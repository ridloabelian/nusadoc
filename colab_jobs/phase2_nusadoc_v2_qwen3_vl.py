#!/usr/bin/env python3
"""Colab GPU training & honest Base vs Fine-Tuned evaluation pipeline for NusaDoc v2.0 (Qwen3-VL-4B LoRA)."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadoc.templates import DOC_GENRES  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
TEST_SPLITS = (
    "test_clean_tables_idr",
    "test_stamp_skew_degraded",
    "test_camera_perspective_shadow",
)
SHARED_6_GENRES = (
    "faktur_pajak_ppn",
    "invoice_b2b_kwitansi",
    "struk_pos_umkm",
    "slip_gaji_pph21",
    "nota_retribusi_pemda",
    "surat_resmi_sk_disposisi",
)
NEW_3_GENRES = (
    "rekening_koran_mutasi",
    "surat_jalan_logistik",
    "formulir_layanan_bpjs_publik",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def parse_json_prediction(raw_text: str) -> dict[str, Any] | None:
    txt = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.DOTALL)
    candidate = m.group(1) if m else txt
    if not candidate.startswith("{"):
        s, e = candidate.find("{"), candidate.rfind("}")
        if s != -1 and e > s:
            candidate = candidate[s : e + 1]
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    if isinstance(val, str):
        digits = re.sub(r"[^\d\-]", "", val)
        if digits and digits != "-":
            try:
                return int(digits)
            except ValueError:
                return None
    return None


def score_prediction(pred: dict[str, Any] | None, gt: dict[str, Any]) -> dict[str, Any]:
    if pred is None:
        return {
            "json_valid": 0.0,
            "doc_type_ok": 0.0,
            "issuer_ok": 0.0,
            "reg_id_ok": 0.0,
            "doc_number_ok": 0.0,
            "doc_date_ok": 0.0,
            "subtotal_ok": 0.0,
            "tax_ok": 0.0,
            "total_ok": 0.0,
            "line_items_ok": 0.0,
            "field_acc": 0.0,
            "exact_record_ok": 0.0,
        }

    doc_type_ok = float(_norm_str(pred.get("doc_type")) == _norm_str(gt["doc_type"]))
    issuer_ok = float(_norm_str(pred.get("issuer_name")) == _norm_str(gt["issuer_name"]))
    reg_id_ok = float(_norm_str(pred.get("issuer_tax_or_reg_id")) == _norm_str(gt["issuer_tax_or_reg_id"]))
    doc_number_ok = float(_norm_str(pred.get("doc_number")) == _norm_str(gt["doc_number"]))
    doc_date_ok = float(_norm_str(pred.get("doc_date")) == _norm_str(gt["doc_date"]))
    subtotal_ok = float(_coerce_int(pred.get("subtotal_idr")) == gt["subtotal_idr"])
    tax_ok = float(_coerce_int(pred.get("tax_or_deduction_idr")) == gt["tax_or_deduction_idr"])
    total_ok = float(_coerce_int(pred.get("total_idr")) == gt["total_idr"])

    pred_items = pred.get("line_items")
    gt_items = gt["line_items"]
    line_items_ok = 0.0
    if isinstance(pred_items, list) and len(pred_items) == len(gt_items):
        all_match = True
        for pi, gi in zip(pred_items, gt_items):
            if not isinstance(pi, dict):
                all_match = False
                break
            if (
                _norm_str(pi.get("description")) != _norm_str(gi["description"])
                or _coerce_int(pi.get("qty")) != gi["qty"]
                or _coerce_int(pi.get("unit_price_idr")) != gi["unit_price_idr"]
                or _coerce_int(pi.get("amount_idr")) != gi["amount_idr"]
            ):
                all_match = False
                break
        line_items_ok = float(all_match)

    checks = [doc_type_ok, issuer_ok, reg_id_ok, doc_number_ok, doc_date_ok, subtotal_ok, tax_ok, total_ok, line_items_ok]
    field_acc = sum(checks) / len(checks)
    exact_record_ok = float(all(c == 1.0 for c in checks))
    return {
        "json_valid": 1.0,
        "doc_type_ok": doc_type_ok,
        "issuer_ok": issuer_ok,
        "reg_id_ok": reg_id_ok,
        "doc_number_ok": doc_number_ok,
        "doc_date_ok": doc_date_ok,
        "subtotal_ok": subtotal_ok,
        "tax_ok": tax_ok,
        "total_ok": total_ok,
        "line_items_ok": line_items_ok,
        "field_acc": field_acc,
        "exact_record_ok": exact_record_ok,
    }


def aggregate_scores(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    keys = [
        "json_valid", "doc_type_ok", "issuer_ok", "reg_id_ok", "doc_number_ok",
        "doc_date_ok", "subtotal_ok", "tax_ok", "total_ok", "line_items_ok", "field_acc", "exact_record_ok",
    ]
    out: dict[str, Any] = {"count": len(records)}
    for k in keys:
        out[k] = round(sum(r[k] for r in records) / len(records), 4)
    return out


def load_jsonl_rows(data_dir: Path, split: str) -> list[dict[str, Any]]:
    rows = []
    for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


class JsonlDocDataset(TorchDataset):
    def __init__(self, data_dir: Path, rows: list[dict[str, Any]]) -> None:
        self.data_dir = data_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        img_path = self.data_dir / row["image_relpath"]
        return {
            "id": row["id"],
            "doc_type": row["doc_type"],
            "image": Image.open(img_path).convert("RGB"),
            "prompt": row["prompt"],
            "target": row["ground_truth_json"],
        }


def make_train_collate_fn(processor: Any):
    assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    m_len = len(assistant_marker)

    def _find_assistant_end(seq: list[int]) -> int:
        for i in range(len(seq) - m_len + 1):
            if seq[i : i + m_len] == assistant_marker:
                return i + m_len
        return len(seq)

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        convs = [
            [
                {"role": "user", "content": [{"type": "image", "image": item["image"]}, {"type": "text", "text": item["prompt"]}]},
                {"role": "assistant", "content": [{"type": "text", "text": item["target"]}]},
            ]
            for item in batch
        ]
        orig_side = processor.tokenizer.padding_side
        processor.tokenizer.padding_side = "right"
        enc = processor.apply_chat_template(
            convs,
            tokenize=True,
            add_generation_prompt=False,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        processor.tokenizer.padding_side = orig_side

        labels = enc["input_ids"].clone()
        for row_idx in range(labels.size(0)):
            seq = enc["input_ids"][row_idx].tolist()
            resp_start = _find_assistant_end(seq)
            if resp_start >= len(seq):
                raise RuntimeError("Assistant marker <|im_start|>assistant\\n not found in encoded sequence.")
            labels[row_idx, :resp_start] = -100
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc

    return collate


def _set_train_mode(model: Any) -> None:
    model.train()
    for target in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if target is not None and hasattr(target, "gradient_checkpointing_enable"):
            try:
                target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                target.gradient_checkpointing_enable()
        if target is not None and hasattr(target, "config"):
            target.config.use_cache = False


def _set_eval_mode(model: Any) -> None:
    model.eval()
    for target in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
        if target is not None and hasattr(target, "gradient_checkpointing_disable"):
            target.gradient_checkpointing_disable()
        if target is not None and hasattr(target, "config"):
            target.config.use_cache = True


@torch.no_grad()
def evaluate_suite(
    model: Any,
    processor: Any,
    data_dir: Path,
    splits: tuple[str, ...],
    batch_size: int = 8,
    max_new_tokens: int = 768,
    ckpt_dir: Path | None = None,
    prefix: str = "eval",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _set_eval_mode(model)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"

    per_split: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    by_genre: dict[str, list[dict[str, Any]]] = {g: [] for g in DOC_GENRES}
    preds_by_id: dict[str, dict[str, Any]] = {}

    def _run_chunk(chunk_rows: list[dict[str, Any]]) -> list[str]:
        imgs = [Image.open(data_dir / r["image_relpath"]).convert("RGB") for r in chunk_rows]
        msgs = [
            [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": r["prompt"]}]}]
            for im, r in zip(imgs, chunk_rows)
        ]
        inputs = processor.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
        in_len = inputs["input_ids"].shape[1]
        return processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

    try:
        for split in splits:
            ckpt_file = ckpt_dir / f"{prefix}_{split}.json" if ckpt_dir is not None else None
            if ckpt_file is not None and ckpt_file.is_file():
                saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
                split_records = saved["records"]
                for r in split_records:
                    preds_by_id[r["id"]] = r
                    by_genre[r["doc_type"]].append(r)
                per_split[split] = aggregate_scores(split_records)
                all_records.extend(split_records)
                print(f"[{prefix}] Loaded checkpoint {split}: {per_split[split]}", flush=True)
                continue

            rows = load_jsonl_rows(data_dir, split)
            split_records = []
            t0 = time.time()
            start = 0
            cur_bs = batch_size
            while start < len(rows):
                chunk = rows[start : start + cur_bs]
                try:
                    decoded = _run_chunk(chunk)
                except torch.cuda.OutOfMemoryError:
                    if cur_bs <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[{prefix}:{split}] OOM at bs={cur_bs * 2}, reducing eval_bs -> {cur_bs}", flush=True)
                    continue

                for r, raw_out in zip(chunk, decoded):
                    gt = json.loads(r["ground_truth_json"])
                    parsed = parse_json_prediction(raw_out)
                    sc = score_prediction(parsed, gt)
                    rec = {
                        "id": r["id"],
                        "split": split,
                        "doc_type": r["doc_type"],
                        "raw_output": raw_out,
                        "parsed": parsed,
                        **sc,
                    }
                    split_records.append(rec)
                    preds_by_id[r["id"]] = rec
                    by_genre[r["doc_type"]].append(rec)

                start += len(chunk)
                if (start % 20 == 0) or start >= len(rows):
                    print(
                        f"[{prefix}:{split}] {start}/{len(rows)} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

            per_split[split] = aggregate_scores(split_records)
            all_records.extend(split_records)
            if ckpt_file is not None:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                ckpt_file.write_text(json.dumps({"records": split_records}, ensure_ascii=False), encoding="utf-8")
            print(f"[{prefix}] Finished {split}: {per_split[split]}", flush=True)
    finally:
        processor.tokenizer.padding_side = orig_side

    shared_6_records = [r for r in all_records if r["doc_type"] in SHARED_6_GENRES]
    new_3_records = [r for r in all_records if r["doc_type"] in NEW_3_GENRES]
    summary = {
        "overall": aggregate_scores(all_records),
        "shared_6_genres": aggregate_scores(shared_6_records),
        "new_3_genres": aggregate_scores(new_3_records),
        "per_split": per_split,
        "per_genre": {g: aggregate_scores(recs) for g, recs in by_genre.items()},
    }
    return summary, preds_by_id


@torch.no_grad()
def compute_val_loss(model: Any, loader: torch.utils.data.DataLoader, compute_dtype: torch.dtype) -> float:
    _set_eval_mode(model)
    losses: list[float] = []
    for batch in loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            out = model(**batch)
        loss_val = float(out.loss.item())
        if not math.isnan(loss_val):
            losses.append(loss_val)
    return round(sum(losses) / max(1, len(losses)), 4)


def make_tarball(src_dir: Path, out_tar: Path) -> None:
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    print(f"[archive] Wrote {out_tar} ({out_tar.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def run_pipeline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    bench_dir = args.bench_dir.resolve()
    lora_dir = args.lora_dir.resolve()
    ckpt_dir = lora_dir / "_checkpoints"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build clean-room v2.0 synthetic dataset if not cached
    audit_path = bench_dir / "dataset_audit.json"
    reuse_bench = False
    if audit_path.is_file():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        reuse_bench = audit_data.get("version") == "2.0.0" and audit_data.get("total_samples") == 2304
    if not reuse_bench:
        print("[phase2] Generating clean-room nusadoc-bench v2.0 dataset (2,304 samples)...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_dataset.py"), "--out-dir", str(bench_dir), "--seed", str(args.seed)],
            check=True,
        )
    else:
        print(f"[phase2] Reusing existing v2.0 {bench_dir}", flush=True)

    # Hardware & dtype detection
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NusaDoc v2.0 Qwen3-VL-4B training.")
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    use_bf16 = cc_major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_native_bf16_lora = vram_gb >= 20 and use_bf16
    quantization_mode = "none_bf16_lora" if use_native_bf16_lora else "4bit_nf4_qlora"
    eval_bs = args.eval_bs if args.eval_bs > 0 else (16 if vram_gb >= 35 else (8 if vram_gb >= 20 else 2))
    train_bs = 4 if (vram_gb >= 35 and args.train_bs == 2 and args.grad_accum == 8) else args.train_bs
    grad_accum = 4 if (vram_gb >= 35 and args.train_bs == 2 and args.grad_accum == 8) else args.grad_accum
    print(
        f"[env] GPU={gpu_name} cc={cc_major}.{cc_minor} VRAM={vram_gb}GB mode={quantization_mode} "
        f"dtype={compute_dtype} train_bs={train_bs} grad_accum={grad_accum} eval_bs={eval_bs}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
    if use_native_bf16_lora:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.enable_input_require_grads()
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=compute_dtype,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_r = 32
    lora_alpha = 64
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Keep trainable LoRA parameters in fp32 for numeric stability
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    train_rows = load_jsonl_rows(bench_dir, "train")
    val_rows = load_jsonl_rows(bench_dir, "validation")
    train_ds = JsonlDocDataset(bench_dir, train_rows)
    val_ds = JsonlDocDataset(bench_dir, val_rows)
    collate_fn = make_train_collate_fn(processor)

    # 2. 60s Smoke Test (forward + backward on mixed sizes + batched KV-cached generate)
    t_smoke = time.time()
    smoke_batch = collate_fn([train_ds[0], train_ds[-1]])
    smoke_dev = {k: v.to(model.device) for k, v in smoke_batch.items()}
    _set_train_mode(model)
    with torch.amp.autocast("cuda", dtype=compute_dtype):
        s_out = model(**smoke_dev)
    s_loss = float(s_out.loss.item())
    if math.isnan(s_loss):
        raise RuntimeError("Smoke test produced NaN loss!")
    s_out.loss.backward()
    model.zero_grad(set_to_none=True)
    supervised_tokens = int((smoke_batch["labels"] != -100).sum().item())

    _set_eval_mode(model)
    if getattr(model, "is_gradient_checkpointing", False):
        raise RuntimeError("gradient_checkpointing remained enabled in eval mode!")
    processor.tokenizer.padding_side = "left"
    g_idxs = [0, 1, len(train_ds) // 2, len(train_ds) - 1]
    g_msgs = [
        [{"role": "user", "content": [{"type": "image", "image": train_ds[i]["image"]}, {"type": "text", "text": train_ds[i]["prompt"]}]}]
        for i in g_idxs
    ]
    g_in = processor.apply_chat_template(
        g_msgs, tokenize=True, add_generation_prompt=True, padding=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    t_gen0 = time.time()
    with torch.no_grad():
        g_out = model.generate(
            **g_in,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )
    gen_dt = time.time() - t_gen0
    if g_out.shape[1] <= g_in["input_ids"].shape[1]:
        raise RuntimeError("Smoke test generate() produced 0 new tokens!")
    print(
        f"[smoke] PASS in {time.time() - t_smoke:.1f}s: loss={s_loss:.4f} supervised_tokens={supervised_tokens} "
        f"gen_bs4_64tok={gen_dt:.1f}s gen_tokens={g_out.shape[1] - g_in['input_ids'].shape[1]}",
        flush=True,
    )

    # 3. Untuned Base Model Baseline Evaluation via disable_adapter() across 324 unseen docs
    t_base = time.time()
    base_ckpt_json = ckpt_dir / "base_summary.json"
    with model.disable_adapter():
        base_summary, base_preds = evaluate_suite(
            model,
            processor,
            bench_dir,
            TEST_SPLITS,
            batch_size=eval_bs,
            max_new_tokens=768,
            ckpt_dir=ckpt_dir,
            prefix="base",
        )
    base_elapsed = round(time.time() - t_base, 1)
    base_ckpt_json.write_text(json.dumps(base_summary, indent=2), encoding="utf-8")
    print(
        f"[base_eval] Done in {base_elapsed}s: overall={base_summary['overall']} "
        f"shared_6={base_summary['shared_6_genres']}",
        flush=True,
    )

    # 4. LoRA Supervised Fine-Tuning (2 full epochs, 1800 train documents, ~225 opt steps)
    _set_train_mode(model)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=train_bs,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=train_bs,
        shuffle=False,
        collate_fn=collate_fn,
    )

    total_opt_steps = max(1, math.ceil((len(train_loader) * args.epochs) / grad_accum))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(4, int(0.06 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    history_steps: list[dict[str, Any]] = []
    epoch_val_losses: list[dict[str, Any]] = []
    t_train = time.time()
    opt_step = 0
    global_micro = 0
    running_loss = 0.0
    micro_count = 0
    total_micro_batches = len(train_loader) * args.epochs

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        _set_train_mode(model)
        for step_idx, batch in enumerate(train_loader):
            batch_dev = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = model(**batch_dev)
                loss = out.loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1
            global_micro += 1

            is_final_micro = global_micro == total_micro_batches
            if global_micro % grad_accum == 0 or is_final_micro:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                    avg_l = round(running_loss / max(1, micro_count), 4)
                    lr_now = round(float(scheduler.get_last_lr()[0]), 7)
                    history_steps.append(
                        {"step": opt_step, "epoch": round(epoch + (step_idx + 1) / len(train_loader), 3), "loss": avg_l, "lr": lr_now}
                    )
                    print(f"[train] step={opt_step}/{total_opt_steps} loss={avg_l} lr={lr_now} elapsed={time.time() - t_train:.1f}s", flush=True)
                    running_loss = 0.0
                    micro_count = 0

        ep_val_loss = compute_val_loss(model, val_loader, compute_dtype=compute_dtype)
        epoch_val_losses.append({"epoch": epoch + 1, "val_loss": ep_val_loss})
        print(f"[train] Epoch {epoch + 1}/{args.epochs} val_loss={ep_val_loss}", flush=True)

    val_loss = epoch_val_losses[-1]["val_loss"]
    train_elapsed = round(time.time() - t_train, 1)
    print(f"[train] Finished {opt_step} steps in {train_elapsed}s | val_loss={val_loss}", flush=True)

    # Save LoRA adapter + processor immediately before post-eval
    model.save_pretrained(lora_dir)
    processor.save_pretrained(lora_dir)

    # 5. Post-Train Fine-Tuned Evaluation on exact same 324 unseen test documents
    t_ft = time.time()
    ft_summary, ft_preds = evaluate_suite(
        model,
        processor,
        bench_dir,
        TEST_SPLITS,
        batch_size=eval_bs,
        max_new_tokens=768,
        ckpt_dir=ckpt_dir,
        prefix="finetuned",
    )
    ft_elapsed = round(time.time() - t_ft, 1)
    print(
        f"[ft_eval] Done in {ft_elapsed}s: overall={ft_summary['overall']} "
        f"shared_6={ft_summary['shared_6_genres']}",
        flush=True,
    )

    # Build Showcase Comparison JSON (18 samples) for nusadoc-playground
    showcase_raw = json.loads((bench_dir / "showcase_manifest.json").read_text(encoding="utf-8"))
    showcase_out = []
    for item in showcase_raw:
        sid = item["id"]
        bp = base_preds[sid]
        fp = ft_preds[sid]
        showcase_out.append(
            {
                **item,
                "base_output": bp["parsed"] or {"raw_text": bp["raw_output"]},
                "base_scores": {k: bp[k] for k in ("json_valid", "doc_number_ok", "total_ok", "line_items_ok", "field_acc", "exact_record_ok")},
                "finetuned_output": fp["parsed"] or {"raw_text": fp["raw_output"]},
                "finetuned_scores": {k: fp[k] for k in ("json_valid", "doc_number_ok", "total_ok", "line_items_ok", "field_acc", "exact_record_ok")},
            }
        )
    (lora_dir / "showcase_samples.json").write_text(json.dumps(showcase_out, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_metrics = {
        "version": "2.0.0",
        "model_id": "ridloabelian/nusadoc-v2-qwen3-vl-4b-lora",
        "base_model": BASE_MODEL_ID,
        "dataset": "ridloabelian/nusadoc-v2-bench",
        "shared_6_genres": list(SHARED_6_GENRES),
        "new_3_genres": list(NEW_3_GENRES),
        "hardware": {
            "gpu": gpu_name,
            "cc": f"{cc_major}.{cc_minor}",
            "vram_gb": vram_gb,
            "dtype": str(compute_dtype),
            "quantization": quantization_mode,
        },
        "training": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "epochs": args.epochs,
            "train_bs": train_bs,
            "grad_accum": grad_accum,
            "optimizer_steps": opt_step,
            "lr": args.lr,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "val_loss": val_loss,
            "train_seconds": train_elapsed,
        },
        "eval_seconds": {"base": base_elapsed, "finetuned": ft_elapsed},
        "base": base_summary,
        "finetuned": ft_summary,
    }
    (lora_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (lora_dir / "training_history.json").write_text(
        json.dumps({"steps": history_steps, "val_loss": val_loss, "epoch_val_losses": epoch_val_losses}, indent=2),
        encoding="utf-8",
    )

    # Clean checkpoints folder before checksum & tarball packaging
    for p in ckpt_dir.glob("*"):
        p.unlink()
    ckpt_dir.rmdir()

    ck_lines = []
    for fpath in sorted(p for p in lora_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = fpath.relative_to(lora_dir).as_posix()
        ck_lines.append(f"{sha256_file(fpath)}  {rel}")
    (lora_dir / "checksums.sha256").write_text("\n".join(ck_lines) + "\n", encoding="utf-8")

    make_tarball(bench_dir, args.out_root / "out_nusadoc_v2_bench.tar.gz")
    make_tarball(lora_dir, args.out_root / "out_nusadoc_v2_lora.tar.gz")
    print("[phase2_nusadoc_v2] ALL DONE.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NusaDoc v2.0 Qwen3-VL-4B LoRA Colab Trainer & Evaluator")
    parser.add_argument("--out-root", type=Path, default=Path("."))
    parser.add_argument("--bench-dir", type=Path, default=Path("out_nusadoc_v2_bench"))
    parser.add_argument("--lora-dir", type=Path, default=Path("out_nusadoc_v2_lora"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-bs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
