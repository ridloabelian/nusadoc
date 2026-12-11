#!/usr/bin/env python3
"""Colab A100 GPU training, Base vs NusaDoc v3.0 eval (n=432), and multimodal GGUF export + llama-mtmd-cli smoke test."""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import io
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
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

from nusadoc.evaluator_v3 import (  # noqa: E402
    aggregate_scores_v3,
    parse_json_prediction_v3,
    score_prediction_v3,
    summarize_suite_v3,
)
from nusadoc.templates_v3 import V3_DOC_GENRES, V3_NEW_3_GENRES, V3_SHARED_9_GENRES, V3_VERSION  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DATASET_REPO_ID = "ridloabelian/nusadoc-v3-bench"
LORA_REPO_ID = "ridloabelian/nusadoc-v3-qwen3-vl-8b-lora"
GGUF_REPO_ID = "ridloabelian/nusadoc-v3-qwen3-vl-8b-gguf"
LLAMA_CPP_TAG = "b13097"
LLAMA_CPP_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-x64.tar.gz"
)
MIN_PIXELS = 256 * 32 * 32
MAX_PIXELS = 640 * 896

TEST_SPLITS_V3: tuple[str, ...] = (
    "test_clean",
    "test_stamp_skew_degraded",
    "test_camera_perspective_shadow",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_disk(label: str) -> None:
    target = "/content" if Path("/content").exists() else str(Path.cwd())
    du = shutil.disk_usage(target)
    print(
        f"[disk:{label}] free={du.free / (1024**3):.1f} GB / total={du.total / (1024**3):.1f} GB",
        flush=True,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(target_dir: Path) -> None:
    lines: list[str] = []
    for fpath in sorted(p for p in target_dir.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = fpath.relative_to(target_dir).as_posix()
        lines.append(f"{sha256_file(fpath)}  {rel}")
    (target_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str] | int:
    print(f"+ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def materialize_hub_parquet_dataset(hub_dir: Path, out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Extract exact HF Hub Parquet shards + images locally so training/eval uses identical Hub pixels."""
    splits_rows: dict[str, list[dict[str, Any]]] = {}
    img_root = out_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", *TEST_SPLITS_V3):
        pq_files = sorted((hub_dir / "data").glob(f"{split}-*.parquet"))
        if not pq_files:
            raise FileNotFoundError(f"Missing Parquet shard for split={split} under {hub_dir / 'data'}")
        split_img_dir = img_root / split
        split_img_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for pqf in pq_files:
            table = pq.read_table(pqf)
            cols = table.to_pydict()
            n = len(cols["id"])
            for i in range(n):
                sid = cols["id"][i]
                img_bytes = cols["image"][i]["bytes"]
                relpath = f"images/{split}/{sid}.jpg"
                img_dest = out_dir / relpath
                if not img_dest.is_file():
                    img_dest.write_bytes(img_bytes)
                rows.append(
                    {
                        "id": sid,
                        "image_relpath": relpath,
                        "split": cols["split"][i],
                        "doc_type": cols["doc_type"][i],
                        "prompt": cols["prompt"][i],
                        "ground_truth_json": cols["ground_truth_json"][i],
                        "issuer_name": cols["issuer_name"][i],
                        "doc_number": cols["doc_number"][i],
                        "effects": cols["effects"][i],
                        "width": cols["width"][i],
                        "height": cols["height"][i],
                    }
                )
        splits_rows[split] = rows
        print(f"[hub_parquet] Materialized {split}: {len(rows)} samples", flush=True)
    return splits_rows


class DocV3Dataset(TorchDataset):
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
def evaluate_suite_v3(
    model: Any,
    processor: Any,
    data_dir: Path,
    splits_rows: dict[str, list[dict[str, Any]]],
    test_sha256: str,
    batch_size: int = 8,
    max_new_tokens: int = 1024,
    ckpt_dir: Path | None = None,
    prefix: str = "eval",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _set_eval_mode(model)
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"

    per_split: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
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
        for split in TEST_SPLITS_V3:
            ckpt_file = ckpt_dir / f"{prefix}_{split}_{test_sha256[:12]}.json" if ckpt_dir is not None else None
            if ckpt_file is not None and ckpt_file.is_file():
                saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if saved.get("test_sha256") == test_sha256:
                    split_records = saved["records"]
                    for r in split_records:
                        preds_by_id[r["id"]] = r
                    per_split[split] = aggregate_scores_v3(split_records)
                    all_records.extend(split_records)
                    print(f"[{prefix}] Loaded SHA-verified checkpoint {split}: {per_split[split]}", flush=True)
                    continue

            rows = splits_rows[split]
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
                    parsed = parse_json_prediction_v3(raw_out)
                    sc = score_prediction_v3(parsed, gt)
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

                start += len(chunk)
                if (start % 24 == 0) or start >= len(rows):
                    print(
                        f"[{prefix}:{split}] {start}/{len(rows)} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

            per_split[split] = aggregate_scores_v3(split_records)
            all_records.extend(split_records)
            if ckpt_file is not None:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                ckpt_file.write_text(
                    json.dumps({"test_sha256": test_sha256, "records": split_records}, ensure_ascii=False),
                    encoding="utf-8",
                )
            print(f"[{prefix}] Finished {split}: {per_split[split]}", flush=True)
    finally:
        processor.tokenizer.padding_side = orig_side

    summary = summarize_suite_v3(all_records, per_split)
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
        if math.isfinite(loss_val):
            losses.append(loss_val)
    return round(sum(losses) / max(1, len(losses)), 4)


def find_binary(root: Path, name: str) -> Path:
    matches = [p for p in root.rglob(name) if p.is_file()]
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    os.chmod(matches[0], 0o755)
    return matches[0]


def validate_gguf_file(gguf_path: Path, min_bytes: int) -> dict[str, Any]:
    raw_hdr = gguf_path.read_bytes()[:8]
    if len(raw_hdr) < 8 or raw_hdr[:4] != b"GGUF":
        raise RuntimeError(f"Invalid GGUF magic header in {gguf_path}: {raw_hdr!r}")
    gguf_ver = struct.unpack("<I", raw_hdr[4:8])[0]
    size_bytes = gguf_path.stat().st_size
    if size_bytes < min_bytes:
        raise RuntimeError(f"GGUF file unexpectedly small ({size_bytes} < {min_bytes}): {gguf_path}")
    info = {
        "filename": gguf_path.name,
        "magic": "GGUF",
        "version": gguf_ver,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": sha256_file(gguf_path),
    }
    print(
        f"[gguf] Validated {gguf_path.name}: magic=b'GGUF' version={gguf_ver} size={info['size_mb']} MB sha256={info['sha256']}",
        flush=True,
    )
    return info


def prepare_llama_cpp(work_root: Path) -> tuple[Path, Path]:
    llama_cpp_dir = work_root / "llama.cpp"
    if not (llama_cpp_dir / "convert_hf_to_gguf.py").is_file():
        run_cmd(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                LLAMA_CPP_TAG,
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_cpp_dir),
            ]
        )

    llama_bin_dir = work_root / "llama-bin"
    if not llama_bin_dir.exists():
        llama_bin_dir.mkdir(parents=True, exist_ok=True)
        tar_path = work_root / "llama-bin.tar.gz"
        print(f"[gguf] Downloading {LLAMA_CPP_TAR_URL}...", flush=True)
        urllib.request.urlretrieve(LLAMA_CPP_TAR_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(llama_bin_dir)
        tar_path.unlink()

    missing: list[str] = []
    for mod in ("gguf", "sentencepiece", "google.protobuf"):
        try:
            __import__(mod)
        except ImportError:
            missing.append("protobuf" if mod == "google.protobuf" else mod)
    if missing:
        print(f"[gguf] Installing missing converter packages: {missing}", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])

    return llama_cpp_dir, llama_bin_dir


def build_modelfile() -> str:
    return """FROM ./nusadoc-v3-qwen3-vl-8b-Q4_K_M.gguf
FROM ./mmproj-nusadoc-v3-qwen3-vl-8b-f16.gguf

PARAMETER temperature 0
PARAMETER num_ctx 8192
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"

TEMPLATE \"\"\"{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ if .Images }}{{ range .Images }}<|vision_start|><|image_pad|><|vision_end|>{{ end }}{{ end }}{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
\"\"\"
"""


def export_multimodal_gguf(
    lora_dir: Path,
    gguf_dir: Path,
    work_root: Path,
    smoke_row: dict[str, Any],
    smoke_image_path: Path,
) -> dict[str, Any]:
    """Merge Qwen3-VL-8B LoRA, export Q4_K_M + mmproj-f16 GGUF, and run live llama-mtmd-cli smoke test."""
    gguf_dir.mkdir(parents=True, exist_ok=True)
    print_disk("gguf_start")
    llama_cpp_dir, llama_bin_dir = prepare_llama_cpp(work_root)

    quantize_bin = find_binary(llama_bin_dir, "llama-quantize")
    mtmd_bin = find_binary(llama_bin_dir, "llama-mtmd-cli")
    bin_env = os.environ.copy()
    ld_prev = bin_env.get("LD_LIBRARY_PATH", "")
    bin_env["LD_LIBRARY_PATH"] = f"{quantize_bin.parent}:{ld_prev}" if ld_prev else str(quantize_bin.parent)

    # 1. Merge LoRA into Qwen/Qwen3-VL-8B-Instruct in bfloat16 on CPU/RAM and reclaim HF cache
    merged_dir = work_root / "nusadoc_v3_merged_bf16"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    print(f"[merge] Merging {lora_dir} into {BASE_MODEL_ID} (bfloat16)...", flush=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
    AutoProcessor.from_pretrained(str(lora_dir)).save_pretrained(merged_dir)

    del base_model, peft_model, merged
    gc.collect()

    hf_hub_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub_cache.exists():
        print(f"[disk] Cleaning HF cache at {hf_hub_cache}...", flush=True)
        shutil.rmtree(hf_hub_cache, ignore_errors=True)
    print_disk("after_merge_and_cache_clean")

    # 2. Export language backbone F16 -> Q4_K_M, deleting intermediate f16 promptly
    hf_converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    f16_gguf = work_root / "nusadoc-v3-qwen3-vl-8b-f16.gguf"
    q4_gguf = gguf_dir / "nusadoc-v3-qwen3-vl-8b-Q4_K_M.gguf"
    mmproj_gguf = gguf_dir / "mmproj-nusadoc-v3-qwen3-vl-8b-f16.gguf"

    run_cmd([sys.executable, str(hf_converter), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_gguf)])
    run_cmd([str(quantize_bin), str(f16_gguf), str(q4_gguf), "Q4_K_M"], env=bin_env)
    f16_gguf.unlink(missing_ok=True)
    print_disk("after_q4km_and_f16_delete")

    # 3. Export vision projector (--mmproj) in F16; if b13097 fails, fallback to upstream master check
    mm_cmd = [sys.executable, str(hf_converter), str(merged_dir), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj_gguf)]
    rc = run_cmd(mm_cmd, check=False)
    if rc != 0 or not mmproj_gguf.is_file():
        print("[gguf] b13097 --mmproj failed; attempting latest upstream llama.cpp master...", flush=True)
        master_dir = work_root / "llama.cpp-master"
        if master_dir.exists():
            shutil.rmtree(master_dir)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(master_dir)])
        master_conv = master_dir / "convert_hf_to_gguf.py"
        rc2 = run_cmd([sys.executable, str(master_conv), str(merged_dir), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj_gguf)], check=False)
        if rc2 != 0 or not mmproj_gguf.is_file():
            raise RuntimeError("Qwen3-VL --mmproj export failed on both llama.cpp b13097 and upstream master!")

    shutil.rmtree(merged_dir, ignore_errors=True)
    print_disk("after_mmproj_and_merged_delete")

    q4_info = validate_gguf_file(q4_gguf, min_bytes=3_500_000_000)
    mmproj_info = validate_gguf_file(mmproj_gguf, min_bytes=300_000_000)

    # 4. Write Modelfile
    (gguf_dir / "Modelfile").write_text(build_modelfile(), encoding="utf-8")

    # 5. Mandatory live llama-mtmd-cli smoke test on unseen test sample PNG
    smoke_png = work_root / f"{smoke_row['id']}.png"
    Image.open(smoke_image_path).convert("RGB").save(smoke_png, format="PNG")
    smoke_cmd = [
        str(mtmd_bin),
        "-m",
        str(q4_gguf),
        "--mmproj",
        str(mmproj_gguf),
        "--image",
        str(smoke_png),
        "-p",
        smoke_row["prompt"],
        "--temp",
        "0.0",
        "-t",
        str(min(8, os.cpu_count() or 4)),
        "-n",
        "512",
    ]
    print(f"[gguf_smoke] Running: {' '.join(smoke_cmd)}", flush=True)
    t_s0 = time.time()
    proc = subprocess.run(
        smoke_cmd,
        env=bin_env,
        text=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=600,
    )
    smoke_elapsed = round(time.time() - t_s0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-mtmd-cli smoke test failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    raw_stdout = proc.stdout.strip()
    parsed = parse_json_prediction_v3(raw_stdout)
    gt = json.loads(smoke_row["ground_truth_json"])
    scores = score_prediction_v3(parsed, gt)
    print(f"[gguf_smoke] elapsed={smoke_elapsed}s parsed_valid={parsed is not None} scores={scores}", flush=True)
    print(f"[gguf_smoke] Output preview:\n{raw_stdout[:600]}", flush=True)
    if parsed is None:
        raise RuntimeError(f"llama-mtmd-cli did not return valid JSON!\nSTDOUT:\n{raw_stdout}\nSTDERR:\n{proc.stderr[-1000:]}")

    smoke_report = {
        "sample_id": smoke_row["id"],
        "split": smoke_row["split"],
        "doc_type": smoke_row["doc_type"],
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "binary": mtmd_bin.name,
        "model_file": q4_gguf.name,
        "mmproj_file": mmproj_gguf.name,
        "elapsed_seconds": smoke_elapsed,
        "exit_code": proc.returncode,
        "prompt": smoke_row["prompt"],
        "raw_output": raw_stdout,
        "parsed_json": parsed,
        "ground_truth": gt,
        "scores": scores,
    }
    (gguf_dir / "gguf_smoke_test.json").write_text(
        json.dumps(smoke_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "llama_cpp_tag": LLAMA_CPP_TAG,
        "q4_k_m": q4_info,
        "mmproj_f16": mmproj_info,
        "smoke_test": {
            "sample_id": smoke_row["id"],
            "doc_type": smoke_row["doc_type"],
            "json_valid": scores["json_valid"],
            "field_acc": scores["field_acc"],
            "exact_record_ok": scores["exact_record_ok"],
            "elapsed_seconds": smoke_elapsed,
        },
    }


def build_inference_example() -> str:
    return """#!/usr/bin/env python3
\"\"\"Minimal inference example for NusaDoc v3.0 (Qwen3-VL-8B-Instruct + PEFT LoRA).\"\"\"

from __future__ import annotations

import sys
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
ADAPTER_REPO = "ridloabelian/nusadoc-v3-qwen3-vl-8b-lora"

DEFAULT_PROMPT = (
    "Ekstrak seluruh data dokumen, formulir tulisan tangan, hasil laboratorium medis, atau grafik infografis Indonesia ini "
    "ke SATU objek JSON ringkas satu baris (tanpa indentasi atau teks di luar JSON). "
    "Kunci umum wajib: doc_type, issuer_name, issuer_tax_or_reg_id, doc_number, doc_date, recipient_name, line_items, dan summary_markdown."
)


def extract_document(image_path: Path, model_dir: str = ADAPTER_REPO) -> str:
    processor = AutoProcessor.from_pretrained(model_dir, min_pixels=256 * 32 * 32, max_pixels=768 * 1024)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    base = Qwen3VLForConditionalGeneration.from_pretrained(BASE_MODEL, device_map="auto", torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, model_dir).eval()

    img = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": DEFAULT_PROMPT}]}]
    inputs = processor.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False, use_cache=True)
    return processor.batch_decode(gen_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python inference_example.py <path_to_doc_image> [local_adapter_dir]")
    print(extract_document(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else ADAPTER_REPO))
"""


def build_lora_model_card(metrics: dict[str, Any]) -> str:
    bo = metrics["base"]["overall"]
    fo = metrics["finetuned"]["overall"]
    bs9 = metrics["base"]["shared_9_genres"]
    fs9 = metrics["finetuned"]["shared_9_genres"]
    bn3 = metrics["base"]["new_3_genres"]
    fn3 = metrics["finetuned"]["new_3_genres"]
    hw = metrics["hardware"]
    tr = metrics["training"]
    return f"""---
language:
  - id
  - en
license: apache-2.0
library_name: peft
pipeline_tag: image-text-to-text
base_model: {BASE_MODEL_ID}
datasets:
  - {DATASET_REPO_ID}
tags:
  - nusastack
  - nusadoc-v3
  - indonesian
  - document-ai
  - ocr
  - handwriting
  - lab-report
  - bps-infographics
  - qwen3-vl
  - lora
---

# NusaDoc v3.0 (`{LORA_REPO_ID}`)

**NusaDoc v3.0** adalah pembaruan Stage-0 untuk ekosistem **[NusaStack](https://github.com/ridloabelian/nusastack)** di atas **`{BASE_MODEL_ID}` (`Apache-2.0`)** dengan cakupan **`12` genre visual Indonesia** (`9` genre keuangan/administrasi + **`3` genre baru**: `formulir_tulisan_tangan`, `hasil_lab_medis`, `grafik_infografis_bps`).

- **Standalone Multimodal GGUF (`Q4_K_M` + `mmproj-f16`):** [`{GGUF_REPO_ID}`](https://huggingface.co/{GGUF_REPO_ID})
- **Benchmark Clean-Room 12 Genre:** [`{DATASET_REPO_ID}`](https://huggingface.co/datasets/{DATASET_REPO_ID}) (`test_sha256`: `{metrics['test_sha256']}`)
- **Live Playground:** [`ridloabelian/nusadoc-playground`](https://huggingface.co/spaces/ridloabelian/nusadoc-playground)
- **GitHub (`v3.0.0`):** [`github.com/ridloabelian/nusadoc`](https://github.com/ridloabelian/nusadoc)

## Evaluasi Unseen (`n = 432` Dokumen × 12 Genre × 3 Kondisi Visual)

Dilatih pada **{hw['gpu']} ({hw['vram_gb']} GB VRAM, `{hw['quantization']}`, `torch.bfloat16`, `LoRA r={tr['lora_r']}, alpha={tr['lora_alpha']}`)** selama `{tr['epochs']}` epoch (`{tr['optimizer_steps']}` optimizer step, `effective_bs={tr['effective_bs']}`, `lr={tr['lr']}`, `val_loss={tr['val_loss']}`).

| Cakupan Uji | Sampel | Base Exact | **NusaDoc v3.0 Exact** | Base Field Acc | **NusaDoc v3.0 Field Acc** | Base Line Items | **NusaDoc v3.0 Line Items** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`12` Genre)** | {fo['count']} | {bo['exact_record_ok']*100:.2f}% | **{fo['exact_record_ok']*100:.2f}%** ({(fo['exact_record_ok']-bo['exact_record_ok'])*100:+.2f} pp) | {bo['field_acc']*100:.2f}% | **{fo['field_acc']*100:.2f}%** | {bo['line_items_ok']*100:.2f}% | **{fo['line_items_ok']*100:.2f}%** |
| **Shared `9` Genre** | {fs9['count']} | {bs9['exact_record_ok']*100:.2f}% | **{fs9['exact_record_ok']*100:.2f}%** | {bs9['field_acc']*100:.2f}% | **{fs9['field_acc']*100:.2f}%** | {bs9['line_items_ok']*100:.2f}% | **{fs9['line_items_ok']*100:.2f}%** |
| **New `3` Genre** | {fn3['count']} | {bn3['exact_record_ok']*100:.2f}% | **{fn3['exact_record_ok']*100:.2f}%** ({(fn3['exact_record_ok']-bn3['exact_record_ok'])*100:+.2f} pp) | {bn3['field_acc']*100:.2f}% | **{fn3['field_acc']*100:.2f}%** | {bn3['line_items_ok']*100:.2f}% | **{fn3['line_items_ok']*100:.2f}%** |
"""


def build_gguf_model_card(metrics: dict[str, Any], gguf_meta: dict[str, Any]) -> str:
    q4 = gguf_meta["q4_k_m"]
    mm = gguf_meta["mmproj_f16"]
    bo = metrics["base"]["overall"]
    fo = metrics["finetuned"]["overall"]
    sm = gguf_meta["smoke_test"]
    return f"""---
license: apache-2.0
base_model:
  - {BASE_MODEL_ID}
  - {LORA_REPO_ID}
base_model_relation: quantized
library_name: gguf
pipeline_tag: image-text-to-text
tags:
  - gguf
  - mmproj
  - multimodal
  - qwen3-vl
  - indonesian
  - ocr
  - nusadoc-v3
  - ollama
  - llama-cpp
---

# NusaDoc v3.0 Multimodal GGUF (`{GGUF_REPO_ID}`)

Bobot **GGUF Multimodal** (model bahasa `Q4_K_M` + proyektor visi **`mmproj` F16**) dari **NusaDoc v3.0** (`{BASE_MODEL_ID}` + `{LORA_REPO_ID}`), diekspor menggunakan `llama.cpp` release `{gguf_meta['llama_cpp_tag']}`.

## File Tersedia & Checksum SHA-256

| File | Tipe | Ukuran | SHA-256 |
|---|---|---:|---|
| `{q4['filename']}` | Language Model `Q4_K_M` | {q4['size_mb']/1024:.2f} GB | `{q4['sha256']}` |
| `{mm['filename']}` | Vision Projector `mmproj F16` | {mm['size_mb']:.1f} MB | `{mm['sha256']}` |
| `Modelfile` | Ollama Multimodal `Modelfile` | - | Lihat `checksums.sha256` |
| `gguf_smoke_test.json` | Bukti Uji Live `llama-mtmd-cli` | - | Lihat `checksums.sha256` |

## Cara Pakai Multimodal (Ollama & `llama-mtmd-cli`)

### 1. Ollama Lokal dengan `Modelfile`

```bash
hf download {GGUF_REPO_ID} --local-dir ./nusadoc-v3-gguf
cd nusadoc-v3-gguf
ollama create nusadoc-v3 -f Modelfile
ollama run nusadoc-v3 "Ekstrak dokumen ini ke JSON" --image ./dokumen.png
```

### 2. `llama.cpp` (`llama-mtmd-cli`)

```bash
llama-mtmd-cli \\
  -m {q4['filename']} \\
  --mmproj {mm['filename']} \\
  --image dokumen.png \\
  -p "Ekstrak seluruh data dokumen ini ke SATU objek JSON ringkas." \\
  --temp 0.0 -n 512
```

## Ringkasan Evaluasi Unseen (`n = 432`) & Live Smoke Test

- **Overall Exact Record (`12` Genre):** `{bo['exact_record_ok']*100:.2f}%` -> **`{fo['exact_record_ok']*100:.2f}%`** (`Field Acc`: `{bo['field_acc']*100:.2f}%` -> **`{fo['field_acc']*100:.2f}%`**)
- **`llama-mtmd-cli` Live Smoke Test (`{sm['sample_id']}`):** `json_valid={sm['json_valid']}`, `field_acc={sm['field_acc']*100:.2f}%`, `exact_record_ok={sm['exact_record_ok']*100:.2f}%` (`{sm['elapsed_seconds']}s`) — lihat [`gguf_smoke_test.json`](./gguf_smoke_test.json).
"""


def run_pipeline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_root = args.out_root.resolve()
    local_bench_dir = args.local_bench_dir.resolve()
    hub_bench_dir = args.hub_bench_dir.resolve()
    work_bench_dir = args.work_bench_dir.resolve()
    lora_dir = args.lora_dir.resolve()
    gguf_dir = args.gguf_dir.resolve()
    work_root = args.work_root.resolve()
    ckpt_dir = lora_dir / "_checkpoints"

    for d in (out_root, lora_dir, ckpt_dir, work_root):
        d.mkdir(parents=True, exist_ok=True)
    print_disk("pipeline_start")

    # 0. Verify HF Hub authentication upfront (never print token)
    token_file = Path("/content/.hf_token")
    hf_token: str | None = None
    hf_api: Any = None
    if args.upload_hf:
        from huggingface_hub import HfApi

        if not token_file.is_file():
            raise RuntimeError(f"--upload-hf requested but {token_file} not found!")
        hf_token = token_file.read_text(encoding="utf-8").strip()
        if not hf_token:
            raise RuntimeError(f"{token_file} is empty!")
        hf_api = HfApi(token=hf_token)
        who = hf_api.whoami()
        print(f"[phase3] HF Hub authenticated as: {who.get('name', 'unknown')}", flush=True)

    try:
        _run_pipeline_body(
            args=args,
            out_root=out_root,
            local_bench_dir=local_bench_dir,
            hub_bench_dir=hub_bench_dir,
            work_bench_dir=work_bench_dir,
            lora_dir=lora_dir,
            gguf_dir=gguf_dir,
            work_root=work_root,
            ckpt_dir=ckpt_dir,
            hf_token=hf_token,
            hf_api=hf_api,
        )
    finally:
        if args.upload_hf and args.stage in ("all", "gguf") and token_file.is_file():
            token_file.unlink(missing_ok=True)


def _run_pipeline_body(
    args: argparse.Namespace,
    out_root: Path,
    local_bench_dir: Path,
    hub_bench_dir: Path,
    work_bench_dir: Path,
    lora_dir: Path,
    gguf_dir: Path,
    work_root: Path,
    ckpt_dir: Path,
    hf_token: str | None,
    hf_api: Any,
) -> None:
    # 1. Verify clean-room generator + strict SHA-256 parity between local test manifest & HF Hub
    sha_cache = work_bench_dir / "_verified_test_sha256.txt"
    if sha_cache.is_file() and (hub_bench_dir / "test.jsonl").is_file() and (work_bench_dir / "images").is_dir():
        test_sha256 = sha_cache.read_text(encoding="utf-8").strip()
        print(f"[phase3] Reusing SHA-verified Hub dataset (test_sha256={test_sha256})", flush=True)
        splits_rows = materialize_hub_parquet_dataset(hub_bench_dir, work_bench_dir)
    else:
        print("[phase3] Auditing 12-genre dataset generator & verifying HF Hub test_sha256 parity...", flush=True)
        run_cmd([sys.executable, str(ROOT / "scripts" / "build_dataset_v3.py"), "--audit-only"])
        if local_bench_dir.exists():
            shutil.rmtree(local_bench_dir)
        run_cmd([sys.executable, str(ROOT / "scripts" / "build_dataset_v3.py"), "--out-dir", str(local_bench_dir), "--test-only"])
        local_test_sha = sha256_file(local_bench_dir / "test.jsonl")

        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            local_dir=str(hub_bench_dir),
            token=hf_token,
        )
        hub_test_sha = sha256_file(hub_bench_dir / "test.jsonl")
        if local_test_sha != hub_test_sha:
            raise RuntimeError(f"HF Hub test.jsonl SHA-256 mismatch! local={local_test_sha} vs hub={hub_test_sha}")
        test_sha256 = hub_test_sha
        print(f"[phase3] Verified local test.jsonl == HF {DATASET_REPO_ID} test.jsonl (test_sha256={test_sha256})", flush=True)

        splits_rows = materialize_hub_parquet_dataset(hub_bench_dir, work_bench_dir)
        sha_cache.write_text(test_sha256, encoding="utf-8")
        shutil.rmtree(local_bench_dir, ignore_errors=True)
    print_disk("after_dataset_sync")

    # Fast path for GGUF-only stage (no GPU model loading needed!)
    if args.stage == "gguf":
        eval_metrics = json.loads((lora_dir / "eval_metrics.json").read_text(encoding="utf-8"))
        smoke_candidates = [r for r in splits_rows["test_clean"] if r["doc_type"] == "formulir_tulisan_tangan"]
        smoke_row = smoke_candidates[0] if smoke_candidates else splits_rows["test_clean"][0]
        smoke_image_path = work_bench_dir / smoke_row["image_relpath"]
        gguf_meta = export_multimodal_gguf(lora_dir, gguf_dir, work_root, smoke_row, smoke_image_path)
        eval_metrics["gguf"] = gguf_meta
        (lora_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_root / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_checksums(lora_dir)
        (gguf_dir / "README.md").write_text(build_gguf_model_card(eval_metrics, gguf_meta), encoding="utf-8")
        write_checksums(gguf_dir)
        if args.upload_hf and hf_api is not None:
            hf_api.create_repo(repo_id=GGUF_REPO_ID, repo_type="model", private=False, exist_ok=True)
            hf_api.upload_folder(
                folder_path=str(gguf_dir),
                repo_id=GGUF_REPO_ID,
                repo_type="model",
                commit_message="Upload NusaDoc v3.0 multimodal Q4_K_M + mmproj-f16 GGUF, Modelfile, and live smoke test",
            )
            hf_api.upload_file(
                path_or_fileobj=str(lora_dir / "eval_metrics.json"),
                path_in_repo="eval_metrics.json",
                repo_id=LORA_REPO_ID,
                repo_type="model",
                commit_message="Record verified multimodal GGUF SHA-256s and smoke test in eval_metrics.json",
            )
            hf_api.upload_file(
                path_or_fileobj=str(lora_dir / "checksums.sha256"),
                path_in_repo="checksums.sha256",
                repo_id=LORA_REPO_ID,
                repo_type="model",
                commit_message="Update checksums.sha256 after GGUF metadata sync",
            )
            print(f"[hf_upload] Uploaded Multimodal GGUF repo https://huggingface.co/{GGUF_REPO_ID} and updated LoRA metrics.", flush=True)
        print("[phase3_nusadoc_v3] STAGE gguf DONE.", flush=True)
        return

    # 2. Hardware validation (A100/H100 -> native_bf16_lora; L4 22GB -> nf4_qlora_bf16_compute)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for NusaDoc v3.0 Qwen3-VL-8B training.")
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
    if not use_bf16 or vram_gb < 20.0:
        raise RuntimeError(
            f"NusaDoc v3.0 Qwen3-VL-8B requires L4-22GB+ or A100-40GB+ bf16 GPU, got {gpu_name} ({vram_gb} GB, cc={cc_major}.{cc_minor})"
        )

    use_native_bf16 = vram_gb >= 35.0
    quant_mode = "native_bf16_lora" if use_native_bf16 else "nf4_qlora_bf16_compute"
    if vram_gb >= 70.0:
        train_bs, grad_accum = (4, 4) if args.train_bs == 2 else (args.train_bs, args.grad_accum)
        eval_bs = args.eval_bs if args.eval_bs > 0 else 16
    elif vram_gb >= 35.0:
        train_bs, grad_accum = args.train_bs, args.grad_accum
        eval_bs = args.eval_bs if args.eval_bs > 0 else 8
    else:
        train_bs, grad_accum = 2, 8
        eval_bs = args.eval_bs if args.eval_bs > 0 else 8

    print(
        f"[env] GPU={gpu_name} cc={cc_major}.{cc_minor} VRAM={vram_gb}GB mode={quant_mode} "
        f"train_bs={train_bs} grad_accum={grad_accum} eval_bs={eval_bs} max_pixels={MAX_PIXELS}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    if use_native_bf16:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.enable_input_require_grads()
    else:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            print("[env] Installing bitsandbytes for 4-bit NF4 QLoRA on L4...", flush=True)
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_r = 32
    lora_alpha = 64
    if args.stage == "ft_eval_upload" and (lora_dir / "adapter_config.json").is_file():
        print(f"[phase3] Loading trained LoRA adapter from {lora_dir} for FT evaluation...", flush=True)
        model = PeftModel.from_pretrained(model, str(lora_dir))
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_rows = splits_rows["train"]
    val_rows = splits_rows["validation"]
    train_ds = DocV3Dataset(work_bench_dir, train_rows)
    val_ds = DocV3Dataset(work_bench_dir, val_rows)
    collate_fn = make_train_collate_fn(processor)

    # 3. 60s Smoke Test (skip on ft_eval_upload)
    if args.stage in ("all", "base_eval", "train"):
        t_smoke = time.time()
        smoke_items = [train_ds[0], train_ds[-1]] if train_bs >= 2 else [train_ds[-1]]
        try:
            smoke_batch = collate_fn(smoke_items)
            smoke_dev = {k: v.to(model.device) for k, v in smoke_batch.items()}
            _set_train_mode(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = model(**smoke_dev)
            s_loss = float(s_out.loss.item())
            if not math.isfinite(s_loss):
                raise RuntimeError(f"Smoke test produced non-finite loss: {s_loss}")
            s_out.loss.backward()
            model.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError:
            if train_bs <= 1:
                raise
            torch.cuda.empty_cache()
            train_bs, grad_accum = 1, 16
            print("[smoke] OOM at train_bs=2; falling back to train_bs=1, grad_accum=16", flush=True)
            smoke_batch = collate_fn([train_ds[-1]])
            smoke_dev = {k: v.to(model.device) for k, v in smoke_batch.items()}
            _set_train_mode(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = model(**smoke_dev)
            s_loss = float(s_out.loss.item())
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
        torch.cuda.empty_cache()
        print(
            f"[smoke] PASS in {time.time() - t_smoke:.1f}s: loss={s_loss:.4f} supervised_tokens={supervised_tokens} "
            f"gen_bs4_64tok={gen_dt:.1f}s train_bs={train_bs} peak_mem_gb={torch.cuda.max_memory_allocated() / (1024**3):.2f}",
            flush=True,
        )

    # 4. Untuned Base Baseline Evaluation across n=432 unseen documents
    t_base = time.time()
    base_ckpt_json = ckpt_dir / f"base_summary_{test_sha256[:12]}.json"
    base_preds_json = ckpt_dir / f"base_preds_{test_sha256[:12]}.json"
    if (
        base_ckpt_json.is_file()
        and base_preds_json.is_file()
        and json.loads(base_ckpt_json.read_text(encoding="utf-8")).get("test_sha256") == test_sha256
    ):
        base_summary = json.loads(base_ckpt_json.read_text(encoding="utf-8"))
        base_preds = json.loads(base_preds_json.read_text(encoding="utf-8"))
        base_elapsed = float(base_summary.get("eval_seconds", 0.0))
    else:
        with model.disable_adapter():
            base_summary, base_preds = evaluate_suite_v3(
                model,
                processor,
                work_bench_dir,
                splits_rows,
                test_sha256=test_sha256,
                batch_size=eval_bs,
                max_new_tokens=args.eval_max_tokens,
                ckpt_dir=ckpt_dir,
                prefix="base",
            )
        base_elapsed = round(time.time() - t_base, 1)
        base_summary["test_sha256"] = test_sha256
        base_summary["eval_seconds"] = base_elapsed
        base_ckpt_json.write_text(json.dumps(base_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        base_preds_json.write_text(json.dumps(base_preds, ensure_ascii=False), encoding="utf-8")
    print(
        f"[base_eval] Done in {base_elapsed}s: overall={base_summary['overall']} new_3={base_summary['new_3_genres']}",
        flush=True,
    )
    if args.stage == "base_eval":
        print("[phase3_nusadoc_v3] STAGE base_eval DONE.", flush=True)
        return

    # 5. LoRA Supervised Fine-Tuning (2 full epochs, 2,160 train docs)
    train_meta_path = ckpt_dir / "train_meta.json"
    if args.stage == "ft_eval_upload" and train_meta_path.is_file():
        tm = json.loads(train_meta_path.read_text(encoding="utf-8"))
        history_steps = tm["history_steps"]
        epoch_val_losses = tm["epoch_val_losses"]
        val_loss = tm["val_loss"]
        train_elapsed = tm["train_elapsed"]
        opt_step = tm["opt_step"]
        train_bs = tm["train_bs"]
        grad_accum = tm["grad_accum"]
    else:
        _set_train_mode(model)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=train_bs, shuffle=True, collate_fn=collate_fn)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=train_bs, shuffle=False, collate_fn=collate_fn)

        total_opt_steps = max(1, math.ceil((len(train_loader) * args.epochs) / grad_accum))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(4, int(0.06 * total_opt_steps)),
            num_training_steps=total_opt_steps,
        )

        history_steps = []
        epoch_val_losses = []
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
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch_dev)
                    loss = out.loss / grad_accum
                loss.backward()
                running_loss += float(out.loss.item())
                micro_count += 1
                global_micro += 1

                is_final_micro = global_micro == total_micro_batches
                if global_micro % grad_accum == 0 or is_final_micro:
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
                        print(
                            f"[train] step={opt_step}/{total_opt_steps} loss={avg_l} lr={lr_now} elapsed={time.time() - t_train:.1f}s",
                            flush=True,
                        )
                        running_loss = 0.0
                        micro_count = 0

            ep_val_loss = compute_val_loss(model, val_loader, compute_dtype=torch.bfloat16)
            epoch_val_losses.append({"epoch": epoch + 1, "val_loss": ep_val_loss})
            print(f"[train] Epoch {epoch + 1}/{args.epochs} val_loss={ep_val_loss}", flush=True)
            model.save_pretrained(lora_dir, safe_serialization=True)
            processor.save_pretrained(lora_dir)

        val_loss = epoch_val_losses[-1]["val_loss"]
        train_elapsed = round(time.time() - t_train, 1)
        print(f"[train] Finished {opt_step} steps in {train_elapsed}s | val_loss={val_loss}", flush=True)
        train_meta_path.write_text(
            json.dumps(
                {
                    "history_steps": history_steps,
                    "epoch_val_losses": epoch_val_losses,
                    "val_loss": val_loss,
                    "train_elapsed": train_elapsed,
                    "opt_step": opt_step,
                    "train_bs": train_bs,
                    "grad_accum": grad_accum,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del optimizer, scheduler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    if args.stage == "train":
        print("[phase3_nusadoc_v3] STAGE train DONE.", flush=True)
        return

    # 6. Post-Train Fine-Tuned Evaluation on exact same n=432 unseen test documents
    t_ft = time.time()
    ft_summary, ft_preds = evaluate_suite_v3(
        model,
        processor,
        work_bench_dir,
        splits_rows,
        test_sha256=test_sha256,
        batch_size=eval_bs,
        max_new_tokens=args.eval_max_tokens,
        ckpt_dir=ckpt_dir,
        prefix="finetuned",
    )
    ft_elapsed = round(time.time() - t_ft, 1)
    print(
        f"[ft_eval] Done in {ft_elapsed}s: overall={ft_summary['overall']} new_3={ft_summary['new_3_genres']}",
        flush=True,
    )

    # 7. Build 24-sample Showcase Comparison JSON
    showcase_raw = json.loads((hub_bench_dir / "showcase_manifest.json").read_text(encoding="utf-8"))
    showcase_out: list[dict[str, Any]] = []
    for item in showcase_raw:
        sid = item["id"]
        bp = base_preds[sid]
        fp = ft_preds[sid]
        showcase_out.append(
            {
                **item,
                "base_output": bp["parsed"] or {"raw_text": bp["raw_output"]},
                "base_scores": {
                    k: bp[k]
                    for k in ("json_valid", "doc_number_ok", "summary_stats_ok", "total_ok", "line_items_ok", "field_acc", "exact_record_ok")
                },
                "finetuned_output": fp["parsed"] or {"raw_text": fp["raw_output"]},
                "finetuned_scores": {
                    k: fp[k]
                    for k in ("json_valid", "doc_number_ok", "summary_stats_ok", "total_ok", "line_items_ok", "field_acc", "exact_record_ok")
                },
            }
        )

    (lora_dir / "showcase_samples.json").write_text(json.dumps(showcase_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_root / "showcase_samples.json").write_text(json.dumps(showcase_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Select unseen test sample for GGUF smoke test (prefer unseen formulir_tulisan_tangan or test_clean sample)
    smoke_candidates = [r for r in splits_rows["test_clean"] if r["doc_type"] == "formulir_tulisan_tangan"]
    smoke_row = smoke_candidates[0] if smoke_candidates else splits_rows["test_clean"][0]
    smoke_image_path = work_bench_dir / smoke_row["image_relpath"]

    eval_metrics: dict[str, Any] = {
        "version": V3_VERSION,
        "model_id": LORA_REPO_ID,
        "gguf_model_id": GGUF_REPO_ID,
        "base_model": BASE_MODEL_ID,
        "dataset": DATASET_REPO_ID,
        "test_sha256": test_sha256,
        "shared_9_genres": list(V3_SHARED_9_GENRES),
        "new_3_genres": list(V3_NEW_3_GENRES),
        "hardware": {
            "gpu": gpu_name,
            "cc": f"{cc_major}.{cc_minor}",
            "vram_gb": vram_gb,
            "dtype": "torch.bfloat16",
            "quantization": quant_mode,
        },
        "training": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": sum(len(splits_rows[s]) for s in TEST_SPLITS_V3),
            "epochs": args.epochs,
            "train_bs": train_bs,
            "grad_accum": grad_accum,
            "effective_bs": train_bs * grad_accum,
            "optimizer_steps": opt_step,
            "lr": args.lr,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "max_pixels": MAX_PIXELS,
            "val_loss": val_loss,
            "train_seconds": train_elapsed,
        },
        "eval_seconds": {"base": base_elapsed, "finetuned": ft_elapsed},
        "base": {k: v for k, v in base_summary.items() if k != "test_sha256"},
        "finetuned": {k: v for k, v in ft_summary.items() if k != "test_sha256"},
    }

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    (lora_dir / "training_history.json").write_text(
        json.dumps({"steps": history_steps, "val_loss": val_loss, "epoch_val_losses": epoch_val_losses}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_root / "training_history.json").write_text(
        json.dumps({"steps": history_steps, "val_loss": val_loss, "epoch_val_losses": epoch_val_losses}, indent=2) + "\n",
        encoding="utf-8",
    )
    (lora_dir / "inference_example.py").write_text(build_inference_example(), encoding="utf-8")
    (lora_dir / "README.md").write_text(build_lora_model_card(eval_metrics), encoding="utf-8")
    (lora_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_root / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_checksums(lora_dir)

    # 7b. Persist LoRA weights & eval_metrics.json to HF Hub IMMEDIATELY before GGUF merge/export
    if args.upload_hf and hf_api is not None:
        hf_api.create_repo(repo_id=LORA_REPO_ID, repo_type="model", private=False, exist_ok=True)
        hf_api.upload_folder(
            folder_path=str(lora_dir),
            repo_id=LORA_REPO_ID,
            repo_type="model",
            commit_message="Upload NusaDoc v3.0 Qwen3-VL-8B bf16 LoRA adapter, eval metrics, and checksums",
        )
        print(f"[hf_upload] Persisted LoRA repo https://huggingface.co/{LORA_REPO_ID} before GGUF export.", flush=True)

    # Free GPU training state before merging + GGUF conversion
    del model, train_ds, val_ds
    gc.collect()
    torch.cuda.empty_cache()

    if args.stage == "ft_eval_upload":
        print("[phase3_nusadoc_v3] STAGE ft_eval_upload DONE.", flush=True)
        return

    # 8. Multimodal GGUF Export (Q4_K_M + mmproj-f16) + Mandatory llama-mtmd-cli live smoke test
    gguf_meta = export_multimodal_gguf(lora_dir, gguf_dir, work_root, smoke_row, smoke_image_path)
    eval_metrics["gguf"] = gguf_meta

    (lora_dir / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_root / "eval_metrics.json").write_text(json.dumps(eval_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_checksums(lora_dir)

    (gguf_dir / "README.md").write_text(build_gguf_model_card(eval_metrics, gguf_meta), encoding="utf-8")
    write_checksums(gguf_dir)

    # 9. Upload Multimodal GGUF repo & update LoRA eval_metrics.json with GGUF SHA-256s
    if args.upload_hf and hf_api is not None:
        hf_api.create_repo(repo_id=GGUF_REPO_ID, repo_type="model", private=False, exist_ok=True)
        hf_api.upload_folder(
            folder_path=str(gguf_dir),
            repo_id=GGUF_REPO_ID,
            repo_type="model",
            commit_message="Upload NusaDoc v3.0 multimodal Q4_K_M + mmproj-f16 GGUF, Modelfile, and live smoke test",
        )
        hf_api.upload_file(
            path_or_fileobj=str(lora_dir / "eval_metrics.json"),
            path_in_repo="eval_metrics.json",
            repo_id=LORA_REPO_ID,
            repo_type="model",
            commit_message="Record verified multimodal GGUF SHA-256s and smoke test in eval_metrics.json",
        )
        hf_api.upload_file(
            path_or_fileobj=str(lora_dir / "checksums.sha256"),
            path_in_repo="checksums.sha256",
            repo_id=LORA_REPO_ID,
            repo_type="model",
            commit_message="Update checksums.sha256 after GGUF metadata sync",
        )
        print(f"[hf_upload] Uploaded Multimodal GGUF repo https://huggingface.co/{GGUF_REPO_ID} and updated LoRA metrics.", flush=True)

    print("[phase3_nusadoc_v3] ALL DONE.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="NusaDoc v3.0 Qwen3-VL-8B LoRA Colab Trainer & Multimodal GGUF Exporter")
    parser.add_argument("--out-root", type=Path, default=Path("/content/nusadoc_v3_out"))
    parser.add_argument("--local-bench-dir", type=Path, default=Path("/content/nusadoc_v3_local_bench"))
    parser.add_argument("--hub-bench-dir", type=Path, default=Path("/content/nusadoc_v3_hub_bench"))
    parser.add_argument("--work-bench-dir", type=Path, default=Path("/content/nusadoc_v3_work_bench"))
    parser.add_argument("--lora-dir", type=Path, default=Path("/content/nusadoc_v3_out/out_nusadoc_v3_lora"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("/content/nusadoc_v3_out/out_nusadoc_v3_gguf"))
    parser.add_argument("--work-root", type=Path, default=Path("/content/nusadoc_v3_work"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-bs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-bs", type=int, default=0)
    parser.add_argument("--eval-max-tokens", type=int, default=640)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--stage", type=str, default="all", choices=("all", "base_eval", "train", "ft_eval_upload", "gguf"))
    parser.add_argument("--upload-hf", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
