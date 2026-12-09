#!/usr/bin/env python3
"""Merge NusaDoc Qwen3-VL LoRA adapter and convert to GGUF (+ multimodal mmproj) via llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _resolve_llama_cpp_dir(explicit: Path | None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([Path("llama.cpp"), Path("..") / "llama.cpp"])
    for cand in candidates:
        if (cand / "convert_hf_to_gguf.py").is_file():
            return cand.resolve()
    return None


def _resolve_quantize_bin(llama_cpp_dir: Path | None) -> str | None:
    if llama_cpp_dir is not None:
        for rel in ("build/bin/llama-quantize", "llama-quantize", "build/bin/quantize"):
            p = llama_cpp_dir / rel
            if p.is_file():
                return str(p)
    return shutil.which("llama-quantize")


def _run_cmd(cmd: list[str], dry_run: bool) -> None:
    print("[export_gguf] $ " + " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def merge_lora_weights(
    base_model_id: str,
    lora_dir: Path,
    merged_dir: Path,
    dtype_name: str,
    dry_run: bool,
) -> None:
    print(f"[export_gguf] Merging {lora_dir} into {base_model_id} -> {merged_dir} (dtype={dtype_name})", flush=True)
    if dry_run:
        return

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    dtype_map = {"bf16": torch.bfloat16, "f16": torch.float16, "fp16": torch.float16}
    torch_dtype = dtype_map[dtype_name]

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    merged = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(str(lora_dir))
    processor.save_pretrained(merged_dir)
    print(f"[export_gguf] Saved merged HF checkpoint to {merged_dir}", flush=True)


def export_to_gguf(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    merged_dir = args.merged_dir.resolve()

    if not args.skip_merge:
        if not args.dry_run and not args.lora_dir.is_dir():
            raise FileNotFoundError(f"LoRA directory not found: {args.lora_dir}")
        merge_lora_weights(
            base_model_id=args.base_model,
            lora_dir=args.lora_dir.resolve(),
            merged_dir=merged_dir,
            dtype_name=args.outtype,
            dry_run=args.dry_run,
        )

    llama_cpp_dir = _resolve_llama_cpp_dir(args.llama_cpp_dir)
    if llama_cpp_dir is None:
        if args.dry_run:
            converter = Path("llama.cpp/convert_hf_to_gguf.py")
        else:
            raise FileNotFoundError(
                "Could not locate llama.cpp (`convert_hf_to_gguf.py`). "
                "Clone https://github.com/ggml-org/llama.cpp and pass --llama-cpp-dir."
            )
    else:
        converter = llama_cpp_dir / "convert_hf_to_gguf.py"

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    stem = args.name_prefix
    fp_gguf = out_dir / f"{stem}-{args.outtype}.gguf"
    _run_cmd(
        [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--outfile",
            str(fp_gguf),
            "--outtype",
            args.outtype,
        ],
        dry_run=args.dry_run,
    )

    exported_files = [fp_gguf]
    if not args.skip_mmproj:
        mmproj_gguf = out_dir / f"{stem}-mmproj-{args.mmproj_outtype}.gguf"
        _run_cmd(
            [
                sys.executable,
                str(converter),
                str(merged_dir),
                "--mmproj",
                "--outfile",
                str(mmproj_gguf),
                "--outtype",
                args.mmproj_outtype,
            ],
            dry_run=args.dry_run,
        )
        exported_files.append(mmproj_gguf)

    quant_name = args.quant.upper()
    if quant_name != "NONE":
        qbin = _resolve_quantize_bin(llama_cpp_dir)
        if qbin is None:
            if args.dry_run:
                qbin = "llama-quantize"
            else:
                raise FileNotFoundError(
                    "Could not find `llama-quantize` binary. Build llama.cpp or pass --quant NONE."
                )
        q_gguf = out_dir / f"{stem}-{quant_name.lower()}.gguf"
        _run_cmd([qbin, str(fp_gguf), str(q_gguf), quant_name], dry_run=args.dry_run)
        exported_files.append(q_gguf)

    if not args.dry_run:
        ck_lines = [f"{_sha256_file(p)}  {p.name}" for p in exported_files if p.is_file()]
        (out_dir / "checksums.sha256").write_text("\n".join(ck_lines) + "\n", encoding="utf-8")
        print(f"[export_gguf] Done. Checksums written to {out_dir / 'checksums.sha256'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge NusaDoc LoRA weights and export GGUF via llama.cpp")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--lora-dir", type=Path, default=Path("out_nusadoc_v2_lora"))
    parser.add_argument("--merged-dir", type=Path, default=Path("out_nusadoc_v2_merged"))
    parser.add_argument("--out-dir", type=Path, default=Path("out_nusadoc_v2_gguf"))
    parser.add_argument("--name-prefix", type=str, default="nusadoc-v2-qwen3-vl-4b")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--outtype", type=str, default="f16", choices=("f16", "bf16"))
    parser.add_argument("--mmproj-outtype", type=str, default="f16", choices=("f16", "bf16"))
    parser.add_argument("--quant", type=str, default="Q4_K_M", help="GGUF quant type (e.g. Q4_K_M, Q8_0, NONE)")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--skip-mmproj", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    export_to_gguf(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
