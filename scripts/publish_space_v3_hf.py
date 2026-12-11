#!/usr/bin/env python3
"""Publish NusaDoc v3.0 Space Playground to Hugging Face Spaces (spaces/ridloabelian/nusadoc-playground)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "ridloabelian/nusadoc-playground"


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish NusaDoc v3.0 Playground to HF Spaces")
    parser.add_argument("--space-dir", type=Path, default=ROOT / "space_playground")
    args = parser.parse_args()

    space_dir = args.space_dir.resolve()
    required = [
        space_dir / "README.md",
        space_dir / "index.html",
        space_dir / "styles.css",
        space_dir / "app.js",
        space_dir / "data" / "eval_metrics.json",
        space_dir / "data" / "showcase_samples.json",
    ]
    for fpath in required:
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required Space file: {fpath}")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF token missing; run via /usr/local/bin/vault-env")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message="Deploy NusaDoc v3.0 interactive 12-genre OCR, handwriting, lab & BPS infographic explorer",
    )
    print(f"[publish_space_v3_hf] Deployed https://huggingface.co/spaces/{SPACE_ID}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
