#!/usr/bin/env python3
"""Generate clean-room `nusadoc-bench` synthetic Indonesian documents, Parquet shards, and leakage audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadoc.generator import generate_document_sample  # noqa: E402
from nusadoc.templates import DOC_GENRES, PROMPT_TEMPLATE, SPLIT_SPEC  # noqa: E402


def build_all(out_dir: Path, base_seed: int = 20261209) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = out_dir / "images"
    hf_data_dir = out_dir / "hf_dataset" / "data"
    showcase_dir = out_dir / "showcase_images"
    img_root.mkdir(parents=True, exist_ok=True)
    hf_data_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import Dataset, Features, Image as HFImage, Sequence, Value
    except ImportError as exc:
        raise ImportError("`datasets` package is required to write HuggingFace Parquet shards.") from exc

    features = Features(
        {
            "image": HFImage(),
            "id": Value("string"),
            "split": Value("string"),
            "doc_type": Value("string"),
            "prompt": Value("string"),
            "ground_truth_json": Value("string"),
            "issuer_name": Value("string"),
            "doc_number": Value("string"),
            "effects": Sequence(Value("string")),
            "width": Value("int32"),
            "height": Value("int32"),
        }
    )

    seed_cursor = base_seed
    split_counts: dict[str, int] = {}
    issuers_by_split: dict[str, set[str]] = {}
    doc_nums_by_split: dict[str, set[str]] = {}
    gt_json_by_split: dict[str, set[str]] = {}
    showcase_manifest: list[dict[str, Any]] = []
    showcase_seen: set[tuple[str, str]] = set()

    for split_name, genre_counts in SPLIT_SPEC.items():
        split_img_dir = img_root / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"{split_name}.jsonl"

        issuers_by_split[split_name] = set()
        doc_nums_by_split[split_name] = set()
        gt_json_by_split[split_name] = set()

        rows_jsonl: list[str] = []
        pq_dict: dict[str, list[Any]] = {k: [] for k in features}

        local_idx = 0
        for genre, count in genre_counts.items():
            for _ in range(count):
                seed_cursor += 1
                img, row = generate_document_sample(
                    split=split_name,
                    genre=genre,
                    sample_idx=local_idx,
                    seed=seed_cursor,
                )
                local_idx += 1
                img_path = split_img_dir / f"{row['id']}.jpg"
                img.save(img_path, format="JPEG", quality=92, optimize=True)

                record = {
                    "id": row["id"],
                    "image_relpath": f"images/{split_name}/{row['id']}.jpg",
                    "split": split_name,
                    "doc_type": genre,
                    "prompt": PROMPT_TEMPLATE,
                    "ground_truth_json": row["ground_truth_json"],
                    "issuer_name": row["issuer_name"],
                    "doc_number": row["doc_number"],
                    "effects": row["effects"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
                rows_jsonl.append(json.dumps(record, ensure_ascii=False))

                pq_dict["image"].append({"bytes": img_path.read_bytes(), "path": img_path.name})
                for col in ("id", "split", "doc_type", "prompt", "ground_truth_json", "issuer_name", "doc_number", "effects", "width", "height"):
                    pq_dict[col].append(record[col])

                issuers_by_split[split_name].add(row["issuer_name"])
                doc_nums_by_split[split_name].add(row["doc_number"])
                gt_json_by_split[split_name].add(row["ground_truth_json"])

                # Pick 12 showcase docs: 2 per genre across the 3 unseen test splits
                if split_name.startswith("test_") and len(showcase_manifest) < 12:
                    key = (split_name, genre)
                    same_genre_count = sum(1 for item in showcase_manifest if item["doc_type"] == genre)
                    if key not in showcase_seen and same_genre_count < 2:
                        showcase_seen.add(key)
                        sc_name = f"{row['id']}.jpg"
                        img.save(showcase_dir / sc_name, format="JPEG", quality=92, optimize=True)
                        showcase_manifest.append(
                            {
                                "id": row["id"],
                                "split": split_name,
                                "doc_type": genre,
                                "image_filename": sc_name,
                                "effects": row["effects"],
                                "ground_truth": json.loads(row["ground_truth_json"]),
                            }
                        )

        jsonl_path.write_text("\n".join(rows_jsonl) + "\n", encoding="utf-8")
        ds = Dataset.from_dict(pq_dict, features=features)
        ds.to_parquet(str(hf_data_dir / f"{split_name}-00000-of-00001.parquet"))
        split_counts[split_name] = local_idx
        print(f"[build_dataset] {split_name}: {local_idx} samples -> Parquet + JSONL", flush=True)

    # Strict cross-split leakage verification (Train/Val vs Test suites)
    train_issuers = issuers_by_split["train"] | issuers_by_split["validation"]
    test_issuers = (
        issuers_by_split["test_clean_tables_idr"]
        | issuers_by_split["test_stamp_skew_degraded"]
        | issuers_by_split["test_public_forms_sk"]
    )
    train_docs = doc_nums_by_split["train"] | doc_nums_by_split["validation"]
    test_docs = (
        doc_nums_by_split["test_clean_tables_idr"]
        | doc_nums_by_split["test_stamp_skew_degraded"]
        | doc_nums_by_split["test_public_forms_sk"]
    )
    train_gts = gt_json_by_split["train"] | gt_json_by_split["validation"]
    test_gts = (
        gt_json_by_split["test_clean_tables_idr"]
        | gt_json_by_split["test_stamp_skew_degraded"]
        | gt_json_by_split["test_public_forms_sk"]
    )

    overlap_issuers = sorted(train_issuers & test_issuers)
    overlap_docs = sorted(train_docs & test_docs)
    overlap_gts = sorted(train_gts & test_gts)
    if overlap_issuers or overlap_docs or overlap_gts:
        raise RuntimeError(
            f"Leakage detected! issuers={len(overlap_issuers)} docs={len(overlap_docs)} gts={len(overlap_gts)}"
        )

    audit = {
        "total_samples": sum(split_counts.values()),
        "split_counts": split_counts,
        "genres": list(DOC_GENRES),
        "unique_issuers_per_split": {k: len(v) for k, v in issuers_by_split.items()},
        "cross_split_issuer_overlap_count": len(overlap_issuers),
        "cross_split_doc_number_overlap_count": len(overlap_docs),
        "cross_split_ground_truth_overlap_count": len(overlap_gts),
        "showcase_count": len(showcase_manifest),
        "synthetic_pii_only": True,
        "base_seed": base_seed,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(json.dumps(showcase_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build_dataset] Audit passed: {json.dumps(audit)}", flush=True)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NusaDoc synthetic clean-room benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("out_nusadoc_bench"))
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    build_all(args.out_dir, base_seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
