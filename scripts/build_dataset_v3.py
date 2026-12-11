#!/usr/bin/env python3
"""Generate clean-room `nusadoc-v3-bench` (12 genres, 2,880 samples), Parquet shards, and zero-leakage audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nusadoc.templates_v3 import (  # noqa: E402
    V3_DOC_GENRES,
    V3_PROMPT_TEMPLATE,
    V3_SPLIT_SPEC,
    V3_VERSION,
    sample_structured_record_v3,
)

TEST_SPLITS_V3: tuple[str, ...] = (
    "test_clean",
    "test_stamp_skew_degraded",
    "test_camera_perspective_shadow",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _build_showcase_targets(test_splits: tuple[str, ...]) -> set[tuple[str, str]]:
    """Select 24 balanced showcase pairs: 2 per genre across 12 genres (8 per test split)."""
    targets: set[tuple[str, str]] = set()
    n_splits = len(test_splits)
    for g_idx, genre in enumerate(V3_DOC_GENRES):
        targets.add((test_splits[g_idx % n_splits], genre))
        targets.add((test_splits[(g_idx + 1) % n_splits], genre))
    return targets


def _write_parquet_from_rows(
    split_name: str,
    records: list[dict[str, Any]],
    out_dir: Path,
    hf_data_dir: Path,
) -> None:
    out_pq = hf_data_dir / f"{split_name}-00000-of-00001.parquet"
    try:
        from datasets import Dataset, Features, Image as HFImage, Sequence, Value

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
        pq_dict: dict[str, list[Any]] = {k: [] for k in features}
        for rec in records:
            img_path = out_dir / rec["image_relpath"]
            pq_dict["image"].append({"bytes": img_path.read_bytes(), "path": img_path.name})
            for col in (
                "id",
                "split",
                "doc_type",
                "prompt",
                "ground_truth_json",
                "issuer_name",
                "doc_number",
                "effects",
                "width",
                "height",
            ):
                pq_dict[col].append(rec[col])
        ds = Dataset.from_dict(pq_dict, features=features)
        ds.to_parquet(str(out_pq))
        return
    except ImportError:
        pass

    import pyarrow as pa
    import pyarrow.parquet as pq

    hf_meta = {
        "info": {
            "features": {
                "image": {"_type": "Image"},
                "id": {"dtype": "string", "_type": "Value"},
                "split": {"dtype": "string", "_type": "Value"},
                "doc_type": {"dtype": "string", "_type": "Value"},
                "prompt": {"dtype": "string", "_type": "Value"},
                "ground_truth_json": {"dtype": "string", "_type": "Value"},
                "issuer_name": {"dtype": "string", "_type": "Value"},
                "doc_number": {"dtype": "string", "_type": "Value"},
                "effects": {"feature": {"dtype": "string", "_type": "Value"}, "_type": "List"},
                "width": {"dtype": "int32", "_type": "Value"},
                "height": {"dtype": "int32", "_type": "Value"},
            }
        }
    }
    schema = pa.schema(
        [
            pa.field("image", pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
            pa.field("id", pa.string()),
            pa.field("split", pa.string()),
            pa.field("doc_type", pa.string()),
            pa.field("prompt", pa.string()),
            pa.field("ground_truth_json", pa.string()),
            pa.field("issuer_name", pa.string()),
            pa.field("doc_number", pa.string()),
            pa.field("effects", pa.list_(pa.string())),
            pa.field("width", pa.int32()),
            pa.field("height", pa.int32()),
        ],
        metadata={b"huggingface": json.dumps(hf_meta).encode("utf-8")},
    )
    img_structs = [
        {"bytes": (out_dir / rec["image_relpath"]).read_bytes(), "path": Path(rec["image_relpath"]).name}
        for rec in records
    ]
    table = pa.Table.from_pydict(
        {
            "image": img_structs,
            "id": [r["id"] for r in records],
            "split": [r["split"] for r in records],
            "doc_type": [r["doc_type"] for r in records],
            "prompt": [r["prompt"] for r in records],
            "ground_truth_json": [r["ground_truth_json"] for r in records],
            "issuer_name": [r["issuer_name"] for r in records],
            "doc_number": [r["doc_number"] for r in records],
            "effects": [r["effects"] for r in records],
            "width": [int(r["width"]) for r in records],
            "height": [int(r["height"]) for r in records],
        },
        schema=schema,
    )
    pq.write_table(table, str(out_pq))


def verify_zero_leakage(
    issuers_by_split: dict[str, set[str]],
    recipients_by_split: dict[str, set[str]],
    doc_nums_by_split: dict[str, set[str]],
    templates_by_split: dict[str, set[str]],
    gt_json_by_split: dict[str, set[str]],
) -> dict[str, int]:
    """Assert zero overlap across splits for issuers, recipients, doc numbers, templates, and JSON targets."""
    train_issuers = issuers_by_split["train"] | issuers_by_split["validation"]
    test_issuers = set().union(*(issuers_by_split[sp] for sp in TEST_SPLITS_V3))
    train_recipients = recipients_by_split["train"] | recipients_by_split["validation"]
    test_recipients = set().union(*(recipients_by_split[sp] for sp in TEST_SPLITS_V3))
    train_docs = doc_nums_by_split["train"] | doc_nums_by_split["validation"]
    test_docs = set().union(*(doc_nums_by_split[sp] for sp in TEST_SPLITS_V3))
    train_tpls = templates_by_split["train"] | templates_by_split["validation"]
    test_tpls = set().union(*(templates_by_split[sp] for sp in TEST_SPLITS_V3))
    train_gts = gt_json_by_split["train"] | gt_json_by_split["validation"]
    test_gts = set().union(*(gt_json_by_split[sp] for sp in TEST_SPLITS_V3))

    overlap_issuers = len(train_issuers & test_issuers)
    overlap_recipients = len(train_recipients & test_recipients)
    overlap_docs = len(train_docs & test_docs)
    overlap_tpls = len(train_tpls & test_tpls)
    overlap_gts = len(train_gts & test_gts)

    all_splits = list(V3_SPLIT_SPEC.keys())
    pairwise_doc_overlaps = 0
    for i in range(len(all_splits)):
        for j in range(i + 1, len(all_splits)):
            a, b = all_splits[i], all_splits[j]
            pairwise_doc_overlaps += len(doc_nums_by_split[a] & doc_nums_by_split[b])
            if issuers_by_split[a] & issuers_by_split[b]:
                raise RuntimeError(f"Issuer overlap between {a} and {b}!")
            if recipients_by_split[a] & recipients_by_split[b]:
                raise RuntimeError(f"Recipient overlap between {a} and {b}!")
            if templates_by_split[a] & templates_by_split[b]:
                raise RuntimeError(f"Template overlap between {a} and {b}!")
            if gt_json_by_split[a] & gt_json_by_split[b]:
                raise RuntimeError(f"Ground truth overlap between {a} and {b}!")

    if (
        overlap_issuers
        or overlap_recipients
        or overlap_docs
        or overlap_tpls
        or overlap_gts
        or pairwise_doc_overlaps
    ):
        raise RuntimeError(
            f"Leakage detected! issuers={overlap_issuers} recipients={overlap_recipients} "
            f"docs={overlap_docs} templates={overlap_tpls} gts={overlap_gts} "
            f"pairwise_docs={pairwise_doc_overlaps}"
        )

    return {
        "cross_split_issuer_overlap_count": overlap_issuers,
        "cross_split_recipient_overlap_count": overlap_recipients,
        "cross_split_doc_number_overlap_count": overlap_docs,
        "cross_split_template_overlap_count": overlap_tpls,
        "cross_split_ground_truth_overlap_count": overlap_gts,
        "pairwise_doc_number_overlap_count": pairwise_doc_overlaps,
    }


def run_audit_only(base_seed: int = 20261211) -> dict[str, Any]:
    """Audit all 2,880 structured records and cross-split disjointness without image rendering."""
    seed_cursor = base_seed
    split_counts: dict[str, int] = {}
    issuers_by_split: dict[str, set[str]] = {}
    recipients_by_split: dict[str, set[str]] = {}
    doc_nums_by_split: dict[str, set[str]] = {}
    templates_by_split: dict[str, set[str]] = {}
    gt_json_by_split: dict[str, set[str]] = {}

    for split_name, genre_counts in V3_SPLIT_SPEC.items():
        issuers_by_split[split_name] = set()
        recipients_by_split[split_name] = set()
        doc_nums_by_split[split_name] = set()
        templates_by_split[split_name] = set()
        gt_json_by_split[split_name] = set()
        local_idx = 0
        for genre, count in genre_counts.items():
            for _ in range(count):
                seed_cursor += 1
                rng = random.Random(seed_cursor)
                record, meta = sample_structured_record_v3(split=split_name, genre=genre, sample_idx=local_idx, rng=rng)
                local_idx += 1
                issuers_by_split[split_name].add(record["issuer_name"])
                recipients_by_split[split_name].add(record["recipient_name"])
                doc_nums_by_split[split_name].add(record["doc_number"])
                templates_by_split[split_name].add(meta["template_signature"])
                gt_json_by_split[split_name].add(meta["json_text"])
        split_counts[split_name] = local_idx

    leak = verify_zero_leakage(
        issuers_by_split,
        recipients_by_split,
        doc_nums_by_split,
        templates_by_split,
        gt_json_by_split,
    )
    audit = {
        "version": V3_VERSION,
        "total_samples": sum(split_counts.values()),
        "split_counts": split_counts,
        "genres": list(V3_DOC_GENRES),
        "unique_issuers_per_split": {k: len(v) for k, v in issuers_by_split.items()},
        "unique_templates_per_split": {k: len(v) for k, v in templates_by_split.items()},
        **leak,
        "synthetic_pii_only": True,
        "base_seed": base_seed,
    }
    print(f"[build_dataset_v3] Audit-only passed: {json.dumps(audit)}", flush=True)
    return audit


def build_parquet_only(out_dir: Path) -> None:
    """Convert existing JSONL + image directory in `out_dir` into HuggingFace Parquet shards."""
    hf_data_dir = out_dir / "hf_dataset" / "data"
    hf_data_dir.mkdir(parents=True, exist_ok=True)
    for split_name in V3_SPLIT_SPEC:
        jsonl_path = out_dir / f"{split_name}.jsonl"
        records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        _write_parquet_from_rows(split_name, records, out_dir, hf_data_dir)
        print(f"[build_dataset_v3:parquet] {split_name}: {len(records)} rows -> Parquet", flush=True)


def build_all(
    out_dir: Path,
    base_seed: int = 20261211,
    skip_parquet: bool = False,
    test_only: bool = False,
) -> dict[str, Any]:
    from nusadoc.generator_v3 import generate_document_sample_v3

    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = out_dir / "images"
    hf_data_dir = out_dir / "hf_dataset" / "data"
    showcase_dir = out_dir / "showcase_images"
    img_root.mkdir(parents=True, exist_ok=True)
    if not skip_parquet and not test_only:
        hf_data_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)

    showcase_targets = _build_showcase_targets(TEST_SPLITS_V3)

    seed_cursor = base_seed
    split_counts: dict[str, int] = {}
    issuers_by_split: dict[str, set[str]] = {}
    recipients_by_split: dict[str, set[str]] = {}
    doc_nums_by_split: dict[str, set[str]] = {}
    templates_by_split: dict[str, set[str]] = {}
    gt_json_by_split: dict[str, set[str]] = {}
    showcase_manifest: list[dict[str, Any]] = []
    showcase_seen: set[tuple[str, str]] = set()
    combined_test_lines: list[str] = []

    for split_name, genre_counts in V3_SPLIT_SPEC.items():
        if test_only and split_name not in TEST_SPLITS_V3:
            seed_cursor += sum(genre_counts.values())
            continue
        split_img_dir = img_root / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"{split_name}.jsonl"

        issuers_by_split[split_name] = set()
        recipients_by_split[split_name] = set()
        doc_nums_by_split[split_name] = set()
        templates_by_split[split_name] = set()
        gt_json_by_split[split_name] = set()

        rows_jsonl: list[str] = []
        records_for_pq: list[dict[str, Any]] = []

        local_idx = 0
        for genre, count in genre_counts.items():
            for _ in range(count):
                seed_cursor += 1
                img, row = generate_document_sample_v3(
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
                    "prompt": V3_PROMPT_TEMPLATE,
                    "ground_truth_json": row["ground_truth_json"],
                    "issuer_name": row["issuer_name"],
                    "recipient_name": row["recipient_name"],
                    "doc_number": row["doc_number"],
                    "template_signature": row["template_signature"],
                    "effects": row["effects"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
                line = json.dumps(record, ensure_ascii=False)
                rows_jsonl.append(line)
                if split_name in TEST_SPLITS_V3:
                    combined_test_lines.append(line)
                records_for_pq.append(record)

                issuers_by_split[split_name].add(row["issuer_name"])
                recipients_by_split[split_name].add(row["recipient_name"])
                doc_nums_by_split[split_name].add(row["doc_number"])
                templates_by_split[split_name].add(row["template_signature"])
                gt_json_by_split[split_name].add(row["ground_truth_json"])

                key = (split_name, genre)
                if key in showcase_targets and key not in showcase_seen:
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
        if not skip_parquet:
            _write_parquet_from_rows(split_name, records_for_pq, out_dir, hf_data_dir)
        split_counts[split_name] = local_idx
        print(f"[build_dataset_v3] {split_name}: {local_idx} samples -> JSONL" + ("" if skip_parquet else " + Parquet"), flush=True)

    test_manifest_path = out_dir / "test.jsonl"
    test_manifest_path.write_text("\n".join(combined_test_lines) + "\n", encoding="utf-8")
    test_sha256 = sha256_file(test_manifest_path)

    if test_only:
        print(f"[build_dataset_v3] test-only manifest written ({len(combined_test_lines)} rows): test_sha256={test_sha256}", flush=True)
        return {"test_sha256": test_sha256, "test_samples": len(combined_test_lines)}

    leak = verify_zero_leakage(
        issuers_by_split,
        recipients_by_split,
        doc_nums_by_split,
        templates_by_split,
        gt_json_by_split,
    )
    if len(showcase_manifest) != 24:
        raise RuntimeError(f"Expected 24 showcase samples, got {len(showcase_manifest)}")

    audit = {
        "version": V3_VERSION,
        "total_samples": sum(split_counts.values()),
        "split_counts": split_counts,
        "genres": list(V3_DOC_GENRES),
        "unique_issuers_per_split": {k: len(v) for k, v in issuers_by_split.items()},
        "unique_templates_per_split": {k: len(v) for k, v in templates_by_split.items()},
        **leak,
        "showcase_count": len(showcase_manifest),
        "test_sha256": test_sha256,
        "synthetic_pii_only": True,
        "base_seed": base_seed,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "showcase_manifest.json").write_text(json.dumps(showcase_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[build_dataset_v3] Audit passed: {json.dumps(audit)}", flush=True)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NusaDoc v3.0 12-genre synthetic clean-room benchmark")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts_v3" / "out_nusadoc_v3_bench")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--skip-parquet", action="store_true")
    parser.add_argument("--parquet-only", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        run_audit_only(base_seed=args.seed)
    elif args.parquet_only:
        build_parquet_only(args.out_dir.resolve())
    else:
        build_all(args.out_dir.resolve(), base_seed=args.seed, skip_parquet=args.skip_parquet or args.test_only, test_only=args.test_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
