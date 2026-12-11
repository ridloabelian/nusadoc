"""Offline unit tests for NusaDoc v3.0 12-genre schemas, renderers, evaluator, and zero-leakage audit."""

from __future__ import annotations

import json
import random

import pytest

import nusadoc
from nusadoc import (
    V3_ALL_SPLITS,
    V3_DOC_GENRES,
    V3_NEW_3_GENRES,
    V3_PROMPT_TEMPLATE,
    V3_SHARED_9_GENRES,
    V3_SPLIT_SPEC,
    V3_VERSION,
    generate_document_sample_v3,
    parse_json_prediction_v3,
    sample_structured_record_v3,
    score_prediction_v3,
    summarize_suite_v3,
)
from nusadoc.templates_v3 import V3_FINANCIAL_AND_FORM_GENRES


def test_v3_inventory_and_split_counts() -> None:
    assert V3_VERSION == "3.0.0"
    assert len(V3_SHARED_9_GENRES) == 9
    assert V3_NEW_3_GENRES == (
        "formulir_tulisan_tangan",
        "hasil_lab_medis",
        "grafik_infografis_bps",
    )
    assert len(V3_DOC_GENRES) == 12
    assert set(nusadoc.DOC_GENRES).issubset(set(V3_DOC_GENRES))
    assert V3_ALL_SPLITS == (
        "train",
        "validation",
        "test_clean",
        "test_stamp_skew_degraded",
        "test_camera_perspective_shadow",
    )
    assert sum(V3_SPLIT_SPEC["train"].values()) == 2160
    assert sum(V3_SPLIT_SPEC["validation"].values()) == 288
    test_total = sum(
        sum(V3_SPLIT_SPEC[s].values())
        for s in ("test_clean", "test_stamp_skew_degraded", "test_camera_perspective_shadow")
    )
    assert test_total == 432
    assert sum(sum(V3_SPLIT_SPEC[s].values()) for s in V3_ALL_SPLITS) == 2880


def test_v3_prompt_covers_all_12_genres_and_keys() -> None:
    for genre in V3_DOC_GENRES:
        assert genre in V3_PROMPT_TEMPLATE
    for key in (
        "doc_type",
        "issuer_name",
        "issuer_tax_or_reg_id",
        "doc_number",
        "doc_date",
        "recipient_name",
        "line_items",
        "summary_markdown",
        "subtotal_idr",
        "tax_or_deduction_idr",
        "total_idr",
        "form_category",
        "patient_id",
        "analyte",
        "ref_range",
        "flag",
        "chart_type",
        "summary_stats",
        "total_or_sum",
    ):
        assert key in V3_PROMPT_TEMPLATE


@pytest.mark.parametrize("genre", V3_DOC_GENRES)
def test_v3_structured_records_all_12_genres(genre: str) -> None:
    rng = random.Random(20261211)
    rec, meta = sample_structured_record_v3("train", genre, 3, rng)
    assert rec["doc_type"] == genre
    assert json.loads(meta["json_text"]) == rec
    assert rec["doc_number"] in rec["summary_markdown"]

    if genre in V3_FINANCIAL_AND_FORM_GENRES:
        calc_sub = sum(item["amount_idr"] for item in rec["line_items"])
        assert rec["subtotal_idr"] == calc_sub
        for item in rec["line_items"]:
            assert item["qty"] * item["unit_price_idr"] == item["amount_idr"]
        if meta["is_deduction"]:
            assert rec["total_idr"] == rec["subtotal_idr"] - rec["tax_or_deduction_idr"]
        else:
            assert rec["total_idr"] == rec["subtotal_idr"] + rec["tax_or_deduction_idr"]
        if genre == "formulir_tulisan_tangan":
            assert rec["form_category"] in ("klinik", "sekolah", "umkm", "desa")
    elif genre == "hasil_lab_medis":
        assert rec["patient_id"].startswith("SYN-")
        high_n = sum(1 for x in rec["line_items"] if x["flag"] == "H")
        low_n = sum(1 for x in rec["line_items"] if x["flag"] == "L")
        assert rec["summary_stats"] == {
            "total_analytes": len(rec["line_items"]),
            "abnormal_count": high_n + low_n,
            "high_count": high_n,
            "low_count": low_n,
        }
    else:
        vals = [x["value"] for x in rec["line_items"]]
        assert rec["summary_stats"]["total_or_sum"] == sum(vals)
        assert rec["summary_stats"]["min_value"] == min(vals)
        assert rec["summary_stats"]["max_value"] == max(vals)
        if rec["chart_type"] == "pie":
            assert sum(vals) == 100


def test_v3_full_2880_zero_leakage_across_splits() -> None:
    from scripts.build_dataset_v3 import run_audit_only

    audit = run_audit_only(base_seed=20261211)
    assert audit["total_samples"] == 2880
    assert audit["cross_split_issuer_overlap_count"] == 0
    assert audit["cross_split_recipient_overlap_count"] == 0
    assert audit["cross_split_doc_number_overlap_count"] == 0
    assert audit["cross_split_template_overlap_count"] == 0
    assert audit["cross_split_ground_truth_overlap_count"] == 0
    assert audit["pairwise_doc_number_overlap_count"] == 0


@pytest.mark.parametrize("genre", V3_NEW_3_GENRES)
@pytest.mark.parametrize(
    "split",
    ("test_clean", "test_stamp_skew_degraded", "test_camera_perspective_shadow"),
)
def test_v3_image_rendering_and_32_multiples(genre: str, split: str) -> None:
    img, row = generate_document_sample_v3(split=split, genre=genre, sample_idx=12, seed=9991)
    assert img.mode == "RGB"
    assert img.width % 32 == 0
    assert img.height % 32 == 0
    assert row["doc_type"] == genre
    assert row["width"] == img.width and row["height"] == img.height


def test_v3_evaluator_scoring_and_suite_breakdown() -> None:
    rng = random.Random(42)
    records_scored = []
    for idx, genre in enumerate(V3_DOC_GENRES):
        gt, _ = sample_structured_record_v3("test_clean", genre, idx, rng)
        raw_perfect = f"```json\n{json.dumps(gt, ensure_ascii=False)}\n```"
        parsed = parse_json_prediction_v3(raw_perfect)
        sc = score_prediction_v3(parsed, gt)
        assert sc["exact_record_ok"] == 1.0
        assert sc["field_acc"] == 1.0
        records_scored.append({"doc_type": genre, **sc})

    # Verify strict error sensitivity on lab flag & chart summary
    lab_gt, _ = sample_structured_record_v3("test_clean", "hasil_lab_medis", 99, random.Random(7))
    lab_bad = json.loads(json.dumps(lab_gt))
    lab_bad["line_items"][0]["flag"] = "H" if lab_gt["line_items"][0]["flag"] != "H" else "L"
    lab_sc = score_prediction_v3(lab_bad, lab_gt)
    assert lab_sc["line_items_ok"] == 0.0
    assert lab_sc["exact_record_ok"] == 0.0

    chart_gt, _ = sample_structured_record_v3("test_clean", "grafik_infografis_bps", 100, random.Random(8))
    chart_bad = json.loads(json.dumps(chart_gt))
    chart_bad["summary_stats"]["total_or_sum"] += 999
    chart_sc = score_prediction_v3(chart_bad, chart_gt)
    assert chart_sc["summary_stats_ok"] == 0.0
    assert chart_sc["exact_record_ok"] == 0.0

    malformed_sc = score_prediction_v3(parse_json_prediction_v3("not json"), chart_gt)
    assert malformed_sc["json_valid"] == 0.0
    assert malformed_sc["exact_record_ok"] == 0.0

    summary = summarize_suite_v3(records_scored, {"test_clean": {"count": 12, "exact_record_ok": 1.0}})
    assert summary["overall"]["count"] == 12
    assert summary["shared_9_genres"]["count"] == 9
    assert summary["new_3_genres"]["count"] == 3
    assert summary["overall"]["exact_record_ok"] == 1.0
