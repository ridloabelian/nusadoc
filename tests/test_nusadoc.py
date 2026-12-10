"""Deterministic offline tests for NusaDoc v2.0 schemas, IDR formatting, and zero-leakage splits."""

from __future__ import annotations

import json
import random

import pytest

import nusadoc
from nusadoc import (
    ALL_SPLITS,
    DOC_GENRES,
    PROMPT_TEMPLATE,
    SPLIT_SPEC,
    format_idr,
    sample_structured_record,
)


def test_package_metadata_and_lazy_exports() -> None:
    assert nusadoc.__version__ == "2.0.0"
    assert set(DOC_GENRES).issubset(set(nusadoc.DOC_GENRES))
    assert "generate_document_sample" in nusadoc.__all__
    assert "apply_scan_degradation" in nusadoc.__all__
    with pytest.raises(AttributeError):
        _ = nusadoc.nonexistent_symbol


def test_split_spec_and_genre_inventory() -> None:
    expected_genres = {
        "faktur_pajak_ppn",
        "invoice_b2b_kwitansi",
        "struk_pos_umkm",
        "slip_gaji_pph21",
        "nota_retribusi_pemda",
        "surat_resmi_sk_disposisi",
        "rekening_koran_mutasi",
        "surat_jalan_logistik",
        "formulir_layanan_bpjs_publik",
    }
    assert len(DOC_GENRES) == 9
    assert set(DOC_GENRES) == expected_genres
    assert ALL_SPLITS == (
        "train",
        "validation",
        "test_clean_tables_idr",
        "test_stamp_skew_degraded",
        "test_camera_perspective_shadow",
    )
    assert sum(SPLIT_SPEC["train"].values()) == 1800
    assert sum(SPLIT_SPEC["validation"].values()) == 180
    assert sum(sum(SPLIT_SPEC[s].values()) for s in ALL_SPLITS) == 2304


def test_format_idr_punctuation_variants() -> None:
    assert format_idr(0) == "Rp 0"
    assert format_idr(1250000) == "Rp 1.250.000"
    assert format_idr(-45000, with_dash=True) == "-Rp 45.000,-"
    assert format_idr(75000, prefix="IDR ") == "IDR 75.000"


def test_prompt_template_covers_all_genres_and_keys() -> None:
    for genre in DOC_GENRES:
        assert genre in PROMPT_TEMPLATE
    for required_key in (
        "doc_type",
        "issuer_name",
        "issuer_tax_or_reg_id",
        "doc_number",
        "doc_date",
        "recipient_name",
        "line_items",
        "subtotal_idr",
        "tax_or_deduction_idr",
        "total_idr",
        "currency",
        "summary_markdown",
    ):
        assert required_key in PROMPT_TEMPLATE


@pytest.mark.parametrize("genre", DOC_GENRES)
def test_sample_structured_record_across_all_nine_genres(genre: str) -> None:
    rng = random.Random(2026)
    record, meta = sample_structured_record("train", genre, 1, rng)

    assert record["doc_type"] == genre
    assert record["currency"] == "IDR"
    assert isinstance(record["line_items"], list) and len(record["line_items"]) >= 2
    calc_subtotal = sum(item["amount_idr"] for item in record["line_items"])
    assert record["subtotal_idr"] == calc_subtotal
    for item in record["line_items"]:
        assert item["qty"] * item["unit_price_idr"] == item["amount_idr"]

    if meta["is_deduction"]:
        assert record["total_idr"] == record["subtotal_idr"] - record["tax_or_deduction_idr"]
    else:
        assert record["total_idr"] == record["subtotal_idr"] + record["tax_or_deduction_idr"]

    assert record["doc_number"] in record["summary_markdown"]
    assert json.loads(meta["json_text"]) == record


def test_sample_structured_record_is_deterministic_and_split_disjoint() -> None:
    r1, _ = sample_structured_record("validation", "faktur_pajak_ppn", 0, random.Random(77))
    r2, _ = sample_structured_record("validation", "faktur_pajak_ppn", 0, random.Random(77))
    assert r1 == r2

    issuers_by_split: dict[str, set[str]] = {}
    recipients_by_split: dict[str, set[str]] = {}
    tax_ids_by_split: dict[str, set[str]] = {}

    for split in ALL_SPLITS:
        rng = random.Random(101)
        issuers_by_split[split] = set()
        recipients_by_split[split] = set()
        tax_ids_by_split[split] = set()
        for genre in DOC_GENRES:
            for idx in range(10):
                rec, _ = sample_structured_record(split, genre, idx, rng)
                issuers_by_split[split].add(rec["issuer_name"])
                recipients_by_split[split].add(rec["recipient_name"])
                tax_ids_by_split[split].add(rec["issuer_tax_or_reg_id"])

    for i, sp_a in enumerate(ALL_SPLITS):
        for sp_b in ALL_SPLITS[i + 1 :]:
            assert not (issuers_by_split[sp_a] & issuers_by_split[sp_b])
            assert not (recipients_by_split[sp_a] & recipients_by_split[sp_b])
            assert not (tax_ids_by_split[sp_a] & tax_ids_by_split[sp_b])
