"""Deterministic 12-genre structured JSON evaluator and suite aggregator for NusaDoc v3.0."""

from __future__ import annotations

import json
import re
from typing import Any

from .templates_v3 import (
    V3_DOC_GENRES,
    V3_FINANCIAL_AND_FORM_GENRES,
    V3_NEW_3_GENRES,
    V3_SHARED_9_GENRES,
)


def parse_json_prediction_v3(raw_text: str) -> dict[str, Any] | None:
    """Extract a single JSON object from raw VLM output, stripping optional think/code blocks."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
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


def _norm_ref_range(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s*[-–—]\s*", "-", str(val).strip().lower())


def _norm_unit(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", "", str(val).strip().lower()).replace("µ", "u").replace("μ", "u")


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(round(val))
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"-?\d+\.\d+", s):
            try:
                return int(round(float(s)))
            except ValueError:
                return None
        digits = re.sub(r"[^\d\-]", "", s)
        if digits and digits != "-":
            try:
                return int(digits)
            except ValueError:
                return None
    return None


def _coerce_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().replace("%", "").replace(" ", "")
        if not s:
            return None
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            digits = re.sub(r"[^\d.\-]", "", s)
            try:
                return float(digits) if digits else None
            except ValueError:
                return None
    return None


def _float_close(pred: Any, gt: int | float, tol: float = 1e-2) -> bool:
    p = _coerce_float(pred)
    return p is not None and abs(p - float(gt)) <= tol


def score_prediction_v3(pred: dict[str, Any] | None, gt: dict[str, Any]) -> dict[str, Any]:
    """Score one predicted JSON dict against clean-room NusaDoc v3.0 ground truth."""
    doc_type = gt["doc_type"]
    is_financial = doc_type in V3_FINANCIAL_AND_FORM_GENRES

    if pred is None:
        return {
            "json_valid": 0.0,
            "doc_type_ok": 0.0,
            "issuer_ok": 0.0,
            "reg_id_ok": 0.0,
            "doc_number_ok": 0.0,
            "doc_date_ok": 0.0,
            "recipient_ok": 0.0,
            "subtotal_ok": 0.0 if is_financial else None,
            "tax_ok": 0.0 if is_financial else None,
            "total_ok": 0.0 if is_financial else None,
            "summary_stats_ok": 0.0,
            "line_items_ok": 0.0,
            "field_acc": 0.0,
            "exact_record_ok": 0.0,
        }

    doc_type_ok = float(_norm_str(pred.get("doc_type")) == _norm_str(gt["doc_type"]))
    issuer_ok = float(_norm_str(pred.get("issuer_name")) == _norm_str(gt["issuer_name"]))
    reg_id_ok = float(_norm_str(pred.get("issuer_tax_or_reg_id")) == _norm_str(gt["issuer_tax_or_reg_id"]))
    doc_number_ok = float(_norm_str(pred.get("doc_number")) == _norm_str(gt["doc_number"]))
    doc_date_ok = float(_norm_str(pred.get("doc_date")) == _norm_str(gt["doc_date"]))
    recipient_ok = float(_norm_str(pred.get("recipient_name")) == _norm_str(gt["recipient_name"]))

    pred_items = pred.get("line_items")
    gt_items = gt["line_items"]
    line_items_ok = 0.0

    checks: list[float] = [doc_type_ok, issuer_ok, reg_id_ok, doc_number_ok, doc_date_ok, recipient_ok]

    subtotal_ok: float | None = None
    tax_ok: float | None = None
    total_ok: float | None = None

    if is_financial:
        subtotal_ok = float(_coerce_int(pred.get("subtotal_idr")) == gt["subtotal_idr"])
        tax_ok = float(_coerce_int(pred.get("tax_or_deduction_idr")) == gt["tax_or_deduction_idr"])
        total_ok = float(_coerce_int(pred.get("total_idr")) == gt["total_idr"])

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

        checks.extend([subtotal_ok, tax_ok, total_ok, line_items_ok])
        if doc_type == "formulir_tulisan_tangan":
            form_cat_ok = float(_norm_str(pred.get("form_category")) == _norm_str(gt["form_category"]))
            checks.append(form_cat_ok)
            summary_stats_ok = float(subtotal_ok == 1.0 and tax_ok == 1.0 and total_ok == 1.0 and form_cat_ok == 1.0)
        else:
            summary_stats_ok = float(subtotal_ok == 1.0 and tax_ok == 1.0 and total_ok == 1.0)

    elif doc_type == "hasil_lab_medis":
        patient_id_ok = float(_norm_str(pred.get("patient_id")) == _norm_str(gt["patient_id"]))
        p_stats = pred.get("summary_stats") if isinstance(pred.get("summary_stats"), dict) else {}
        g_stats = gt["summary_stats"]
        abnormal_ok = float(_coerce_int(p_stats.get("abnormal_count")) == g_stats["abnormal_count"])
        breakdown_ok = float(
            _coerce_int(p_stats.get("total_analytes")) == g_stats["total_analytes"]
            and _coerce_int(p_stats.get("high_count")) == g_stats["high_count"]
            and _coerce_int(p_stats.get("low_count")) == g_stats["low_count"]
        )

        if isinstance(pred_items, list) and len(pred_items) == len(gt_items):
            all_match = True
            for pi, gi in zip(pred_items, gt_items):
                if not isinstance(pi, dict):
                    all_match = False
                    break
                if (
                    _norm_str(pi.get("analyte")) != _norm_str(gi["analyte"])
                    or not _float_close(pi.get("value"), gi["value"], tol=1e-2)
                    or _norm_unit(pi.get("unit")) != _norm_unit(gi["unit"])
                    or _norm_ref_range(pi.get("ref_range")) != _norm_ref_range(gi["ref_range"])
                    or _norm_str(pi.get("flag")) != _norm_str(gi["flag"])
                ):
                    all_match = False
                    break
            line_items_ok = float(all_match)

        summary_stats_ok = float(patient_id_ok == 1.0 and abnormal_ok == 1.0 and breakdown_ok == 1.0)
        checks.extend([patient_id_ok, abnormal_ok, breakdown_ok, line_items_ok])

    elif doc_type == "grafik_infografis_bps":
        chart_meta_ok = float(
            _norm_str(pred.get("chart_type")) == _norm_str(gt["chart_type"])
            and _norm_str(pred.get("unit")) == _norm_str(gt["unit"])
        )
        p_stats = pred.get("summary_stats") if isinstance(pred.get("summary_stats"), dict) else {}
        g_stats = gt["summary_stats"]
        min_max_ok = float(
            _norm_str(p_stats.get("min_label")) == _norm_str(g_stats["min_label"])
            and _float_close(p_stats.get("min_value"), g_stats["min_value"], tol=1e-2)
            and _norm_str(p_stats.get("max_label")) == _norm_str(g_stats["max_label"])
            and _float_close(p_stats.get("max_value"), g_stats["max_value"], tol=1e-2)
        )
        sum_mean_ok = float(
            _float_close(p_stats.get("total_or_sum"), g_stats["total_or_sum"], tol=5e-2)
            and _float_close(p_stats.get("mean"), g_stats["mean"], tol=5e-2)
        )

        if isinstance(pred_items, list) and len(pred_items) == len(gt_items):
            all_match = True
            for pi, gi in zip(pred_items, gt_items):
                if not isinstance(pi, dict):
                    all_match = False
                    break
                if (
                    _norm_str(pi.get("series")) != _norm_str(gi["series"])
                    or _norm_str(pi.get("label")) != _norm_str(gi["label"])
                    or not _float_close(pi.get("value"), gi["value"], tol=1e-2)
                    or _norm_str(pi.get("unit")) != _norm_str(gi["unit"])
                ):
                    all_match = False
                    break
            line_items_ok = float(all_match)

        summary_stats_ok = float(chart_meta_ok == 1.0 and min_max_ok == 1.0 and sum_mean_ok == 1.0)
        checks.extend([chart_meta_ok, min_max_ok, sum_mean_ok, line_items_ok])
    else:
        raise ValueError(f"Unsupported doc_type in evaluator_v3: {doc_type!r}")

    field_acc = sum(checks) / len(checks)
    exact_record_ok = float(all(c == 1.0 for c in checks))
    return {
        "json_valid": 1.0,
        "doc_type_ok": doc_type_ok,
        "issuer_ok": issuer_ok,
        "reg_id_ok": reg_id_ok,
        "doc_number_ok": doc_number_ok,
        "doc_date_ok": doc_date_ok,
        "recipient_ok": recipient_ok,
        "subtotal_ok": subtotal_ok,
        "tax_ok": tax_ok,
        "total_ok": total_ok,
        "summary_stats_ok": summary_stats_ok,
        "line_items_ok": line_items_ok,
        "field_acc": field_acc,
        "exact_record_ok": exact_record_ok,
    }


def aggregate_scores_v3(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate NusaDoc v3.0 metrics safely across homogeneous or mixed genres."""
    if not records:
        return {"count": 0}
    out: dict[str, Any] = {"count": len(records)}
    for k in (
        "json_valid",
        "doc_type_ok",
        "issuer_ok",
        "reg_id_ok",
        "doc_number_ok",
        "doc_date_ok",
        "recipient_ok",
        "summary_stats_ok",
        "line_items_ok",
        "field_acc",
        "exact_record_ok",
    ):
        out[k] = round(sum(float(r[k]) for r in records) / len(records), 4)

    for opt_k in ("subtotal_ok", "tax_ok", "total_ok"):
        vals = [float(r[opt_k]) for r in records if r.get(opt_k) is not None]
        out[opt_k] = round(sum(vals) / len(vals), 4) if vals else None
    return out


def summarize_suite_v3(
    all_records: list[dict[str, Any]],
    per_split: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build full Overall, Shared-9 vs New-3, Per-Condition, and Per-Genre summary dictionary."""
    by_genre: dict[str, list[dict[str, Any]]] = {g: [] for g in V3_DOC_GENRES}
    for r in all_records:
        by_genre[r["doc_type"]].append(r)

    shared_9 = [r for r in all_records if r["doc_type"] in V3_SHARED_9_GENRES]
    new_3 = [r for r in all_records if r["doc_type"] in V3_NEW_3_GENRES]
    return {
        "overall": aggregate_scores_v3(all_records),
        "shared_9_genres": aggregate_scores_v3(shared_9),
        "new_3_genres": aggregate_scores_v3(new_3),
        "per_split": per_split,
        "per_genre": {g: aggregate_scores_v3(recs) for g, recs in by_genre.items()},
    }
