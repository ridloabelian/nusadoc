"""NusaDoc clean-room Indonesian scanned & camera-captured document generator and schema utilities."""

from __future__ import annotations

from typing import Any

from .templates import (
    ALL_SPLITS,
    DOC_GENRES,
    PROMPT_TEMPLATE,
    SPLIT_SPEC,
    format_idr,
    sample_structured_record,
)
from .templates_v3 import (
    V3_ALL_SPLITS,
    V3_DOC_GENRES,
    V3_NEW_3_GENRES,
    V3_PROMPT_TEMPLATE,
    V3_SHARED_9_GENRES,
    V3_SPLIT_SPEC,
    V3_VERSION,
    sample_structured_record_v3,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "DOC_GENRES",
    "SPLIT_SPEC",
    "ALL_SPLITS",
    "PROMPT_TEMPLATE",
    "format_idr",
    "sample_structured_record",
    "apply_scan_degradation",
    "generate_document_sample",
    "V3_VERSION",
    "V3_DOC_GENRES",
    "V3_SHARED_9_GENRES",
    "V3_NEW_3_GENRES",
    "V3_SPLIT_SPEC",
    "V3_ALL_SPLITS",
    "V3_PROMPT_TEMPLATE",
    "sample_structured_record_v3",
    "apply_scan_degradation_v3",
    "generate_document_sample_v3",
    "parse_json_prediction_v3",
    "score_prediction_v3",
    "aggregate_scores_v3",
    "summarize_suite_v3",
]


def __getattr__(name: str) -> Any:
    if name == "apply_scan_degradation":
        from .degradations import apply_scan_degradation

        globals()[name] = apply_scan_degradation
        return apply_scan_degradation
    if name == "generate_document_sample":
        from .generator import generate_document_sample

        globals()[name] = generate_document_sample
        return generate_document_sample
    if name == "apply_scan_degradation_v3":
        from .degradations_v3 import apply_scan_degradation_v3

        globals()[name] = apply_scan_degradation_v3
        return apply_scan_degradation_v3
    if name == "generate_document_sample_v3":
        from .generator_v3 import generate_document_sample_v3

        globals()[name] = generate_document_sample_v3
        return generate_document_sample_v3
    if name in ("parse_json_prediction_v3", "score_prediction_v3", "aggregate_scores_v3", "summarize_suite_v3"):
        from . import evaluator_v3

        val = getattr(evaluator_v3, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
