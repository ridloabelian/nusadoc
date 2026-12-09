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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
