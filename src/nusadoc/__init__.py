"""NusaDoc clean-room Indonesian scanned document generator and schema utilities."""

from .degradations import apply_scan_degradation
from .generator import generate_document_sample
from .templates import (
    ALL_SPLITS,
    DOC_GENRES,
    PROMPT_TEMPLATE,
    SPLIT_SPEC,
    format_idr,
    sample_structured_record,
)

__version__ = "1.0.0"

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
