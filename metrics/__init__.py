"""Event log schema, invariant validation, metrics calculation, and paired run comparison."""

from .aggregate import aggregate_paired_runs, aggregate_runs, format_aggregate_markdown
from .calculator import compute_metrics, format_metrics_markdown
from .compare import compare_paired_runs, format_paired_comparison_markdown
from .schema import Event, EventLogger, RunMeta, load_event_log, write_event_log
from .validator import ValidationIssue, ValidationReport, validate_event_log

__all__ = [
    "Event",
    "EventLogger",
    "RunMeta",
    "ValidationIssue",
    "ValidationReport",
    "aggregate_paired_runs",
    "aggregate_runs",
    "compare_paired_runs",
    "compute_metrics",
    "format_aggregate_markdown",
    "format_metrics_markdown",
    "format_paired_comparison_markdown",
    "load_event_log",
    "validate_event_log",
    "write_event_log",
]
