"""Trace request schema, JSONL I/O, SHA-256 metadata sidecar, and trace validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_PRIORITIES = ("normal", "high")
DEFAULT_MAX_MODEL_LEN = 2048
TIME_EPS = 1e-12


def _require_str(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__} ({value!r})")
    return value


def _require_int(value: Any, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an integer, got {type(value).__name__} ({value!r})")
    return value


def _require_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__} ({value!r})")
    return float(value)


@dataclass(frozen=True)
class TraceRequest:
    """Single input request in a simulation workload trace."""

    request_id: str
    arrival_time_s: float
    input_tokens: int
    output_tokens: int
    priority: str = "normal"
    slo_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "arrival_time_s": self.arrival_time_s,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "priority": self.priority,
        }
        if self.slo_s is not None:
            payload["slo_s"] = self.slo_s
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TraceRequest":
        raw_priority = data.get("priority", "normal")
        raw_slo = data.get("slo_s")
        return cls(
            request_id=_require_str(data["request_id"], "request_id"),
            arrival_time_s=_require_number(data["arrival_time_s"], "arrival_time_s"),
            input_tokens=_require_int(data["input_tokens"], "input_tokens"),
            output_tokens=_require_int(data["output_tokens"], "output_tokens"),
            priority=_require_str(raw_priority, "priority"),
            slo_s=None if raw_slo is None else _require_number(raw_slo, "slo_s"),
        )


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trace(path: str | Path) -> list[TraceRequest]:
    requests: list[TraceRequest] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            try:
                requests.append(TraceRequest.from_dict(obj))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid request: {exc}") from exc
    return requests


def validate_trace(
    requests: Sequence[TraceRequest],
    *,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
) -> list[str]:
    """Return list of validation error messages (empty list means valid)."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    prev_t: float | None = None

    for idx, req in enumerate(requests):
        if not isinstance(req.request_id, str) or not req.request_id:
            errors.append(f"row {idx}: invalid or empty request_id={req.request_id!r}")
        elif req.request_id in seen_ids:
            errors.append(f"row {idx}: duplicate request_id '{req.request_id}'")
        else:
            seen_ids.add(req.request_id)

        if isinstance(req.arrival_time_s, bool) or not isinstance(req.arrival_time_s, (int, float)):
            errors.append(
                f"row {idx} ({req.request_id}): non-numeric arrival_time_s={req.arrival_time_s!r}"
            )
        elif not math.isfinite(req.arrival_time_s):
            errors.append(
                f"row {idx} ({req.request_id}): non-finite arrival_time_s={req.arrival_time_s}"
            )
        else:
            if req.arrival_time_s < -TIME_EPS:
                errors.append(
                    f"row {idx} ({req.request_id}): negative arrival_time_s={req.arrival_time_s}"
                )
            if prev_t is not None and req.arrival_time_s < prev_t - TIME_EPS:
                errors.append(
                    f"row {idx} ({req.request_id}): arrival_time_s {req.arrival_time_s} < prev {prev_t}"
                )
            prev_t = req.arrival_time_s

        in_is_int = type(req.input_tokens) is int
        out_is_int = type(req.output_tokens) is int
        if not in_is_int:
            errors.append(
                f"row {idx} ({req.request_id}): non-integer input_tokens={req.input_tokens!r}"
            )
        elif req.input_tokens <= 0:
            errors.append(
                f"row {idx} ({req.request_id}): non-positive input_tokens={req.input_tokens}"
            )
        if not out_is_int:
            errors.append(
                f"row {idx} ({req.request_id}): non-integer output_tokens={req.output_tokens!r}"
            )
        elif req.output_tokens <= 0:
            errors.append(
                f"row {idx} ({req.request_id}): non-positive output_tokens={req.output_tokens}"
            )
        if in_is_int and out_is_int and req.input_tokens + req.output_tokens > max_model_len:
            errors.append(
                f"row {idx} ({req.request_id}): input+output="
                f"{req.input_tokens + req.output_tokens} > max_model_len={max_model_len}"
            )
        if not isinstance(req.priority, str) or req.priority not in VALID_PRIORITIES:
            errors.append(
                f"row {idx} ({req.request_id}): invalid priority '{req.priority}'"
            )
        if req.slo_s is not None and (
            isinstance(req.slo_s, bool)
            or not isinstance(req.slo_s, (int, float))
            or not math.isfinite(req.slo_s)
            or req.slo_s <= 0
        ):
            errors.append(
                f"row {idx} ({req.request_id}): invalid slo_s={req.slo_s!r}"
            )

    return errors


def write_trace(
    path: str | Path,
    requests: Sequence[TraceRequest],
    metadata: Mapping[str, Any] | None = None,
    *,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
) -> tuple[Path, Path | None, str]:
    """Validate and write trace JSONL plus optional .meta.json sidecar with SHA-256."""
    errors = validate_trace(requests, max_model_len=max_model_len)
    if errors:
        raise ValueError("Cannot write invalid trace:\n" + "\n".join(errors[:10]))

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for req in requests:
            fh.write(json.dumps(req.to_dict(), ensure_ascii=False) + "\n")

    sha256 = compute_file_sha256(target)
    meta_path: Path | None = None
    if metadata is not None:
        meta_path = target.with_name(target.stem + ".meta.json")
        full_meta = dict(metadata)
        full_meta["trace_file"] = target.name
        full_meta["request_count"] = len(requests)
        full_meta["max_model_len"] = max_model_len
        full_meta["sha256"] = sha256
        meta_path.write_text(
            json.dumps(full_meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return target, meta_path, sha256


def verify_trace_metadata(
    trace_path: str | Path,
    requests: Sequence[TraceRequest] | None = None,
    meta_path: str | Path | None = None,
) -> list[str]:
    """Verify trace SHA-256 and request_count against its .meta.json sidecar."""
    tpath = Path(trace_path)
    mpath = Path(meta_path) if meta_path is not None else tpath.with_name(tpath.stem + ".meta.json")
    if not mpath.exists():
        return [f"metadata file not found: {mpath}"]

    try:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"failed to read metadata {mpath}: {exc}"]
    if not isinstance(meta, dict):
        return [f"metadata {mpath}: expected JSON object"]

    errors: list[str] = []
    actual_sha = compute_file_sha256(tpath)
    expected_sha = meta.get("sha256")
    if expected_sha != actual_sha:
        errors.append(
            f"sha256 mismatch vs {mpath.name}: actual={actual_sha}, expected={expected_sha}"
        )
    if requests is not None and "request_count" in meta:
        if int(meta["request_count"]) != len(requests):
            errors.append(
                f"request_count mismatch vs {mpath.name}: actual={len(requests)}, expected={meta['request_count']}"
            )
    return errors


def summarize_trace(requests: Sequence[TraceRequest]) -> dict[str, Any]:
    """Return compact descriptive statistics for a workload trace."""
    if not requests:
        return {
            "count": 0,
            "duration_s": 0.0,
            "high_count": 0,
            "high_share_pct": 0.0,
            "input_tokens": {"min": None, "mean": None, "max": None},
            "output_tokens": {"min": None, "mean": None, "max": None},
            "slo_present_count": 0,
        }
    ins = [r.input_tokens for r in requests]
    outs = [r.output_tokens for r in requests]
    high_cnt = sum(1 for r in requests if r.priority == "high")
    return {
        "count": len(requests),
        "duration_s": requests[-1].arrival_time_s - requests[0].arrival_time_s,
        "high_count": high_cnt,
        "high_share_pct": 100.0 * high_cnt / len(requests),
        "input_tokens": {"min": min(ins), "mean": sum(ins) / len(ins), "max": max(ins)},
        "output_tokens": {"min": min(outs), "mean": sum(outs) / len(outs), "max": max(outs)},
        "slo_present_count": sum(1 for r in requests if r.slo_s is not None),
    }
