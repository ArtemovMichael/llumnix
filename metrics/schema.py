"""Event log schema, JSONL I/O, and drop-in EventLogger for the discrete-event simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "1.0"
VALID_PRIORITIES = ("normal", "high")
VALID_EVENT_TYPES = (
    "request_arrive",
    "prefill_start",
    "kv_update",
    "request_preempt",
    "migration_start",
    "migration_pause_start",
    "migration_complete",
    "migration_cancel",
    "request_finish",
    "run_end",
)


@dataclass
class RunMeta:
    """Metadata header recorded as the first line (event_type='run_meta') of an event log."""

    run_id: str
    policy: str
    migration_enabled: bool
    instances: dict[str, dict[str, Any]]
    schema_version: str = SCHEMA_VERSION
    block_size_tokens: int = 16
    trace_path: str | None = None
    trace_sha256: str | None = None
    profile_version: str | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event_type": "run_meta",
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "policy": self.policy,
            "migration_enabled": self.migration_enabled,
            "instances": self.instances,
            "block_size_tokens": self.block_size_tokens,
        }
        if self.trace_path is not None:
            payload["trace_path"] = self.trace_path
        if self.trace_sha256 is not None:
            payload["trace_sha256"] = self.trace_sha256
        if self.profile_version is not None:
            payload["profile_version"] = self.profile_version
        if self.config:
            payload["config"] = self.config
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunMeta":
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            run_id=str(data.get("run_id", "")),
            policy=str(data.get("policy", "")),
            migration_enabled=bool(data.get("migration_enabled", False)),
            instances=dict(data.get("instances") or {}),
            block_size_tokens=int(data.get("block_size_tokens", 16)),
            trace_path=data.get("trace_path"),
            trace_sha256=data.get("trace_sha256"),
            profile_version=data.get("profile_version"),
            config=dict(data.get("config") or {}),
        )

    def instance_capacities(self) -> dict[str, int]:
        capacities: dict[str, int] = {}
        for inst_id, info in self.instances.items():
            if isinstance(info, Mapping) and "capacity_blocks" in info:
                capacities[str(inst_id)] = int(info["capacity_blocks"])
            elif isinstance(info, (int, float)):
                capacities[str(inst_id)] = int(info)
        return capacities

    @classmethod
    def from_trace(
        cls,
        trace_path: str | Path,
        *,
        run_id: str,
        policy: str,
        migration_enabled: bool,
        instances: Mapping[str, Any],
        block_size_tokens: int = 16,
        profile_version: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> "RunMeta":
        """Build RunMeta and automatically compute trace_sha256 from trace_path."""
        path = Path(trace_path)
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return cls(
            run_id=run_id,
            policy=policy,
            migration_enabled=migration_enabled,
            instances=dict(instances),
            block_size_tokens=block_size_tokens,
            trace_path=str(trace_path),
            trace_sha256=h.hexdigest(),
            profile_version=profile_version,
            config=dict(config or {}),
        )


@dataclass
class Event:
    """Single simulation event in chronological order (time, seq)."""

    time: float
    seq: int
    event_type: str
    request_id: str | None = None
    instance: str | None = None
    priority: str | None = None
    slo_s: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    memory: dict[str, dict[str, int]] | None = None
    migration_id: str | None = None
    src_instance: str | None = None
    dst_instance: str | None = None
    reserved_blocks: int | None = None
    delta_reserved_blocks: int | None = None
    precopy_duration_s: float | None = None
    final_copy_duration_s: float | None = None
    copy_duration_s: float | None = None
    pause_duration_s: float | None = None
    copied_blocks: int | None = None
    reason: str | None = None
    status: str | None = None
    stop_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "time": self.time,
            "seq": self.seq,
            "event_type": self.event_type,
        }
        optional_fields = (
            "request_id",
            "instance",
            "priority",
            "slo_s",
            "input_tokens",
            "output_tokens",
            "memory",
            "migration_id",
            "src_instance",
            "dst_instance",
            "reserved_blocks",
            "delta_reserved_blocks",
            "precopy_duration_s",
            "final_copy_duration_s",
            "copy_duration_s",
            "pause_duration_s",
            "copied_blocks",
            "reason",
            "status",
            "stop_reason",
        )
        for name in optional_fields:
            val = getattr(self, name)
            if val is not None:
                payload[name] = val
        if self.extra:
            payload["extra"] = self.extra
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Event":
        known = {
            "time",
            "seq",
            "event_type",
            "request_id",
            "instance",
            "priority",
            "slo_s",
            "input_tokens",
            "output_tokens",
            "memory",
            "migration_id",
            "src_instance",
            "dst_instance",
            "reserved_blocks",
            "delta_reserved_blocks",
            "precopy_duration_s",
            "final_copy_duration_s",
            "copy_duration_s",
            "pause_duration_s",
            "copied_blocks",
            "reason",
            "status",
            "stop_reason",
            "extra",
        }
        raw_mem = data.get("memory")
        memory: dict[str, dict[str, int]] | None = None
        if raw_mem is not None:
            if not isinstance(raw_mem, Mapping):
                raise ValueError("memory field must be a mapping")
            memory = {}
            for inst_id, state in raw_mem.items():
                if not isinstance(state, Mapping):
                    raise ValueError(f"memory state for instance '{inst_id}' must be a mapping")
                memory[str(inst_id)] = {
                    "used_blocks": int(state["used_blocks"]),
                    "reserved_blocks": int(state["reserved_blocks"]),
                }
        extra = dict(data.get("extra") or {})
        for k, v in data.items():
            if k not in known:
                extra[k] = v
        return cls(
            time=float(data["time"]),
            seq=int(data["seq"]),
            event_type=str(data["event_type"]),
            request_id=None if data.get("request_id") is None else str(data["request_id"]),
            instance=None if data.get("instance") is None else str(data["instance"]),
            priority=None if data.get("priority") is None else str(data["priority"]),
            slo_s=None if data.get("slo_s") is None else float(data["slo_s"]),
            input_tokens=None if data.get("input_tokens") is None else int(data["input_tokens"]),
            output_tokens=None if data.get("output_tokens") is None else int(data["output_tokens"]),
            memory=memory,
            migration_id=None if data.get("migration_id") is None else str(data["migration_id"]),
            src_instance=None if data.get("src_instance") is None else str(data["src_instance"]),
            dst_instance=None if data.get("dst_instance") is None else str(data["dst_instance"]),
            reserved_blocks=(
                None if data.get("reserved_blocks") is None else int(data["reserved_blocks"])
            ),
            delta_reserved_blocks=(
                None
                if data.get("delta_reserved_blocks") is None
                else int(data["delta_reserved_blocks"])
            ),
            precopy_duration_s=(
                None if data.get("precopy_duration_s") is None else float(data["precopy_duration_s"])
            ),
            final_copy_duration_s=(
                None
                if data.get("final_copy_duration_s") is None
                else float(data["final_copy_duration_s"])
            ),
            copy_duration_s=(
                None if data.get("copy_duration_s") is None else float(data["copy_duration_s"])
            ),
            pause_duration_s=(
                None if data.get("pause_duration_s") is None else float(data["pause_duration_s"])
            ),
            copied_blocks=(
                None if data.get("copied_blocks") is None else int(data["copied_blocks"])
            ),
            reason=None if data.get("reason") is None else str(data["reason"]),
            status=None if data.get("status") is None else str(data["status"]),
            stop_reason=None if data.get("stop_reason") is None else str(data["stop_reason"]),
            extra=extra,
        )


def _normalize_memory(
    memory: Mapping[str, Mapping[str, int] | tuple[int, int]] | None,
) -> dict[str, dict[str, int]] | None:
    if memory is None:
        return None
    normalized: dict[str, dict[str, int]] = {}
    for inst_id, state in memory.items():
        if isinstance(state, Mapping):
            normalized[str(inst_id)] = {
                "used_blocks": int(state["used_blocks"]),
                "reserved_blocks": int(state["reserved_blocks"]),
            }
        else:
            used, reserved = state
            normalized[str(inst_id)] = {
                "used_blocks": int(used),
                "reserved_blocks": int(reserved),
            }
    return normalized


class EventLogger:
    """Drop-in JSONL event logger for the simulator with automatic sequence numbering.

    Pass ``path=None`` for in-memory-only event collection; when a file path is given,
    use as a context manager (``with EventLogger(path, meta) as log:``) or call ``open()``.
    """

    def __init__(self, path: str | Path | None = None, run_meta: RunMeta | None = None) -> None:
        self.path: Path | None = None if path is None else Path(path)
        self.run_meta = run_meta
        self._seq = 0
        self._fh: Any = None
        self.events: list[Event] = []

    def __enter__(self) -> "EventLogger":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def open(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        if self.run_meta is not None:
            self._write_json(self.run_meta.to_dict())

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _write_json(self, record: Mapping[str, Any]) -> None:
        if self.path is not None and self._fh is None:
            raise RuntimeError(
                f"EventLogger for '{self.path}' is not open; "
                "use 'with EventLogger(...) as log:' or call log.open() first"
            )
        if self._fh is not None:
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log(self, event: Event) -> Event:
        self._write_json(event.to_dict())
        self.events.append(event)
        return event

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def request_arrive(
        self,
        *,
        time: float,
        request_id: str,
        instance: str,
        priority: str = "normal",
        slo_s: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="request_arrive",
                request_id=request_id,
                instance=instance,
                priority=priority,
                slo_s=slo_s,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def prefill_start(
        self,
        *,
        time: float,
        request_id: str,
        instance: str,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="prefill_start",
                request_id=request_id,
                instance=instance,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def kv_update(
        self,
        *,
        time: float,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        instance: str | None = None,
        request_id: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="kv_update",
                request_id=request_id,
                instance=instance,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def request_preempt(
        self,
        *,
        time: float,
        request_id: str,
        instance: str,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="request_preempt",
                request_id=request_id,
                instance=instance,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def migration_start(
        self,
        *,
        time: float,
        migration_id: str,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        reserved_blocks: int,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="migration_start",
                migration_id=migration_id,
                request_id=request_id,
                src_instance=src_instance,
                dst_instance=dst_instance,
                reserved_blocks=int(reserved_blocks),
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def migration_pause_start(
        self,
        *,
        time: float,
        migration_id: str,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        precopy_duration_s: float | None = None,
        delta_reserved_blocks: int | None = None,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="migration_pause_start",
                migration_id=migration_id,
                request_id=request_id,
                src_instance=src_instance,
                dst_instance=dst_instance,
                precopy_duration_s=precopy_duration_s,
                delta_reserved_blocks=delta_reserved_blocks,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def migration_complete(
        self,
        *,
        time: float,
        migration_id: str,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        copy_duration_s: float | None = None,
        precopy_duration_s: float | None = None,
        final_copy_duration_s: float | None = None,
        pause_duration_s: float | None = None,
        copied_blocks: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="migration_complete",
                migration_id=migration_id,
                request_id=request_id,
                src_instance=src_instance,
                dst_instance=dst_instance,
                memory=_normalize_memory(memory),
                copy_duration_s=copy_duration_s,
                precopy_duration_s=precopy_duration_s,
                final_copy_duration_s=final_copy_duration_s,
                pause_duration_s=pause_duration_s,
                copied_blocks=copied_blocks,
                extra=dict(extra or {}),
            )
        )

    def migration_cancel(
        self,
        *,
        time: float,
        migration_id: str,
        request_id: str,
        src_instance: str,
        dst_instance: str,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        reason: str = "cancelled",
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="migration_cancel",
                migration_id=migration_id,
                request_id=request_id,
                src_instance=src_instance,
                dst_instance=dst_instance,
                memory=_normalize_memory(memory),
                reason=reason,
                extra=dict(extra or {}),
            )
        )

    def request_finish(
        self,
        *,
        time: float,
        request_id: str,
        instance: str,
        memory: Mapping[str, Mapping[str, int] | tuple[int, int]],
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="request_finish",
                request_id=request_id,
                instance=instance,
                memory=_normalize_memory(memory),
                extra=dict(extra or {}),
            )
        )

    def run_end(
        self,
        *,
        time: float,
        status: str = "completed",
        stop_reason: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Event:
        return self.log(
            Event(
                time=float(time),
                seq=self._next_seq(),
                event_type="run_end",
                status=status,
                stop_reason=stop_reason,
                extra=dict(extra or {}),
            )
        )


def load_event_log(path: str | Path) -> tuple[RunMeta | None, list[Event]]:
    """Read a JSONL event log file and return (run_meta, events)."""
    run_meta: RunMeta | None = None
    events: list[Event] = []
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
            event_type = obj.get("event_type")
            if event_type == "run_meta":
                if run_meta is not None:
                    raise ValueError(f"{path}:{line_no}: duplicate run_meta record")
                try:
                    run_meta = RunMeta.from_dict(obj)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: invalid run_meta: {exc}") from exc
            else:
                try:
                    events.append(Event.from_dict(obj))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: invalid event: {exc}") from exc
    return run_meta, events


def write_event_log(
    path: str | Path,
    run_meta: RunMeta | None,
    events: Sequence[Event],
) -> None:
    """Write RunMeta (optional) and Event sequence to a JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        if run_meta is not None:
            fh.write(json.dumps(run_meta.to_dict(), ensure_ascii=False) + "\n")
        for event in events:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
