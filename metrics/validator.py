"""Invariant validator for Llumnix discrete-event simulator logs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from .schema import Event, RunMeta, VALID_EVENT_TYPES, VALID_PRIORITIES

TIME_EPS = 1e-12


@dataclass
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    seq: int | None = None
    time: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "seq": self.seq,
            "time": self.time,
        }


@dataclass
class ValidationReport:
    ok: bool
    is_complete: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "is_complete": self.is_complete,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "stats": self.stats,
        }


def validate_event_log(
    run_meta: RunMeta | None,
    events: Sequence[Event],
    *,
    instance_capacities: Mapping[str, int] | None = None,
    allow_incomplete: bool = False,
) -> ValidationReport:
    """Validate event ordering, request conservation, single ownership, memory, and migrations."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    def add_error(code: str, msg: str, ev: Event | None = None) -> None:
        errors.append(
            ValidationIssue(
                severity="error",
                code=code,
                message=msg,
                seq=None if ev is None else ev.seq,
                time=None if ev is None else ev.time,
            )
        )

    def add_warning(code: str, msg: str, ev: Event | None = None) -> None:
        warnings.append(
            ValidationIssue(
                severity="warning",
                code=code,
                message=msg,
                seq=None if ev is None else ev.seq,
                time=None if ev is None else ev.time,
            )
        )

    capacities: dict[str, int] = {}
    if run_meta is not None:
        capacities.update(run_meta.instance_capacities())
    if instance_capacities is not None:
        capacities.update({str(k): int(v) for k, v in instance_capacities.items()})

    mem_state: dict[str, dict[str, int]] = {
        inst: {"used_blocks": 0, "reserved_blocks": 0} for inst in capacities
    }

    # Request tracking
    req_state: dict[str, dict[str, Any]] = {}
    # Migration tracking
    mig_state: dict[str, dict[str, Any]] = {}
    active_mig_by_req: dict[str, str] = {}
    # Track sum of active reserved blocks per destination instance
    expected_mig_reserves: dict[str, int] = {inst: 0 for inst in capacities}
    warned_undeclared_instances: set[str] = set()

    prev_seq: int | None = None
    prev_time: float | None = None
    run_end_seen = False
    declared_incomplete = False
    stop_reason: str | None = None

    def ensure_instance(inst: str, ev: Event | None = None) -> None:
        if capacities and inst not in capacities and inst not in warned_undeclared_instances:
            warned_undeclared_instances.add(inst)
            add_warning(
                "UNDECLARED_INSTANCE",
                f"Instance '{inst}' is not declared in run_meta.instances ({sorted(capacities)})",
                ev,
            )
        if inst not in mem_state:
            mem_state[inst] = {"used_blocks": 0, "reserved_blocks": 0}
        if inst not in expected_mig_reserves:
            expected_mig_reserves[inst] = 0

    def apply_memory(ev: Event) -> None:
        if not ev.memory:
            return
        for inst, st in ev.memory.items():
            ensure_instance(inst, ev)
            used = st["used_blocks"]
            reserved = st["reserved_blocks"]
            mem_state[inst] = {"used_blocks": used, "reserved_blocks": reserved}
            if used < 0 or reserved < 0:
                add_error(
                    "MEMORY_NEGATIVE",
                    f"Instance {inst} has negative memory (used={used}, reserved={reserved})",
                    ev,
                )
            if inst in capacities and used + reserved > capacities[inst]:
                add_error(
                    "MEMORY_OVER_CAPACITY",
                    (
                        f"Instance {inst} exceeds capacity: "
                        f"used({used}) + reserved({reserved}) = {used + reserved} > {capacities[inst]}"
                    ),
                    ev,
                )

    for ev in events:
        if run_end_seen:
            add_error("EVENT_AFTER_RUN_END", f"Event {ev.event_type} appears after run_end", ev)

        if ev.event_type not in VALID_EVENT_TYPES:
            add_error("UNKNOWN_EVENT_TYPE", f"Unknown event_type '{ev.event_type}'", ev)

        if not math.isfinite(ev.time):
            add_error("NON_FINITE_TIME", f"Non-finite event time {ev.time}", ev)
        else:
            if ev.time < -TIME_EPS:
                add_error("TIME_NEGATIVE", f"Negative event time {ev.time}", ev)

        if prev_seq is not None and ev.seq <= prev_seq:
            add_error(
                "SEQ_NOT_INCREASING",
                f"seq {ev.seq} is not strictly greater than previous seq {prev_seq}",
                ev,
            )
        prev_seq = ev.seq

        if math.isfinite(ev.time):
            if prev_time is not None and ev.time < prev_time - TIME_EPS:
                add_error(
                    "TIME_REGRESSION",
                    f"time {ev.time} < previous time {prev_time}",
                    ev,
                )
            prev_time = ev.time

        if ev.event_type == "request_arrive":
            if not ev.request_id:
                add_error("MISSING_REQUEST_ID", "request_arrive requires request_id", ev)
                continue
            if ev.request_id in req_state:
                add_error(
                    "DUPLICATE_REQUEST_ID",
                    f"Duplicate request_arrive for request '{ev.request_id}'",
                    ev,
                )
                continue
            priority = ev.priority or "normal"
            if priority not in VALID_PRIORITIES:
                add_error(
                    "INVALID_PRIORITY",
                    f"Request '{ev.request_id}' has invalid priority '{priority}'",
                    ev,
                )
            if ev.slo_s is not None and (not math.isfinite(ev.slo_s) or ev.slo_s <= 0):
                add_error(
                    "INVALID_SLO",
                    f"Request '{ev.request_id}' has invalid slo_s={ev.slo_s}",
                    ev,
                )
            if ev.input_tokens is not None and ev.input_tokens <= 0:
                add_error(
                    "INVALID_INPUT_TOKENS",
                    f"Request '{ev.request_id}' has non-positive input_tokens={ev.input_tokens}",
                    ev,
                )
            if ev.output_tokens is not None and ev.output_tokens <= 0:
                add_error(
                    "INVALID_OUTPUT_TOKENS",
                    f"Request '{ev.request_id}' has non-positive output_tokens={ev.output_tokens}",
                    ev,
                )
            if ev.instance is not None:
                ensure_instance(ev.instance, ev)
            else:
                add_warning(
                    "MISSING_INSTANCE",
                    f"request_arrive for '{ev.request_id}' omitted initial instance assignment",
                    ev,
                )
            req_state[ev.request_id] = {
                "arrive_time": ev.time,
                "owner": ev.instance,
                "status": "queued",  # queued | active | finished
                "first_prefill_time": None,
                "finish_time": None,
            }
            apply_memory(ev)

        elif ev.event_type == "prefill_start":
            if not ev.request_id or ev.request_id not in req_state:
                add_error(
                    "UNKNOWN_REQUEST",
                    f"prefill_start for unknown request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if not ev.instance:
                add_error("MISSING_INSTANCE", "prefill_start requires instance", ev)
                apply_memory(ev)
                continue
            if ev.memory is None:
                add_error("MISSING_MEMORY", "prefill_start requires memory field", ev)
            ensure_instance(ev.instance, ev)
            st = req_state[ev.request_id]
            if st["status"] == "finished":
                add_error(
                    "EVENT_ON_FINISHED_REQUEST",
                    f"prefill_start on already finished request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            elif st["status"] == "active":
                add_error(
                    "DOUBLE_PREFILL_WITHOUT_PREEMPT",
                    f"prefill_start on already active request '{ev.request_id}' without preemption",
                    ev,
                )
            if st["owner"] is not None and st["owner"] != ev.instance:
                add_error(
                    "OWNER_MISMATCH",
                    (
                        f"prefill_start for '{ev.request_id}' on instance '{ev.instance}', "
                        f"expected owner '{st['owner']}'"
                    ),
                    ev,
                )
            st["owner"] = ev.instance
            st["status"] = "active"
            if st["first_prefill_time"] is None:
                st["first_prefill_time"] = ev.time
            apply_memory(ev)

        elif ev.event_type == "kv_update":
            if ev.request_id is not None:
                if ev.request_id not in req_state:
                    add_error(
                        "UNKNOWN_REQUEST",
                        f"kv_update references unknown request '{ev.request_id}'",
                        ev,
                    )
                else:
                    st = req_state[ev.request_id]
                    if st["status"] == "finished":
                        add_error(
                            "EVENT_ON_FINISHED_REQUEST",
                            f"kv_update on already finished request '{ev.request_id}'",
                            ev,
                        )
                    if ev.instance is not None and st["owner"] is not None and st["owner"] != ev.instance:
                        add_error(
                            "OWNER_MISMATCH",
                            (
                                f"kv_update for '{ev.request_id}' on '{ev.instance}', "
                                f"expected owner '{st['owner']}'"
                            ),
                            ev,
                        )
            if ev.memory is None:
                add_error("MISSING_MEMORY", "kv_update requires memory field", ev)
            apply_memory(ev)

        elif ev.event_type == "request_preempt":
            if not ev.request_id or ev.request_id not in req_state:
                add_error(
                    "UNKNOWN_REQUEST",
                    f"request_preempt for unknown request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if not ev.instance:
                add_error("MISSING_INSTANCE", "request_preempt requires instance", ev)
            if ev.memory is None:
                add_error("MISSING_MEMORY", "request_preempt requires memory field", ev)
            st = req_state[ev.request_id]
            if st["status"] == "finished":
                add_error(
                    "EVENT_ON_FINISHED_REQUEST",
                    f"request_preempt on already finished request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if st["status"] != "active":
                add_error(
                    "INVALID_PREEMPT_STATE",
                    f"request_preempt for '{ev.request_id}' in state '{st['status']}'",
                    ev,
                )
            if ev.instance is not None and st["owner"] != ev.instance:
                add_error(
                    "OWNER_MISMATCH",
                    (
                        f"request_preempt for '{ev.request_id}' on '{ev.instance}', "
                        f"expected owner '{st['owner']}'"
                    ),
                    ev,
                )
            if ev.request_id in active_mig_by_req:
                add_error(
                    "PREEMPT_WITH_ACTIVE_MIGRATION",
                    (
                        f"request_preempt for '{ev.request_id}' while migration "
                        f"'{active_mig_by_req[ev.request_id]}' is still active "
                        "(cancel migration first)"
                    ),
                    ev,
                )
            st["status"] = "queued"
            apply_memory(ev)

        elif ev.event_type == "migration_start":
            if not ev.migration_id:
                add_error("MISSING_MIGRATION_ID", "migration_start requires migration_id", ev)
                apply_memory(ev)
                continue
            if ev.migration_id in mig_state:
                add_error(
                    "DUPLICATE_MIGRATION_ID",
                    f"Duplicate migration_id '{ev.migration_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if not ev.request_id or ev.request_id not in req_state:
                add_error(
                    "UNKNOWN_REQUEST",
                    f"migration_start for unknown request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if not ev.src_instance or not ev.dst_instance:
                add_error(
                    "MISSING_MIGRATION_ENDPOINTS",
                    "migration_start requires src_instance and dst_instance",
                    ev,
                )
                apply_memory(ev)
                continue
            if ev.src_instance == ev.dst_instance:
                add_error(
                    "MIGRATION_SAME_INSTANCE",
                    f"migration '{ev.migration_id}' has src == dst == '{ev.src_instance}'",
                    ev,
                )
            ensure_instance(ev.src_instance, ev)
            ensure_instance(ev.dst_instance, ev)
            for mid_other, m_other in mig_state.items():
                if m_other["status"] == "active" and (
                    ev.src_instance in (m_other["src_instance"], m_other["dst_instance"])
                    or ev.dst_instance in (m_other["src_instance"], m_other["dst_instance"])
                ):
                    add_warning(
                        "CONCURRENT_INSTANCE_MIGRATION",
                        (
                            f"migration '{ev.migration_id}' ({ev.src_instance}->{ev.dst_instance}) "
                            f"overlaps on instance with active migration '{mid_other}'"
                        ),
                        ev,
                    )
                    break
            st = req_state[ev.request_id]
            if st["status"] != "active":
                add_error(
                    "MIGRATION_OF_INACTIVE_REQUEST",
                    f"migration_start for '{ev.request_id}' in state '{st['status']}'",
                    ev,
                )
            if st["owner"] != ev.src_instance:
                add_error(
                    "OWNER_MISMATCH",
                    (
                        f"migration_start '{ev.migration_id}' src='{ev.src_instance}', "
                        f"actual owner of '{ev.request_id}' is '{st['owner']}'"
                    ),
                    ev,
                )
            if ev.request_id in active_mig_by_req:
                add_error(
                    "CONCURRENT_REQUEST_MIGRATION",
                    f"Request '{ev.request_id}' already has active migration '{active_mig_by_req[ev.request_id]}'",
                    ev,
                )

            dst_res_before = mem_state[ev.dst_instance]["reserved_blocks"]
            if ev.memory is None:
                add_error("MISSING_MEMORY", "migration_start requires memory field", ev)
            apply_memory(ev)
            dst_res_after = mem_state[ev.dst_instance]["reserved_blocks"]
            res_blocks = ev.reserved_blocks
            if res_blocks is None:
                res_blocks = max(0, dst_res_after - dst_res_before)
            elif res_blocks < 0:
                add_error(
                    "NEGATIVE_MIGRATION_RESERVE",
                    f"migration '{ev.migration_id}' has reserved_blocks={res_blocks}",
                    ev,
                )
                res_blocks = 0
            elif res_blocks > 0 and (not ev.memory or ev.dst_instance not in ev.memory):
                add_error(
                    "MISSING_MIGRATION_MEMORY",
                    (
                        f"migration_start '{ev.migration_id}' reserves {res_blocks} blocks on "
                        f"'{ev.dst_instance}' without reporting '{ev.dst_instance}' in memory"
                    ),
                    ev,
                )
            elif ev.memory and ev.dst_instance in ev.memory:
                if dst_res_after - dst_res_before != res_blocks:
                    add_warning(
                        "RESERVE_DELTA_MISMATCH",
                        (
                            f"migration_start '{ev.migration_id}' reserved_blocks={res_blocks}, "
                            f"but dst '{ev.dst_instance}' reserved changed by {dst_res_after - dst_res_before}"
                        ),
                        ev,
                    )

            mig_state[ev.migration_id] = {
                "request_id": ev.request_id,
                "src_instance": ev.src_instance,
                "dst_instance": ev.dst_instance,
                "start_time": ev.time,
                "pause_start_time": None,
                "status": "active",
                "reserved_blocks": res_blocks,
            }
            active_mig_by_req[ev.request_id] = ev.migration_id
            expected_mig_reserves[ev.dst_instance] += res_blocks

        elif ev.event_type == "migration_pause_start":
            if not ev.migration_id or ev.migration_id not in mig_state:
                add_error(
                    "UNKNOWN_MIGRATION",
                    f"migration_pause_start for unknown migration '{ev.migration_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            mst = mig_state[ev.migration_id]
            if mst["status"] != "active":
                add_error(
                    "MIGRATION_NOT_ACTIVE",
                    f"migration_pause_start for '{ev.migration_id}' in status '{mst['status']}'",
                    ev,
                )
            if mst["pause_start_time"] is not None:
                add_error(
                    "DUPLICATE_MIGRATION_PAUSE",
                    f"Duplicate migration_pause_start for '{ev.migration_id}'",
                    ev,
                )
            if ev.request_id and ev.request_id != mst["request_id"]:
                add_error(
                    "MIGRATION_REQUEST_MISMATCH",
                    f"migration_pause_start request_id '{ev.request_id}' != '{mst['request_id']}'",
                    ev,
                )
            if ev.src_instance and ev.src_instance != mst["src_instance"]:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_pause_start src '{ev.src_instance}' != '{mst['src_instance']}'",
                    ev,
                )
            if ev.dst_instance and ev.dst_instance != mst["dst_instance"]:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_pause_start dst '{ev.dst_instance}' != '{mst['dst_instance']}'",
                    ev,
                )
            if ev.precopy_duration_s is not None:
                if not math.isfinite(ev.precopy_duration_s):
                    add_error(
                        "NON_FINITE_DURATION",
                        f"precopy_duration_s={ev.precopy_duration_s} is not finite",
                        ev,
                    )
                elif ev.precopy_duration_s < -TIME_EPS:
                    add_error(
                        "NEGATIVE_DURATION",
                        f"precopy_duration_s={ev.precopy_duration_s} < 0",
                        ev,
                    )
            mst["pause_start_time"] = ev.time
            dst = mst["dst_instance"]
            dst_res_before = mem_state[dst]["reserved_blocks"]
            apply_memory(ev)
            dst_res_after = mem_state[dst]["reserved_blocks"]
            if ev.delta_reserved_blocks is not None:
                if ev.delta_reserved_blocks < 0:
                    add_error(
                        "NEGATIVE_MIGRATION_RESERVE",
                        f"delta_reserved_blocks={ev.delta_reserved_blocks} < 0",
                        ev,
                    )
                else:
                    if ev.delta_reserved_blocks > 0:
                        if not ev.memory or dst not in ev.memory:
                            add_error(
                                "MISSING_MIGRATION_MEMORY",
                                (
                                    f"migration_pause_start '{ev.migration_id}' adds "
                                    f"delta_reserved_blocks={ev.delta_reserved_blocks} on '{dst}' "
                                    f"without reporting '{dst}' in memory"
                                ),
                                ev,
                            )
                        elif dst_res_after - dst_res_before != ev.delta_reserved_blocks:
                            add_warning(
                                "RESERVE_DELTA_MISMATCH",
                                (
                                    f"migration_pause_start '{ev.migration_id}' "
                                    f"delta_reserved_blocks={ev.delta_reserved_blocks}, "
                                    f"but dst '{dst}' reserved changed by {dst_res_after - dst_res_before}"
                                ),
                                ev,
                            )
                    mst["reserved_blocks"] += ev.delta_reserved_blocks
                    expected_mig_reserves[dst] += ev.delta_reserved_blocks
            elif ev.memory and dst in ev.memory and dst_res_after > dst_res_before:
                delta = dst_res_after - dst_res_before
                mst["reserved_blocks"] += delta
                expected_mig_reserves[dst] += delta

        elif ev.event_type == "migration_complete":
            if not ev.migration_id or ev.migration_id not in mig_state:
                add_error(
                    "UNKNOWN_MIGRATION",
                    f"migration_complete for unknown migration '{ev.migration_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            mst = mig_state[ev.migration_id]
            if mst["status"] != "active":
                add_error(
                    "MIGRATION_ALREADY_ENDED",
                    f"migration_complete for '{ev.migration_id}' already in status '{mst['status']}'",
                    ev,
                )
                apply_memory(ev)
                continue
            req_id = mst["request_id"]
            src = mst["src_instance"]
            dst = mst["dst_instance"]
            if ev.request_id and ev.request_id != req_id:
                add_error(
                    "MIGRATION_REQUEST_MISMATCH",
                    f"migration_complete request_id '{ev.request_id}' != '{req_id}'",
                    ev,
                )
            if ev.src_instance and ev.src_instance != src:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_complete src '{ev.src_instance}' != '{src}'",
                    ev,
                )
            if ev.dst_instance and ev.dst_instance != dst:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_complete dst '{ev.dst_instance}' != '{dst}'",
                    ev,
                )
            if req_state[req_id]["status"] != "active":
                add_error(
                    "MIGRATION_OF_INACTIVE_REQUEST",
                    f"migration_complete for '{req_id}' in state '{req_state[req_id]['status']}'",
                    ev,
                )
            if not ev.memory or src not in ev.memory or dst not in ev.memory:
                add_error(
                    "NON_ATOMIC_MIGRATION_COMPLETE",
                    (
                        f"migration_complete '{ev.migration_id}' must atomically include "
                        f"post-event memory for both src '{src}' and dst '{dst}'"
                    ),
                    ev,
                )

            src_used_before = mem_state[src]["used_blocks"]
            dst_res_before = mem_state[dst]["reserved_blocks"]
            expected_mig_reserves[dst] = max(0, expected_mig_reserves[dst] - mst["reserved_blocks"])
            apply_memory(ev)
            src_used_after = mem_state[src]["used_blocks"]
            dst_res_after = mem_state[dst]["reserved_blocks"]
            if ev.memory and src in ev.memory and src_used_after > src_used_before:
                add_warning(
                    "UNEXPECTED_SRC_MEMORY_INCREASE",
                    (
                        f"migration_complete '{ev.migration_id}' increased src '{src}' used_blocks "
                        f"({src_used_before} -> {src_used_after})"
                    ),
                    ev,
                )
            if mst["reserved_blocks"] > 0 and ev.memory and dst in ev.memory:
                if dst_res_after > dst_res_before - mst["reserved_blocks"]:
                    add_error(
                        "RESERVE_NOT_RELEASED_ON_COMPLETE",
                        (
                            f"migration_complete '{ev.migration_id}' expected dst '{dst}' reserved "
                            f"to drop by at least {mst['reserved_blocks']} "
                            f"(before={dst_res_before}, after={dst_res_after})"
                        ),
                        ev,
                    )
            if mem_state[dst]["reserved_blocks"] < expected_mig_reserves[dst]:
                add_warning(
                    "RESERVE_TRACKING_UNDERFLOW",
                    (
                        f"After migration_complete '{ev.migration_id}', dst '{dst}' reserved="
                        f"{mem_state[dst]['reserved_blocks']} < expected remaining {expected_mig_reserves[dst]}"
                    ),
                    ev,
                )

            # Duration consistency checks
            total_dur = ev.time - mst["start_time"]
            for dur_name, dur_val in (
                ("copy_duration_s", ev.copy_duration_s),
                ("pause_duration_s", ev.pause_duration_s),
                ("precopy_duration_s", ev.precopy_duration_s),
                ("final_copy_duration_s", ev.final_copy_duration_s),
            ):
                if dur_val is not None:
                    if not math.isfinite(dur_val):
                        add_error("NON_FINITE_DURATION", f"{dur_name}={dur_val} is not finite", ev)
                    elif dur_val < -TIME_EPS:
                        add_error("NEGATIVE_DURATION", f"{dur_name}={dur_val} < 0", ev)
            if ev.copied_blocks is not None and ev.copied_blocks < 0:
                add_error(
                    "NEGATIVE_COPIED_BLOCKS",
                    f"migration '{ev.migration_id}' has copied_blocks={ev.copied_blocks} < 0",
                    ev,
                )
            if (
                mst["pause_start_time"] is not None
                and ev.pause_duration_s is not None
                and math.isfinite(ev.time)
                and math.isfinite(mst["pause_start_time"])
                and math.isfinite(ev.pause_duration_s)
            ):
                ts_pause = ev.time - mst["pause_start_time"]
                if abs(ts_pause - ev.pause_duration_s) > 1e-6:
                    add_error(
                        "PAUSE_DURATION_MISMATCH",
                        (
                            f"migration '{ev.migration_id}' pause_duration_s={ev.pause_duration_s} "
                            f"differs from timestamps ({ts_pause:.6f}s)"
                        ),
                        ev,
                    )
            if (
                ev.pause_duration_s is not None
                and math.isfinite(ev.pause_duration_s)
                and math.isfinite(total_dur)
                and ev.pause_duration_s > total_dur + 1e-6
            ):
                add_error(
                    "PAUSE_EXCEEDS_TOTAL",
                    (
                        f"migration '{ev.migration_id}' pause_duration_s={ev.pause_duration_s} "
                        f"exceeds total duration {total_dur:.6f}s"
                    ),
                    ev,
                )
            if (
                ev.copy_duration_s is not None
                and math.isfinite(ev.copy_duration_s)
                and math.isfinite(total_dur)
                and ev.copy_duration_s > total_dur + 1e-6
            ):
                add_error(
                    "COPY_EXCEEDS_TOTAL",
                    (
                        f"migration '{ev.migration_id}' copy_duration_s={ev.copy_duration_s} "
                        f"exceeds total duration {total_dur:.6f}s"
                    ),
                    ev,
                )

            # Atomic ownership transfer
            req_state[req_id]["owner"] = dst
            mst["status"] = "completed"
            active_mig_by_req.pop(req_id, None)

        elif ev.event_type == "migration_cancel":
            if not ev.migration_id or ev.migration_id not in mig_state:
                add_error(
                    "UNKNOWN_MIGRATION",
                    f"migration_cancel for unknown migration '{ev.migration_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            mst = mig_state[ev.migration_id]
            if mst["status"] != "active":
                add_error(
                    "MIGRATION_ALREADY_ENDED",
                    f"migration_cancel for '{ev.migration_id}' already in status '{mst['status']}'",
                    ev,
                )
                apply_memory(ev)
                continue
            req_id = mst["request_id"]
            src = mst["src_instance"]
            dst = mst["dst_instance"]
            if ev.request_id and ev.request_id != req_id:
                add_error(
                    "MIGRATION_REQUEST_MISMATCH",
                    f"migration_cancel request_id '{ev.request_id}' != '{req_id}'",
                    ev,
                )
            if ev.src_instance and ev.src_instance != src:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_cancel src '{ev.src_instance}' != '{src}'",
                    ev,
                )
            if ev.dst_instance and ev.dst_instance != dst:
                add_error(
                    "MIGRATION_ENDPOINT_MISMATCH",
                    f"migration_cancel dst '{ev.dst_instance}' != '{dst}'",
                    ev,
                )
            dst_res_before = mem_state[dst]["reserved_blocks"]
            expected_mig_reserves[dst] = max(0, expected_mig_reserves[dst] - mst["reserved_blocks"])
            apply_memory(ev)
            dst_res_after = mem_state[dst]["reserved_blocks"]
            if mst["reserved_blocks"] > 0:
                if not ev.memory or dst not in ev.memory:
                    add_error(
                        "RESERVE_NOT_RELEASED_ON_CANCEL",
                        (
                            f"migration_cancel '{ev.migration_id}' did not include memory "
                            f"update releasing {mst['reserved_blocks']} blocks on '{dst}'"
                        ),
                        ev,
                    )
                elif dst_res_after > dst_res_before - mst["reserved_blocks"]:
                    add_error(
                        "RESERVE_NOT_RELEASED_ON_CANCEL",
                        (
                            f"migration_cancel '{ev.migration_id}' expected dst '{dst}' reserved "
                            f"to drop by at least {mst['reserved_blocks']} "
                            f"(before={dst_res_before}, after={dst_res_after})"
                        ),
                        ev,
                    )
            mst["status"] = "cancelled"
            active_mig_by_req.pop(req_id, None)

        elif ev.event_type == "request_finish":
            if not ev.request_id or ev.request_id not in req_state:
                add_error(
                    "UNKNOWN_REQUEST",
                    f"request_finish for unknown request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            st = req_state[ev.request_id]
            if not ev.instance:
                add_error("MISSING_INSTANCE", "request_finish requires instance", ev)
            if ev.memory is None:
                add_error("MISSING_MEMORY", "request_finish requires memory field", ev)
            if st["status"] == "finished":
                add_error(
                    "DUPLICATE_FINISH",
                    f"Duplicate request_finish for request '{ev.request_id}'",
                    ev,
                )
                apply_memory(ev)
                continue
            if st["first_prefill_time"] is None:
                add_error(
                    "FINISH_WITHOUT_PREFILL",
                    f"request_finish for '{ev.request_id}' without prior prefill_start",
                    ev,
                )
            elif st["status"] != "active":
                add_error(
                    "FINISH_OF_INACTIVE_REQUEST",
                    f"request_finish for '{ev.request_id}' in state '{st['status']}'",
                    ev,
                )
            if ev.instance is not None and st["owner"] is not None and st["owner"] != ev.instance:
                add_error(
                    "OWNER_MISMATCH",
                    (
                        f"request_finish for '{ev.request_id}' on '{ev.instance}', "
                        f"expected owner '{st['owner']}'"
                    ),
                    ev,
                )
            if ev.request_id in active_mig_by_req:
                add_error(
                    "FINISH_WITH_ACTIVE_MIGRATION",
                    (
                        f"request_finish for '{ev.request_id}' while migration "
                        f"'{active_mig_by_req[ev.request_id]}' is still active "
                        "(cancel migration before/at finish)"
                    ),
                    ev,
                )
            st["status"] = "finished"
            st["finish_time"] = ev.time
            apply_memory(ev)

        elif ev.event_type == "run_end":
            run_end_seen = True
            if ev.status == "incomplete":
                declared_incomplete = True
                stop_reason = ev.stop_reason
                if not stop_reason:
                    add_warning(
                        "INCOMPLETE_WITHOUT_STOP_REASON",
                        "run_end has status='incomplete' without stop_reason",
                        ev,
                    )
            elif ev.status not in (None, "completed"):
                add_error("INVALID_RUN_END_STATUS", f"Invalid run_end status '{ev.status}'", ev)

    unfinished = [rid for rid, st in req_state.items() if st["status"] != "finished"]
    active_migs = [mid for mid, mst in mig_state.items() if mst["status"] == "active"]
    non_zero_mem = {
        inst: st
        for inst, st in mem_state.items()
        if st["used_blocks"] != 0 or st["reserved_blocks"] != 0
    }

    is_complete = (
        not declared_incomplete
        and len(unfinished) == 0
        and len(active_migs) == 0
        and len(non_zero_mem) == 0
    )

    if not allow_incomplete and not declared_incomplete:
        if unfinished:
            add_error(
                "UNFINISHED_REQUESTS_AT_END",
                f"{len(unfinished)} request(s) did not finish: {unfinished[:5]}",
            )
        if active_migs:
            add_error(
                "ACTIVE_MIGRATIONS_AT_END",
                f"{len(active_migs)} migration(s) still active at end: {active_migs[:5]}",
            )
        if non_zero_mem:
            add_error(
                "NON_ZERO_MEMORY_AT_END",
                f"Non-zero memory remains at end of complete run: {non_zero_mem}",
            )

    stats = {
        "event_count": len(events),
        "requests_arrived": len(req_state),
        "requests_finished": len(req_state) - len(unfinished),
        "requests_unfinished": len(unfinished),
        "migrations_started": len(mig_state),
        "migrations_completed": sum(1 for m in mig_state.values() if m["status"] == "completed"),
        "migrations_cancelled": sum(1 for m in mig_state.values() if m["status"] == "cancelled"),
        "migrations_active_at_end": len(active_migs),
        "declared_incomplete": declared_incomplete,
        "stop_reason": stop_reason,
    }

    return ValidationReport(
        ok=len(errors) == 0,
        is_complete=is_complete,
        errors=errors,
        warnings=warnings,
        stats=stats,
    )
