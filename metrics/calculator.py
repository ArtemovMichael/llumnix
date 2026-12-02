"""Exact metrics calculation from simulator event logs per nis/experiment-plan.md."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .schema import Event, RunMeta, VALID_PRIORITIES

EPS = 1e-12


def quantile_ceil(values: Sequence[float], q_num: int, q_den: int = 100) -> float:
    """Return the ceil(q * N)-th element (1-indexed) of sorted values using exact integer math."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if q_den <= 0 or not (0 < q_num <= q_den):
        raise ValueError(f"Invalid quantile {q_num}/{q_den}: require q_den > 0 and 0 < q_num <= q_den")
    ordered = sorted(values)
    n = len(ordered)
    # 1-based ceil((q_num / q_den) * n)
    idx_1based = (q_num * n + q_den - 1) // q_den
    idx_1based = max(1, min(n, idx_1based))
    return float(ordered[idx_1based - 1])


def summarize_times(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p95": quantile_ceil(values, 95, 100),
        "p99": quantile_ceil(values, 99, 100),
        "min": min(values),
        "max": max(values),
    }


def _summarize_group(req_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not req_records:
        return {"count": 0, "status": "нет запросов"}

    waits = [
        r["initial_wait_s"] for r in req_records if r["initial_wait_s"] is not None
    ]
    totals = [
        r["total_time_s"] for r in req_records if r["total_time_s"] is not None
    ]
    slo_checked = [r for r in req_records if r["slo_violated"] is not None]
    slo_violated = sum(1 for r in slo_checked if r["slo_violated"])
    slo_rate = (100.0 * slo_violated / len(slo_checked)) if slo_checked else None

    return {
        "count": len(req_records),
        "finished_count": sum(1 for r in req_records if r["finish_s"] is not None),
        "initial_wait_s": summarize_times(waits),
        "total_time_s": summarize_times(totals),
        "slo": {
            "checked": len(slo_checked),
            "violated": slo_violated,
            "violation_rate_pct": slo_rate,
        },
    }


def compute_metrics(
    run_meta: RunMeta | None,
    events: Sequence[Event],
) -> dict[str, Any]:
    """Compute all metrics defined in nis/experiment-plan.md from an event log."""
    already_ordered = all(
        events[i].seq < events[i + 1].seq and events[i + 1].time >= events[i].time - EPS
        for i in range(len(events) - 1)
    )
    ordered_events = list(events) if already_ordered else sorted(events, key=lambda e: (e.time, e.seq))

    req_map: dict[str, dict[str, Any]] = {}
    mig_map: dict[str, dict[str, Any]] = {}
    declared_incomplete = False
    stop_reason: str | None = None

    # Pass 1: collect request timelines, migration lifecycles, and window boundaries
    for ev in ordered_events:
        if ev.event_type == "request_arrive" and ev.request_id is not None:
            req_map[ev.request_id] = {
                "request_id": ev.request_id,
                "priority": ev.priority or "normal",
                "initial_instance": ev.instance,
                "final_instance": ev.instance,
                "arrive_s": ev.time,
                "arrive_seq": ev.seq,
                "first_prefill_start_s": None,
                "first_prefill_seq": None,
                "finish_s": None,
                "finish_seq": None,
                "slo_s": ev.slo_s,
                "input_tokens": ev.input_tokens,
                "output_tokens": ev.output_tokens,
                "preemptions": 0,
                "migrations": [],
            }
        elif ev.event_type == "prefill_start" and ev.request_id in req_map:
            rec = req_map[ev.request_id]
            if rec["first_prefill_start_s"] is None:
                rec["first_prefill_start_s"] = ev.time
                rec["first_prefill_seq"] = ev.seq
            if rec["initial_instance"] is None and ev.instance is not None:
                rec["initial_instance"] = ev.instance
            if ev.instance is not None:
                rec["final_instance"] = ev.instance
        elif ev.event_type == "request_preempt" and ev.request_id in req_map:
            req_map[ev.request_id]["preemptions"] += 1
        elif ev.event_type == "request_finish" and ev.request_id in req_map:
            rec = req_map[ev.request_id]
            rec["finish_s"] = ev.time
            rec["finish_seq"] = ev.seq
            if ev.instance is not None:
                rec["final_instance"] = ev.instance
        elif ev.event_type == "migration_start" and ev.migration_id is not None:
            mig_map[ev.migration_id] = {
                "migration_id": ev.migration_id,
                "request_id": ev.request_id,
                "src_instance": ev.src_instance,
                "dst_instance": ev.dst_instance,
                "start_s": ev.time,
                "start_seq": ev.seq,
                "pause_start_s": None,
                "pause_start_seq": None,
                "end_s": None,
                "end_seq": None,
                "outcome": "in_progress",
                "reserved_blocks": ev.reserved_blocks,
                "total_duration_s": None,
                "precopy_duration_s": None,
                "final_copy_duration_s": None,
                "kv_copy_duration_s": None,
                "pause_duration_s": None,
                "copied_blocks": None,
                "reason": None,
            }
        elif ev.event_type == "migration_pause_start" and ev.migration_id in mig_map:
            mrec = mig_map[ev.migration_id]
            mrec["pause_start_s"] = ev.time
            mrec["pause_start_seq"] = ev.seq
            if ev.precopy_duration_s is not None:
                mrec["precopy_duration_s"] = ev.precopy_duration_s
        elif ev.event_type == "migration_complete" and ev.migration_id in mig_map:
            mrec = mig_map[ev.migration_id]
            mrec["end_s"] = ev.time
            mrec["end_seq"] = ev.seq
            mrec["outcome"] = "completed"
            total_dur = ev.time - mrec["start_s"]
            mrec["total_duration_s"] = total_dur
            if ev.precopy_duration_s is not None:
                mrec["precopy_duration_s"] = ev.precopy_duration_s
            if ev.final_copy_duration_s is not None:
                mrec["final_copy_duration_s"] = ev.final_copy_duration_s

            if ev.pause_duration_s is not None:
                pause_dur = ev.pause_duration_s
            elif mrec["pause_start_s"] is not None:
                pause_dur = ev.time - mrec["pause_start_s"]
            else:
                pause_dur = 0.0
            mrec["pause_duration_s"] = pause_dur

            if ev.copy_duration_s is not None:
                copy_dur = ev.copy_duration_s
            elif (
                mrec["precopy_duration_s"] is not None
                and mrec["final_copy_duration_s"] is not None
            ):
                copy_dur = mrec["precopy_duration_s"] + mrec["final_copy_duration_s"]
            elif mrec["precopy_duration_s"] is not None:
                copy_dur = mrec["precopy_duration_s"] + pause_dur
            else:
                copy_dur = total_dur
            mrec["kv_copy_duration_s"] = copy_dur
            mrec["copied_blocks"] = ev.copied_blocks

            req_id = mrec["request_id"]
            if req_id in req_map:
                req_map[req_id]["final_instance"] = mrec["dst_instance"]
                req_map[req_id]["migrations"].append(ev.migration_id)
        elif ev.event_type == "migration_cancel" and ev.migration_id in mig_map:
            mrec = mig_map[ev.migration_id]
            mrec["end_s"] = ev.time
            mrec["end_seq"] = ev.seq
            mrec["outcome"] = "cancelled"
            mrec["total_duration_s"] = ev.time - mrec["start_s"]
            mrec["reason"] = ev.reason
        elif ev.event_type == "run_end":
            if ev.status == "incomplete":
                declared_incomplete = True
                stop_reason = ev.stop_reason

    # Enrich request records with derived metrics
    requests_list: list[dict[str, Any]] = []
    for rec in req_map.values():
        wait_s = (
            None
            if rec["first_prefill_start_s"] is None
            else rec["first_prefill_start_s"] - rec["arrive_s"]
        )
        total_s = (
            None if rec["finish_s"] is None else rec["finish_s"] - rec["arrive_s"]
        )
        slo_violated: bool | None = None
        if total_s is not None and rec["slo_s"] is not None:
            slo_violated = (total_s - rec["slo_s"]) > EPS
        rec["initial_wait_s"] = wait_s
        rec["total_time_s"] = total_s
        rec["slo_violated"] = slo_violated
        requests_list.append(rec)

    arrivals = [r["arrive_s"] for r in requests_list]
    finishes = [r["finish_s"] for r in requests_list if r["finish_s"] is not None]
    t_first_arrival = min(arrivals) if arrivals else (ordered_events[0].time if ordered_events else 0.0)
    if len(finishes) == len(requests_list) and finishes:
        t_window_end = max(finishes)
    elif ordered_events:
        t_window_end = max(max(finishes, default=t_first_arrival), ordered_events[-1].time)
    else:
        t_window_end = t_first_arrival
    duration_s = max(0.0, t_window_end - t_first_arrival)

    # Pass 2: exact time-weighted & peak memory over [t_first_arrival, t_window_end]
    inst_names: set[str] = set()
    if run_meta is not None:
        inst_names.update(run_meta.instances.keys())
    for ev in ordered_events:
        if ev.instance:
            inst_names.add(ev.instance)
        if ev.src_instance:
            inst_names.add(ev.src_instance)
        if ev.dst_instance:
            inst_names.add(ev.dst_instance)
        if ev.memory:
            inst_names.update(ev.memory.keys())

    cur_mem: dict[str, dict[str, int]] = {
        inst: {"used_blocks": 0, "reserved_blocks": 0} for inst in sorted(inst_names)
    }
    area_used: dict[str, float] = {inst: 0.0 for inst in cur_mem}
    area_res: dict[str, float] = {inst: 0.0 for inst in cur_mem}
    peak_inst: dict[str, int] = {inst: 0 for inst in cur_mem}

    total_area = 0.0
    peak_total = 0
    peak_time_s: float | None = None

    def current_total() -> int:
        return sum(st["used_blocks"] + st["reserved_blocks"] for st in cur_mem.values())

    prev_t: float | None = None
    for ev in ordered_events:
        if prev_t is not None and ev.time > prev_t:
            seg_start = max(prev_t, t_first_arrival)
            seg_end = min(ev.time, t_window_end)
            dt = seg_end - seg_start
            if dt > 0:
                tot = current_total()
                total_area += tot * dt
                for inst, st in cur_mem.items():
                    area_used[inst] += st["used_blocks"] * dt
                    area_res[inst] += st["reserved_blocks"] * dt
                    inst_tot = st["used_blocks"] + st["reserved_blocks"]
                    if inst_tot > peak_inst[inst]:
                        peak_inst[inst] = inst_tot
                if tot > peak_total:
                    peak_total = tot
                    peak_time_s = seg_start

        if ev.memory:
            for inst, st in ev.memory.items():
                if inst not in cur_mem:
                    cur_mem[inst] = {"used_blocks": 0, "reserved_blocks": 0}
                    area_used[inst] = 0.0
                    area_res[inst] = 0.0
                    peak_inst[inst] = 0
                cur_mem[inst] = {
                    "used_blocks": int(st["used_blocks"]),
                    "reserved_blocks": int(st["reserved_blocks"]),
                }

        if t_first_arrival - EPS <= ev.time <= t_window_end + EPS:
            tot_after = current_total()
            if tot_after > peak_total:
                peak_total = tot_after
                peak_time_s = ev.time
            for inst, st in cur_mem.items():
                inst_tot = st["used_blocks"] + st["reserved_blocks"]
                if inst_tot > peak_inst[inst]:
                    peak_inst[inst] = inst_tot

        prev_t = ev.time

    if prev_t is not None and prev_t < t_window_end:
        seg_start = max(prev_t, t_first_arrival)
        dt = t_window_end - seg_start
        if dt > 0:
            tot = current_total()
            total_area += tot * dt
            for inst, st in cur_mem.items():
                area_used[inst] += st["used_blocks"] * dt
                area_res[inst] += st["reserved_blocks"] * dt
                inst_tot = st["used_blocks"] + st["reserved_blocks"]
                if inst_tot > peak_inst[inst]:
                    peak_inst[inst] = inst_tot
            if tot > peak_total:
                peak_total = tot
                peak_time_s = seg_start

    if duration_s > 0:
        mean_total = total_area / duration_s
        mean_used_total = sum(area_used.values()) / duration_s
        mean_reserved_total = sum(area_res.values()) / duration_s
        per_instance_mem = {
            inst: {
                "mean_used": area_used[inst] / duration_s,
                "mean_reserved": area_res[inst] / duration_s,
                "mean_total": (area_used[inst] + area_res[inst]) / duration_s,
                "peak_total": peak_inst[inst],
            }
            for inst in sorted(cur_mem)
        }
    else:
        mean_total = float(current_total())
        mean_used_total = float(sum(st["used_blocks"] for st in cur_mem.values()))
        mean_reserved_total = float(sum(st["reserved_blocks"] for st in cur_mem.values()))
        per_instance_mem = {
            inst: {
                "mean_used": float(cur_mem[inst]["used_blocks"]),
                "mean_reserved": float(cur_mem[inst]["reserved_blocks"]),
                "mean_total": float(cur_mem[inst]["used_blocks"] + cur_mem[inst]["reserved_blocks"]),
                "peak_total": peak_inst[inst],
            }
            for inst in sorted(cur_mem)
        }

    # Migrations summary
    mig_list = list(mig_map.values())
    completed_migs = [m for m in mig_list if m["outcome"] == "completed"]
    cancelled_migs = [m for m in mig_list if m["outcome"] == "cancelled"]
    in_progress_migs = [m for m in mig_list if m["outcome"] == "in_progress"]

    unfinished_count = sum(1 for r in requests_list if r["finish_s"] is None)
    end_mem_nonzero = any(
        st["used_blocks"] != 0 or st["reserved_blocks"] != 0 for st in cur_mem.values()
    )
    completed = (
        not declared_incomplete
        and unfinished_count == 0
        and len(in_progress_migs) == 0
        and not end_mem_nonzero
    )

    by_priority = {
        prio: _summarize_group([r for r in requests_list if r["priority"] == prio])
        for prio in VALID_PRIORITIES
    }

    return {
        "run_id": None if run_meta is None else run_meta.run_id,
        "policy": None if run_meta is None else run_meta.policy,
        "migration_enabled": None if run_meta is None else run_meta.migration_enabled,
        "trace_path": None if run_meta is None else run_meta.trace_path,
        "trace_sha256": None if run_meta is None else run_meta.trace_sha256,
        "profile_version": None if run_meta is None else run_meta.profile_version,
        "block_size_tokens": None if run_meta is None else run_meta.block_size_tokens,
        "instances": None if run_meta is None else dict(run_meta.instances),
        "config": {} if run_meta is None else dict(run_meta.config),
        "completed": completed,
        "stop_reason": stop_reason,
        "counts": {
            "arrived": len(requests_list),
            "started_prefill": sum(
                1 for r in requests_list if r["first_prefill_start_s"] is not None
            ),
            "finished": len(requests_list) - unfinished_count,
            "unfinished": unfinished_count,
        },
        "window": {
            "t_first_arrival_s": t_first_arrival,
            "t_window_end_s": t_window_end,
            "duration_s": duration_s,
        },
        "overall": _summarize_group(requests_list),
        "by_priority": by_priority,
        "memory_blocks": {
            "mean_used": mean_used_total,
            "mean_reserved": mean_reserved_total,
            "mean_total": mean_total,
            "peak_total": peak_total,
            "peak_time_s": peak_time_s,
            "per_instance": per_instance_mem,
        },
        "migrations": {
            "started": len(mig_list),
            "completed": len(completed_migs),
            "cancelled": len(cancelled_migs),
            "in_progress": len(in_progress_migs),
            "total_duration_s": summarize_times(
                [m["total_duration_s"] for m in completed_migs if m["total_duration_s"] is not None]
            ),
            "kv_copy_duration_s": summarize_times(
                [
                    m["kv_copy_duration_s"]
                    for m in completed_migs
                    if m["kv_copy_duration_s"] is not None
                ]
            ),
            "pause_duration_s": summarize_times(
                [m["pause_duration_s"] for m in completed_migs if m["pause_duration_s"] is not None]
            ),
            "details": mig_list,
        },
        "requests": requests_list,
    }


def _fmt_num(val: float | int | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def format_metrics_markdown(metrics: Mapping[str, Any]) -> str:
    """Format computed metrics as a clean Markdown summary in Russian."""
    lines: list[str] = []
    title = metrics.get("run_id") or "Запуск симулятора"
    status = "полный" if metrics["completed"] else f"неполный ({metrics.get('stop_reason') or 'не указано'})"
    lines.append(f"## Метрики запуска: {title}")
    lines.append("")
    lines.append(
        f"- Политика: `{metrics.get('policy') or '—'}` | "
        f"Миграция: `{metrics.get('migration_enabled')}` | "
        f"Статус: **{status}**"
    )
    c = metrics["counts"]
    w = metrics["window"]
    lines.append(
        f"- Запросы: поступило {c['arrived']}, завершено {c['finished']}, "
        f"незавершённых {c['unfinished']} | "
        f"Окно измерения: `[{w['t_first_arrival_s']:.4f}, {w['t_window_end_s']:.4f}]` "
        f"({w['duration_s']:.4f} с)"
    )
    lines.append("")
    lines.append("| Класс | Кол-во | Ожидание ср / P95 / P99, с | Полное время ср / P95 / P99, с | Нарушения SLO |")
    lines.append("| --- | ---: | --- | --- | --- |")

    def add_group_row(label: str, grp: Mapping[str, Any]) -> None:
        if grp.get("count", 0) == 0:
            lines.append(f"| {label} | 0 | нет запросов | нет запросов | нет запросов |")
            return
        wt = grp["initial_wait_s"]
        tt = grp["total_time_s"]
        slo = grp["slo"]
        slo_str = (
            f"{slo['violated']}/{slo['checked']} ({slo['violation_rate_pct']:.2f}%)"
            if slo["checked"] > 0
            else "—"
        )
        lines.append(
            f"| {label} | {grp['count']} | "
            f"{_fmt_num(wt['mean'])} / {_fmt_num(wt['p95'])} / {_fmt_num(wt['p99'])} | "
            f"{_fmt_num(tt['mean'])} / {_fmt_num(tt['p95'])} / {_fmt_num(tt['p99'])} | "
            f"{slo_str} |"
        )

    add_group_row("Все", metrics["overall"])
    add_group_row("normal", metrics["by_priority"]["normal"])
    add_group_row("high", metrics["by_priority"]["high"])
    lines.append("")

    mem = metrics["memory_blocks"]
    lines.append(
        f"- Память (занято + резерв): средняя **{_fmt_num(mem['mean_total'])}** блоков, "
        f"пиковая **{mem['peak_total']}** блоков (t = {_fmt_num(mem['peak_time_s'])} с)."
    )
    if mem.get("per_instance"):
        inst_parts = [
            f"`{inst}`: ср. {_fmt_num(st['mean_total'])} / пик {st['peak_total']}"
            for inst, st in mem["per_instance"].items()
        ]
        lines.append(f"  - По экземплярам (блоки): {'; '.join(inst_parts)}.")
    migs = metrics["migrations"]
    lines.append(
        f"- Миграции: успешных **{migs['completed']}**, отменённых **{migs['cancelled']}**."
    )
    if migs["details"]:
        lines.append("")
        lines.append(
            "| Миграция | Запрос | Маршрут | Исход | Начало, с | Конец, с | Всего, с | Копирование KV, с | Пауза запроса, с | Блоков |"
        )
        lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in migs["details"]:
            lines.append(
                f"| {m['migration_id']} | {m['request_id']} | "
                f"{m['src_instance']} -> {m['dst_instance']} | {m['outcome']} | "
                f"{_fmt_num(m['start_s'])} | {_fmt_num(m['end_s'])} | "
                f"{_fmt_num(m['total_duration_s'])} | "
                f"{_fmt_num(m['kv_copy_duration_s'])} | {_fmt_num(m['pause_duration_s'])} | "
                f"{_fmt_num(m['copied_blocks'])} |"
            )

    return "\n".join(lines) + "\n"
