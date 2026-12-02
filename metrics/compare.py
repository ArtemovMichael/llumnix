"""Paired run comparison (without migration vs with migration) for KT2 reporting."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .calculator import compute_metrics
from .schema import Event, RunMeta
from .validator import validate_event_log

TIME_EPS = 1e-9


def _is_migration_only_config_key(key: str) -> bool:
    low = key.lower()
    return low == "migration_enabled" or low.startswith("migration_")


def _config_values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= TIME_EPS
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_config_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_config_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _check_run_meta_parity(
    no_mig_meta: RunMeta | None,
    with_mig_meta: RunMeta | None,
) -> tuple[list[str], list[str], bool]:
    """Compare cluster instances, block size, trace checksum, profile version, and config."""
    issues: list[str] = []
    warnings: list[str] = []

    if no_mig_meta is None and with_mig_meta is None:
        warnings.append(
            "Both runs omit run_meta; configuration and profile parity could not be verified"
        )
        return issues, warnings, True
    if no_mig_meta is None or with_mig_meta is None:
        issues.append(
            "Only one run provides run_meta; cannot verify configuration and profile parity"
        )
        return issues, warnings, False

    if no_mig_meta.migration_enabled:
        issues.append("no_migration run has run_meta.migration_enabled=True")
    if not with_mig_meta.migration_enabled:
        warnings.append("with_migration run has run_meta.migration_enabled=False")

    no_caps = no_mig_meta.instance_capacities()
    wi_caps = with_mig_meta.instance_capacities()
    if no_caps != wi_caps:
        issues.append(
            f"Instance capacities differ: no_mig={no_caps} vs with_mig={wi_caps}"
        )
    elif not _config_values_equal(no_mig_meta.instances, with_mig_meta.instances):
        issues.append(
            f"Instance metadata differs: no_mig={no_mig_meta.instances} vs with_mig={with_mig_meta.instances}"
        )

    if no_mig_meta.block_size_tokens != with_mig_meta.block_size_tokens:
        issues.append(
            f"block_size_tokens differs: no_mig={no_mig_meta.block_size_tokens} "
            f"vs with_mig={with_mig_meta.block_size_tokens}"
        )

    if no_mig_meta.profile_version != with_mig_meta.profile_version:
        issues.append(
            f"profile_version differs: no_mig={no_mig_meta.profile_version!r} "
            f"vs with_mig={with_mig_meta.profile_version!r}"
        )
    elif no_mig_meta.profile_version is None:
        warnings.append(
            "profile_version is omitted in both runs; profile parity could not be verified"
        )

    if (
        no_mig_meta.trace_sha256 is not None
        and with_mig_meta.trace_sha256 is not None
        and no_mig_meta.trace_sha256 != with_mig_meta.trace_sha256
    ):
        issues.append(
            f"trace_sha256 differs: no_mig={no_mig_meta.trace_sha256[:12]} "
            f"vs with_mig={with_mig_meta.trace_sha256[:12]}"
        )
    elif (no_mig_meta.trace_sha256 is None) != (with_mig_meta.trace_sha256 is None):
        warnings.append("Only one run records trace_sha256 in run_meta")

    no_cfg = no_mig_meta.config or {}
    wi_cfg = with_mig_meta.config or {}
    for key in sorted(set(no_cfg.keys()) | set(wi_cfg.keys())):
        if _is_migration_only_config_key(key):
            continue
        if key not in no_cfg or key not in wi_cfg or not _config_values_equal(no_cfg[key], wi_cfg[key]):
            issues.append(
                f"config['{key}'] differs: no_mig={no_cfg.get(key)!r} vs with_mig={wi_cfg.get(key)!r}"
            )

    return issues, warnings, len(issues) == 0


def compare_paired_runs(
    no_mig_meta: RunMeta | None,
    no_mig_events: Sequence[Event],
    with_mig_meta: RunMeta | None,
    with_mig_events: Sequence[Event],
    *,
    waiting_request_id: str | None = None,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Validate and compare two runs on the same trace with identical initial assignment."""
    val_no = validate_event_log(no_mig_meta, no_mig_events, allow_incomplete=allow_incomplete)
    val_with = validate_event_log(with_mig_meta, with_mig_events, allow_incomplete=allow_incomplete)

    m_no = compute_metrics(no_mig_meta, no_mig_events)
    m_with = compute_metrics(with_mig_meta, with_mig_events)

    req_no = {r["request_id"]: r for r in m_no["requests"]}
    req_with = {r["request_id"]: r for r in m_with["requests"]}

    pairing_issues, pairing_warnings, config_matches = _check_run_meta_parity(
        no_mig_meta, with_mig_meta
    )
    if not allow_incomplete:
        if not val_no.is_complete:
            pairing_issues.append(
                f"no_migration run is incomplete (stop_reason={val_no.stats.get('stop_reason')!r})"
            )
        if not val_with.is_complete:
            pairing_issues.append(
                f"with_migration run is incomplete (stop_reason={val_with.stats.get('stop_reason')!r})"
            )
    initial_assignment_matches = True
    if set(req_no.keys()) != set(req_with.keys()):
        initial_assignment_matches = False
        only_no = sorted(set(req_no) - set(req_with))
        only_with = sorted(set(req_with) - set(req_no))
        pairing_issues.append(
            f"Different request sets: only_no_mig={only_no[:5]}, only_with_mig={only_with[:5]}"
        )

    common_ids = sorted(set(req_no.keys()) & set(req_with.keys()))
    for rid in common_ids:
        a = req_no[rid]
        b = req_with[rid]
        if abs(a["arrive_s"] - b["arrive_s"]) > TIME_EPS:
            pairing_issues.append(
                f"Request '{rid}' arrival time differs: {a['arrive_s']} vs {b['arrive_s']}"
            )
        if a["priority"] != b["priority"]:
            pairing_issues.append(
                f"Request '{rid}' priority differs: {a['priority']} vs {b['priority']}"
            )
        if (a["slo_s"] is None) != (b["slo_s"] is None) or (
            a["slo_s"] is not None and b["slo_s"] is not None and abs(a["slo_s"] - b["slo_s"]) > TIME_EPS
        ):
            pairing_issues.append(
                f"Request '{rid}' slo_s differs: {a['slo_s']} vs {b['slo_s']}"
            )
        if a["input_tokens"] != b["input_tokens"] or a["output_tokens"] != b["output_tokens"]:
            pairing_issues.append(
                f"Request '{rid}' token lengths differ: "
                f"({a['input_tokens']}, {a['output_tokens']}) vs ({b['input_tokens']}, {b['output_tokens']})"
            )
        if a["initial_instance"] != b["initial_instance"]:
            initial_assignment_matches = False
            pairing_issues.append(
                f"Request '{rid}' initial assignment differs: "
                f"no_mig='{a['initial_instance']}' vs with_mig='{b['initial_instance']}'"
            )

    if m_no["migrations"]["started"] > 0:
        pairing_issues.append(
            f"no_migration run contains {m_no['migrations']['started']} migration(s)"
        )

    # Identify focus waiting request
    focus_id = waiting_request_id
    if focus_id is not None and (focus_id not in req_no or focus_id not in req_with):
        pairing_issues.append(
            f"Requested waiting_request_id '{focus_id}' not found in both runs"
        )
    if focus_id is None and common_ids:
        candidates = [
            rid for rid in common_ids if req_no[rid]["initial_wait_s"] is not None
        ]
        if candidates:
            focus_id = max(
                candidates,
                key=lambda rid: (
                    req_no[rid]["initial_wait_s"],
                    -req_with[rid]["initial_wait_s"]
                    if req_with[rid]["initial_wait_s"] is not None
                    else -math.inf,
                    rid,
                ),
            )

    waiting_comparison: dict[str, Any] | None = None
    if focus_id is not None and focus_id in req_no and focus_id in req_with:
        rn = req_no[focus_id]
        rw = req_with[focus_id]
        wait_delta = (
            None
            if rn["initial_wait_s"] is None or rw["initial_wait_s"] is None
            else rw["initial_wait_s"] - rn["initial_wait_s"]
        )
        start_delta = (
            None
            if rn["first_prefill_start_s"] is None or rw["first_prefill_start_s"] is None
            else rw["first_prefill_start_s"] - rn["first_prefill_start_s"]
        )
        total_delta = (
            None
            if rn["total_time_s"] is None or rw["total_time_s"] is None
            else rw["total_time_s"] - rn["total_time_s"]
        )
        finish_delta = (
            None
            if rn["finish_s"] is None or rw["finish_s"] is None
            else rw["finish_s"] - rn["finish_s"]
        )
        waiting_comparison = {
            "request_id": focus_id,
            "initial_instance": rn["initial_instance"],
            "arrive_s": rn["arrive_s"],
            "slo_s": rn["slo_s"],
            "no_migration": {
                "arrive_seq": rn["arrive_seq"],
                "first_prefill_start_s": rn["first_prefill_start_s"],
                "first_prefill_seq": rn["first_prefill_seq"],
                "initial_wait_s": rn["initial_wait_s"],
                "finish_s": rn["finish_s"],
                "finish_seq": rn["finish_seq"],
                "total_time_s": rn["total_time_s"],
                "slo_violated": rn["slo_violated"],
            },
            "with_migration": {
                "arrive_seq": rw["arrive_seq"],
                "first_prefill_start_s": rw["first_prefill_start_s"],
                "first_prefill_seq": rw["first_prefill_seq"],
                "initial_wait_s": rw["initial_wait_s"],
                "finish_s": rw["finish_s"],
                "finish_seq": rw["finish_seq"],
                "total_time_s": rw["total_time_s"],
                "slo_violated": rw["slo_violated"],
            },
            "delta_with_minus_no": {
                "first_prefill_start_s": start_delta,
                "initial_wait_s": wait_delta,
                "finish_s": finish_delta,
                "total_time_s": total_delta,
            },
        }

    # Aggregate deltas (with_migration - no_migration)
    def _diff(x: float | None, y: float | None) -> float | None:
        if x is None or y is None:
            return None
        return y - x

    ov_no = m_no["overall"]
    ov_with = m_with["overall"]
    agg_deltas = {
        "initial_wait_mean_s": _diff(
            ov_no.get("initial_wait_s", {}).get("mean"),
            ov_with.get("initial_wait_s", {}).get("mean"),
        ),
        "initial_wait_p95_s": _diff(
            ov_no.get("initial_wait_s", {}).get("p95"),
            ov_with.get("initial_wait_s", {}).get("p95"),
        ),
        "total_time_mean_s": _diff(
            ov_no.get("total_time_s", {}).get("mean"),
            ov_with.get("total_time_s", {}).get("mean"),
        ),
        "slo_violation_rate_pp": _diff(
            ov_no.get("slo", {}).get("violation_rate_pct"),
            ov_with.get("slo", {}).get("violation_rate_pct"),
        ),
        "memory_mean_blocks": _diff(
            m_no["memory_blocks"]["mean_total"],
            m_with["memory_blocks"]["mean_total"],
        ),
        "memory_peak_blocks": (
            m_with["memory_blocks"]["peak_total"] - m_no["memory_blocks"]["peak_total"]
        ),
    }

    return {
        "valid_pairing": val_no.ok and val_with.ok and len(pairing_issues) == 0,
        "initial_assignment_matches": initial_assignment_matches,
        "config_matches": config_matches,
        "pairing_issues": pairing_issues,
        "pairing_warnings": pairing_warnings,
        "validation": {
            "no_migration": val_no.to_dict(),
            "with_migration": val_with.to_dict(),
        },
        "waiting_request": waiting_comparison,
        "migrations_with_migration": m_with["migrations"],
        "aggregate": {
            "no_migration": {
                "run_id": m_no["run_id"],
                "counts": m_no["counts"],
                "window": m_no["window"],
                "overall": m_no["overall"],
                "memory_blocks": m_no["memory_blocks"],
                "migrations": {
                    "completed": m_no["migrations"]["completed"],
                    "cancelled": m_no["migrations"]["cancelled"],
                },
            },
            "with_migration": {
                "run_id": m_with["run_id"],
                "counts": m_with["counts"],
                "window": m_with["window"],
                "overall": m_with["overall"],
                "memory_blocks": m_with["memory_blocks"],
                "migrations": {
                    "completed": m_with["migrations"]["completed"],
                    "cancelled": m_with["migrations"]["cancelled"],
                },
            },
            "delta_with_minus_no": agg_deltas,
        },
    }


def _fmt(val: float | int | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val:+d}" if signed else str(val)
    fmt_spec = f"+.{digits}f" if signed else f".{digits}f"
    return format(val, fmt_spec)


def format_paired_comparison_text(report: Mapping[str, Any]) -> str:
    if not report["valid_pairing"]:
        lines = ["Проверка журналов не прошла."]
        for key, label in (("no_migration", "без миграции"), ("with_migration", "с миграцией")):
            for error in report["validation"][key]["errors"]:
                lines.append(f"{label}: [{error['code']}] {error['message']}")
        lines.extend(report["pairing_issues"])
        return "\n".join(lines) + "\n"

    lines = ["Журналы проверены. Начальные назначения совпали."]
    request = report["waiting_request"]
    if request is not None:
        before, after = request["no_migration"], request["with_migration"]
        lines.append(f"\nЗапрос {request['request_id']} на узле {request['initial_instance']}")
        lines.append(f"{'Показатель':<24} {'Без миграции':>13} {'С миграцией':>13}")
        for label, field in (
            ("Начало обработки, с", "first_prefill_start_s"),
            ("Ожидание, с", "initial_wait_s"),
            ("Полное время, с", "total_time_s"),
        ):
            lines.append(f"{label:<24} {_fmt(before[field], 3):>13} {_fmt(after[field], 3):>13}")
        if request["slo_s"] is not None:
            deadline = f"SLO {request['slo_s']:g} с"
            status = {True: "нарушен", False: "выполнен", None: "—"}
            lines.append(f"{deadline:<24} {status[before['slo_violated']]:>13} {status[after['slo_violated']]:>13}")
        delta = request["delta_with_minus_no"]["first_prefill_start_s"]
        if delta is not None:
            lines.append(f"Изменение времени старта: {delta:+.3f} с")

    migrations = report["migrations_with_migration"]
    lines.append(f"\nМиграции: завершено {migrations['completed']}, отменено {migrations['cancelled']}")
    for move in migrations["details"]:
        if move["outcome"] == "completed":
            lines.append(f"{move['request_id']}: {move['src_instance']} → {move['dst_instance']}")
            if move["kv_copy_duration_s"] is not None:
                lines.append(f"  Копирование KV-кэша: {move['kv_copy_duration_s'] * 1000:.0f} мс")
            if move["pause_duration_s"] is not None:
                lines.append(f"  Пауза запроса:       {move['pause_duration_s'] * 1000:.0f} мс")
    return "\n".join(lines) + "\n"


def format_paired_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Render paired comparison (without vs with migration) as Markdown for KT2."""
    lines: list[str] = []
    lines.append("## Сравнение запусков с миграцией и без неё")
    lines.append("")
    lines.append(
        f"- Проверка журналов и условий сравнения: **{'OK' if report['valid_pairing'] else 'ЕСТЬ ПРОБЛЕМЫ'}** "
        f"(совпадение начального назначения: **{'да' if report['initial_assignment_matches'] else 'нет'}**, "
        f"совпадение конфигурации и профиля: **{'да' if report.get('config_matches', True) else 'нет'}**)"
    )
    for label, key in (("без миграции", "no_migration"), ("с миграцией", "with_migration")):
        val_rep = report.get("validation", {}).get(key, {})
        for err in val_rep.get("errors", []):
            lines.append(
                f"  - Ошибка валидации ({label}) `[{err['code']}]` (seq={err['seq']}, t={err['time']}): {err['message']}"
            )
    if report["pairing_issues"]:
        for issue in report["pairing_issues"]:
            lines.append(f"  - Ошибка при сравнении запусков: {issue}")
    for warn in report.get("pairing_warnings", []):
        lines.append(f"  - Предупреждение: {warn}")
    lines.append("")

    wr = report.get("waiting_request")
    if wr is not None:
        lines.append(f"### Ожидающий запрос `{wr['request_id']}` (экземпляр `{wr['initial_instance']}`, поступление `t = {_fmt(wr['arrive_s'])} с`)")
        lines.append("")
        lines.append("| Показатель | Без миграции | С миграцией | Разница (с − без) |")
        lines.append("| --- | ---: | ---: | ---: |")
        no_w = wr["no_migration"]
        wi_w = wr["with_migration"]
        dl_w = wr["delta_with_minus_no"]

        def _time_with_seq(t_val: float | None, seq_val: int | None) -> str:
            if t_val is None:
                return "—"
            return f"{_fmt(t_val)} (seq={seq_val})" if seq_val is not None else _fmt(t_val)

        lines.append(
            f"| Начало prefill, с | {_time_with_seq(no_w['first_prefill_start_s'], no_w.get('first_prefill_seq'))} | "
            f"{_time_with_seq(wi_w['first_prefill_start_s'], wi_w.get('first_prefill_seq'))} | "
            f"{_fmt(dl_w['first_prefill_start_s'], signed=True)} |"
        )
        lines.append(
            f"| Начальное ожидание, с | {_fmt(no_w['initial_wait_s'])} | "
            f"{_fmt(wi_w['initial_wait_s'])} | {_fmt(dl_w['initial_wait_s'], signed=True)} |"
        )
        lines.append(
            f"| Завершение, с | {_time_with_seq(no_w['finish_s'], no_w.get('finish_seq'))} | "
            f"{_time_with_seq(wi_w['finish_s'], wi_w.get('finish_seq'))} | "
            f"{_fmt(dl_w.get('finish_s'), signed=True)} |"
        )
        lines.append(
            f"| Полное время, с | {_fmt(no_w['total_time_s'])} | "
            f"{_fmt(wi_w['total_time_s'])} | {_fmt(dl_w['total_time_s'], signed=True)} |"
        )
        if wr["slo_s"] is not None:
            def _slo_lbl(v: bool | None) -> str:
                if v is None:
                    return "—"
                return "нарушен" if v else "выполнен"
            lines.append(
                f"| SLO ({_fmt(wr['slo_s'], 2)} с) | {_slo_lbl(no_w['slo_violated'])} | "
                f"{_slo_lbl(wi_w['slo_violated'])} | — |"
            )
        lines.append("")

    migs = report["migrations_with_migration"]
    lines.append("### Детали миграций (вариант с миграцией)")
    lines.append("")
    if not migs["details"]:
        lines.append("Миграции не выполнялись.")
    else:
        lines.append(
            "| Миграция | Запрос | Маршрут | Исход | Начало, с | Конец, с | Всего, с | "
            "Копирование KV-кэша, с | Остановка (пауза) запроса, с | Скопировано блоков |"
        )
        lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in migs["details"]:
            lines.append(
                f"| {m['migration_id']} | {m['request_id']} | "
                f"{m['src_instance']} -> {m['dst_instance']} | {m['outcome']} | "
                f"{_fmt(m['start_s'])} | {_fmt(m['end_s'])} | {_fmt(m['total_duration_s'])} | "
                f"{_fmt(m['kv_copy_duration_s'])} | {_fmt(m['pause_duration_s'])} | "
                f"{_fmt(m['copied_blocks'])} |"
            )
    lines.append("")

    agg = report["aggregate"]
    a_no = agg["no_migration"]
    a_wi = agg["with_migration"]
    dl = agg["delta_with_minus_no"]
    ov_no = a_no["overall"]
    ov_wi = a_wi["overall"]
    slo_pp = dl["slo_violation_rate_pp"]
    slo_pp_str = "—" if slo_pp is None else f"{_fmt(slo_pp, 2, signed=True)} п.п."
    lines.append("### Сводные метрики по всей трассе")
    lines.append("")
    lines.append("| Метрика | Без миграции | С миграцией | Разница (с − без) |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| Среднее ожидание, с | {_fmt(ov_no.get('initial_wait_s', {}).get('mean'))} | "
        f"{_fmt(ov_wi.get('initial_wait_s', {}).get('mean'))} | {_fmt(dl['initial_wait_mean_s'], signed=True)} |"
    )
    lines.append(
        f"| P95 ожидания, с | {_fmt(ov_no.get('initial_wait_s', {}).get('p95'))} | "
        f"{_fmt(ov_wi.get('initial_wait_s', {}).get('p95'))} | {_fmt(dl['initial_wait_p95_s'], signed=True)} |"
    )
    lines.append(
        f"| Среднее полное время, с | {_fmt(ov_no.get('total_time_s', {}).get('mean'))} | "
        f"{_fmt(ov_wi.get('total_time_s', {}).get('mean'))} | {_fmt(dl['total_time_mean_s'], signed=True)} |"
    )
    lines.append(
        f"| Нарушения SLO, % | {_fmt(ov_no.get('slo', {}).get('violation_rate_pct'), 2)} | "
        f"{_fmt(ov_wi.get('slo', {}).get('violation_rate_pct'), 2)} | {slo_pp_str} |"
    )
    lines.append(
        f"| Средняя память, блоки | {_fmt(a_no['memory_blocks']['mean_total'])} | "
        f"{_fmt(a_wi['memory_blocks']['mean_total'])} | {_fmt(dl['memory_mean_blocks'], signed=True)} |"
    )
    lines.append(
        f"| Пиковая память, блоки | {a_no['memory_blocks']['peak_total']} | "
        f"{a_wi['memory_blocks']['peak_total']} | {_fmt(dl['memory_peak_blocks'], signed=True)} |"
    )
    lines.append(
        f"| Миграции (успешные / отменённые) | "
        f"{a_no['migrations']['completed']} / {a_no['migrations']['cancelled']} | "
        f"{a_wi['migrations']['completed']} / {a_wi['migrations']['cancelled']} | — |"
    )
    return "\n".join(lines) + "\n"
