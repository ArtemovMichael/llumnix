"""Run the KT2 experiment."""

import argparse
from pathlib import Path

from metrics import RunMeta, write_event_log
from metrics.compare import compare_paired_runs, format_paired_comparison_markdown, format_paired_comparison_text
from simulator.engine import BLOCK_TOKENS, Simulator
from simulator.llumnix_policy import PRIORITY_HEADROOM, choose_migrations, choose_node
from workloads.kt2_trace import A10_CAPACITY_BLOCKS
from workloads.trace import load_trace


KT2_TRACE = Path("nis/data/kt2-paired-trace/trace.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the KT2 trace with and without Llumnix migration.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the two JSONL logs.")
    parser.add_argument("--output", type=Path, help="Write the full Markdown report to this file.")
    args = parser.parse_args()

    trace = load_trace(KT2_TRACE)
    capacities = {"A": A10_CAPACITY_BLOCKS, "B": A10_CAPACITY_BLOCKS}
    instances = {name: {"capacity_blocks": size} for name, size in capacities.items()}
    engine_config = {"migration_cost": 1.0, "mixed_step_factor": 1.0}
    runs = []
    for run_id, migration_enabled in (("no_migration", False), ("with_migration", True)):
        meta = RunMeta.from_trace(
            KT2_TRACE, run_id=run_id, policy="llumnix", migration_enabled=migration_enabled,
            instances=instances, block_size_tokens=BLOCK_TOKENS, profile_version="llama7b-a10-kt1-fit",
            config={**engine_config, "priority_headroom_blocks": PRIORITY_HEADROOM},
        )
        migration_policy = choose_migrations if migration_enabled else None
        engine = Simulator(capacities, choose_node, migration_policy, **engine_config)
        runs.append((meta, engine.run(trace)))

    report = compare_paired_runs(*runs[0], *runs[1], waiting_request_id="r16")
    if not report["valid_pairing"]:
        parser.exit(1, format_paired_comparison_text(report))

    migrations = report["migrations_with_migration"]["details"]
    if not any(move["request_id"] == "r14" and move["outcome"] == "completed" for move in migrations):
        parser.exit(1, "Проверка КТ2 не прошла: перенос r14 не завершился.\n")
    start_delta = report["waiting_request"]["delta_with_minus_no"]["first_prefill_start_s"]
    if start_delta is None or start_delta >= 0:
        parser.exit(1, "Проверка КТ2 не прошла: с миграцией r16 должен начать обработку раньше.\n")

    log_paths = [args.output_dir / f"{meta.run_id}.jsonl" for meta, _ in runs]
    if args.output is not None and args.output.resolve() in {path.resolve() for path in [KT2_TRACE, *log_paths]}:
        parser.error("--output must differ from the trace and JSONL log paths")

    for path, (meta, events) in zip(log_paths, runs):
        write_event_log(path, meta, events)
    if args.output is None:
        print(format_paired_comparison_text(report), end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(format_paired_comparison_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
