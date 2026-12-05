"""Run one configured benchmark or compare completed experiment records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evox.benchmarking import (
    compare_experiments,
    compare_independent_experiments,
    run_benchmark_experiment,
)
from evox.benchmarking.analysis import write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="validate local data, train, evaluate, and export reports")
    run.add_argument("--dataset", choices=("cifar10", "ag_news", "speech_commands", "ucf101"), required=True)
    run.add_argument("--scale", choices=("small", "medium", "full"), required=True)
    run.add_argument("--plan", default="configs/benchmarking.yaml")
    run.add_argument("--data-config")
    run.add_argument("--pipeline-config")
    run.add_argument("--root-dir", help="optional local dataset root override; no download is performed")
    run.add_argument("--seed", type=int)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"))
    run.add_argument("--resume-checkpoint", help="resume from a .pt checkpoint in a recorded prior experiment")
    run.add_argument(
        "--max-epochs-this-call",
        type=int,
        help="optional segment limit; partial runs are resumable and do not touch the test split",
    )
    compare = commands.add_parser("compare", help="compare runs with identical held-out sample IDs")
    compare.add_argument("records", nargs="+", type=Path)
    compare.add_argument("--output", type=Path, default=Path("experiments/benchmarks/comparison.json"))
    compare.add_argument(
        "--independent",
        action="store_true",
        help="write a descriptive comparison across different datasets; metrics are not directly comparable",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            record = run_benchmark_experiment(
                args.dataset,
                args.scale,
                plan_path=args.plan,
                data_config_path=args.data_config,
                pipeline_config_path=args.pipeline_config,
                root_dir=args.root_dir,
                seed=args.seed,
                device=args.device,
                resume_checkpoint=args.resume_checkpoint,
                max_epochs_this_call=args.max_epochs_this_call,
            )
            print(record["experiment_id"])
            print(record["status"])
            print(record.get("test_evaluation", {}).get("metrics", {}))
        else:
            report = (
                compare_independent_experiments(args.records)
                if args.independent
                else compare_experiments(args.records)
            )
            write_json(args.output, report)
            print(args.output)
        return 0
    except Exception as exc:
        print(f"benchmark command failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
