"""CLI for the isolated dataset manager."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dataset_manager.storage import default_store_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SOC dataset manager")
    parser.add_argument("--store", type=Path, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init")
    discover = subparsers.add_parser("discover")
    discover.add_argument("--search-dir", action="append", default=None)
    download = subparsers.add_parser("download")
    download.add_argument("--source", required=True)
    import_archive = subparsers.add_parser("import-archive")
    import_archive.add_argument("--source", required=True)
    import_archive.add_argument("--archive", required=True, type=Path)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--dataset", required=True)
    validate.add_argument("--sample-rows", type=int, default=10000)
    feature_map = subparsers.add_parser("map")
    feature_map.add_argument("--dataset", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--dataset", required=True)
    train.add_argument("--estimators", type=int, default=20)
    train.add_argument("--per-class-limit", type=int, default=2000)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--experiment", required=True)
    external_evaluate = subparsers.add_parser("evaluate-frozen-external")
    external_evaluate.add_argument("--dataset", required=True)
    external_evaluate.add_argument("--chunk-size", type=int, default=25_000)
    subparsers.add_parser("status")
    request = subparsers.add_parser("request-approval")
    request.add_argument("--experiment", required=True)
    approve = subparsers.add_parser("approve")
    approve.add_argument("--experiment", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = args.store or default_store_dir()
    if args.command == "init":
        from dataset_manager.baseline import snapshot_baseline
        from dataset_manager.catalog import initialize_store

        initialize_store(store)
        print(json.dumps(snapshot_baseline(store), default=str, indent=2))
    elif args.command == "discover":
        from dataset_manager.discover import discover_local_cic

        search = [Path(path) for path in args.search_dir] if args.search_dir else None
        print(json.dumps(discover_local_cic(store, search), indent=2))
    elif args.command == "download":
        from dataset_manager.download import download_source

        print(json.dumps(download_source(store, args.source), indent=2))
    elif args.command == "import-archive":
        from dataset_manager.download import import_local_archive

        def show_progress(name: str, processed: int, total: int) -> None:
            print(
                f"\rExtracting {name}: {processed / 1_000_000_000:.2f} / "
                f"{total / 1_000_000_000:.2f} GB",
                end="",
                file=sys.stderr,
                flush=True,
            )

        result = import_local_archive(
            store,
            args.source,
            args.archive,
            progress=show_progress,
        )
        print(file=sys.stderr)
        print(json.dumps(result, indent=2))
    elif args.command == "validate":
        from dataset_manager.validate import validate_dataset

        print(json.dumps(validate_dataset(
            store,
            args.dataset,
            sample_rows_per_file=args.sample_rows,
        ), indent=2))
    elif args.command == "map":
        from dataset_manager.features import map_dataset_features

        print(json.dumps(map_dataset_features(store, args.dataset), indent=2))
    elif args.command == "train":
        from dataset_manager.train import train_experiment

        print(json.dumps(train_experiment(
            store,
            args.dataset,
            n_estimators=args.estimators,
            per_class_limit=args.per_class_limit,
        ), indent=2))
    elif args.command == "evaluate":
        from dataset_manager.evaluate import evaluate_experiment

        print(json.dumps(evaluate_experiment(store, args.experiment), indent=2))
    elif args.command == "evaluate-frozen-external":
        from dataset_manager.external_evaluation import evaluate_frozen_baseline

        next_report_at = [1_000_000]

        def show_external_progress(name: str, processed: int, total: int) -> None:
            if processed >= next_report_at[0] or processed == total:
                print(
                    f"Scored {processed:,} / {total:,} rows (current file: {name})",
                    file=sys.stderr,
                    flush=True,
                )
                while next_report_at[0] <= processed:
                    next_report_at[0] += 1_000_000

        result = evaluate_frozen_baseline(
            store,
            args.dataset,
            chunk_size=args.chunk_size,
            progress=show_external_progress,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "status":
        from dataset_manager.status import read_status

        print(json.dumps(read_status(store), default=str, indent=2))
    elif args.command == "request-approval":
        from dataset_manager.approve import request_approval

        print(json.dumps(request_approval(store, args.experiment), default=str, indent=2))
    elif args.command == "approve":
        from dataset_manager.approve import approve

        print(json.dumps(approve(store, args.experiment), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
