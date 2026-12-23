"""CLI for the isolated dataset manager."""

from __future__ import annotations

import argparse
import json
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
