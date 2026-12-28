"""CLI entrypoint for isolated ml_lab."""
from __future__ import annotations

import argparse
import json
import pathlib

from ml_lab.export import train_and_export_bundle

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(prog="folium-ml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Train on real OHLCV and export ONNX bundle")
    tr.add_argument("--model", choices=["xgboost", "lightgbm"], default="xgboost")
    tr.add_argument("--db", type=pathlib.Path, default=REPO_ROOT / "data" / "ihsg_trading.db")
    tr.add_argument("--artifacts", type=pathlib.Path, default=REPO_ROOT / "artifacts")
    tr.add_argument("--state-db", type=pathlib.Path, default=REPO_ROOT / "data" / "folium_state.db")
    tr.add_argument("--promote", action="store_true")
    tr.add_argument("--n-splits", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "train":
        res = train_and_export_bundle(
            model_type=args.model,
            db_path=args.db,
            artifacts_dir=args.artifacts,
            state_db=args.state_db,
            promote=args.promote,
            n_splits=args.n_splits,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
