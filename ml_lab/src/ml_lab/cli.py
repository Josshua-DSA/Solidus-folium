"""CLI entrypoint for isolated ml_lab."""
from __future__ import annotations

import argparse
import json
import pathlib

from ml_lab.export import train_and_export_bundle
from ml_lab.kaggle_import import DEFAULT_MAX_DATE, import_kaggle_bundle
from ml_lab.multimodal_research import (
    DEFAULT_CUTOFF_DATE,
    DEFAULT_MODEL_ID,
    MAX_REPLAY_DATES,
    MAX_REPLAY_TICKERS,
    train_multimodal_research_bundle,
)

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

    res_p = sub.add_parser(
        "train-research",
        help="Train multimodal IDX500 research LightGBM bundle (OHLCV+KSEI+fundamentals+macro)",
    )
    res_p.add_argument(
        "--pack-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "data" / "eulerpool" / "ml_packs" / "folium-idx-alpha" / "tables",
    )
    res_p.add_argument("--artifacts", type=pathlib.Path, default=REPO_ROOT / "artifacts")
    res_p.add_argument(
        "--state-db", type=pathlib.Path, default=REPO_ROOT / "data" / "folium_state.db"
    )
    res_p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    res_p.add_argument("--cutoff-date", default=DEFAULT_CUTOFF_DATE)
    res_p.add_argument("--n-splits", type=int, default=4)
    res_p.add_argument("--max-tickers", type=int, default=MAX_REPLAY_TICKERS)
    res_p.add_argument("--max-dates", type=int, default=MAX_REPLAY_DATES)

    imp_p = sub.add_parser(
        "import-kaggle",
        help="Validate (SHA-256, schema hash, anti-leakage, ONNX golden parity) and import a Kaggle bundle (.zip or dir)",
    )
    imp_p.add_argument("source", type=pathlib.Path, help="Path to Kaggle output .zip or extracted bundle dir")
    imp_p.add_argument("--artifacts", type=pathlib.Path, default=REPO_ROOT / "artifacts")
    imp_p.add_argument(
        "--state-db", type=pathlib.Path, default=REPO_ROOT / "data" / "folium_state.db"
    )
    imp_p.add_argument("--promote", action="store_true", help="Promote validated production model immediately")
    imp_p.add_argument(
        "--rebuild-snapshot",
        action="store_true",
        help="Rebuild data/folium_snapshot.db after importing a research bundle",
    )
    imp_p.add_argument(
        "--snapshot-out",
        type=pathlib.Path,
        default=REPO_ROOT / "data" / "folium_snapshot.db",
    )
    imp_p.add_argument(
        "--version-id",
        default=None,
        help="Optional safe version_id override for production bundles (rewritten in staged copy)",
    )
    imp_p.add_argument("--max-date", default=DEFAULT_MAX_DATE)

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
    elif args.cmd == "train-research":
        res = train_multimodal_research_bundle(
            pack_tables_dir=args.pack_dir,
            artifacts_dir=args.artifacts,
            state_db=args.state_db,
            model_id=args.model_id,
            cutoff_date=args.cutoff_date,
            n_splits=args.n_splits,
            max_tickers=args.max_tickers,
            max_dates=args.max_dates,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "import-kaggle":
        res = import_kaggle_bundle(
            args.source,
            artifacts_dir=args.artifacts,
            state_db=args.state_db,
            promote=args.promote,
            rebuild_snapshot=args.rebuild_snapshot,
            snapshot_out=args.snapshot_out,
            max_date=args.max_date,
            version_id_override=args.version_id,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
