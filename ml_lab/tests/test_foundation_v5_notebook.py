"""Static AST, zero-GRU, v2.0.0 contract, and helper checks for 05_idx_nongru_foundation_v5_onnx.ipynb."""
from __future__ import annotations

import ast
import datetime as dt
import json
import math
import pathlib

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "ml_lab" / "kaggle" / "05_idx_nongru_foundation_v5_onnx.ipynb"
README_PATH = REPO_ROOT / "ml_lab" / "kaggle" / "README.md"
SPEC_V2_PATH = REPO_ROOT / "spec" / "feature_spec_v2.json"

EXPECTED_HASH_V2 = "a8900c1c0004c6529b5c9e8a28042d579bdfe6b63dfe033f804be4894002754e"


def _load_nb() -> dict:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_sources(nb: dict) -> list[str]:
    return ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]


def _all_text(nb: dict) -> str:
    return "\n".join("".join(c.get("source", [])) for c in nb["cells"])


def test_nbformat_45_ast_no_magics_and_zero_em_dashes():
    nb = _load_nb()
    assert nb.get("nbformat") == 4 and nb.get("nbformat_minor") == 5
    code_cells = _code_sources(nb)
    assert len(code_cells) == 7
    assert "\u2014" not in NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in README_PATH.read_text(encoding="utf-8")
    for idx, src in enumerate(code_cells):
        for line in src.splitlines():
            assert not line.lstrip().startswith(("%", "!")), f"Magic in cell {idx}: {line!r}"
        tree = ast.parse(src, filename=f"nb05_cell_{idx}.py")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "over"
            ):
                for inner in ast.walk(node.func.value):
                    if (
                        isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == "over"
                    ):
                        raise AssertionError(f"Nested .over() in cell {idx} line {node.lineno}")


def test_v2_contract_zero_gru_and_v5_curriculum():
    spec = json.loads(SPEC_V2_PATH.read_text(encoding="utf-8"))
    assert spec["feature_schema_hash"] == EXPECTED_HASH_V2
    text = _all_text(_load_nb())

    assert EXPECTED_HASH_V2 in text
    assert 'MIN_ENTRY_DATE = "2005-01-01"' in text
    assert "nn.GRU" not in text and "nn.LSTM" not in text
    assert 'assert "GRU" not in op_types' in text
    assert 'assert "LSTM" not in op_types' in text
    assert "edges.std(" not in text
    assert "torch.flatten(member_probs, 1)" in text
    assert "dynamo=False" in text and "OPSET_VERSION = 15" in text

    for cls in (
        "RevIN",
        "RobustNorm",
        "GatedResidualNetwork",
        "VariableSelectionNetwork",
        "RegimeFiLM",
        "MultiScalePatchTST",
        "ModernTCN",
        "SAE_ResMixer",
        "InvertedChannelTransformer",
        "RegimeMetaGater",
        "FoliumNonGruV5",
    ):
        assert f"class {cls}" in text, f"Missing {cls}"

    assert "n_members=8" in text
    assert "d_model=480" in text and "ff_dim=1280" in text and "n_heads=8" in text
    assert "bottleneck=128" in text
    assert "IS_TPU" in text and "xm.optimizer_step" in text and "drop_last=IS_TPU" in text
    assert "strict=True" in text
    assert "m_sae_b.sae_decoder = nn.Identity()" in text
    assert "US_EPOCHS = 1 if FAST_SMOKE else 1" in text
    assert "WARMUP_EPOCHS = 1 if FAST_SMOKE else 3" in text
    assert "FT_EPOCHS = 2 if FAST_SMOKE else 12" in text
    assert "PATIENCE = 2 if FAST_SMOKE else 4" in text
    assert '"lr": 1.0e-5' in text
    assert "best_tag" in text and 'f"P2-WU ep{ep + 1}"' in text
    assert "meta_w = torch.where(bp.detach()[:, 2] >= 0.55, 3.0, 1.0)" in text
    assert '"version_id": "neural_v005"' in text
    assert "neural_v005_nongru_bundle.zip" in text


def test_build_market_panel_and_cell4_helpers_live():
    code_cells = _code_sources(_load_nb())

    # build_market_panel live execution
    c2_tree = ast.parse(code_cells[2])
    fn_nodes = [n for n in c2_tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_market_panel"]
    assert len(fn_nodes) == 1
    ns2: dict = {"pl": pl}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "nb05_c2.py", "exec"), ns2)
    rng = np.random.default_rng(13)
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(70)]
    rows = []
    for sym, base in (("AAA.JK", 1000.0), ("BBB.JK", 1500.0)):
        px = base * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(dates))))
        for d, c in zip(dates, px):
            rows.append({"symbol": sym, "date": d, "close": float(c), "close_adj": float(c), "volume": 2e6})
    out = ns2["build_market_panel"](pl.DataFrame(rows), dates[-1], min_adv20=0.0)
    for col in ("adv20", "mkt_ret_1d", "mkt_breadth_50d", "mkt_mom_20d", "cs_rank_ret_20d", "cs_rank_vol_20d"):
        assert col in out.columns

    # Cell 4 NumPy helpers live execution
    c4_tree = ast.parse(code_cells[4])
    keep = [
        n
        for n in c4_tree.body
        if (
            isinstance(n, ast.FunctionDef)
            and n.name in ("_sm", "_nll", "_auc", "_compute_recency_weights", "fit_temperature_scalar")
        )
        or (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") in ("MEMBER_NAMES", "_WU_KEYS", "LOG_HDR") for t in n.targets)
        )
    ]
    ns4 = {"np": np, "math": math, "datetime": dt.datetime, "roc_auc_score": roc_auc_score}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "nb05_c4.py", "exec"), ns4)
    assert len(ns4["MEMBER_NAMES"]) == 8
    z = rng.normal(0, 1.3, (250, 3))
    y = rng.integers(0, 3, 250)
    p = ns4["_sm"](z)
    assert abs(ns4["_nll"](p, y) - log_loss(y, p, labels=[0, 1, 2])) < 1e-6
    assert 0.6 <= ns4["fit_temperature_scalar"](z, y) <= 2.2
    w = ns4["_compute_recency_weights"](np.array(["2005-01-03", "2015-06-01", "2026-12-01"]))
    assert w.dtype == np.float32 and abs(float(w.mean()) - 1.0) < 1e-5 and w[0] < w[1] < w[2]


def test_readme_documents_track_5():
    readme = README_PATH.read_text(encoding="utf-8")
    assert "Track 5" in readme
    assert "05_idx_nongru_foundation_v5_onnx.ipynb" in readme
    assert "neural_v005" in readme
    assert "neural_v005_nongru_bundle.zip" in readme
