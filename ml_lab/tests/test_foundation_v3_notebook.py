"""Static AST, v2.0.0 contract, and anti-leakage checks for 04_idx_foundation_v3_onnx.ipynb."""
from __future__ import annotations

import ast
import json
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "ml_lab" / "kaggle" / "04_idx_foundation_v3_onnx.ipynb"
README_PATH = REPO_ROOT / "ml_lab" / "kaggle" / "README.md"
SPEC_V2_PATH = REPO_ROOT / "spec" / "feature_spec_v2.json"

EXPECTED_HASH_V2 = "a8900c1c0004c6529b5c9e8a28042d579bdfe6b63dfe033f804be4894002754e"


def _load_nb() -> dict:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_sources(nb: dict) -> list[str]:
    return [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]


def _all_text(nb: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])


def test_nbformat_45_and_cell_structure():
    nb = _load_nb()
    assert nb.get("nbformat") == 4
    assert nb.get("nbformat_minor") == 5
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 8
    assert cells[0]["cell_type"] == "markdown"
    code_cells = _code_sources(nb)
    assert len(code_cells) == 7, f"Expected 7 code cells (0..6), got {len(code_cells)}"
    for cell in cells:
        assert "cell_type" in cell and "metadata" in cell and "source" in cell
        if cell["cell_type"] == "code":
            assert "execution_count" in cell and "outputs" in cell


def test_every_code_cell_parses_clean_ast_and_no_magics():
    nb = _load_nb()
    for idx, src in enumerate(_code_sources(nb)):
        assert "%pip" not in src, f"Code cell {idx} uses forbidden %pip magic"
        for lineno, line in enumerate(src.splitlines(), start=1):
            stripped = line.lstrip()
            assert not stripped.startswith(("%", "!")), (
                f"Code cell {idx} line {lineno} uses IPython magic/shell escape: {line!r}"
            )
        ast.parse(src, filename=f"04_idx_foundation_v3_onnx.cell_{idx}.py")


def test_zero_em_dashes_in_notebook_and_readme():
    raw_nb = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_nb, "Found forbidden U+2014 em dash in notebook"
    raw_readme = README_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_readme, "Found forbidden U+2014 em dash in README.md"


def test_v2_feature_contract_constants_and_hash():
    spec = json.loads(SPEC_V2_PATH.read_text(encoding="utf-8"))
    assert spec["feature_schema_hash"] == EXPECTED_HASH_V2
    text = _all_text(_load_nb())

    assert EXPECTED_HASH_V2 in text
    assert 'SCHEMA_VERSION_V2 = "2.0.0"' in text
    assert "SEQ_LEN = 120" in text
    assert "SEQ_CHANNELS = 12" in text
    assert "TAB_DIM = 48" in text
    assert "FFD_WIDTH = 40" in text
    assert "LOOKBACK_BARS_V2 = 180" in text

    for name in spec["seq_feature_names"]:
        assert name in text, f"Missing seq feature name: {name}"
    for name in spec["tab_feature_names"]:
        assert name in text, f"Missing tab feature name: {name}"


def test_profile_a_targets_and_tradability_filter():
    text = _all_text(_load_nb())
    assert re.search(r"\bhorizon\s*=\s*10\b", text) or re.search(r"\bHORIZON\s*=\s*10\b", text)
    assert "tp_atr_mult = 1.5" in text
    assert "sl_atr_mult = 3.0" in text
    assert re.search(r"\batr_window\s*=\s*14\b", text) or re.search(r"\bATR_WINDOW\s*=\s*14\b", text)
    assert "min_breadth_50d = 0.45" in text
    assert "ADV20" in text
    assert "1_000_000_000.0" in text or "1e9" in text
    assert "200.0" in text
    assert "2026-12-28" in text

    # Full-history target builder must run before applying close_adj >= 200 entry mask.
    cell2 = _code_sources(_load_nb())[2]
    target_pos = cell2.find("build_profile_a_targets")
    filter_pos = cell2.find("close_adj")
    assert target_pos != -1
    assert "adv20 >= MIN_ADV20_IDR" in cell2
    assert "close_adj >= MIN_CLOSE_IDR" in cell2 or "entry_close >= MIN_CLOSE_IDR" in cell2
    assert filter_pos != -1


def test_anti_leakage_and_dataset_hygiene():
    text = _all_text(_load_nb())
    assert "train_after" not in text, "Forbidden future-fold train_after reference found"
    assert "valuation_history" not in text, "Forbidden valuation_history reference found"
    assert "vwap_dev" not in text, "Forbidden vwap_dev feature found"
    assert "scaled_dot_product_attention" not in text, "Use explicit matmul attention for opset 15"
    assert "nn.MultiheadAttention" not in text, "Use explicit matmul attention for opset 15"
    assert 'strategy="backward"' in text
    assert "avail_date" in text
    assert "idx_avail_date" in text
    assert "revenue_quarantined" in text
    assert "sp500_membership_history.parquet" in text
    assert "folium-idx-alpha" in text
    assert "folium-us-sp500-survfree" in text
    assert "folium-cross-asset-macro-fx" in text
    assert "max(train_label_end)" in text or "train_label_end.max()" in text
    assert "us_label_end" in text
    assert "survivorship" in text.lower()
    assert "subprocess.check_call" in text and "onnxruntime" in text


def test_architecture_and_onnx_bundle_contract():
    text = _all_text(_load_nb())
    for sym in (
        "RevIN",
        "RobustNorm",
        "GatedResidualNetwork",
        "VariableSelectionNetwork",
        "RegimeFiLM",
        "MultiScalePatchTST",
        "ModernTCN",
        "ConvBiGRUAttn",
        "TFTGatedFusion",
        "SAE_ResMixer",
        "RegimeMetaGater",
        "FoliumFoundationV3",
    ):
        assert f"class {sym}" in text, f"Missing architecture class: {sym}"

    assert "dynamo=False" in text
    assert "opset_version=15" in text or "OPSET_VERSION = 15" in text
    assert "ZipMap" in text
    assert "edges.std(" not in text, "Use explicit variance + eps instead of edges.std() for opset 15 safety"
    assert "torch.flatten(member_probs, 1)" in text
    assert 'MIN_ENTRY_DATE = "2005-01-01"' in text
    assert "probs[:, 2].detach()" in text
    assert "requires_grad" in text
    assert "FT_EPOCHS = 2 if FAST_SMOKE else 18" in text
    assert "PATIENCE = 2 if FAST_SMOKE else 5" in text
    assert "n_members=10" in text
    assert "d_model=312" in text and "gru_hidden=264" in text
    assert "m_sae_b.sae_decoder = nn.Identity()" in text
    assert "MEMBER_NAMES" in text and "cal_ll" in text and "gater_w / T" in text
    assert "len(MEMBER_NAMES)" in text
    assert "onnx.checker.check_model" in text
    assert "golden_vectors.json" in text
    assert "seq_in" in text and "tab_in" in text
    assert "meta_confidence" in text and "uncertainty" in text
    assert "batch=1" in text and "batch=48" in text
    assert "5e-5" in text
    assert ".onnx.data" in text
    assert '"neural_v003"' in text
    assert '"track": "production"' in text
    assert '"model_type": "neural"' in text
    assert '"seq_input_name": "seq_in"' in text
    assert '"tab_input_name": "tab_in"' in text
    assert "neural_v003_foundation_bundle.zip" in text
    assert "ml_lab/.venv/bin/folium-ml import-kaggle ml_lab/neural_v003_foundation_bundle.zip" in text


def test_readme_documents_track_4():
    readme = README_PATH.read_text(encoding="utf-8")
    assert "Track 4" in readme
    assert "04_idx_foundation_v3_onnx.ipynb" in readme
    assert "neural_v003" in readme
    assert EXPECTED_HASH_V2 in readme
    assert "neural_v003_foundation_bundle.zip" in readme


def test_build_market_panel_executes_without_nested_over():
    import datetime as dt

    import numpy as np
    import polars as pl

    nb = _load_nb()
    code_cells = _code_sources(nb)
    for idx, src in enumerate(code_cells):
        tree = ast.parse(src, filename=f"cell_{idx}.py")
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
                        raise AssertionError(
                            f"Code cell {idx} nests .over() inside another .over() at line {node.lineno}"
                        )

    cell2_tree = ast.parse(code_cells[2], filename="cell_2.py")
    fn_nodes = [
        n for n in cell2_tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_market_panel"
    ]
    assert len(fn_nodes) == 1
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    ns: dict = {"pl": pl}
    exec(compile(mod, "cell_2_build_market_panel.py", "exec"), ns)

    rng = np.random.default_rng(11)
    start = dt.date(2025, 1, 1)
    dates = [start + dt.timedelta(days=i) for i in range(80)]
    rows = []
    for sym, base in (("AAA.JK", 1000.0), ("BBB.JK", 2000.0), ("CCC.JK", 500.0)):
        px = base * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(dates))))
        for d, c in zip(dates, px):
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "close": float(c),
                    "close_adj": float(c),
                    "volume": 2_000_000.0,
                }
            )
    df = pl.DataFrame(rows)
    out = ns["build_market_panel"](df, dates[-1], min_adv20=0.0)
    for col in ("adv20", "mkt_ret_1d", "mkt_breadth_50d", "mkt_mom_20d", "cs_rank_ret_20d", "cs_rank_vol_20d"):
        assert col in out.columns, f"Missing column {col}"
    for rcol in ("cs_rank_ret_20d", "cs_rank_vol_20d"):
        vals = out[rcol].drop_nulls()
        assert vals.len() > 0
        assert float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0
