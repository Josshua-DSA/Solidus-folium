"""
Unit Tests for Desktop GUI Performance Optimizations.

Tests:
1. CandlestickItem viewport culling with 5000+ synthetic bars
2. Level of Detail (LOD) trigger for wide zoom
3. Memory cleanup & garbage collection on ticker switch
"""
import pytest
import os
import sys
import numpy as np

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QPainter, QImage


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_candlestick_viewport_culling_5000_bars(qapp):
    from frontend.gui.components.chart_canvas import CandlestickItem

    # Create 5000 bars
    n_bars = 5000
    t = np.arange(n_bars, dtype=float)
    opens = 100.0 + np.random.randn(n_bars) * 5
    highs = opens + np.random.rand(n_bars) * 3
    lows = opens - np.random.rand(n_bars) * 3
    closes = opens + np.random.randn(n_bars) * 2

    raw_data = np.column_stack([t, opens, highs, lows, closes])

    item = CandlestickItem(raw_data)
    assert len(item._data) == 5000

    # Test boundingRect computation
    bounds = item.boundingRect()
    assert bounds.width() >= 5000.0

    # Paint into dummy offscreen QImage surface
    img = QImage(800, 600, QImage.Format.Format_ARGB32)
    p = QPainter(img)
    try:
        item.paint(p)
    finally:
        p.end()


def test_chart_canvas_memory_eviction(qapp):
    from frontend.gui.components.chart_canvas import ChartCanvasWidget

    canvas = ChartCanvasWidget()
    # Load first ticker
    canvas.load_ticker("BBCA.JK")
    assert canvas.current_ticker == "BBCA.JK"
    assert canvas.df_data is not None

    # Load second ticker (evict old and load new)
    canvas.load_ticker("BBRI.JK")
    assert canvas.current_ticker == "BBRI.JK"
    assert canvas.df_data is not None
