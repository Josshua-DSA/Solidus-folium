"""
Tests for TUI App — Frontend TUI application initialization & backtest integration.
"""
import pytest

from frontend.cli.app import TUIApp
from frontend.cli.keyboard import KeyPressReader


def test_tui_app_init():
    app = TUIApp()
    assert app.active_screen == "dashboard"
    assert app.capital > 0
    assert hasattr(app, "portfolio")
    assert hasattr(app, "scanner_signals")


def test_tui_app_backtest_service_binding():
    from app.services.backtest_service import BacktestService
    assert BacktestService is not None

    bt_service = BacktestService()
    res = bt_service.run_momentum_backtest(tickers=["BBCA.JK"])
    assert "metrics" in res
    assert "total_return" in res["metrics"]
    assert "sharpe_ratio" in res["metrics"]


def test_keypress_reader_context_manager(monkeypatch):
    reader = KeyPressReader()
    calls = []
    monkeypatch.setattr(reader, "set_raw", lambda: calls.append("set_raw"))
    monkeypatch.setattr(reader, "restore_normal", lambda: calls.append("restore_normal"))

    with reader as entered:
        assert entered is reader
        assert calls == ["set_raw"]
    assert calls == ["set_raw", "restore_normal"]

    calls.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with reader as entered:
            assert entered is reader
            raise RuntimeError("boom")
    assert calls == ["set_raw", "restore_normal"]


def test_tui_app_run_exits_cleanly_on_x(monkeypatch):
    app = TUIApp()
    monkeypatch.setattr(app.reader, "get_key", lambda timeout=None: "x")
    monkeypatch.setattr(app.console, "print", lambda *args, **kwargs: None)
    monkeypatch.setattr("sys.stdout.write", lambda s: len(s))
    monkeypatch.setattr("sys.stdout.flush", lambda: None)

    app.run()
