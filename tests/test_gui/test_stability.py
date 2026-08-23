"""
Unit Tests for Desktop GUI Stability, Crash Traps & Graceful Shutdown.

Tests:
1. Global exception hook captures unhandled exceptions into crash.log
2. FoliumMainWindow.closeEvent gracefully terminates active QThread workers
3. Concurrent multi-threaded SQLite read/write operations with WAL mode
"""
import pytest
import os
import sys
import threading
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QCloseEvent


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_global_exception_trap(tmp_path):
    from frontend.gui.app import global_exception_handler, CRASH_LOG_FILE

    # Trigger synthetic exception into handler
    try:
        raise ValueError("Simulated quant engine fault for testing")
    except ValueError as e:
        exctype, value, tb = sys.exc_info()
        global_exception_handler(exctype, value, tb)

    assert CRASH_LOG_FILE.exists(), "crash.log was not created"
    content = CRASH_LOG_FILE.read_text()
    assert "Simulated quant engine fault" in content
    assert "[UNHANDLED EXCEPTION]" in content


def test_main_window_close_event_graceful_teardown(qapp):
    from frontend.gui.main_window import FoliumMainWindow
    from frontend.gui.workers.async_workers import ScannerWorker

    window = FoliumMainWindow()
    # Attach a simulated running worker
    worker = ScannerWorker(tickers=["BBCA.JK"])
    window._scanner_worker = worker
    worker.start()

    assert worker.isRunning()

    # Trigger closeEvent
    event = QCloseEvent()
    window.closeEvent(event)

    # Worker must be safely cancelled and terminated
    assert worker.isFinished() or not worker.isRunning()


def test_multithreaded_sqlite_wal_concurrency(tmp_path):
    from pipeline.storage import StorageManager
    import pandas as pd

    db_file = str(tmp_path / "test_concurrency.db")
    storage = StorageManager(db_path=db_file)

    dates = pd.date_range("2024-01-01", periods=10, freq="B")
    df1 = pd.DataFrame({
        "open": [100.0] * 10, "high": [105.0] * 10,
        "low": [95.0] * 10, "close": [102.0] * 10,
        "volume": [10000] * 10
    }, index=dates)

    errors = []

    def writer_thread(ticker):
        try:
            sm = StorageManager(db_path=db_file)
            sm.save_prices(ticker=ticker, df=df1)
        except Exception as e:
            errors.append((ticker, str(e)))

    threads = [
        threading.Thread(target=writer_thread, args=(f"TICKER_{i}.JK",))
        for i in range(5)
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert len(errors) == 0, f"Concurrent SQLite errors: {errors}"
    tickers = storage.get_available_tickers()
    assert len(tickers) == 5
