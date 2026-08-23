#!/usr/bin/env python3
"""
Folium Quant Desk — PySide6/PyQt6 Desktop GUI Application Entrypoint.

Launch with:
    python -m frontend.gui.app
    folium gui
    python main.py --gui
"""
import sys
import os
import traceback
import logging
from datetime import datetime
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtGui import QFont

from frontend.gui.main_window import FoliumMainWindow
from frontend.gui.workers.signal_bus import SignalBus

# Ensure crash log directory exists
CRASH_LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
CRASH_LOG_DIR.mkdir(parents=True, exist_ok=True)
CRASH_LOG_FILE = CRASH_LOG_DIR / "crash.log"

logger = logging.getLogger("FoliumGUI")


def global_exception_handler(exctype, value, tb):
    """
    Global Unhandled Exception Hook (Zero-Crash Policy).
    Catat traceback ke outputs/logs/crash.log dan tampilkan dialog non-fatal
    sehingga UI tetap hidup tanpa silent crash.
    """
    error_msg = "".join(traceback.format_exception(exctype, value, tb))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Log to crash.log file
    try:
        with open(CRASH_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*70}\n[UNHANDLED EXCEPTION] {timestamp}\n{'='*70}\n")
            f.write(error_msg)
            f.write("\n")
    except Exception as io_err:
        sys.stderr.write(f"Failed to write to crash log: {io_err}\n")

    sys.stderr.write(f"[Folium Global Exception Trap] {timestamp}\n{error_msg}\n")

    # 2. Emit signal if QApplication exists
    try:
        SignalBus.instance().status_message.emit(f"⚠️ Internal Error: {value}", 8000)
    except Exception:
        pass

    # 3. Show non-blocking QMessageBox if interactive GUI is running (skip in test/offscreen)
    app = QApplication.instance()
    is_offscreen = os.environ.get("QT_QPA_PLATFORM") == "offscreen" or "pytest" in sys.modules
    if app is not None and not is_offscreen:
        try:
            msg_box = QMessageBox()
            msg_box.setIcon(QMessageBox.Icon.Critical)
            msg_box.setWindowTitle("Folium System Alert — Non-Fatal Exception")
            msg_box.setText(f"An unexpected error occurred:\n<b>{exctype.__name__}: {value}</b>")
            msg_box.setInformativeText("The application state was preserved. Details written to outputs/logs/crash.log")
            msg_box.setDetailedText(error_msg)
            msg_box.exec()
        except Exception:
            pass


def setup_exception_trap():
    """Install the global exception hook."""
    sys.excepthook = global_exception_handler


def run_gui():
    """Launch the Folium Quant Desk Desktop GUI."""
    # Install exception trap prior to app start
    setup_exception_trap()

    app = QApplication(sys.argv)
    app.setApplicationName("Folium Quant Desk")
    app.setOrganizationName("Folium")
    app.setApplicationVersion("7.0.0")

    # Set default monospace font
    font = QFont("JetBrains Mono", 11)
    font.setStyleHint(QFont.StyleHint.Monospace)
    app.setFont(font)

    window = FoliumMainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()
