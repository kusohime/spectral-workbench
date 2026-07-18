"""Desktop application entry point."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .ui.main_window import MainWindow


def create_application(argv: Sequence[str] | None = None) -> QtWidgets.QApplication:
    existing = QtWidgets.QApplication.instance()
    if existing is not None:
        return existing
    application = QtWidgets.QApplication(list(argv or sys.argv))
    application.setApplicationName("Spectral Workbench")
    application.setApplicationVersion("0.1.0")
    application.setOrganizationName("Spectral Workbench")
    application.setStyle("Fusion")
    application.setWindowIcon(QtGui.QIcon())
    return application


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv or sys.argv)
    application = create_application(arguments)
    window = MainWindow()
    window.show()
    if os.environ.get("SPECTRAL_WORKBENCH_SMOKE_TEST") == "1":
        QtCore.QTimer.singleShot(1_000, application.quit)
    if len(arguments) > 1:
        candidate = Path(arguments[1])
        if candidate.suffix.lower() == ".swork":
            QtCore.QTimer.singleShot(0, lambda: window.open_project(candidate))
        elif candidate.is_file():
            QtCore.QTimer.singleShot(0, lambda: window.load_audio_file(candidate))
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
