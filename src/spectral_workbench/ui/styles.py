"""Application-wide visual constants.

The workbench deliberately uses a quiet neutral palette.  Evidence colours are
the exception: measured values are cyan, tracked values amber, and inferred
values violet so the three kinds of result cannot be mistaken for one another.
"""

from __future__ import annotations

BACKGROUND = "#17191d"
PANEL = "#202329"
PANEL_ALT = "#262a31"
BORDER = "#383d46"
TEXT = "#e7e9ed"
MUTED = "#9ca3ae"
ACCENT = "#60a5c8"
MEASURED = "#58c7d8"
TRACKED = "#e2b65c"
INFERRED = "#bd8af3"
DANGER = "#e17076"
SUCCESS = "#76c79a"


DARK_STYLESHEET = f"""
QWidget {{
    background: {BACKGROUND};
    color: {TEXT};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}}
QMainWindow, QDialog {{ background: {BACKGROUND}; }}
QFrame#card, QWidget#card, QGroupBox {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 7px;
}}
QGroupBox {{
    margin-top: 12px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #cdd2da;
}}
QLabel#muted, QLabel#hint {{ color: {MUTED}; }}
QLabel#warning {{
    color: #f2c879;
    background: #322c20;
    border: 1px solid #5a4b2c;
    border-radius: 5px;
    padding: 6px 9px;
}}
QLabel#error {{ color: #f29aa0; }}
QLabel#evidenceMeasured {{ color: {MEASURED}; font-weight: 600; }}
QLabel#evidenceTracked {{ color: {TRACKED}; font-weight: 600; }}
QLabel#evidenceInferred {{ color: {INFERRED}; font-weight: 600; }}
QPushButton, QToolButton {{
    background: {PANEL_ALT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 6px 10px;
}}
QPushButton:hover, QToolButton:hover {{
    background: #30353e;
    border-color: #525965;
}}
QPushButton:pressed, QToolButton:pressed {{ background: #1b1e23; }}
QPushButton:disabled, QToolButton:disabled {{
    color: #666c75;
    background: #1b1d21;
    border-color: #292d34;
}}
QPushButton#primary {{
    background: #315d73;
    border-color: #4c86a1;
    color: white;
    font-weight: 600;
}}
QPushButton#primary:hover {{ background: #3a6c84; }}
QPushButton#record {{ color: #f19aa0; }}
QPushButton#danger {{ color: #f19aa0; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: #191b20;
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 5px 7px;
    selection-background-color: #315d73;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {PANEL_ALT};
    border: 1px solid {BORDER};
    selection-background-color: #315d73;
}}
QCheckBox, QRadioButton {{ spacing: 6px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; }}
QProgressBar {{
    background: #15171a;
    border: 1px solid {BORDER};
    border-radius: 4px;
    text-align: center;
    color: #cbd0d8;
}}
QProgressBar::chunk {{ background: {SUCCESS}; border-radius: 3px; }}
QTableWidget, QTableView, QTreeView {{
    background: #191b20;
    alternate-background-color: #1e2126;
    border: 1px solid {BORDER};
    border-radius: 5px;
    gridline-color: #2d3138;
    selection-background-color: #315366;
    selection-color: white;
}}
QHeaderView::section {{
    background: {PANEL_ALT};
    color: #cdd2da;
    border: 0;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 6px;
    font-weight: 600;
}}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 5px; }}
QTabBar::tab {{
    background: #1d2025;
    border: 1px solid {BORDER};
    border-bottom: 0;
    padding: 7px 13px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{ background: {PANEL_ALT}; color: white; }}
QSplitter::handle {{ background: #2c3037; }}
QSplitter::handle:horizontal {{ width: 2px; }}
QSplitter::handle:vertical {{ height: 2px; }}
QScrollBar:vertical {{ background: #191b20; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: #191b20; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: #404650; min-height: 24px; min-width: 24px; border-radius: 4px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QMenuBar {{ background: #1d2025; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: #315366; }}
QMenu {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; }}
QStatusBar {{ background: #1d2025; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QToolTip {{
    background: #2a2e35;
    color: {TEXT};
    border: 1px solid #4b525d;
    padding: 4px;
}}
"""


__all__ = [
    "ACCENT",
    "BACKGROUND",
    "BORDER",
    "DANGER",
    "DARK_STYLESHEET",
    "INFERRED",
    "MEASURED",
    "MUTED",
    "PANEL",
    "SUCCESS",
    "TEXT",
    "TRACKED",
]
