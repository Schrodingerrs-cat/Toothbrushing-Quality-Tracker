"""Application-wide light-theme stylesheet.

Applied at QApplication level in run.py so QMessageBox, QFileDialog and
other system dialogs inherit it — without that, Qt picks up the system
colour scheme and the "session complete" pop-up renders white-on-white
or black-on-black depending on the host theme.
"""

APP_QSS = """
* {
    font-family: -apple-system, "Segoe UI", "Helvetica Neue", "Inter",
                  Arial, sans-serif;
}

QMainWindow, QDialog, QWidget {
    background: #f5f5f7;
    color: #1a1a1a;
}

QLabel {
    color: #1a1a1a;
    background: transparent;
}

QPushButton {
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #cfcfcf;
    border-radius: 6px;
    padding: 8px 18px;
    font-size: 13px;
}
QPushButton:hover {
    background: #f3f7ff;
    border-color: #2d6cdf;
}
QPushButton:pressed {
    background: #e8eefb;
}
QPushButton:disabled {
    background: #f5f5f5;
    color: #b0b0b0;
    border-color: #e6e6e6;
}

QLineEdit {
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #cfcfcf;
    border-radius: 4px;
    padding: 6px 8px;
    font-size: 14px;
    selection-background-color: #b8d3ff;
}
QLineEdit:focus {
    border-color: #2d6cdf;
}

QCheckBox {
    color: #1a1a1a;
    font-size: 13px;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #b0b0b0;
    border-radius: 3px;
    background: #ffffff;
}
QCheckBox::indicator:hover {
    border-color: #2d6cdf;
}
QCheckBox::indicator:checked {
    background: #2d6cdf;
    border-color: #2d6cdf;
    image: none;
}

QComboBox {
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #cfcfcf;
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 13px;
}
QComboBox:hover {
    border-color: #2d6cdf;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background: #ffffff;
    color: #1a1a1a;
    border: 1px solid #cfcfcf;
    selection-background-color: #2d6cdf;
    selection-color: #ffffff;
    outline: none;
}

/* Make sure the system pop-ups are readable too. */
QMessageBox {
    background: #ffffff;
}
QMessageBox QLabel {
    color: #1a1a1a;
    font-size: 14px;
    min-width: 360px;
}
QMessageBox QPushButton {
    min-width: 90px;
    padding: 8px 16px;
}
"""


# Primary action button — used for "Continue" / "Finish session" buttons
# that should be visually loud. Apply per-widget.
PRIMARY_BUTTON_QSS = (
    "QPushButton { font-size: 14px; font-weight: 600; "
    "  padding: 10px 22px; background: #2d6cdf; color: white; "
    "  border: 1px solid #2860c5; border-radius: 6px; } "
    "QPushButton:hover { background: #3a7cf0; border-color: #2d6cdf; } "
    "QPushButton:pressed { background: #2860c5; } "
    "QPushButton:disabled { background: #d8dfeb; color: #ffffff; "
    "  border-color: #d8dfeb; }"
)

SECONDARY_BUTTON_QSS = (
    "QPushButton { padding: 10px 18px; background: #ffffff; "
    "color: #555; border: 1px solid #cfcfcf; border-radius: 6px; } "
    "QPushButton:hover { background: #f5f5f5; border-color: #888; }"
)

SUBTLE_BUTTON_QSS = (
    "QPushButton { font-size: 13px; padding: 8px 16px; "
    "background: #ffffff; color: #555; border: 1px solid #cfcfcf; "
    "border-radius: 6px; } "
    "QPushButton:hover { background: #fff4f4; color: #c53030; "
    "  border-color: #c53030; }"
)

# Danger / stop action — outlined red so the eye lands on it without
# competing with the bright blue PRIMARY action. Used for "End this
# quadrant" during a brushing window.
DANGER_BUTTON_QSS = (
    "QPushButton { font-size: 14px; font-weight: 600; "
    "  padding: 10px 22px; background: #ffffff; color: #c53030; "
    "  border: 2px solid #c53030; border-radius: 6px; } "
    "QPushButton:hover { background: #fff4f4; } "
    "QPushButton:pressed { background: #ffe4e4; }"
)
