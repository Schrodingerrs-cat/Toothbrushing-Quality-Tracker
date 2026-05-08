"""Brief consent attestation + participant ID + clear instructions.

One screen, one click. The detailed information sheet is handed to the
participant on paper before they sit down — this dialog only captures
the click-through attestation, the participant ID, and the eye-blur
preference, and sets expectations for what the next ~90 seconds look
like.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QVBoxLayout,
)

from .theme import PRIMARY_BUTTON_QSS, SECONDARY_BUTTON_QSS


CONSENT_TEXT = (
    "By continuing, you consent to providing data for multi-modal "
    "toothbrush data collection."
)

INSTRUCTIONS_HTML = """
<div style="font-size:14px; color:#1a1a1a; line-height:1.6;">
  <p style="font-size:15px; font-weight:600; color:#1a1a1a; margin:0 0 6px 0;">
    What happens next
  </p>
  <ol style="margin:0 0 14px 18px; padding:0;">
    <li>Quick check that the camera, microphone, and IMU are working.</li>
    <li>Pick a quadrant of your mouth on the screen and brush it for ~20 seconds.</li>
    <li>Repeat for the other three quadrants &mdash; <i>you control the pacing</i>.</li>
  </ol>

  <p style="font-size:15px; font-weight:600; color:#1a1a1a; margin:0 0 6px 0;">
    While brushing
  </p>
  <ul style="margin:0 0 0 18px; padding:0;">
    <li>Hold the IMU-equipped toothbrush in your usual hand.</li>
    <li>Stay roughly centred in the camera frame so the hand pipeline can see you.</li>
    <li>Brush normally &mdash; no special technique needed.</li>
  </ul>
</div>
"""


@dataclass
class ConsentResult:
    participant_id: str
    eye_blur: bool
    consent_text: str


class ConsentDialog(QDialog):
    def __init__(self, eye_blur_default: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Toothbrushing Data Collection")
        self.setMinimumSize(580, 520)
        self._result: Optional[ConsentResult] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 28, 28, 24)
        layout.setSpacing(16)

        title = QLabel("Toothbrushing Data Collection")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #1a1a1a;")
        layout.addWidget(title)

        consent = QLabel(CONSENT_TEXT)
        consent.setWordWrap(True)
        consent.setStyleSheet("font-size: 14px; color: #444444;")
        layout.addWidget(consent)

        instructions = QLabel(INSTRUCTIONS_HTML)
        instructions.setTextFormat(Qt.RichText)
        instructions.setWordWrap(True)
        instructions.setStyleSheet(
            "background: #ffffff; border: 1px solid #dcdcdc; "
            "border-radius: 8px; padding: 14px;"
        )
        layout.addWidget(instructions)

        layout.addStretch(1)

        # Participant ID
        pid_row = QHBoxLayout()
        pid_label = QLabel("Participant ID:")
        pid_label.setStyleSheet("font-size: 14px; color: #1a1a1a;")
        pid_row.addWidget(pid_label)
        self._pid = QLineEdit()
        self._pid.setPlaceholderText("e.g. P01")
        pid_row.addWidget(self._pid, stretch=1)
        layout.addLayout(pid_row)

        self._blur = QCheckBox("Blur eyes in recorded video (recommended)")
        self._blur.setChecked(eye_blur_default)
        layout.addWidget(self._blur)

        # Accept / cancel
        buttons = QDialogButtonBox()
        self._accept_btn = buttons.addButton(
            "I consent — Continue", QDialogButtonBox.AcceptRole
        )
        self._accept_btn.setStyleSheet(PRIMARY_BUTTON_QSS)
        cancel_btn = buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        cancel_btn.setStyleSheet(SECONDARY_BUTTON_QSS)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons, alignment=Qt.AlignRight)

        # Continue gates on a non-empty participant ID
        self._accept_btn.setEnabled(False)
        self._pid.textChanged.connect(
            lambda t: self._accept_btn.setEnabled(bool(t.strip()))
        )

    def _on_accept(self) -> None:
        self._result = ConsentResult(
            participant_id=self._pid.text().strip(),
            eye_blur=self._blur.isChecked(),
            consent_text=CONSENT_TEXT,
        )
        self.accept()

    def result_payload(self) -> Optional[ConsentResult]:
        return self._result
