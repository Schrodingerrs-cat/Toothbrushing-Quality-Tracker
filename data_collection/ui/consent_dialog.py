"""Consent + participant-info dialog. Must be accepted before recording.

Returns the participant ID (string) and an `eye_blur` bool. Cancel/close
returns None — the caller should exit cleanly when that happens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit,
    QTextEdit, QVBoxLayout,
)


CONSENT_TEXT = """\
You are participating in a multimodal toothbrushing data-collection
session for a research prototype.

What we will record while you brush:
  • Video of you brushing (USB camera in front of you)
  • Audio (USB microphone)
  • Wrist motion (wearable IMU on your dominant wrist)
  • Hand-pose angles, computed from the camera

What is stored on disk:
  • A folder per session, identified by the participant ID below
  • No name, age, or contact details are recorded by this software
  • If you tick "Blur eyes in video", eyes are blurred BEFORE the
    video is written. There is no raw, unblurred copy.

Instructions during the session:
  1. Use ONLY the provided camera, microphone, and IMU.
  2. Make sure all three devices show a green "Connected" indicator
     before you press Start.
  3. Follow the on-screen brushing prompts. Each region lasts about
     ten seconds.
  4. Stay in the camera view for the full session.
  5. After the session ends, place the IMU back on its charger.

You may stop the session at any time by pressing Stop. Recorded data
will be retained unless you ask the researcher to delete it.
"""


@dataclass
class ConsentResult:
    participant_id: str
    eye_blur: bool
    consent_text: str


class ConsentDialog(QDialog):
    def __init__(self, eye_blur_default: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Consent and participant info")
        self.setMinimumSize(640, 560)
        self._result: Optional[ConsentResult] = None

        layout = QVBoxLayout(self)

        title = QLabel("Please read the consent text below before continuing.")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        body = QTextEdit()
        body.setReadOnly(True)
        body.setPlainText(CONSENT_TEXT)
        layout.addWidget(body, stretch=1)

        # Participant ID
        pid_row = QHBoxLayout()
        pid_row.addWidget(QLabel("Participant ID:"))
        self._pid = QLineEdit()
        self._pid.setPlaceholderText("e.g. P01")
        pid_row.addWidget(self._pid, stretch=1)
        layout.addLayout(pid_row)

        # Eye blur toggle
        self._blur = QCheckBox("Blur eyes in recorded video (recommended)")
        self._blur.setChecked(eye_blur_default)
        layout.addWidget(self._blur)

        # Accept / cancel
        buttons = QDialogButtonBox()
        self._accept_btn = buttons.addButton("I consent — continue",
                                             QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Disable Continue until a participant ID is entered.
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
