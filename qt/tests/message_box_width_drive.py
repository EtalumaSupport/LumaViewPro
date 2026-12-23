# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Message boxes headed by ``qt.questions.headed`` on one offscreen screen; prints each box's width as JSON.

Run in a process of its own by ``test_message_box_width.py``, under
``QT_QPA_PLATFORM=offscreen:configfile=<a screen of a given width>``: Qt
reads the screen once a process. For a long body, over a window as wide as
the screen and over none, with and without an icon set after the heading,
and with one button and three, it shows the box and reports its width, where
the body's last pixel column ends within it and the margin to its right edge.
"""

from __future__ import annotations

import json

from PySide6.QtWidgets import QLabel, QMainWindow, QMessageBox

from qt import questions
from qt.testing import window_application

REPORT_MARK = 'MESSAGE_BOX_WIDTH_REPORT '

# A refusal's length: 232 characters, six or seven lines in a box Qt sizes alone.
BODY = (
    'The save location has 1.2 GB free, below the 2 GB a run needs to start. '
    'Please free space on the drive or choose another save location in Microscope Settings, '
    'then start the run again. Nothing was captured and the protocol has not changed.'
)


def main() -> None:
    app = window_application('message_box_width_drive', background=True)
    screen_width = app.primaryScreen().availableGeometry().width()
    window = QMainWindow()
    window.resize(screen_width, 700)
    window.show()
    rows = []
    for over_the_window in (True, False):
        for icon in (False, True):
            for buttons in (1, 3):
                box = questions.headed(
                    QMessageBox(window if over_the_window else None), 'Not Enough Disk Space', BODY
                )
                if icon:
                    box.setIcon(QMessageBox.Icon.Critical)
                for n in range(buttons):
                    box.addButton(f'Choice {n}', QMessageBox.ButtonRole.AcceptRole)
                box.show()
                app.processEvents()
                body = box.findChild(QLabel, 'qt_msgbox_informativelabel')
                rows.append(
                    {
                        'over_the_window': over_the_window,
                        'icon': icon,
                        'buttons': buttons,
                        'window_width': window.width(),
                        'box_width': box.width(),
                        'body_end': body.mapTo(box, body.rect().topLeft()).x() + body.width(),
                        # The body's right margin: the box's own and its layout's. Each
                        # platform puts it in one of them, the Mac in the box (24 px),
                        # Linux in the layout (11 px), the other 0.
                        'right_margin': box.contentsMargins().right()
                        + box.layout().contentsMargins().right(),
                    }
                )
                box.close()
    print(REPORT_MARK + json.dumps({'screen_width': screen_width, 'rows': rows}), flush=True)


if __name__ == '__main__':
    main()
