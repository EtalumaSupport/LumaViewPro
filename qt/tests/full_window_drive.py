# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The whole Qt window on the simulator, every panel worked through its widgets as a person would.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH, on the native platform:

    python -m qt.tests.full_window_drive <shots_dir> <report.json> [idle_s]

It starts the real host (``lumaviewpro_qt.main``) and, once the start has
finished, walks a script on the UI thread: light the LED, pick channels and
set BF to acquire; jog XY and Z; take a still, a recording and an autofocus;
acquire a z-stack; z-project it and count it; add two protocol steps and run
one scan; open Advanced Settings and toggle the crosshair. It saves a picture
of every tab, keeps the live image up for ``idle_s`` more seconds, writes the
outcomes the session reported and the live view's figures, and closes the
window as a person would.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import lumaviewpro_qt
from qt.testing import start_host_here

SHOTS = pathlib.Path(sys.argv[1])
REPORT = pathlib.Path(sys.argv[2])
IDLE_S = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0


def _scenario(host, report: dict):
    from PySide6.QtWidgets import QApplication, QDialog, QPushButton

    window = host.window
    session = host.session
    panels = {panel.title: panel for panel in window.panels}
    report['panels'] = list(panels)
    report['steps'] = []

    def note(step: str, **facts) -> None:
        report['steps'].append({'step': step, 't': round(time.monotonic() - started, 1), **facts})

    def shot(name: str, title: str | None = None) -> None:
        if title is not None:
            window.select_panel(title)
            QApplication.processEvents()
        window.grab().save(str(SHOTS / f'full_{name}.png'))

    def press(panel, text: str) -> None:
        next(b for b in panel.findChildren(QPushButton) if b.text() == text).click()

    def idle() -> bool:
        return not session.controls_lock.run_lockout and not session.live_work.work

    started = time.monotonic()

    # ---- Image Settings ----
    illumination = panels['Image Settings']
    window.select_panel('Image Settings')
    illumination._led.click()
    yield 1.5
    note('led', lit=session.shown_channel.lit, checked=illumination._led.isChecked())
    shot('image_settings', 'Image Settings')
    image_button = next(b for b in illumination._acquire.buttons() if b.text() == 'Image')
    image_button.click()
    yield 1.0
    note('bf_acquire_image', stored=str(session.channel_settings('BF').acquire))
    channel_buttons = {b.text(): b for b in illumination._channel_buttons.buttons()}
    report['channel_buttons'] = list(channel_buttons)
    fluorescent = next(b for text, b in channel_buttons.items() if '488' in text)
    fluorescent.click()
    yield 2.0
    note('show_488', shown=session.shown_channel.channel)
    shot('image_settings_488', 'Image Settings')
    next(b for text, b in channel_buttons.items() if 'Bright' in text).click()
    yield 1.5
    if not session.shown_channel.lit:
        illumination._led.click()
        yield 1.0
    note('back_to_bf', shown=session.shown_channel.channel, lit=session.shown_channel.lit)

    # ---- Motion ----
    motion = panels['Objective Control']
    window.select_panel('Objective Control')
    x_before = session.scope.motion.target_positions.get('X')
    motion._xy_jog_buttons[('X', 1, False)].click()
    yield 1.5
    motion._z_jog_buttons[(1, True)].click()
    yield 1.5
    note(
        'jogs',
        x_moved_um=round(session.scope.motion.target_positions.get('X') - x_before, 2),
    )
    shot('motion', 'Motion')

    # ---- Capture ----
    capture = panels['Capture']
    capture._capture.click()
    yield 1.0
    shot('capture_still', 'Capture')
    yield (idle, 30)
    note('still', last_save_folder=str(session.last_save_folder))
    capture._record.click()
    yield 3.0
    note(
        'recording',
        recording=session.manual_recording.is_recording,
        checked=capture._record.isChecked(),
    )
    capture._record.click()
    yield (lambda: not session.manual_recording.is_recording and idle(), 30)
    note('recording_stopped', checked=capture._record.isChecked())
    motion._focus_buttons[0].click()
    yield 1.0
    note('autofocus_running', button=motion._focus_buttons[0].text())
    yield (
        lambda: (
            idle()
            and motion._focus_buttons[0].isEnabled()
            and not motion._focus_buttons[0].isChecked()
        ),
        180,
    )
    note('autofocus_done', button=motion._focus_buttons[0].text())

    # ---- Objective Control's z-stack first, for the post-processing panels ----
    zstack = motion.zstack
    for box, text in ((zstack.step_size, '10'), (zstack.range, '20')):
        box.committed.emit(text)
    yield 1.0
    zstack.acquire.click()
    yield 1.0
    note('zstack_running', button=zstack.acquire.text())
    yield (lambda: idle() and not zstack.acquire.isChecked(), 180)
    note('zstack_done', last_save_folder=str(session.last_save_folder))

    # ---- Post-processing ----
    post = panels['Post Processing']
    window.select_panel('Post Processing')
    from PySide6.QtWidgets import QFileDialog

    # a stand-in by design: the native folder dialog, which no drive can press;
    # each build's question is answered with the folder the z-stack landed in.
    QFileDialog.getExistingDirectory = lambda parent, title, start: str(session.last_save_folder)
    folder = str(session.last_save_folder)
    from qt.tests.in_process import requests_answered
    from qt.tests.progress_popup_watch import PopupWatch

    popup = PopupWatch(lambda: press(post, 'Z-Project Folder...'))
    yield (popup.sample, 120)
    note('zproject', popup=popup.seen(), folder=folder)
    shot('post_processing', 'Post Processing')

    # ---- Object Analysis ----
    counting = panels['Post Processing'].object_analysis
    window.select_panel('Post Processing')
    # Set as a person lets go of it: the slider's write signal.
    counting._threshold.setValue(35)
    counting._threshold.set_by_hand.emit()
    popup = PopupWatch(lambda: press(counting, 'Apply Method to Folder'))
    yield (popup.sample, 120)
    note('count', popup=popup.seen())
    shot('object_analysis')

    # ---- Protocol: two steps, one scan ----
    protocol = panels['Protocol']
    window.select_panel('Protocol')
    answered = requests_answered()
    for _ in range(2):
        protocol.add_button.click()
        yield (lambda: answered() and idle(), 30)
        yield 1.0
    note('steps_added', steps=protocol.protocol.num_steps)
    protocol.runs._buttons['scan'].click()
    yield 2.0
    note('scan_running', button=protocol.runs._buttons['scan'].text())
    shot('protocol_running', 'Protocol')
    yield (lambda: idle() and answered(), 180)
    yield 1.0
    note('scan_done', button=protocol.runs._buttons['scan'].text())
    shot('protocol', 'Protocol')

    # ---- Settings ----
    settings = panels['Microscope Settings']
    window.select_panel('Microscope Settings')
    settings._crosshairs.click()
    yield 1.0
    note('crosshairs', checked=settings._crosshairs.isChecked())
    shot('settings', 'Settings')
    settings._advanced_button.click()
    yield 1.0
    dialogs = [
        w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()
    ]
    note('advanced', dialogs=[d.windowTitle() for d in dialogs])
    for dialog in dialogs:
        dialog.grab().save(str(SHOTS / 'full_settings_advanced.png'))
        dialog.close()
    settings._crosshairs.click()
    yield 0.5

    # ---- Session ----
    shot('session', 'Session')

    # ---- The live image kept up ----
    window.select_panel('Image Settings')
    yield IDLE_S
    shot('end', 'Image Settings')
    window.live_view.grabFramebuffer().save(str(SHOTS / 'full_end_live.png'))
    stats = window.live_view.stats()
    report['live'] = {
        'camera_fps': session.scope.imaging.delivered_rate.frame_rate_fps,
        'display_fps': stats.display_fps,
        'frames_heard': stats.frames_heard,
        'frames_drawn': stats.frames_drawn,
        'arrival_to_swap_ms': stats.arrival_to_swap_ms,
        'paint_ms': stats.paint_ms,
    }
    report['seconds'] = round(time.monotonic() - started, 1)
    report['finished'] = True


def _drive(host, arguments) -> None:
    from PySide6.QtCore import QTimer

    report: dict = {'outcomes': [], 'finished': False}

    def write_and_close() -> None:
        """Close as a person would: the close asks first when work is running or the protocol is unsaved
        (the script leaves its two steps unsaved), and the person answers Don't Save; what it asked is reported."""
        from PySide6.QtWidgets import QMessageBox

        host.request_close()
        # The box is on screen once the close returns; no events are pumped
        # while it is up (``close_question_drive``).
        shown = [
            box
            for box in host.window.findChildren(QMessageBox)
            if box.isVisible() and box.text() == 'Confirm Exit'
        ]
        report['close_asked'] = [box.informativeText() for box in shown]
        REPORT.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
        for box in shown:
            next(b for b in box.buttons() if b.text() == "Don't Save").click()

    def when_started(session) -> None:
        session.add_outcome_listener(
            lambda n: report['outcomes'].append(
                {'kind': str(n.kind), 'title': n.title, 'message': n.detail}
            )
        )
        steps = _scenario(host, report)
        # A step that raises reaches the loop's handler and ends the script:
        # the deadline still writes what was seen and closes the window.
        QTimer.singleShot(int((IDLE_S + 900) * 1000), write_and_close)

        def advance() -> None:
            step = next(steps, None)
            if step is None:
                write_and_close()
            elif isinstance(step, tuple):
                done, timeout_s = step
                deadline = time.monotonic() + timeout_s

                def poll() -> None:
                    if done() or time.monotonic() > deadline:
                        report.setdefault('waits', []).append(
                            {
                                'met': done(),
                                'after': report['steps'][-1]['step'] if report['steps'] else None,
                            }
                        )
                        advance()
                    else:
                        QTimer.singleShot(100, poll)

                poll()
            else:
                QTimer.singleShot(int(step * 1000), advance)

        advance()

    host.run_when_started(when_started)


if __name__ == '__main__':
    SHOTS.mkdir(parents=True, exist_ok=True)
    lumaviewpro_qt._finish_automatically = _drive
    sys.exit(start_host_here(['--simulate', '--quit-after=0'], background=False))
