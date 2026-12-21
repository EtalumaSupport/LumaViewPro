# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window's plugins: which the session loaded by the start's end, and whether engineering mode is on.

Run from an installation's root (``qt.testing.make_installation``), with no
PYTHONPATH, its window flags after the module:

    python -m qt.tests.plugins_drive [--no-engineering] [--run-at-close | --question-at-close | --stop-sign]

It starts the real host (``lumaviewpro_qt.main``) on the simulator and,
once the start has finished, reads the session's plugin health and
engineering mode, then closes the window. It prints, on one line after
the mark, the window's exit code, what it read and the window's warnings.
A plugin the test installed in the installation's root reports whether its
panel's builder was called (``MOUNT_PLUGIN``). The window's left sections
are read by their titles, with its docks and whether it has a Window menu. With
``--run-at-close`` it starts the panel plugin's held run (``PANEL_PLUGIN``)
before it closes the window, and records the close's progress lines
(``CLOSE_PROGRESS``) and what the run's stop was told. With
``--question-at-close`` it starts the panel plugin's asking run, asks for
the close while the run's question is on the screen, confirms it, and
records which box was on top and how the run ended. With ``--stop-sign``
it starts the held run, presses the window's stop sign once it is lit, and
records how the run ended and what its stop was told, then closes.
"""

from __future__ import annotations

import json
import logging
import sys

import lumaviewpro_qt
from qt.testing import start_host_here

REPORT_MARK = 'PLUGINS_DRIVE_REPORT '
# The module of the plugin ``test_qt_host.py`` installs, which registers a panel.
MOUNT_PLUGIN = 'qt_test_mount_plugin'
# The module of the plugin that registers a described panel with a held run.
PANEL_PLUGIN = 'qt_test_panel_plugin'
RUN_AT_CLOSE = '--run-at-close'
QUESTION_AT_CLOSE = '--question-at-close'
STOP_SIGN = '--stop-sign'

_report: dict = {}
_warnings: list[str] = []
_held: dict = {}


class _Warnings(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _warnings.append(record.getMessage())


def _drive(host, arguments) -> None:
    def when_started(session) -> None:
        health = session.plugin_health
        _report['asked'] = health is not None
        if health is not None:
            _report['loaded'] = sorted(
                {status.name for space in health.namespaces for status in space.loaded}
            )
            _report['not_loaded'] = [repr(each) for each in health.not_loaded]
        _report['engineering_mode'] = session.engineering_mode
        from PySide6.QtWidgets import QDockWidget

        window = host.window
        sections = window._left
        _report['sections'] = [sections.itemText(i) for i in range(sections.count())]
        _report['docks'] = len(window.findChildren(QDockWidget))
        _report['window_menu'] = 'Window' in [a.text() for a in window.menuBar().actions()]
        if RUN_AT_CLOSE in arguments:
            _close_with_a_run(host, session)
        elif QUESTION_AT_CLOSE in arguments:
            _close_over_a_runs_question(host, session)
        elif STOP_SIGN in arguments:
            _stop_sign_with_a_run(host, session)
        else:
            host.request_close(confirmed=True)

    host.run_when_started(when_started)


def _close_with_a_run(host, session) -> None:
    """Start the panel's held run, then close the window, recording the close's progress."""
    from _lumascope.modules import gui_logger
    from qt.tests.host_drive import Steps

    plugin = sys.modules[PANEL_PLUGIN]
    session.plugins.panels.start_run(PANEL_PLUGIN, 'hold', {})
    if not plugin.started.wait(30):
        raise RuntimeError('the held run never started')
    real_display = gui_logger.display
    progress: list[str] = []
    _report['close_progress'] = progress

    # A stand-in by design: the record is the subject, as gui_logger's is the product.
    def display(name, value, *args, stage=None, **kwargs):
        if name == 'CLOSE_PROGRESS':
            progress.append(str(stage))
        return real_display(name, value, *args, stage=stage, **kwargs)

    gui_logger.display = display
    host.request_close()

    # With the run live the close asks first; confirmed as a person confirms it.
    def confirm() -> None:
        from PySide6.QtWidgets import QMessageBox

        (question,) = [
            box
            for box in host.window.findChildren(QMessageBox)
            if box.isVisible() and box.text() == 'Confirm Exit'
        ]
        _report['exit_question'] = question.informativeText()
        next(b for b in question.buttons() if b.text() == 'Confirm Exit').click()

    Steps(host, _report).later(confirm)


def _close_over_a_runs_question(host, session) -> None:
    """Ask for the close while the panel's asking run waits on its question, and confirm the exit question over it."""
    from PySide6.QtWidgets import QMessageBox

    from qt import modality
    from qt.tests.host_drive import Steps

    steps = Steps(host, _report)
    _held['session'] = session

    def close_and_confirm(asked: bool) -> None:
        _report['question_shown'] = asked
        host.request_close()
        top = modality.held_by()
        _report['on_top'] = top.text()
        next(b for b in top.buttons() if b.text() == 'Confirm Exit').click()

    def question_is_up() -> bool:
        return any(
            box.isVisible() and box.informativeText() == 'Go on?'
            for box in host.window.findChildren(QMessageBox)
        )

    session.plugins.panels.start_run(PANEL_PLUGIN, 'ask', {})
    steps.wait(question_is_up, close_and_confirm, 30)


def _stop_sign_with_a_run(host, session) -> None:
    """Start the panel's held run, press the window's stop sign once it is lit, and record how the run ended."""
    from qt.panels.capture import StopSign
    from qt.tests.host_drive import Steps

    plugin = sys.modules[PANEL_PLUGIN]
    steps = Steps(host, _report)
    panels = session.plugins.panels
    panels.start_run(PANEL_PLUGIN, 'hold', {})
    if not plugin.started.wait(30):
        raise RuntimeError('the held run never started')
    sign = host.window.findChild(StopSign)

    def ended(met: bool) -> None:
        end = panels.panel_state(PANEL_PLUGIN).last_end
        _report['run_end'] = None if end is None else end.value
        # The confirmed close, asking nothing: a run the press left going
        # would hold a close question nobody answers.
        host._close(host.session)

    def press(lit: bool) -> None:
        _report['stop_sign_lit'] = lit
        sign.click()
        steps.wait(lambda: panels.panel_state(PANEL_PLUGIN).last_end is not None, ended, 30)

    steps.wait(sign.isEnabled, press)


if __name__ == '__main__':
    logging.getLogger('LVP.qt.host').addHandler(_Warnings(logging.WARNING))
    flags = [
        flag for flag in sys.argv[1:] if flag not in (RUN_AT_CLOSE, QUESTION_AT_CLOSE, STOP_SIGN)
    ]
    lumaviewpro_qt._finish_automatically = lambda host, _arguments: _drive(host, sys.argv[1:])
    code = start_host_here(['--simulate', '--quit-after=0', *flags], background=True)
    plugin = sys.modules.get(MOUNT_PLUGIN)
    if plugin is not None:
        _report['mount_built'] = plugin.built
    panel_plugin = sys.modules.get(PANEL_PLUGIN)
    if panel_plugin is not None:
        _report['stop_told'] = panel_plugin.stop_told
        _report['answers'] = panel_plugin.answers
    if 'session' in _held:
        end = _held['session'].plugins.panels.panel_state(PANEL_PLUGIN).last_end
        _report['run_end'] = None if end is None else end.value
    print(REPORT_MARK + json.dumps({'exit': code, 'warnings': _warnings, **_report}))
    sys.exit(0)
