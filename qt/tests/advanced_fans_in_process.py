# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The fans in Advanced Settings over a simulated 5.0 motor board: what the board states is shown, and a person's change sets it.

Each fan the unit has is a row, watched while the dialog is open and not
after it closes; a pick or a release sets the fan and the row shows the
board's answer; a control in the person's hand is not moved by a read; a
board that stops answering leaves dashes and is reported once.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(microscope='LS850', prefix='lvp_qt_fans_')
testing.enter(_INSTALLATION)

import contextlib  # noqa: E402

import pytest  # noqa: E402
import shiboken6  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from qt.tests.in_process import drain_redraws, pump_for, pump_until  # noqa: E402

_ONE_FAN = {'HiLo': 'none', 'PWM': 100}


@pytest.fixture(scope='module', autouse=True)
def _the_installation_goes_with_the_module():
    yield
    _INSTALLATION.remove()


@contextlib.contextmanager
def _dialog(*, motor_fan=None, firmware='5.0'):
    """The application, a session whose unit has ``motor_fan`` (None: both fans), and the dialog over it, not yet shown."""
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside
    from qt.dispatch import install_ui_dispatcher
    from qt.panels.settings_advanced import AdvancedSettingsDialog

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    settings = ScopeSession.load_user_settings(_INSTALLATION.root)
    settings['simulator_tier'] = 'firmware'
    settings['simulator_firmware'] = firmware
    settings['motion']['fan'] = {'on_off': None, 'pwm_pct': None}
    session = ScopeSession.create(
        settings,
        _INSTALLATION.root,
        simulate=True,
        simulated_scope=SimulatedScope(motor_fan=motor_fan),
    )
    install_ui_dispatcher()
    parent = QWidget()
    dialog = AdvancedSettingsDialog(
        session, ServedBeside(lambda session: session.shutdown()), parent
    )
    try:
        yield app, session, dialog
    finally:
        dialog.close()
        drain_redraws(app)
        shiboken6.delete(parent)
        session.shutdown()
        ScopeSession.set_ui_dispatcher(None)


def _reads(session, monkeypatch) -> list:
    """Each answer the board gives to a read of its fans from here on."""
    motion = session.scope.motion
    real = motion.read_fans
    answers = []

    def read_fans():
        answers.append(real())
        return answers[-1]

    monkeypatch.setattr(motion, 'read_fans', read_fans)
    return answers


def test_each_fan_is_shown_as_the_board_states_it_and_set_from_its_row(monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    with _dialog() as (app, session, dialog):
        reads = _reads(session, monkeypatch)
        fans = dialog._fans
        dialog.show()
        pump_until(app, lambda: fans.on_off.currentText() == 'High')
        assert (fans.pwm_slider.value(), fans.pwm_value.text()) == (100, '100')
        assert fans.tachometer.text() == 'No pulses', 'two fans on one line: never a speed'
        assert all(w.isVisibleTo(dialog) for w in (fans.on_off, fans.pwm, fans.tachometer))

        # Read again with nobody asking.
        seen = len(reads)
        pump_until(app, lambda: len(reads) >= seen + 2)

        fans.on_off.setCurrentIndex(fans.on_off.findText('Low'))
        fans.on_off.activated.emit(fans.on_off.currentIndex())
        QTest.keyClick(fans.pwm_slider, Qt.Key.Key_PageDown)
        asked = fans.pwm_slider.value()
        assert asked < 100
        pump_until(
            app, lambda: session.setting('motion.fan') == {'on_off': 'low', 'pwm_pct': asked}
        )
        seen = len(reads)
        pump_until(app, lambda: len(reads) >= seen + 2)
        assert (fans.on_off.currentText(), fans.pwm_value.text()) == ('Low', str(asked))

        # Another client's change is shown, but not on a slider in the person's hand.
        fans.pwm_slider.setSliderDown(True)
        session.scope.motion.set_pwm_fan_pct(20)
        pump_until(app, lambda: reads[-1].pwm_fan_pct == 20)
        pump_for(app, 0.2)
        assert fans.pwm_slider.value() == asked
        fans.pwm_slider.setSliderDown(False)
        pump_until(app, lambda: fans.pwm_slider.value() == 20)

        dialog.close()
        pump_for(app, 0.2)
        seen = len(reads)
        pump_for(app, 2.5)
        assert len(reads) == seen, 'nothing is read once the dialog is closed'

        dialog.show()
        pump_until(app, lambda: len(reads) >= seen + 2)


def test_a_board_that_stops_answering_leaves_dashes_and_is_reported_once():
    from _lumascope.modules.scope_parts import Board

    with _dialog() as (app, session, dialog):
        outcomes = []
        session.add_outcome_listener(outcomes.append)
        fans = dialog._fans
        dialog.show()
        pump_until(app, lambda: fans.on_off.currentText() == 'High')

        session.scope.simulation.unplug(Board.MOTOR)
        pump_until(app, lambda: fans.tachometer.text() == '--')
        pump_for(app, 1.5)
        assert (fans.on_off.currentIndex(), fans.pwm_value.text()) == (-1, '--')
        shown = [o for o in outcomes if o.reason == 'board_port_failed' and o.shown]
        assert len(shown) == 1, outcomes


def test_only_a_fitted_fan_has_a_row_and_one_fan_alone_has_a_speed():
    with _dialog(motor_fan=_ONE_FAN) as (app, _session, dialog):
        fans = dialog._fans
        dialog.show()
        pump_until(app, lambda: fans.tachometer.text() == '0 rpm')
        assert not fans.on_off.isVisibleTo(dialog)
        assert fans.pwm.isVisibleTo(dialog)


def test_a_board_that_drives_no_fan_has_no_row_and_nothing_is_asked_of_it():
    with _dialog(firmware='field') as (app, session, dialog):
        outcomes = []
        session.add_outcome_listener(outcomes.append)
        dialog.show()
        pump_for(app, 0.5)
        fans = dialog._fans
        assert not any(w.isVisibleTo(dialog) for w in (fans.on_off, fans.pwm, fans.tachometer))
        assert outcomes == []
