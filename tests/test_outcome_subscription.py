# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every outcome no caller waits on reaches any client, from the Session.

Before, the one listener was the GUI's popup bridge, registered on a module
global, and the centre decided whether a post was shown before any listener
heard it: a script or a REST client could reach the outcomes only by
importing past the Session, and a fault muted during an unattended run
reached nobody but the log. Now a client subscribes on the Session (at
``create``, to hear bring-up), hears every outcome with its kind, and reads
``shown`` -- the centre's display decision -- off the record.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import CancelledError
from typing import ClassVar

import pytest

from _lumascope import lvp_logger
from _lumascope.lib.lumascope_error import NoticeLevel
from _lumascope.lvp_logger import OUTCOME_ID_MARK, custom_except_hook
from _lumascope.modules.lumascope_api.illumination import LedReading, LedState
from _lumascope.modules.lumascope_api.simulation import SimulatedScope

from _lumascope.modules.exceptions import (
    CatalogNameRefusedError,
    Notice,
    ProtocolRunRefusedError,
    RefusalCause,
    SettingRefusedError,
)
from _lumascope.modules.notification_center import NotificationCenter, OutcomeKind, notifications
from _lumascope.modules.scope_session import ScopeSession, _scheduler_callback_error
from _lumascope.modules.ui_queue import UiDispatcher
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED2


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        yield s
    finally:
        s.shutdown()


class _PositionNotRecordedError(Notice, Exception):
    title = 'Position Not Recorded'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'probe_position_not_recorded': None}


class _StreamStoppedError(Exception):
    pass


def _listening(session):
    heard = []
    session.add_outcome_listener(heard.append)
    return heard


class TestBringUpIsHeard:
    def test_a_listener_given_to_create_hears_what_the_scope_reports_while_it_is_built(
        self, tmp_path, monkeypatch
    ):
        import _lumascope.modules.lumascope_api as lumascope_api

        real = lumascope_api.Lumascope

        class _ReportsWhileBuilt(real):
            def __init__(self, *args, **kwargs):
                notifications.warning('Hardware', 'Camera not detected', 'no camera')
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(lumascope_api, 'Lumascope', _ReportsWhileBuilt)
        heard = []

        s = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            outcome_listener=heard.append,
        )
        try:
            assert 'Camera not detected' in [n.title for n in heard]
        finally:
            s.shutdown()

    def test_a_factory_that_raises_gives_the_listener_back(self, tmp_path, monkeypatch):
        import _lumascope.modules.lumascope_api as lumascope_api

        def _refuses(*args, **kwargs):
            raise RuntimeError('the scope could not be built')

        monkeypatch.setattr(lumascope_api, 'Lumascope', _refuses)
        heard = []

        with pytest.raises(RuntimeError):
            ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                outcome_listener=heard.append,
            )
        # It heard the raise before it was given back.
        heard.clear()
        notifications.error('Hardware', 'After', 'a post after the failed compose')

        assert heard == [], 'a host composing again would hear every outcome twice'

    def test_shutdown_takes_the_listener_back(self, tmp_path):
        heard = []
        s = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            outcome_listener=heard.append,
        )
        s.shutdown()
        heard.clear()

        notifications.error('Hardware', 'After', 'a post after shutdown')

        assert heard == []


def _create_as_a_window_does(**kwargs):
    """Bring a session up as a customer's window does, through ``start_window_bring_up``; its session or raise.

    The listener given in ``kwargs`` hears on the bring-up thread; the
    raise is read off the operation, as a window reads it on its UI thread.
    """
    # The window has named its UI thread, as start_window_bring_up asks; none is
    # named as the thread whose waits are refused, so this one reads the
    # operation.
    ScopeSession.set_ui_dispatcher(
        UiDispatcher(schedule=lambda func, delay: func(delay), thread=None)
    )
    try:
        brought_up = ScopeSession.start_window_bring_up(**kwargs)
    finally:
        ScopeSession.set_ui_dispatcher(None)
    raised = brought_up.exception()
    return {'raised': raised} if raised is not None else {'session': brought_up.result()}


class TestABringUpRaiseIsReportedOnce:
    """``create`` reports its own raise to its listener before it takes the listener back."""

    def test_a_refused_model_is_heard_once_before_create_raises(self, tmp_path):
        heard = []

        done = _create_as_a_window_does(
            settings=complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            simulated_scope=SimulatedScope(model='LS999'),
            outcome_listener=heard.append,
        )

        raised = done['raised']
        assert isinstance(raised, CatalogNameRefusedError)
        assert raised.reason == 'model_unknown'
        told = [n for n in heard if n.reason == 'model_unknown']
        assert len(told) == 1
        assert told[0].kind == OutcomeKind.REFUSAL
        assert told[0].shown

    def test_a_refused_settings_dict_is_heard_once_before_create_raises(self, tmp_path):
        # Refused while the handed dict is prepared, before anything is built.
        heard = []

        done = _create_as_a_window_does(
            settings=complete_settings(live_folder=str(tmp_path), jpg_quality=500),
            simulate=True,
            outcome_listener=heard.append,
        )

        raised = done['raised']
        assert isinstance(raised, SettingRefusedError)
        assert raised.reason == 'out_of_range'
        told = [n for n in heard if n.reason == 'out_of_range']
        assert len(told) == 1
        assert told[0].kind == OutcomeKind.REFUSAL

    def test_a_raise_already_reported_where_it_happened_is_heard_once(self, tmp_path, monkeypatch):
        # A raise a lane's wait has already reported (``notifications.reported``)
        # reaches create as the same object; its caller's report adds nothing.
        import _lumascope.modules.lumascope_api as lumascope_api

        lost = _StreamStoppedError('the camera stopped')

        def _reported_then_raised(*_args, **_kwargs):
            notifications.report_outcome(lost, solicited=False, category='Camera')
            raise lost

        # a stand-in by design: the simulator has no fault that a lane reports
        # and then raises out of the scope's construction.
        monkeypatch.setattr(lumascope_api, 'Lumascope', _reported_then_raised)
        heard = []

        done = _create_as_a_window_does(
            settings=complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            outcome_listener=heard.append,
        )

        assert done['raised'] is lost
        assert len(heard) == 1
        assert heard[0].kind == OutcomeKind.FAULT

    def test_a_caller_reporting_the_raise_again_adds_nothing(self, tmp_path, caplog):
        heard = []
        done = _create_as_a_window_does(
            settings=complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            simulated_scope=SimulatedScope(model='LS999'),
            outcome_listener=heard.append,
        )
        notifications.add_listener(heard.append)
        try:
            with caplog.at_level(logging.DEBUG):
                caplog.clear()
                notifications.report_outcome(done['raised'], solicited=True, category='Host')
        finally:
            notifications.remove_listener(heard.append)

        assert [n.reason for n in heard] == ['model_unknown']
        assert 'model_unknown' not in caplog.text

    def test_a_cancel_from_on_progress_is_logged_and_never_shown(self, tmp_path, caplog):
        def _cancelled(_percent, _step):
            raise CancelledError()

        heard = []
        with caplog.at_level(logging.INFO, logger='LVP.outcomes'):
            done = _create_as_a_window_does(
                settings=complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                outcome_listener=heard.append,
                on_progress=_cancelled,
            )

        assert isinstance(done['raised'], CancelledError)
        assert [
            r for r in caplog.records if r.name == 'LVP.outcomes' and 'CancelledError' in r.message
        ]
        assert heard == []

    def test_a_keyboard_interrupt_from_on_progress_is_not_reported(self, tmp_path, caplog):
        def _interrupted(_percent, _step):
            raise KeyboardInterrupt()

        heard = []
        with caplog.at_level(logging.DEBUG, logger='LVP.outcomes'):
            done = _create_as_a_window_does(
                settings=complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                outcome_listener=heard.append,
                on_progress=_interrupted,
            )

        assert isinstance(done['raised'], KeyboardInterrupt)
        assert 'KeyboardInterrupt' not in caplog.text
        assert heard == []

    def test_a_reported_raise_reaching_the_crash_hook_is_logged_with_its_traceback_once(
        self, tmp_path, caplog
    ):
        done = _create_as_a_window_does(
            settings=complete_settings(live_folder=str(tmp_path)),
            simulate=True,
            simulated_scope=SimulatedScope(model='LS999'),
        )
        raised = done['raised']

        with caplog.at_level(logging.DEBUG):
            caplog.clear()
            custom_except_hook(type(raised), raised, raised.__traceback__)

        crash = [r for r in caplog.records if 'CRASH' in r.getMessage()]
        assert len(crash) == 1
        assert 'Traceback' not in caplog.text
        assert f'logged as outcome {getattr(raised, OUTCOME_ID_MARK)}' in crash[0].getMessage()

    def test_an_unreported_raise_reaching_the_crash_hook_keeps_its_traceback(self, caplog):
        try:
            raise _StreamStoppedError('never reported')
        except _StreamStoppedError as raised:
            unreported = raised

        with caplog.at_level(logging.DEBUG):
            custom_except_hook(type(unreported), unreported, unreported.__traceback__)

        assert 'Traceback' in caplog.text
        assert 'never reported' in caplog.text

    def test_a_reported_raise_ending_a_thread_is_named_without_a_second_traceback(
        self, tmp_path, caplog, monkeypatch
    ):
        # Qt's bring-up thread, or any thread a host runs create on, that
        # lets the raise go.
        monkeypatch.setattr(threading, 'excepthook', lvp_logger._thread_except_hook)

        def _bring_up():
            ScopeSession.create(
                complete_settings(live_folder=str(tmp_path)),
                simulate=True,
                simulated_scope=SimulatedScope(model='LS999'),
            )

        with caplog.at_level(logging.DEBUG):
            thread = threading.Thread(target=_bring_up, name='bring-up')
            thread.start()
            thread.join()

        crash = [r for r in caplog.records if 'CRASH' in r.getMessage()]
        assert len(crash) == 1
        assert "in thread 'bring-up', logged as outcome" in crash[0].getMessage()
        assert 'Traceback' not in crash[0].getMessage()


class TestWhatASubscriberHears:
    def test_each_kind_arrives_declared(self, session):
        heard = _listening(session)
        refusal = ProtocolRunRefusedError('empty_protocol', 'Add a step first.')

        notifications.report_outcome(refusal, solicited=True, category='Protocol')
        notifications.report_outcome(
            _PositionNotRecordedError('Saved without a well.'), solicited=False, category='Capture'
        )
        notifications.report_outcome(
            _StreamStoppedError('stopped'), solicited=False, category='Camera'
        )
        notifications.warning('Camera', 'Raw', 'posted straight to the centre')

        assert [(n.title, n.kind) for n in heard] == [
            ('No Steps', OutcomeKind.REFUSAL),
            ('Position Not Recorded', OutcomeKind.NOTICE),
            ('Operation failed', OutcomeKind.FAULT),
            ('Raw', OutcomeKind.UNCLASSIFIED),
        ]
        assert heard[0].reason == 'empty_protocol'
        assert all(n.shown for n in heard)

    def test_a_fault_muted_by_an_unattended_run_still_arrives_marked_not_shown(
        self, session, unattended_run
    ):
        heard = _listening(session)

        shown = notifications.error('Camera', 'Camera Not Delivering Frames', 'stalled')

        assert shown is False
        assert [(n.title, n.shown) for n in heard] == [('Camera Not Delivering Frames', False)]

    def test_a_repeat_inside_the_dedup_window_arrives_marked_not_shown(self, session):
        heard = _listening(session)

        notifications.error('Camera', 'Stalled', 'first')
        notifications.error('Camera', 'Stalled', 'second')

        assert [n.shown for n in heard] == [True, False]
        assert heard[0].outcome_id != heard[1].outcome_id

    def test_one_outcome_muted_then_shown_arrives_twice_under_one_id(self, session):
        heard = _listening(session)
        fault = _StreamStoppedError('stopped')

        notifications.open_run_scope(attended=False)
        notifications.report_outcome(fault, solicited=False, category='Camera')
        notifications.close_run_scope()
        notifications.report_outcome(fault, solicited=True, category='Camera')

        assert [n.shown for n in heard] == [False, True]
        assert heard[0].outcome_id == heard[1].outcome_id

    def test_a_fault_whose_type_says_fatal_is_shown_through_the_mute_with_its_remedy(
        self, session, unattended_run
    ):
        from _lumascope.modules.exceptions import Remedy, RunFailedError

        remedy = Remedy('recover_file_writer', 'Discard and unlock', 'Keep waiting')
        # A fault whose type says fatal, given a remedy as every outcome
        # takes one: per instance, on the field the root declares.
        fault = RunFailedError(reason='camera_failure', message='The camera stopped.')
        fault.remedy = remedy

        heard = _listening(session)
        notifications.report_outcome(fault, solicited=False, category='Files')

        assert [(n.kind, n.fatal, n.shown, n.remedy) for n in heard] == [
            (OutcomeKind.FAULT, True, True, remedy)
        ]

    def test_a_removed_listener_hears_nothing_more(self, session):
        heard = _listening(session)
        session.remove_outcome_listener(heard.append)

        notifications.error('Camera', 'After', 'removed')

        assert heard == []


class TestABrokenListenerIsLoud:
    def test_a_raising_subscriber_is_logged_with_its_traceback_and_the_next_is_still_told(
        self, caplog
    ):
        # The centre's own listener guard, on a centre of its own.
        own = NotificationCenter()

        def _broken(n):
            raise ValueError('the subscriber is broken')

        heard = []
        own.add_listener(_broken)
        own.add_listener(heard.append)

        with caplog.at_level(logging.DEBUG, logger='LVP.notifications'):
            own.error('Camera', 'Stalled', 'stalled')

        raised = [r for r in caplog.records if 'listener raised' in r.getMessage()]
        assert [r.levelno for r in raised] == [logging.ERROR]
        assert raised[0].exc_info is not None
        assert [n.title for n in heard] == ['Stalled']

    @pytest.mark.parametrize(
        ('add', 'fire'),
        [
            (
                lambda s, cb: s.scope.motion.add_position_listener(cb),
                lambda s: s.scope.motion._fire_position_listeners('Z'),
            ),
            (
                lambda s, cb: s.scope.illumination.add_led_listener(cb),
                lambda s: s.scope.illumination._fire_led_listeners(
                    LedReading(2, LED2, LedState.LIT, 10.0)
                ),
            ),
            (
                lambda s, cb: s.scope.camera.add_gain_listener(cb),
                lambda s: s.scope.camera._fire_gain_listeners(1.0),
            ),
            (
                lambda s, cb: s.scope.camera.add_exposure_listener(cb),
                lambda s: s.scope.camera._fire_exposure_listeners(1.0),
            ),
        ],
        ids=['position', 'led', 'gain', 'exposure'],
    )
    def test_a_raising_scope_listener_is_reported_once(self, session, add, fire):
        heard = _listening(session)

        def _broken(*args):
            raise ValueError('the listener is broken')

        add(session, _broken)
        heard.clear()
        fire(session)

        faults = [n for n in heard if n.kind is OutcomeKind.FAULT]
        assert len(faults) == 1

    def test_a_raising_scheduled_callback_is_reported_once(self, session):
        heard = _listening(session)

        _scheduler_callback_error(RuntimeError('the health check raised'))

        assert [(n.category, n.kind) for n in heard] == [('Scheduler', OutcomeKind.FAULT)]


class TestTheGuiIsOneSubscriber:
    def test_the_app_gives_its_popup_bridge_to_the_factory_and_registers_nothing_else(self):
        """The bridge registered on the centre as well would show every popup
        twice; not given to the factory, it would show none, bring-up's
        included."""
        import ast

        from tests.ast_seams import find_def, parse_module

        bring_up = find_def('lumaviewpro.py', '_start_bring_up', class_name='LumaViewProApp')
        assert bring_up is not None, 'LumaViewProApp._start_bring_up is gone'
        creates = [
            node
            for node in ast.walk(bring_up)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'start_window_bring_up'
            and ast.unparse(node.func.value) == 'ScopeSession'
        ]
        assert len(creates) == 1, 'the App composes its session through one factory call'
        given = {kw.arg: ast.unparse(kw.value) for kw in creates[0].keywords}
        assert given.get('outcome_listener') == 'notification_popup_bridge'

        registrations = [
            node
            for node in ast.walk(parse_module('lumaviewpro.py'))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ('add_listener', 'add_outcome_listener')
        ]
        assert registrations == [], 'the App registers its popups somewhere besides the factory'
