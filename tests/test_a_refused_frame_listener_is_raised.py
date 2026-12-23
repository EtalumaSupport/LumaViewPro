# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A frame listener registration that raised reaches whoever registered it, as itself.

``add_frame_listener`` used to show a popup and return normally when the
registration raised, so every registrant's own handling was dead: a protocol
video step's unwind never ran, a manual recording started with no frames, and
a plugin was listed as loaded with a handler that never ran. Registering asks
nothing of the camera (a lock and a list append in the driver), so whatever
it raises is our own defect: it leaves as itself, never named the camera's,
and each registrant unwinds before letting it go on.

Beside it, the rest of the listener surface: a handler that raises on every
frame is bounded like a slow one (it logged a traceback per frame, 80 in
2 s on the simulator), a removal is reported once as a notice, and a
removal stops new calls whatever the driver does.
"""

from __future__ import annotations

import logging
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

import _lumascope.modules.lumascope_api.imaging as imaging_mod
import _lumascope.modules.protocol_recording as protocol_recording
from _lumascope.modules import notification_center
from _lumascope.modules.lumascope_api.imaging import (
    HANDLER_BUDGET_MS,
    HANDLER_DROP_K,
    _BudgetedHandler,
)
from _lumascope.modules.notification_center import OutcomeKind, Severity
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.image_mode import RecordingFormat
from tests.test_manual_recording_controller import make_controller
from tests.scope_fakes import bind_settings_like_a_session
from tests.protocol_drives import run_identity
from tests.video_step_drives import video_step_on
from tests.log_capture import records_of


def _refuse(*_a, **_kw):
    # a stand-in by design: our own defect inside the driver's registration,
    # which the simulator has no member to produce, since no driver raises there
    raise RuntimeError('scripted defect')


@pytest.fixture
def sim_scope():
    from tests.scope_fakes import build_scope

    scope = build_scope(simulate=True, sim_model='LS850')
    bind_settings_like_a_session(scope, objective_id='4x Oly')
    yield scope
    scope.imaging.disable_streaming()
    scope.disconnect()


class TestTheRegistrantHearsTheFailure:
    def test_a_registration_that_raised_leaves_as_itself_and_can_be_retried(
        self, sim_scope, centre_posts, monkeypatch
    ):
        def handler(*_a):
            pass

        with monkeypatch.context() as m:
            m.setattr(sim_scope._camera_driver, 'register_frame_callback', _refuse)
            with pytest.raises(RuntimeError, match='scripted defect') as raised:
                sim_scope.imaging.add_frame_listener(handler, name='probe')

        assert raised.value.__cause__ is None, 'our defect, not relabelled as the camera'
        assert centre_posts == [], 'the registrant reports it; the API shows nothing itself'
        assert handler not in sim_scope.imaging._frame_listener_wrappers

        sim_scope.imaging.add_frame_listener(handler, name='probe')
        assert handler in sim_scope.imaging._frame_listener_wrappers

    def test_a_plugin_whose_listener_is_refused_is_not_listed_as_loaded(
        self, sim_scope, monkeypatch
    ):
        from _lumascope.modules.plugins import PluginRegistry, PluginSpec

        registry = PluginRegistry(sim_scope)
        spec = PluginSpec(
            name='refused_plugin',
            version='1.0.0',
            requires_lvp_version='>=4.0.0',
            description='A plugin whose listener the camera refuses.',
        )

        def handler(*_a):
            pass

        with monkeypatch.context() as m:
            m.setattr(sim_scope._camera_driver, 'register_frame_callback', _refuse)
            with pytest.raises(RuntimeError, match='scripted defect'):
                registry.live_processing.register(spec, handler)

        assert 'refused_plugin' not in registry.live_processing.names()
        # Not refused as a duplicate once the camera takes it.
        registry.live_processing.register(spec, handler)
        assert 'refused_plugin' in registry.live_processing.names()
        registry.live_processing.unregister('refused_plugin')

    @pytest.mark.parametrize('recording_format', [RecordingFormat.FRAMES, RecordingFormat.MP4])
    def test_a_record_press_whose_registration_raised_leaves_nothing(
        self, tmp_path, recording_format, post_processing
    ):
        controller, scope, _ = make_controller(
            tmp_path, recording_format=recording_format, post_processing=post_processing
        )
        scope.imaging.add_frame_listener = MagicMock(side_effect=_refuse)

        with pytest.raises(RuntimeError, match='scripted defect'):
            controller.start()

        assert not controller.is_recording and not controller.is_draining
        manual = tmp_path / 'Manual'
        leftovers = sorted(p.name for p in manual.iterdir()) if manual.exists() else []
        assert leftovers == [], f'a start that never happened left {leftovers}'

    def test_a_video_step_whose_registration_raised_unwinds_and_lets_it_go_on(
        self, sim_scope, tmp_path, monkeypatch
    ):
        recorder = video_step_on(sim_scope, tmp_path, recording_format=RecordingFormat.MP4)
        monkeypatch.setattr(sim_scope._camera_driver, 'register_frame_callback', _refuse)
        reported = []
        monkeypatch.setattr(
            protocol_recording.notifications,
            'report_outcome',
            lambda exc, **kw: reported.append((exc, kw)),
        )

        with (
            patch.object(recorder, '_prologue', return_value=None),
            pytest.raises(RuntimeError, match='scripted defect'),
        ):
            recorder.run_blocking()

        assert recorder._engine is None
        assert reported == [], 'the run reports our defect where it ends, not the step'


def _tracebacks(caplog):
    """The imaging API's lines logged with a traceback (``logger.exception``)."""
    return [r for r in records_of(caplog, imaging_mod) if r.levelno == logging.ERROR and r.exc_info]


def _warnings(caplog):
    return [r for r in records_of(caplog, imaging_mod) if r.levelno == logging.WARNING]


class TestAFailingHandlerIsBounded:
    def test_a_handler_raising_k_frames_running_is_removed_with_one_traceback(
        self, centre_posts, caplog
    ):
        imaging = MagicMock()
        calls = []

        def raises(*_a):
            calls.append(1)
            raise ValueError('plugin bug')

        w = _BudgetedHandler(imaging, raises, name='bad_plugin')
        for _ in range(HANDLER_DROP_K + 5):
            w(None)

        assert len(calls) == HANDLER_DROP_K, 'no call reaches the handler once it is removed'
        assert len(_tracebacks(caplog)) == 1, 'the first failure is logged; the rest counted'
        imaging._remove_wrapper.assert_called_once_with(w)
        assert [(n.kind, n.title, n.reason) for n in centre_posts] == [
            (OutcomeKind.NOTICE, 'Frame Handler Removed', 'handler_raised')
        ]

    def test_a_handler_that_recovers_before_k_is_kept(self, centre_posts):
        imaging = MagicMock()
        results = iter([ValueError('x')] * (HANDLER_DROP_K - 1) + [None] * 3)

        def flaky(*_a):
            result = next(results)
            if result is not None:
                raise result

        w = _BudgetedHandler(imaging, flaky, name='flaky')
        for _ in range(HANDLER_DROP_K + 2):
            w(None)

        imaging._remove_wrapper.assert_not_called()
        assert w._consecutive_raised == 0
        assert centre_posts == []

    def test_on_a_streaming_camera_a_raising_handler_logs_once_and_is_removed(
        self, sim_scope, centre_posts, monkeypatch, caplog
    ):
        removed = threading.Event()
        original_remove = sim_scope.imaging._remove_wrapper

        def observing_remove(wrapper):
            original_remove(wrapper)
            removed.set()

        monkeypatch.setattr(sim_scope.imaging, '_remove_wrapper', observing_remove)
        reported = threading.Event()

        def _reported(_n):
            reported.set()

        notification_center.notifications.add_listener(_reported, min_severity=Severity.INFO)

        def bad(*_a):
            raise ValueError('plugin bug')

        try:
            sim_scope.camera.set_exposure_ms(1.0)
            sim_scope.imaging.add_frame_listener(bad, name='bad_plugin')
            sim_scope.imaging.enable_streaming()
            assert removed.wait(timeout=5.0), 'a handler failing every frame must be removed'
            # The removal is reported after it is made; the report is the signal.
            assert reported.wait(timeout=5.0), 'the removal was never reported'
        finally:
            notification_center.notifications.remove_listener(_reported)

        logged = _tracebacks(caplog)
        assert len(logged) == 1, f'one traceback, not one per frame: {len(logged)}'
        assert bad not in sim_scope.imaging._frame_listener_wrappers
        assert [(n.severity, n.title) for n in centre_posts] == [
            (Severity.NOTICE, 'Frame Handler Removed')
        ]


class TestARemovalIsReportedAndStopsCalls:
    def test_an_over_budget_removal_is_one_notice_and_no_traceback(self, centre_posts, caplog):
        imaging = MagicMock()
        calls = []

        def slow(*_a):
            calls.append(1)
            time.sleep((HANDLER_BUDGET_MS + 5) / 1000.0)

        w = _BudgetedHandler(imaging, slow, name='slow_plugin')
        for _ in range(HANDLER_DROP_K + 2):
            w(None)

        assert len(calls) == HANDLER_DROP_K
        assert [(n.severity, n.title) for n in centre_posts] == [
            (Severity.NOTICE, 'Frame Handler Removed')
        ]
        # Any frame listener is removed this way (a recording's, the live
        # view's), so the words name a frame handler, never a plugin.
        assert centre_posts[0].detail.startswith("The frame handler 'slow_plugin' ")
        errors = [
            r.getMessage()
            for r in caplog.records
            if r.name == notification_center._outcome_logger.name and r.levelno == logging.ERROR
        ]
        assert errors == [], 'a removal is a notice: no ERROR, no traceback'

    def test_a_removal_the_driver_fails_to_unregister_still_stops_calls(
        self, sim_scope, monkeypatch, caplog
    ):
        calls = []

        def handler(*_a):
            calls.append(1)

        sim_scope.imaging.add_frame_listener(handler, name='leaky')
        wrapper = sim_scope.imaging._frame_listener_wrappers[handler]
        monkeypatch.setattr(sim_scope._camera_driver, 'unregister_frame_callback', _refuse)
        sim_scope.imaging.remove_frame_listener(handler)

        # The driver still holds the wrapper; a frame it delivers does not
        # reach the handler.
        wrapper(None)
        assert calls == []
        assert len(_warnings(caplog)) == 1, [r.getMessage() for r in _warnings(caplog)]
        assert _tracebacks(caplog) == []


def test_a_handler_slow_every_other_frame_is_counted_not_logged_each(
    sim_scope, monkeypatch, caplog
):
    """It is never removed, so it warned on every other frame for as long as it was registered."""

    class _HandClock:
        now = 0.0

        def perf_counter(self):
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    clock = _HandClock()
    monkeypatch.setattr(imaging_mod, 'time', clock)
    slow_next = [True]

    def handler(_frame):
        if slow_next[0]:
            clock.now += (HANDLER_BUDGET_MS + 5) / 1000.0
        slow_next[0] = not slow_next[0]

    sim_scope.imaging.add_frame_listener(handler, name='half_slow')
    wrapper = sim_scope.imaging._frame_listener_wrappers[handler]
    for _ in range(200):
        wrapper(None)
    sim_scope.imaging.remove_frame_listener(handler)

    lines = [r.getMessage() for r in _warnings(caplog)]
    assert len(lines) == 2, lines
    assert "'half_slow' over budget" in lines[0]
    assert '100 in ' in lines[1], lines[1]


class TestTheUnwindAndRemovalEdges:
    """Each pins one hunk that no test above catches when reverted."""

    def test_an_auto_remove_stops_calls_even_when_the_driver_unregister_raises(
        self, sim_scope, monkeypatch, caplog
    ):
        calls = []

        def bad(*_a):
            calls.append(1)
            raise ValueError('plugin bug')

        sim_scope.imaging.add_frame_listener(bad, name='leaky_bad')
        wrapper = sim_scope.imaging._frame_listener_wrappers[bad]
        monkeypatch.setattr(sim_scope._camera_driver, 'unregister_frame_callback', _refuse)
        for _ in range(HANDLER_DROP_K + 3):
            wrapper(None)

        assert len(calls) == HANDLER_DROP_K
        assert bad not in sim_scope.imaging._frame_listener_wrappers
        # The first failure's traceback only; the unregister failure is a WARNING.
        assert len(_tracebacks(caplog)) == 1
        assert len(_warnings(caplog)) == 1, [r.getMessage() for r in _warnings(caplog)]

    def test_a_removal_with_no_driver_still_stops_calls_and_forgets_the_listener(self, sim_scope):
        calls = []

        def handler(*_a):
            calls.append(1)

        sim_scope.imaging.add_frame_listener(handler, name='orphan')
        wrapper = sim_scope.imaging._frame_listener_wrappers[handler]
        driver = sim_scope._camera_driver
        sim_scope._camera_driver = None
        try:
            sim_scope.imaging.remove_frame_listener(handler)
        finally:
            sim_scope._camera_driver = driver
        wrapper(None)
        assert calls == []
        assert handler not in sim_scope.imaging._frame_listener_wrappers
        driver.unregister_frame_callback(wrapper)

    def test_a_start_refused_at_the_engine_leaves_no_empty_frames_folder(
        self, tmp_path, post_processing
    ):
        from _lumascope.modules.exceptions import RecordingRefusedError

        controller, _, _ = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES, post_processing=post_processing
        )
        controller._claim.try_claim('protocol', run=run_identity())
        with pytest.raises(RecordingRefusedError):
            controller.start()
        manual = tmp_path / 'Manual'
        leftovers = sorted(p.name for p in manual.iterdir()) if manual.exists() else []
        assert leftovers == []

    def test_a_frames_folder_with_something_in_it_is_kept(self, tmp_path, post_processing):
        controller, scope, _ = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES, post_processing=post_processing
        )

        def write_then_refuse(*_a, **_kw):
            folder = max((tmp_path / 'Manual').glob('Video_*'))
            (folder / 'frame_0001.tiff').write_bytes(b'x')
            _refuse()

        scope.imaging.add_frame_listener = write_then_refuse
        with pytest.raises(RuntimeError, match='scripted defect'):
            controller.start()
        kept = list((tmp_path / 'Manual').glob('Video_*/frame_0001.tiff'))
        assert len(kept) == 1, 'a folder holding anything is kept'

    def test_a_video_step_that_never_began_sends_no_progress(
        self, sim_scope, tmp_path, monkeypatch
    ):
        # Stopped before it records, the step sent no phase, so it owes no
        # 'ended': 'ended' follows a recording or writing phase only.
        progress = MagicMock()
        recorder = video_step_on(
            sim_scope,
            tmp_path,
            recording_format=RecordingFormat.MP4,
            events=RunEvents(video_progress=progress),
        )
        monkeypatch.setattr(sim_scope._camera_driver, 'register_frame_callback', _refuse)

        with (
            patch.object(recorder, '_prologue', return_value=None),
            pytest.raises(RuntimeError, match='scripted defect'),
        ):
            recorder.run_blocking()
        progress.assert_not_called()
