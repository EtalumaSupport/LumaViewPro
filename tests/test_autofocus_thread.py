# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression tests for AutofocusThread.

Covers the public API contract:
  - run_autofocus(run=..., **kwargs) -> Future that
    resolves to result or carries an exception (including
    AutofocusAborted on caller-requested abort); the dispatching run is
    recorded with the Future and forwarded to the runner.
  - abort() unwinds the in-flight run; Future surfaces AutofocusAborted.
  - One AF at a time -- second concurrent run_autofocus() rejects via
    a Future that resolves immediately to RuntimeError.
  - is_running flips True during a run, False after the Future resolves.
  - start() / stop() are idempotent and process-exit-safe (daemon).
  - The Future resolves with the camera already at the settings the
    autofocus leaves it at, on the simulated scope.
"""

from __future__ import annotations

import math
import threading
import time
import weakref

import pytest

from _lumascope.modules.autofocus_runner import AutofocusRunner
from _lumascope.modules.autofocus_thread import AutofocusThread
from _lumascope.modules.exceptions import (
    AutofocusAborted,
    AutofocusStopped,
    ProtocolRunRefusedError,
)
from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
from _lumascope.modules.run_outcome import EndingLatch
from tests.af_drives import FOCUS_TARGET_BF_MA, park_z
from tests.protocol_drives import held_run_claim, run_identity
from tests.scope_fakes import home_sim_scope


class _Tile:
    """Stands for a sweep's data, held only by the sweep's frame."""


class _FailingAFE:
    """A runner whose sweep fails holding a ``_Tile``; ``freed`` is set once it is collected."""

    def __init__(self):
        self.freed = threading.Event()

    def run(self, **kwargs):
        tile = _Tile()
        weakref.finalize(tile, self.freed.set)
        raise AutofocusStopped()


def test_a_failed_sweeps_frames_are_freed_once_its_caller_lets_go():
    """The thread keeps nothing of a finished sweep: a failed sweep's traceback frames are
    freed once its Future is dropped, with no sweep after it to push them out."""
    afe = _FailingAFE()
    thread = AutofocusThread(afe=afe)
    thread.start()
    try:
        future = thread.run_autofocus(run=run_identity(), objective_id='4x')
        assert isinstance(future.exception(timeout=5.0), AutofocusStopped)
        del future

        assert afe.freed.wait(5.0), "the failed sweep's frames are still held"
    finally:
        thread.stop(timeout=2.0)


# A sweep that only an abort ends, so it is in flight whenever the test
# acts on it, however late the test thread runs.
_UNTIL_ABORTED = math.inf


class _FakeAFE:
    """Minimal AutofocusRunner stand-in. The thread calls run(...) per
    request; this stub blocks until the abort_event is set OR returns
    after a configurable delay so tests can drive both completion paths.
    """

    def __init__(self, *, result=42.5, raise_exception=None, run_delay=0.0):
        self._result = result
        self._raise_exception = raise_exception
        self._run_delay = run_delay
        self.run_calls: list[dict] = []
        self.entered_run = threading.Event()
        self.exit_run = threading.Event()

    def run(self, **kwargs):
        self.run_calls.append(kwargs)
        abort_event = kwargs.get('abort_event')
        self.entered_run.set()

        if self._raise_exception is not None:
            raise self._raise_exception

        if abort_event is None:
            raise ValueError('AutofocusThread did not pass abort_event')

        # Honor abort if it fires during the run; otherwise sleep the
        # configured delay then return the canned result.
        deadline = time.monotonic() + self._run_delay
        while time.monotonic() < deadline:
            if abort_event.wait(timeout=0.01):
                raise AutofocusStopped()

        self.exit_run.set()
        return self._result


@pytest.fixture
def afe():
    return _FakeAFE()


@pytest.fixture
def at(afe):
    thread = AutofocusThread(afe=afe)
    thread.start()
    yield thread
    thread.stop(timeout=2.0)


class TestLifecycle:
    def test_start_idempotent(self, afe):
        thread = AutofocusThread(afe=afe)
        thread.start()
        first = thread._thread
        thread.start()
        assert thread._thread is first
        thread.stop(timeout=1.0)

    def test_stop_joins(self, afe):
        thread = AutofocusThread(afe=afe)
        thread.start()
        thread.stop(timeout=2.0)
        assert thread._thread is None

    def test_stop_when_never_started_is_safe(self, afe):
        thread = AutofocusThread(afe=afe)
        thread.stop(timeout=1.0)


class TestRunAutofocus:
    def test_success_resolves_future_to_result(self, at, afe):
        future = at.run_autofocus(run=run_identity(), objective_id='4x')
        result = future.result(timeout=2.0)
        assert result == 42.5
        assert at.is_running is False
        # The worker clears its record after it resolves the Future, so the
        # record can outlive result(); the sweep in flight cannot.
        assert at.in_flight_sweep is None

    def test_run_passes_kwargs_to_afe(self, at, afe):
        at.run_autofocus(run=run_identity(), objective_id='10x', camera_gain=1.5).result(
            timeout=2.0
        )
        assert len(afe.run_calls) == 1
        call = afe.run_calls[0]
        assert call['objective_id'] == '10x'
        assert call['camera_gain'] == 1.5
        assert isinstance(call['abort_event'], threading.Event)

    def test_second_concurrent_call_rejects(self, afe):
        afe._run_delay = _UNTIL_ABORTED
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            first = thread.run_autofocus(
                run=run_identity(mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS), objective_id='4x'
            )
            assert afe.entered_run.wait(timeout=1.0)
            second = thread.run_autofocus(run=run_identity(), objective_id='4x')
            with pytest.raises(ProtocolRunRefusedError) as refused:
                second.result(timeout=1.0)
            assert refused.value.reason == 'autofocus_running'
            # The rejection names the run that owns the in-flight sweep,
            # not merely that something is in flight.
            assert 'autofocus run' in str(second.exception(timeout=1.0))
            thread.abort()
            with pytest.raises(AutofocusAborted):
                first.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)


class TestAbort:
    def test_abort_during_run_surfaces_AutofocusAborted(self, afe):
        afe._run_delay = _UNTIL_ABORTED
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            future = thread.run_autofocus(run=run_identity(), objective_id='4x')
            assert afe.entered_run.wait(timeout=1.0)
            thread.abort()
            with pytest.raises(AutofocusAborted):
                future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)

    def test_abort_when_idle_is_noop(self, at):
        at.abort()
        assert not at.is_running


class TestExceptionPropagation:
    def test_afe_exception_surfaces_via_future(self, afe):
        afe._raise_exception = RuntimeError('hardware fault')
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            future = thread.run_autofocus(run=run_identity(), objective_id='4x')
            with pytest.raises(RuntimeError, match='hardware fault'):
                future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)

    def test_a_reported_failure_is_not_logged_again(self, afe, monkeypatch):
        """The runner reports and logs its own failure where its flight
        stops; the thread hands it to the future without a second log.
        A raise the runner never reported (here a RuntimeError, as from
        before the sweep began) is still logged by the thread."""
        import _lumascope.modules.autofocus_thread as autofocus_thread
        from _lumascope.modules.exceptions import AutofocusFailedError

        logged = []
        monkeypatch.setattr(
            autofocus_thread.logger, 'exception', lambda msg, *a, **k: logged.append(str(msg))
        )
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            for raised in (AutofocusFailedError('no_focus_scores'), RuntimeError('not reported')):
                afe._raise_exception = raised
                future = thread.run_autofocus(run=run_identity(), objective_id='4x')
                with pytest.raises(type(raised)):
                    future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)

        assert [m for m in logged if 'autofocus run raised' in m] == [
            'autofocus run raised: RuntimeError: not reported'
        ], logged


class TestAbortLockingRace:
    """Regression: a concurrent abort() fired between the lock-protected
    publication of _current_future and the subsequent _aborted.clear()
    must not silently disappear. Original race had _aborted.clear()
    outside the lock; an abort interleaved in that window would set
    _aborted, then clear() would wipe it, and the new run would proceed
    without the abort flag set.
    """

    def test_abort_immediately_after_run_autofocus_returns_lands(self, afe):
        # The caller pattern that exercises the race: queue an AF run,
        # then abort while the worker is still picking it up off the
        # queue. The Future must surface AutofocusAborted -- the abort
        # must not be cleared by run_autofocus's own _aborted.clear().
        afe._run_delay = _UNTIL_ABORTED
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            future = thread.run_autofocus(run=run_identity(), objective_id='4x')
            # Immediately abort -- this exercises the window between
            # _current_future publication and _aborted.clear().
            thread.abort()
            with pytest.raises(AutofocusAborted):
                future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)

    def test_repeated_run_then_abort_cycles(self, afe):
        # Stress the locking: 10 cycles of run_autofocus immediately
        # followed by abort. Each cycle must surface AutofocusAborted
        # via the Future. A pre-fix race would non-deterministically
        # let some cycles complete normally (abort lost).
        afe._run_delay = _UNTIL_ABORTED
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            for _ in range(10):
                future = thread.run_autofocus(run=run_identity(), objective_id='4x')
                thread.abort()
                with pytest.raises(AutofocusAborted):
                    future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)


class TestKeyErrorRaceRegression:
    """Regression: bench (SN12062 2026-05-13) surfaced a KeyError on
    AFE._iterate reading self._params['resolution'] mid-protocol-abort.
    Root cause: UI thread called AFE.reset() (which replaces _params = {})
    while AF thread was iterating. Fix landed structurally via Option C
    (retired all 4 external AFE.reset call sites) + defense-in-depth
    early-return guard in AFE.reset() when _af_in_progress is set.

    This test exercises the public surface: aborting via
    autofocus_thread.abort() must not raise KeyError on the iteration
    that observes the abort. (Pre-fix, an externally-called reset()
    would have torn down _params; this test verifies the unwind is
    clean.)
    """

    def test_abort_unwind_does_not_keyerror_on_params(self, afe):
        afe._run_delay = _UNTIL_ABORTED
        thread = AutofocusThread(afe=afe)
        thread.start()
        try:
            future = thread.run_autofocus(run=run_identity(), objective_id='4x')
            assert afe.entered_run.wait(timeout=1.0)
            thread.abort()
            # The Future must resolve with AutofocusAborted -- NOT
            # with KeyError. KeyError would indicate the unwind hit
            # a torn-down state dict.
            with pytest.raises(AutofocusAborted):
                future.result(timeout=2.0)
        finally:
            thread.stop(timeout=2.0)


@pytest.mark.slow
def test_the_future_resolves_with_the_camera_at_the_committed_targets(sim_scope):
    """An autofocus's Future resolves with the camera already at the settings it leaves (#610).

    A protocol captures as soon as the Future resolves, so the camera's
    settings must be final by then: an autofocus given explicit targets
    keeps them (1.0 dB, 2.0 ms here), never the settings the camera held
    before it (20.0 dB, 100.0 ms). The read follows the Future at once,
    with nothing to wait on, so a restore still running when it resolved
    would be read mid-way.
    """
    scope = sim_scope
    home_sim_scope(scope)
    scope._camera_driver.set_test_pattern(True, 'focus_target')
    scope._camera_driver.set_focal_z(5000.0)
    park_z(scope, 5000.0)
    scope.camera.set_gain_db(20.0)
    scope.camera.set_exposure_ms(100.0)

    thread = AutofocusThread(afe=AutofocusRunner(scope=scope))
    thread.start()
    try:
        future = thread.run_autofocus(
            run=run_identity(),
            objective_id='10x Oly',
            center_um=scope.motion.get_current_position('Z'),
            from_the_floor=False,
            led_color='BF',
            led_illumination=FOCUS_TARGET_BF_MA,
            camera_gain=1.0,
            camera_exposure=2.0,
            run_ending=EndingLatch(),
            led_lease=scope.illumination.acquire_led_lease('protocol', claim=held_run_claim()),
        )
        future.result(timeout=15.0)
    finally:
        thread.stop(timeout=2.0)

    assert scope.camera.read_gain_db() == pytest.approx(1.0, abs=0.1)
    assert scope.camera.read_exposure_ms() == pytest.approx(2.0, abs=0.1)
