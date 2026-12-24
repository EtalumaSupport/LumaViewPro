# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""_PylonImageGrabWorker unit tests (Stage B of OnImageGrabbed split).

Pure-mock tests -- no hardware flag, no real Pylon SDK. Exercise the
worker lifecycle (start / stop / restart / daemon flag) plus the
per-item processing paths (_process_frame, _process_failure) by
handing items to the worker through Stage A's door, ``enqueue``.

The cross-thread smart-pointer release contract (per
class_pylon_1_1_c_grab_result_ptr.html: "grabbing will stop with an
input queue underrun, when the grab results are never released") is
the load-bearing invariant -- _run taking every pending item before it
exits, plus the per-item `finally: del grabResult`, are the mechanism.
Tests assert those refs are released after stop().
"""

import logging
import queue
import threading
import time
import unittest
import weakref
from unittest.mock import MagicMock

import pytest

from pypylon import genicam

from _lumascope.drivers import pyloncamera
from _lumascope.drivers.camera import HandOver
from _lumascope.drivers.pyloncamera import (
    _PYLON_ERR_BUFFER_CANCELED,
    _PYLON_ERR_PAYLOAD_DISCARDED,
    _PylonImageGrabWorker,
)
from _lumascope.lib import log_helpers
from tests.camera_fakes import bare_grab_worker


class _FakeGrabResult:
    """Minimal stand-in for a Pylon CGrabResultPtr.

    GetArray returns a tiny numpy-like list-of-list so _process_frame
    can call .copy(); err_code / err_desc return preset values so
    _process_failure can classify them. Real numpy isn't imported in
    the test deliberately -- conftest leaves numpy unmocked but the
    test path doesn't need it.
    """

    def __init__(self, err_code=0, err_desc='ok'):
        self._err_code = err_code
        self._err_desc = err_desc

    def GetArray(self):
        # Object exposing .copy() that returns itself; sufficient for
        # the worker's "img = grabResult.GetArray().copy()" line.
        arr = MagicMock()
        arr.copy.return_value = arr
        return arr

    def GetPayloadSize(self):
        # The bytes this grab carried on the link; the store counts them.
        return 4321

    def GetPixelType(self):
        # Real pypylon PixelType_Mono8 value; the worker reads this to stamp
        # the frame's depth (pylon.BitDepth maps it to 8).
        return 0x01080001

    def GetErrorCode(self):
        return self._err_code

    def GetErrorDescription(self):
        return self._err_desc


def _make_worker(queue_depth=None, clock=time.monotonic):
    """Build a worker with mocked parent + base for unit testing.

    queue_depth and clock are passed straight to _PylonImageGrabWorker.__init__
    as its kwargs; None leaves the default depth in place.
    """
    parent = MagicMock()
    parent._device_removed = False
    parent.active = MagicMock()
    parent.is_grabbing.return_value = True
    base = MagicMock()
    base._record_failure.return_value = False
    worker = _PylonImageGrabWorker(
        parent,
        base,
        queue_depth=queue_depth,
        clock=clock,
    )
    return worker, parent, base


class TestWorkerLifecycle(unittest.TestCase):
    def test_start_spawns_daemon_thread(self):
        worker, _, _ = _make_worker()
        try:
            worker.start()
            self.assertIsNotNone(worker._thread)
            self.assertTrue(worker._thread.is_alive())
            self.assertTrue(worker._thread.daemon)
            self.assertEqual(worker._thread.name, 'PylonImageGrabWorker')
        finally:
            worker.stop()

    def test_start_is_idempotent(self):
        worker, _, _ = _make_worker()
        try:
            worker.start()
            first_thread = worker._thread
            worker.start()
            self.assertIs(worker._thread, first_thread)
        finally:
            worker.stop()

    def test_stop_joins_within_timeout(self):
        worker, _, _ = _make_worker()
        worker.start()
        t0 = time.monotonic()
        worker.stop(timeout=2.0)
        elapsed = time.monotonic() - t0
        self.assertFalse(worker._thread.is_alive())
        # Stop should be quick (well under timeout) because its notify
        # wakes the waiting worker immediately. Real-world margin in test env.
        self.assertLess(elapsed, 1.5, f'stop took {elapsed:.2f}s')

    def test_stop_idempotent(self):
        worker, _, _ = _make_worker()
        worker.start()
        worker.stop()
        # Second stop on an already-stopped worker should not raise.
        worker.stop()
        self.assertFalse(worker._thread.is_alive())

    def test_stop_without_start_is_noop(self):
        worker, _, _ = _make_worker()
        # Should not raise; thread was never spawned.
        worker.stop()
        self.assertIsNone(worker._thread)

    def test_restart_after_stop(self):
        worker, _, _ = _make_worker()
        worker.start()
        worker.stop()
        worker.start()
        try:
            self.assertTrue(worker._thread.is_alive())
        finally:
            worker.stop()


def _stage_b_order(worker, base, count):
    """Start the worker on what is queued; what Stage B handled, in order.

    A frame is its hand-over ``seq``, a failed grab ``'fail'``; returned
    once ``count`` items are handled, with the worker stopped.
    """
    order = []
    handled = threading.Event()

    def note(entry):
        order.append(entry)
        if len(order) == count:
            handled.set()

    base._store_frame.side_effect = lambda img, **kw: note(kw['handed_over'].seq)
    base._record_failure.side_effect = lambda: note('fail') or False
    worker.start()
    try:
        assert handled.wait(2.0), order
    finally:
        worker.stop()
    return order


# parametrize-justified: the default depth and an override are each the depth a worker keeps
@pytest.mark.parametrize('queue_depth, holds', [(None, 8), (16, 16)])
def test_a_full_handoff_of_frames_drops_its_oldest_frame_for_the_new_one(queue_depth, holds):
    """After a stall Stage B delivers the newest frames: the full handoff
    used to drop the new frame and deliver the stale ones."""
    worker, _, base = _make_worker(queue_depth=queue_depth)
    for seq in range(1, holds + 2):
        worker.enqueue('frame', _FakeGrabResult(), HandOver(seq, 0, 0))

    assert _stage_b_order(worker, base, holds) == list(range(2, holds + 2))


def test_a_failed_grab_is_never_dropped_for_a_frame(caplog):
    """The oldest frame leaves, not the older failed grab, which the
    failed-grab cascade counts; the burst counts the frame dropped."""
    caplog.set_level(logging.WARNING, logger='LVP.camera')
    worker, _, base = _make_worker(queue_depth=3)
    worker.enqueue('fail', _FakeGrabResult(err_code=999, err_desc='x'), None, error_code=999)
    worker.enqueue('frame', _FakeGrabResult(), HandOver(1, 0, 0))
    worker.enqueue('frame', _FakeGrabResult(), HandOver(2, 0, 0))
    worker.enqueue('frame', _FakeGrabResult(), HandOver(3, 0, 0))

    assert _stage_b_order(worker, base, 3) == ['fail', 2, 3]
    lines = _stage_a_lines(caplog)
    assert lines[0].startswith('[CAM Class ] Stage A: worker queue full -- dropping a frame;')
    assert len(lines) == 1, lines


class TestProcessFrame(unittest.TestCase):
    def test_a_frame_is_stored_with_its_hand_over(self):
        # _FakeGrabResult has no Chunk* attributes, so _read_validity_chunks
        # returns None via the getattr-default path -- no need to patch
        # the static method.
        worker, _, base = _make_worker()
        gr = _FakeGrabResult()
        handed_over = HandOver(5, 777, 0)
        worker._process_frame(gr, handed_over)
        base._store_frame.assert_called_once()
        # The wire bytes are the grab result's own payload, not the array's,
        # and the number and steady time are Stage A's hand-over.
        assert base._store_frame.call_args.kwargs['wire_bytes'] == 4321
        assert base._store_frame.call_args.kwargs['handed_over'] is handed_over


class _ArrayGrabResult(_FakeGrabResult):
    """A grab result whose array is a real one of the given shape."""

    def __init__(self, height, width):
        super().__init__()
        self._shape = (height, width)

    def GetArray(self):
        import numpy as np

        return np.arange(self._shape[0] * self._shape[1], dtype=np.uint8).reshape(self._shape)


class TestABaslerCaptureIsTheFrameStoredAfterTheCall(unittest.TestCase):
    """A Basler capture waits on the store, as every camera's does: it is the
    frame the store kept after the call, the cropped one, never a frame stored
    before it.

    The worker drives the real store, as Stage B does; the frames come
    free-running until the capture answers.
    """

    def test_the_capture_is_the_cropped_frame_stored_after_the_call(self):
        from _lumascope.drivers.camera import FrameWindow, ImageHandlerBase
        from tests.camera_fakes import bare_pylon_camera

        cam = bare_pylon_camera()
        store = ImageHandlerBase()
        store.frame_window = FrameWindow(acquired_width=8, acquired_height=6, crop=(1, 1, 4, 3))
        cam.cam_image_handler = store
        worker = _PylonImageGrabWorker(cam, store)
        worker._process_frame(_ArrayGrabResult(6, 8), store.hand_over())
        stored_before = store.get_last_image()

        result = []
        waiter = threading.Thread(target=lambda: result.append(cam.grab_new_capture(5.0)))
        waiter.start()
        while waiter.is_alive():
            worker._process_frame(_ArrayGrabResult(6, 8), store.hand_over())
        waiter.join()

        capture = result[0]
        assert capture is not None, 'no frame was stored after the call'
        assert capture.stored > stored_before.stored, (
            'the capture is a frame stored before the call'
        )
        assert capture.image.shape == (3, 4)


class TestProcessFailure(unittest.TestCase):
    def test_buffer_canceled_does_not_record_failure(self):
        worker, _, base = _make_worker()
        gr = _FakeGrabResult(err_code=_PYLON_ERR_BUFFER_CANCELED, err_desc='cancelled')
        worker._process_failure(gr)
        base._record_failure.assert_not_called()

    def test_payload_discarded_does_not_record_failure(self):
        worker, _, base = _make_worker()
        gr = _FakeGrabResult(err_code=_PYLON_ERR_PAYLOAD_DISCARDED, err_desc='discarded')
        worker._process_failure(gr)
        base._record_failure.assert_not_called()

    def test_payload_discarded_literal_bench_code_does_not_record_failure(self):
        # Inject the literal hardware code (3791651346 = 0xE2000212), NOT the
        # constant -- the constant-based test above stays green even if the
        # constant drifts off the real value, so it can't catch the typo that
        # left the benign branch dead. This pins the real-hardware code.
        worker, _, base = _make_worker()
        gr = _FakeGrabResult(err_code=3791651346, err_desc='Payload data has been discarded')
        worker._process_failure(gr)
        base._record_failure.assert_not_called()

    def test_device_removed_skips_failure_counter(self):
        worker, parent, base = _make_worker()
        parent._device_removed = True
        gr = _FakeGrabResult(err_code=9999, err_desc='whatever')
        worker._process_failure(gr)
        base._record_failure.assert_not_called()

    def test_generic_failure_records(self):
        worker, _, base = _make_worker()
        gr = _FakeGrabResult(err_code=999, err_desc='transport err')
        worker._process_failure(gr)
        base._record_failure.assert_called_once()

    def test_the_cascade_marks_the_camera_removed_and_touches_no_sdk_call(self):
        """At the cascade's limit the camera is removed: it is marked and torn
        down off this thread, like every other definite removal, and the
        worker sends it nothing. It called StopGrabbing here, on the grab
        worker, outside any teardown and on a camera it was declaring gone:
        the call pypylon #225 names as a native-abort hazard on a removed
        handle, which the teardown itself skips for a removed camera."""
        worker, parent, base = _make_worker()
        base._record_failure.return_value = True
        gr = _FakeGrabResult(err_code=999, err_desc='transport err')
        worker._process_failure(gr)
        parent.stop_grabbing.assert_not_called()
        parent._mark_disconnected.assert_called_once()
        parent._schedule_async_teardown.assert_called_once()

    def test_grabresult_introspection_failure_is_tolerated(self):
        """err_code / desc readers may themselves raise on a dead handle."""
        worker, _, base = _make_worker()
        gr = MagicMock()
        gr.GetErrorCode.side_effect = genicam.RuntimeException('handle dead')
        gr.GetErrorDescription.side_effect = genicam.RuntimeException('handle dead')
        # Should not raise; treats as a generic failure.
        worker._process_failure(gr)
        base._record_failure.assert_called_once()


class TestRunLoop(unittest.TestCase):
    """End-to-end: items enqueued, worker drains them via _run."""

    def test_frame_kind_routes_to_process_frame(self):
        worker, _, base = _make_worker()
        worker.start()
        try:
            worker.enqueue('frame', _FakeGrabResult(), HandOver(1, 0, 0))
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if base._store_frame.called:
                    break
                time.sleep(0.01)
            self.assertTrue(base._store_frame.called)
        finally:
            worker.stop()

    def test_fail_kind_routes_to_process_failure(self):
        worker, _, base = _make_worker()
        worker.start()
        try:
            worker.enqueue('fail', _FakeGrabResult(err_code=999, err_desc='x'), None)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if base._record_failure.called:
                    break
                time.sleep(0.01)
            self.assertTrue(base._record_failure.called)
        finally:
            worker.stop()

    def test_device_removed_short_circuits_in_run(self):
        worker, parent, base = _make_worker()
        parent._device_removed = True
        worker.start()
        try:
            worker.enqueue('frame', _FakeGrabResult(), HandOver(1, 0, 0))
            # Worker should consume but NOT call _process_frame.
            time.sleep(0.2)
            base._store_frame.assert_not_called()
        finally:
            worker.stop()

    def test_exception_in_processing_does_not_kill_thread(self):
        worker, _, base = _make_worker()
        base._store_frame.side_effect = RuntimeError('boom')
        worker.start()
        try:
            worker.enqueue('frame', _FakeGrabResult(), HandOver(1, 0, 0))
            time.sleep(0.2)
            self.assertTrue(worker._thread.is_alive())
            base._store_frame.side_effect = None
            worker.enqueue('frame', _FakeGrabResult(), HandOver(1, 0, 0))
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                if base._store_frame.call_count >= 2:
                    break
                time.sleep(0.01)
            self.assertGreaterEqual(base._store_frame.call_count, 2)
        finally:
            worker.stop()


class TestStopReleasesWhatIsPending(unittest.TestCase):
    @pytest.mark.slow
    def test_stop_releases_every_pending_item(self):
        """Stop must release whatever Stage A enqueued before SDK teardown.

        Otherwise grabResult smart pointers leak past disconnect and the
        SDK input queue underruns on the next connect cycle.
        """
        import gc

        worker, parent, _ = _make_worker()
        # Flagging device_removed has the worker take and release each item
        # without calling the _process_* mocks.
        parent._device_removed = True
        pending = [_FakeGrabResult(), _FakeGrabResult(err_code=1), _FakeGrabResult()]
        refs = [weakref.ref(gr) for gr in pending]
        worker.enqueue('frame', pending[0], HandOver(1, 0, 0))
        worker.enqueue('fail', pending[1], None)
        worker.enqueue('frame', pending[2], HandOver(2, 0, 0))
        del pending
        worker.start()
        worker.stop()

        self.assertFalse(worker._thread.is_alive())
        gc.collect()
        self.assertEqual([r() for r in refs], [None, None, None])


class TestGrabResultRelease(unittest.TestCase):
    """Verify the worker drops its reference to each grabResult.

    Uses weakref to assert the smart pointer is releasable after the
    worker has processed an item. The SDK's underlying CGrabResultPtr
    has well-defined cross-thread semantics provided the smart pointer
    is released promptly -- this test pins the release contract on the
    Python side.
    """

    @pytest.mark.slow
    def test_processed_grabresult_is_dereferenced(self):
        worker, _, _base = _make_worker()

        class _Releasable:
            """Smart-pointer stand-in supporting weakref."""

            def __init__(self):
                self._err_code = _PYLON_ERR_BUFFER_CANCELED
                self._err_desc = 'cancelled'

            def GetErrorCode(self):
                return self._err_code

            def GetErrorDescription(self):
                return self._err_desc

        gr = _Releasable()
        ref = weakref.ref(gr)
        worker.start()
        try:
            worker.enqueue('fail', gr, None)
            # Wait for processing.
            time.sleep(0.2)
        finally:
            worker.stop()
        # Drop our local reference; if the worker properly del'd, the
        # weakref should be None on the next gc cycle.
        del gr
        import gc

        gc.collect()
        self.assertIsNone(ref(), 'worker did not release its grabResult reference after processing')


def _stage_a_lines(caplog):
    return [r.getMessage() for r in caplog.records if 'Stage A:' in r.getMessage()]


class _Clock:
    """A test's time for the worker's bursts, moved by hand."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _full_worker(caplog, clock):
    """A worker whose queue (depth 1, never started) holds one failed grab,
    which no new item displaces, so each new item is dropped."""
    caplog.set_level(logging.WARNING, logger='LVP.camera')
    worker, _, _ = _make_worker(queue_depth=1, clock=clock)
    worker.enqueue('fail', _FakeGrabResult(), None)
    return worker


def _drop(worker, kind, error_code=None):
    with pytest.raises(queue.Full):
        worker.enqueue(kind, _FakeGrabResult(), None, error_code=error_code)


def _take(worker):
    """Stage B takes the one failed grab queued, and the queue takes the next."""
    worker._items.popleft()
    worker.enqueue('fail', _FakeGrabResult(), None)


def test_a_drop_burst_is_said_at_its_start_and_summarized_once_the_queue_goes_quiet(caplog):
    """A line for each cause's first drop; a grab taken a quiet second later closes the burst
    with the counts and codes.

    A field bundle held one warning per dropped grab (568 in four bursts),
    and its failed grabs named no error code.
    """
    clock = _Clock()
    worker = _full_worker(caplog, clock)
    _drop(worker, 'frame')
    _drop(worker, 'frame')
    clock.now += 0.3
    _drop(worker, 'fail', error_code=_PYLON_ERR_PAYLOAD_DISCARDED)
    _drop(worker, 'fail', error_code='exception')
    clock.now += 1.0

    _take(worker)

    lines = _stage_a_lines(caplog)
    assert len(lines) == 4, lines
    assert lines[0].startswith('[CAM Class ] Stage A: worker queue full -- dropping a frame;')
    assert '0xE2000212' in lines[1] and 'exception' in lines[2], lines
    assert lines[3] == (
        '[CAM Class ] Stage A: worker queue full: over, none for 1 s; 4 in 0.3 s '
        '(frame x2, failed grab 0xE2000212 x1, failed grab exception x1)'
    ), lines[3]


def test_drops_between_grabs_taken_inside_a_quiet_second_are_one_burst(caplog):
    """A stall drops grabs and takes some between them: one burst, first drop to last.

    Closed at the first grab taken, a field box's one 1 s stall logged as
    5 - 24 bursts of 0.0 - 0.2 s each.
    """
    clock = _Clock()
    worker = _full_worker(caplog, clock)
    for _ in range(4):
        _drop(worker, 'frame')
        clock.now += 0.2
        _take(worker)
    assert len(_stage_a_lines(caplog)) == 1, _stage_a_lines(caplog)
    _drop(worker, 'fail', error_code=_PYLON_ERR_PAYLOAD_DISCARDED)

    clock.now += 1.0
    _take(worker)

    lines = _stage_a_lines(caplog)
    assert len(lines) == 3, lines
    assert lines[2] == (
        '[CAM Class ] Stage A: worker queue full: over, none for 1 s; 5 in 0.8 s '
        '(frame x4, failed grab 0xE2000212 x1)'
    ), lines[2]


def test_a_burst_still_open_when_the_worker_stops_is_summarized_there(caplog):
    worker = _full_worker(caplog, _Clock())
    _drop(worker, 'fail', error_code=None)
    _drop(worker, 'fail', error_code=None)

    worker.stop(timeout=0.1)

    lines = _stage_a_lines(caplog)
    assert len(lines) == 2, lines
    assert lines[0].startswith('[CAM Class ] Stage A: worker queue full -- dropping a failed grab ')
    assert lines[1] == (
        '[CAM Class ] Stage A: worker queue full: still going at the end; '
        '2 in 0.0 s (failed grab unknown x2)'
    ), lines[1]


def _run_through(caplog, worker, items):
    """The worker's own camera-log records of these (kind, grab result) items, run through it.

    By the file that wrote them (a line mirrored to both logs is written by
    ``log_helpers``): another test's camera, collected during this one, logs
    to the same logger.
    """
    caplog.set_level(logging.INFO, logger='LVP.camera')
    worker.start()
    for kind, result in items:
        worker.enqueue(kind, result, HandOver(1, 0, 0) if kind == 'frame' else None)
    assert worker.stop(timeout=10.0)
    own = {pyloncamera.__file__, log_helpers.__file__}
    return [r for r in caplog.records if r.name == 'LVP.camera' and r.pathname in own]


def test_failed_grabs_among_good_ones_are_counted_by_error_code_not_logged_each(caplog):
    worker, _, _ = _make_worker(queue_depth=500)
    items = []
    for i in range(100):
        code = 0xE1000014 if i % 2 else 0xE1000015
        items += [('fail', _FakeGrabResult(code, 'link')), ('frame', _FakeGrabResult())]

    lines = [r.getMessage() for r in _run_through(caplog, worker, items)]

    assert len(lines) == 3, lines
    assert '100 in ' in lines[2], lines[2]
    assert lines[2].endswith('(0xE1000015 x50, 0xE1000014 x50)'), lines[2]


def test_discarded_payloads_are_counted_at_info_not_logged_each(caplog):
    """A Basler dart's log held 3,441 of these from one 19 hour run."""
    worker, _, _ = _make_worker(queue_depth=500)
    discarded = _FakeGrabResult(_PYLON_ERR_PAYLOAD_DISCARDED, 'discarded')

    records = _run_through(
        caplog, worker, [('fail', discarded), ('frame', _FakeGrabResult())] * 100
    )

    assert [r.levelno for r in records] == [logging.INFO] * 2, [r.getMessage() for r in records]
    assert 'payload discarded' in records[0].getMessage()
    assert records[1].getMessage().endswith('(0xE2000212 x100)'), records[1].getMessage()


def test_frames_the_worker_cannot_read_are_counted_not_logged_each(caplog):
    class _Unreadable(_FakeGrabResult):
        def GetArray(self):
            raise genicam.RuntimeException('buffer gone')

        def GrabSucceeded(self):
            return False

        def GetBlockID(self):
            return 7

        def GetID(self):
            return 7

    worker, _, _ = _make_worker(queue_depth=500)

    records = _run_through(caplog, worker, [('frame', _Unreadable())] * 100)

    lines = [r.getMessage() for r in records]
    assert len(lines) == 2, lines
    assert 'buffer gone' in lines[0]
    assert lines[1].endswith('(RuntimeException x100)'), lines[1]


@pytest.mark.slow
def test_a_defect_met_on_every_frame_is_one_traceback_and_a_count(caplog):
    worker, _, base = _make_worker(queue_depth=500)
    base._store_frame.side_effect = ValueError('no such row')

    records = _run_through(caplog, worker, [('frame', _FakeGrabResult())] * 100)

    assert [r.levelno for r in records] == [logging.ERROR] * 2, [r.getMessage() for r in records]
    first, total = (r.getMessage() for r in records)
    assert 'no such row; repeats are counted' in first and 'Traceback' in first, first
    assert total.endswith('(ValueError x100)') and 'Traceback' not in total, total


def test_an_isolated_failed_grab_is_one_line(caplog):
    """It was two: the worker's, and the failure counter's own."""
    worker, base = bare_grab_worker()
    del base._record_failure  # the real counter

    lines = [
        r.getMessage()
        for r in _run_through(caplog, worker, [('fail', _FakeGrabResult(0xE1000014, 'link'))])
    ]

    assert len(lines) == 1, lines
    assert '0xE1000014' in lines[0] or '3774873620' in lines[0], lines


if __name__ == '__main__':
    unittest.main()


def test_a_stop_answers_whether_the_worker_ended():
    """A worker held in a grab result past the stop's bound is reported still
    running, so the teardown does not close the device under it; once the
    result is let go, the next stop reports it ended."""
    worker, _, base = _make_worker()
    holding, let_go = threading.Event(), threading.Event()

    def hold_the_grab_result():
        holding.set()
        let_go.wait(5.0)
        return False

    base._record_failure.side_effect = hold_the_grab_result
    worker.start()
    try:
        worker.enqueue('fail', _FakeGrabResult(), None)
        assert holding.wait(2.0)
        assert worker.stop(timeout=0.05) is False
    finally:
        let_go.set()
    assert worker.stop(timeout=2.0) is True


class _ChunkNode:
    """A grab result's chunk: its value, or the SDK's failure to read it."""

    def __init__(self, value):
        self._value = value

    @property
    def Value(self):
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


def test_a_chunk_that_stops_reading_is_told_once_until_it_reads_again(caplog, monkeypatch):
    from _lumascope.drivers import pyloncamera

    monkeypatch.setattr(pyloncamera.genicam, 'IsReadable', lambda node: True, raising=False)
    failing: set[str] = set()

    def read(gain):
        result = MagicMock(spec=['ChunkGain'])
        result.ChunkGain = _ChunkNode(gain)
        return pyloncamera._read_validity_chunks(result, failing)

    def told():
        return [r for r in caplog.records if 'ChunkGain chunk unreadable' in r.getMessage()]

    with caplog.at_level(logging.WARNING):
        assert read(genicam.RuntimeException('chunk gone')) is None
        assert read(genicam.RuntimeException('chunk gone')) is None
        assert len(told()) == 1
        assert read(6.0) == {'Gain': 6.0}
        read(genicam.RuntimeException('chunk gone'))
    assert len(told()) == 2
