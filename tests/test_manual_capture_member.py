# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still is captured and saved by one Session member, headless.

The GUI's Capture button used to decide the channel, folder, name,
summing, format, depth and overlay copy itself, reaching past the API to
do it, so a script or REST caller had no way to make the same file.
`session.manual_capture.start_save_still` makes every one of those decisions from
the session's settings and its shown channel; the caller names only its
false-colour state and the overlays it wants.

Run against the simulator with the lanes the factory builds and starts, so
the capture goes through the real camera lane and its files through the real
file lane -- each started once: a second start puts a second worker on a
lane, and a still would no longer be serialized against the camera writes
these tests queue beside it.
"""

import concurrent.futures
import contextlib
import pathlib
import threading
import time

import numpy as np
import pytest
import tifffile

import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.image_mode as image_mode
from _lumascope.modules.exceptions import (
    BlockingCallRefusedError,
    CaptureFailedError,
    FileWriterStalledError,
    HardwareCommandRefusedError,
    LaneCallStillRunningError,
    PathRefusedError,
)
from _lumascope.modules.image_mode import OutputFormat
from _lumascope.modules.image_utils import (
    FILE_FACTS,
    FactKind,
    read_file_record,
    read_tiff_with_legacy_collapse,
)
from _lumascope.modules.lumascope_api.runtime_state import PlateWell
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.sequential_io_executor import IOTask
from tests.scope_fakes import home_sim_scope
from tests.test_composite_run_e2e import headless_settings
from tests.protocol_drives import run_identity
from tests.test_run_refusal_contract import _a_closed_batch_still_writing
from tests.stock_channels import LED0, LED2
from tests.test_disk_space_helper import _stub_disk_usage

RESULT_TIMEOUT_S = 30.0


def _settings(tmp_path, **overrides):
    settings = headless_settings(tmp_path, **overrides)
    settings['separate_folder_per_channel'] = False
    return settings


@contextlib.contextmanager
def _open_session(settings):
    from _lumascope.modules.scope_session import ScopeSession

    session = ScopeSession.create(settings, simulate=True)
    try:
        scope = session.scope
        scope._led_driver.set_timing_mode('fast')
        scope._motion_driver.set_timing_mode('fast')
        scope._camera_driver.set_timing_mode('fast')
        home_sim_scope(scope)
        scope.illumination.leds_off()
        yield session
    finally:
        session.shutdown()


@pytest.fixture
def still_session(tmp_path):
    with _open_session(_settings(tmp_path)) as session:
        yield session, tmp_path


def over_the_first_well(session) -> str:
    """Move the stage over the plate's first well and return its label.

    A homed stage is off the plate's wells, and a position off them names
    no well, so a test about the well a file records puts the stage over one.
    """
    scope = session.scope
    x_mm, y_mm = scope.runtime_state.get_labware().well_position(0, 0)
    stage = scope.runtime_state.plate_to_stage(x_mm, y_mm)
    scope.motion.move_xy(x_um=stage.x_um)
    scope.motion.move_xy(y_um=stage.y_um)
    well = scope.runtime_state.target_well().well
    assert isinstance(well, PlateWell), f'the stage was moved over a well, not {well!r}'
    return well.label


def _show_summing(session, frames_summed, **values):
    """Show LED 0's channel, summing ``frames_summed`` frames: transmitted light offers no sum."""
    session.set_channel_settings(LED0, frames_summed=frames_summed, **values)
    session.show_channel(LED0)


def _capture(session, **kwargs):
    return session.manual_capture.start_save_still(**kwargs).result(timeout=RESULT_TIMEOUT_S)


def _files(session, **kwargs):
    return [still.file for still in _capture(session, **kwargs)]


class _LaneBlocker:
    """Holds a lane (the camera's, or the file lane a still's files are written on) with a task of its own until released."""

    def __init__(self, lane):
        self._release = threading.Event()
        self._running = threading.Event()
        lane.put(IOTask(action=self._hold))
        assert self._running.wait(5.0), f'the blocker never reached {lane.executor_name}'

    def _hold(self):
        self._running.set()
        self._release.wait(RESULT_TIMEOUT_S)

    def release(self):
        self._release.set()


def _wait_until_queued(session, depth):
    deadline = time.monotonic() + 5.0
    while session.camera_executor.queue_size() < depth:
        assert time.monotonic() < deadline, 'the still never reached the camera lane'
        time.sleep(0.01)


class TestWhereTheFileLands:
    def test_a_fresh_session_shows_brightfield_and_names_it_in_manual(self, still_session):
        session, tmp_path = still_session
        well = over_the_first_well(session)

        stills = _capture(session, bullseye=False, crosshairs=False)

        assert len(stills) == 1
        path = stills[0].file
        assert isinstance(path, pathlib.Path)
        assert path.parent == tmp_path / 'Manual'
        assert path.name == f'live_{well}_BF_000001.tiff'
        assert path.is_file()

    def test_a_lost_position_saves_the_image_without_a_well_and_says_so_once(
        self, still_session, monkeypatch
    ):
        # After a failed home the target cache keeps its last well, real and
        # stale. The image is still real, so it is saved -- without the well.
        from _lumascope.modules.axes import AxisState
        from _lumascope.modules.notification_center import notifications

        session, _ = still_session
        shown = []
        monkeypatch.setattr(
            notifications,
            'report_outcome',
            lambda outcome, **kwargs: shown.append(outcome.title),
        )
        with session.scope.motion._axis_state_lock:
            session.scope.motion._axis_state['X'] = AxisState.UNKNOWN

        stills = _capture(session, bullseye=False, crosshairs=False)

        assert [s.file.name for s in stills] == ['live_BF_000001.tiff']
        assert stills[0].file.is_file()
        assert stills[0].well_label is None
        assert shown == ['Position Not Recorded']

    def test_the_shown_channel_names_the_still_when_nothing_is_lit(self, still_session):
        session, _ = still_session
        session.show_channel(LED0)

        (path,) = _files(session, bullseye=False, crosshairs=False)

        assert f'_{LED0}_' in path.name
        assert read_file_record(path)['channel'] == LED0

    def test_a_second_still_takes_the_next_number(self, still_session):
        session, _ = still_session

        (first,) = _files(session, bullseye=False, crosshairs=False)
        (second,) = _files(session, bullseye=False, crosshairs=False)

        assert first.name.endswith('_000001.tiff')
        assert second.name.endswith('_000002.tiff')

    def test_a_folder_per_channel(self, tmp_path):
        settings = _settings(tmp_path)
        settings['separate_folder_per_channel'] = True
        with _open_session(settings) as session:
            session.show_channel(LED2)
            (path,) = _files(session, bullseye=False, crosshairs=False)

        assert path.parent == tmp_path / 'Manual' / LED2

    def test_the_live_format_is_the_settings(self, tmp_path):
        with _open_session(_settings(tmp_path, live_format='JPG')) as session:
            (path,) = _files(session, bullseye=False, crosshairs=False)

        assert path.suffix == '.jpg'
        assert path.read_bytes()[:2] == b'\xff\xd8'


class TestTheRenderingIsTheChannels:
    def test_a_still_is_rendered_by_its_channels_stored_false_colour(self, still_session):
        # Ex405 ships with false colour on; its stored choice, not a caller's
        # word, decides. An 8-bit fluorescence TIFF in colour carries its
        # colour as a palette; a grey one carries none.
        session, _ = still_session
        session.show_channel(LED0)
        session.set_channel_settings(LED0, false_color=False)
        (grey,) = _files(session, bullseye=False, crosshairs=False)
        session.set_channel_settings(LED0, false_color=True)
        (colour,) = _files(session, bullseye=False, crosshairs=False)

        with tifffile.TiffFile(grey) as tif:
            assert tif.pages[0].colormap is None
        with tifffile.TiffFile(colour) as tif:
            assert tif.pages[0].colormap is not None

    def test_a_client_naming_the_rendering_is_refused_on_the_wire(self, still_session):
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        session, tmp_path = still_session
        with TestClient(build_app(session)) as client:
            answer = client.post(
                '/api/v1/manual_capture/start_save_still',
                json={'bullseye': False, 'crosshairs': False, 'false_color_on': True},
            )

        assert answer.status_code == 422, answer.text
        (unfit,) = answer.json()['errors']
        assert (unfit['loc'][-1], unfit['type']) == ('false_color_on', 'extra_forbidden')
        assert not (tmp_path / 'Manual').exists(), 'nothing was captured'


class TestOverlays:
    def test_a_still_that_does_not_say_which_overlays_it_wants_is_refused(self, still_session):
        """Whether the marked copy is wanted is the caller's word, which no
        default may give for it: a GUI that forgot its Crosshairs toggle would
        save no marked copy and nobody would be told. A call that leaves the
        two out is refused before anything is taken, in-process and on the
        wire, and the next still that says them is taken."""
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        session, tmp_path = still_session

        with pytest.raises(TypeError, match='bullseye') as missing:
            session.manual_capture.start_save_still()
        assert 'crosshairs' in str(missing.value)
        with TestClient(build_app(session)) as client:
            answer = client.post('/api/v1/manual_capture/start_save_still', json={})
            jobs = client.get('/api/v1/jobs').json()

        assert answer.status_code == 422, answer.text
        assert answer.json()['reason'] == 'invalid_request'
        assert sorted(unfit['loc'][-1] for unfit in answer.json()['errors']) == [
            'bullseye',
            'crosshairs',
        ]
        assert jobs == [], 'no job was started'
        assert not (tmp_path / 'Manual').exists(), 'nothing was captured'
        assert len(_files(session, bullseye=False, crosshairs=False)) == 1

    def test_an_overlay_is_a_second_file_from_the_same_capture(self, still_session):
        session, _ = still_session

        raw, overlay = _files(session, bullseye=False, crosshairs=True)

        assert overlay.name == raw.name.replace('.tiff', '_overlay.tiff')
        raw_pixels = read_tiff_with_legacy_collapse(raw)
        overlay_pixels = read_tiff_with_legacy_collapse(overlay)
        center = raw_pixels.shape[1] // 2
        assert overlay_pixels[:, center - 1 : center + 1].min() == 255
        assert raw_pixels[:, center - 1 : center + 1].min() < np.iinfo(raw_pixels.dtype).max, (
            'the unmarked file carries the crosshairs'
        )

    def test_a_still_answers_the_tuple_its_signature_declares(self, still_session):
        """The operation's result is ``tuple[SavedStill, ...]``, the unmarked
        file first, as ``start_save_still`` declares it: a caller comparing it
        with a tuple, or a type checker, reads what it was promised."""
        session, _ = still_session

        stills = session.manual_capture.start_save_still(bullseye=False, crosshairs=True).result(
            timeout=RESULT_TIMEOUT_S
        )

        assert type(stills) is tuple
        assert [still.file.name.endswith('_overlay.tiff') for still in stills] == [False, True]

    def test_a_summed_capture_saves_its_overlay(self, tmp_path):
        """A lit 12-bit frame summed three times peaks above 4095; the
        overlay's 8-bit rendering must scale against the summed depth, since
        scaling against the per-frame depth refuses the frame."""
        settings = _settings(tmp_path)
        settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
        with _open_session(settings) as session:
            _show_summing(session, 3)
            # At the sample: homing leaves Z at the floor, where the
            # simulated specimen is a defocused blur with no bright detail.
            sample_z = session.scope._camera_driver.get_nominal_focal_z()
            session.scope.motion.move_z(sample_z)
            session.scope.illumination.led_on(LED0, 200.0)
            paths = _files(session, bullseye=True, crosshairs=True)
            peak = int(read_tiff_with_legacy_collapse(paths[0]).max())

        assert peak > 4095, f'the summed frame never left the per-frame range (peak {peak})'

        assert len(paths) == 2
        assert all(p.is_file() for p in paths)

    @pytest.mark.parametrize('output_format', [OutputFormat.TIFF, OutputFormat.OME_TIFF])
    def test_an_overlay_file_states_a_derived_files_record_and_names_its_marks(
        self, still_session, output_format
    ):
        """The marked copy is a rendering of the capture, not the capture: its
        file names what was drawn and states none of the capture's own facts,
        and agrees with the unmarked file on every other. The unmarked file
        keeps its capture facts and names no marks."""
        session, _ = still_session
        session.set_setting('image_output_format.live', output_format)

        for bullseye, crosshairs, marks in (
            (True, False, 'bullseye'),
            (False, True, 'crosshairs'),
            (True, True, 'bullseye+crosshairs'),
        ):
            raw, overlay = _files(session, bullseye=bullseye, crosshairs=crosshairs)
            still, copy = read_file_record(raw), read_file_record(overlay)

            assert copy.pop('algorithm', None) == marks
            assert 'algorithm' not in still
            of_the_capture = {k for k in still if FILE_FACTS[k].kind is FactKind.CAPTURE}
            assert 'timestamp_iso' in of_the_capture
            assert copy.pop('datetime') >= still.pop('datetime')
            assert copy == {k: v for k, v in still.items() if k not in of_the_capture}, marks


class TestTheStillSendsItsSavedFrame:
    def test_a_summed_still_sends_the_frame_its_file_holds_once_its_file_is_written(self, tmp_path):
        settings = _settings(tmp_path)
        settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
        sent = []

        def _captured(captured):
            written = sorted((tmp_path / 'Manual').glob('live_*'))
            sent.append(
                (
                    captured.image,
                    captured.frames_summed,
                    captured.frame_significant_bits,
                    captured.channel,
                    written,
                )
            )

        with _open_session(settings) as session:
            _show_summing(session, 3)
            (still,) = _capture(
                session,
                bullseye=False,
                crosshairs=False,
                events=RunEvents(frame_captured=_captured),
            )

        assert len(sent) == 1, sent
        image, frames_summed, bits, channel, written = sent[0]
        assert written == [still.file], 'the frame is sent once its file is written'
        assert np.array_equal(image, read_tiff_with_legacy_collapse(still.file))
        assert not image.flags.writeable
        assert (frames_summed, bits, channel) == (
            3,
            still.record.frame_significant_bits,
            LED0,
        )

    def test_a_handlers_raise_fails_nothing_and_is_reported_once(self, still_session, monkeypatch):
        from _lumascope.modules.notification_center import notifications

        session, _ = still_session
        reported = []
        monkeypatch.setattr(
            notifications, 'report_outcome', lambda e, **kwargs: reported.append((e, kwargs))
        )
        failure = ValueError('a display that cannot draw it')

        def _captured(_captured):
            raise failure

        stills = _capture(
            session, bullseye=False, crosshairs=False, events=RunEvents(frame_captured=_captured)
        )

        assert stills[0].file.is_file()
        assert reported == [(failure, {'solicited': False, 'category': 'frame_captured'})]


class TestASumIsTakenBackToBack:
    def test_a_summed_still_spans_its_own_frames(self, tmp_path):
        """A still summing four frames takes four of the camera's frames from
        its first to its last: the camera paces a sum, so nothing waits
        between its frames or after the last.

        Counted in the camera's own frames from the first summed frame to
        the capture's return, which leaves out the still's start and its
        file's write; one frame of slack for the frame under way at the end."""
        sum_count = 4
        settings = _settings(tmp_path)
        with _open_session(settings) as session:
            _show_summing(session, sum_count, exposure_ms=50.0)
            # The simulated camera's hand-over ordinal is the frame count
            # the claim is made in.
            camera = session.scope._camera_driver
            imaging = session.scope.imaging
            seq_at_each_frame = []
            spans = []
            real_capture = imaging.capture_holding_channel_on_lane

            # The real capture, observed: the span runs from the sum's first
            # frame, which the sum's own per-frame callback marks, to the return.
            def observed(*args, sum_iteration_callback, **kwargs):
                def marked(progress):
                    seq_at_each_frame.append(camera.grab().seq)
                    sum_iteration_callback(progress)

                taken = real_capture(*args, sum_iteration_callback=marked, **kwargs)
                spans.append(camera.grab().seq - seq_at_each_frame[0])
                return taken

            imaging.capture_holding_channel_on_lane = observed
            still = _capture(session, bullseye=False, crosshairs=False)[0]

        assert still.record.frames_summed == sum_count
        assert len(spans) == 1, f'the still took {len(spans)} captures, not one'
        assert spans[0] <= sum_count, (
            f"a still summing {sum_count} frames spanned {spans[0]} of the camera's "
            'frames past its first: something waits between the frames of a sum '
            f'(the camera at each summed frame: {seq_at_each_frame})'
        )


class TestRefusalsAndFailures:
    def test_a_still_has_no_stop_so_stop_leaves_it_to_finish(self, still_session):
        """A still is an ``Operation`` with no stop: ``stop()`` while it is
        on the lane does nothing, and the still is written (Eric 2026-10-13:
        refusing it "seems rude")."""
        session, _ = still_session
        blocker = _LaneBlocker(session.camera_executor)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert still.stop() is None
            assert not still.done()
        finally:
            blocker.release()
        assert still.result(timeout=RESULT_TIMEOUT_S)[0].file.is_file()

    def test_a_second_still_while_one_is_in_flight_is_refused(self, still_session):
        session, _ = still_session
        blocker = _LaneBlocker(session.camera_executor)
        try:
            first = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert refused.value.reason == 'capture_in_flight'
        finally:
            blocker.release()
        assert first.result(timeout=RESULT_TIMEOUT_S)[0].file.is_file()
        assert not session.manual_capture.in_flight

    @pytest.mark.slow
    def test_the_guard_holds_until_the_lane_body_ends_not_the_callers_wait(self, tmp_path):
        """A slow still -- summed frames, each a 400 ms exposure --
        is still running on the lane when its caller stops waiting; a second
        press then must not start a still beside it."""
        settings = _settings(tmp_path)
        with _open_session(settings) as session:
            _show_summing(session, 3, exposure_ms=400.0)
            body_running = threading.Event()
            original = session.manual_capture._take

            def observed(request):
                body_running.set()
                return original(request)

            session.manual_capture._take = observed
            first = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert body_running.wait(5.0), 'the still never started on the lane'
            with pytest.raises(concurrent.futures.TimeoutError):
                first.result(timeout=0.1)

            assert session.manual_capture.in_flight
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert refused.value.reason == 'capture_in_flight'
            first.result(timeout=RESULT_TIMEOUT_S)
            assert not session.manual_capture.in_flight

    def test_a_still_while_a_run_holds_the_camera_is_refused_at_the_call(self, still_session):
        session, _ = still_session
        held = session._activity_claim.try_claim('protocol', run=run_identity())
        assert held is not None
        try:
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        finally:
            held.release()
        assert refused.value.reason == 'scope_held'
        assert not session.manual_capture.in_flight, 'a refused still kept the guard'

    def test_a_still_queued_when_the_scope_disconnects_is_refused_and_frees_the_guard(
        self, still_session
    ):
        """The camera lane closes as the scope disconnects; a still it held
        queued is refused saying so, not left with its caller and the guard
        waiting."""
        session, _ = still_session
        blocker = _LaneBlocker(session.camera_executor)
        try:
            future = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            _wait_until_queued(session, 1)
            session.camera_executor.shutdown(wait=False)
        finally:
            blocker.release()
        with pytest.raises(HardwareCommandRefusedError) as refused:
            future.result(timeout=RESULT_TIMEOUT_S)
        assert refused.value.reason == 'scope_disconnected'
        assert not session.manual_capture.in_flight, 'a refused still kept the guard'

    @pytest.mark.slow
    def test_no_frame_raises_the_captures_own_failure(self, still_session):
        session, tmp_path = still_session
        session.scope.simulation.stall_stream(0.0, 600.0)

        future = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)

        with pytest.raises(CaptureFailedError) as failed:
            future.result(timeout=RESULT_TIMEOUT_S)
        assert failed.value.reason == 'no_frame', (
            "the still raises the capture's own reason, not a save-time placeholder"
        )
        assert not list((tmp_path / 'Manual').glob('*.tiff'))
        assert not session.manual_capture.in_flight

    def test_a_stopped_feed_is_refused_as_not_streaming(self, still_session):
        session, tmp_path = still_session
        session.scope._camera_driver.stop_grabbing()

        future = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)

        with pytest.raises(HardwareCommandRefusedError) as refused:
            future.result(timeout=RESULT_TIMEOUT_S)
        assert refused.value.reason == 'camera_not_streaming'
        assert not list((tmp_path / 'Manual').glob('*.tiff'))
        assert not session.manual_capture.in_flight

    def test_a_still_to_a_drive_short_of_room_is_refused_and_writes_nothing(
        self, still_session, monkeypatch
    ):
        """Judged as a run's write is, on the file lane once the frame is taken."""
        session, tmp_path = still_session
        # a stand-in by design: the simulator has no drive of its own to
        # fill; the one reading of free space answers 100 MB.
        monkeypatch.setattr(common_utils.psutil, 'disk_usage', _stub_disk_usage(100 * 1024**2))

        future = session.manual_capture.start_save_still(bullseye=False, crosshairs=True)

        with pytest.raises(PathRefusedError) as refused:
            future.result(timeout=RESULT_TIMEOUT_S)
        assert refused.value.reason == 'no_room_to_write'
        assert not list((tmp_path / 'Manual').glob('*.*'))
        assert not session.manual_capture.in_flight


class TestTheWaitingForm:
    def test_save_still_returns_once_every_file_is_on_disk(self, still_session):
        session, _ = still_session

        stills = session.manual_capture.save_still(bullseye=False, crosshairs=True)

        assert type(stills) is tuple
        assert [still.file.name.endswith('_overlay.tiff') for still in stills] == [False, True]
        assert all(still.file.is_file() for still in stills)
        assert not session.manual_capture.in_flight

    def test_save_still_on_a_lane_worker_is_refused_before_it_starts(self, still_session):
        """The still is camera-lane work, so a lane's worker waiting for it
        could be waiting behind itself; it is refused before anything is
        queued, and the session can take a still at once after."""
        session, tmp_path = still_session
        answered = concurrent.futures.Future()

        def on_the_lane():
            try:
                answered.set_result(
                    session.manual_capture.save_still(bullseye=False, crosshairs=False)
                )
            except Exception as raised:
                answered.set_exception(raised)

        session.camera_executor.put(IOTask(action=on_the_lane))

        with pytest.raises(BlockingCallRefusedError) as refused:
            answered.result(timeout=RESULT_TIMEOUT_S)
        assert (refused.value.reason, refused.value.member) == ('blocking_on_worker', 'save_still')
        assert not (tmp_path / 'Manual').exists()
        assert _files(session, bullseye=False, crosshairs=False)[0].is_file()


def _after_the_lanes_queue(session):
    """Return once the camera lane, then the file lane, has run everything queued before this call.

    Each lane is serial, so a marker put now runs after what it holds; the
    camera stage puts the still's write on the file lane before it ends, so
    the file lane's marker, put after the camera lane's ran, runs after it.
    """
    for lane in (session.camera_executor, session.file_io_executor):
        done = threading.Event()
        lane.put(IOTask(action=done.set))
        assert done.wait(RESULT_TIMEOUT_S), f'{lane.executor_name} never reached the marker'


class TestAStillIsWaitedForWithinItsBound:
    """The still's wait is bounded: past it the caller is told the still is
    still running, and the still may yet be taken and saved."""

    @pytest.fixture
    def short_bound(self, monkeypatch):
        # a stand-in by design: the bound's size is not what these tests pin,
        # only what the caller is told when it runs out. The still's bound is
        # called through, cut short; every other bounded call keeps its own.
        from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

        bounded = SequentialIOExecutor.bounded

        def cut_short(self, waiter, member, bound_s):
            if member == 'manual_capture.start_save_still':
                bound_s = 0.2
            return bounded(self, waiter, member, bound_s)

        monkeypatch.setattr(SequentialIOExecutor, 'bounded', cut_short)

    def test_a_still_past_its_bound_is_told_still_running_and_is_saved_after(
        self, still_session, short_bound
    ):
        session, tmp_path = still_session
        blocker = _LaneBlocker(session.camera_executor)
        try:
            operation = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            with pytest.raises(LaneCallStillRunningError) as overran:
                operation.result(timeout=RESULT_TIMEOUT_S)
            assert overran.value.reason == 'call_overran'
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert refused.value.reason == 'capture_in_flight'
        finally:
            blocker.release()
        _after_the_lanes_queue(session)

        assert not session.manual_capture.in_flight
        assert len(list((tmp_path / 'Manual').glob('*.tiff'))) == 1

    def test_a_still_whose_write_runs_past_its_bound_is_told_still_running_and_is_saved_after(
        self, still_session, short_bound
    ):
        session, tmp_path = still_session
        files = _LaneBlocker(session.file_io_executor)
        try:
            operation = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            with pytest.raises(LaneCallStillRunningError) as overran:
                operation.result(timeout=RESULT_TIMEOUT_S)
            assert overran.value.reason == 'call_overran'
            # Capture stays refused until the write really ends, never only
            # until the bound.
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert refused.value.reason == 'capture_in_flight'
        finally:
            files.release()
        _after_the_lanes_queue(session)

        assert not session.manual_capture.in_flight
        assert len(list((tmp_path / 'Manual').glob('*.tiff'))) == 1

    def test_a_still_past_its_bound_then_refused_unrun_frees_the_guard(
        self, still_session, short_bound
    ):
        session, _ = still_session
        blocker = _LaneBlocker(session.camera_executor)
        try:
            operation = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            with pytest.raises(LaneCallStillRunningError):
                operation.result(timeout=RESULT_TIMEOUT_S)
            # The lane answers what it will not run as it closes, and the
            # guard goes with it.
            session.camera_executor.shutdown(wait=False)
        finally:
            blocker.release()

        assert not session.manual_capture.in_flight, 'a refused still kept the guard'


class TestTheRecordIsTheCapturesMoment:
    def test_a_gain_write_queued_during_the_still_does_not_reach_its_record(self, still_session):
        session, _ = still_session
        session.scope.camera.set_gain_db(1.0)
        blocker = _LaneBlocker(session.camera_executor)
        try:
            future = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            # The still is queued behind the blocker before the write is sent.
            _wait_until_queued(session, 1)
            writer = threading.Thread(target=session.scope.camera.set_gain_db, args=(20.0,))
            writer.start()
        finally:
            blocker.release()
        (still,) = future.result(timeout=RESULT_TIMEOUT_S)
        path = still.file
        writer.join(RESULT_TIMEOUT_S)

        assert read_file_record(path)['gain_db'] == pytest.approx(1.0)


class TestTheCameraIsFreeWhileAStillIsWritten:
    """A still's files are written on the file lane, after its frame is taken
    on the camera lane: a camera write waits for the frame, never for the
    files. The file lane is held, as a slow save drive holds it, by a task of
    its own ahead of the still's write."""

    def test_a_gain_write_is_answered_before_the_stills_files_are_written(self, still_session):
        session, _ = still_session
        files = _LaneBlocker(session.file_io_executor)
        try:
            still = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            # Queued behind the still's frame on the camera lane, answered
            # once the frame is taken.
            session.scope.camera.set_gain_db(5.0)
            assert not still.done(), "the gain write waited for the still's files"
            assert session.manual_capture.in_flight
        finally:
            files.release()
        (saved,) = still.result(timeout=RESULT_TIMEOUT_S)
        assert saved.file.is_file()

    def test_settings_changed_while_the_files_are_written_change_nothing_in_them(
        self, still_session
    ):
        session, _ = still_session
        camera = session.scope.camera
        camera.set_gain_db(1.0)
        exposure_ms = camera.read_exposure_ms()
        sent = []
        files = _LaneBlocker(session.file_io_executor)
        try:
            still = session.manual_capture.start_save_still(
                bullseye=False,
                crosshairs=False,
                events=RunEvents(frame_captured=lambda frame: sent.append(frame.image)),
            )
            # Each answered while the still's files wait on the held lane.
            camera.set_gain_db(20.0)
            camera.set_exposure_ms(exposure_ms * 2)
            session.show_channel(LED0)
            assert not still.done()
        finally:
            files.release()
        (saved,) = still.result(timeout=RESULT_TIMEOUT_S)

        record = read_file_record(saved.file)
        assert (record['channel'], record['gain_db'], record['exposure_ms']) == (
            'BF',
            pytest.approx(1.0),
            pytest.approx(exposure_ms),
        )
        assert np.array_equal(read_tiff_with_legacy_collapse(str(saved.file)), sent[0])

    def test_a_second_still_while_the_first_is_written_is_refused_then_taken(self, still_session):
        session, _ = still_session
        files = _LaneBlocker(session.file_io_executor)
        try:
            first = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            # Answered once the first still's frame is taken: only its files
            # are left.
            session.scope.camera.set_gain_db(1.0)
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            assert refused.value.reason == 'capture_in_flight'
        finally:
            files.release()
        first.result(timeout=RESULT_TIMEOUT_S)

        assert _files(session, bullseye=False, crosshairs=False)[0].is_file()

    def test_the_frame_is_sent_on_the_file_lane_once_its_file_is_on_disk(self, still_session):
        session, tmp_path = still_session
        seen = []

        def sent(_frame):
            seen.append(
                (
                    threading.current_thread().name,
                    len(list((tmp_path / 'Manual').glob('*.tiff'))),
                )
            )

        _capture(session, bullseye=False, crosshairs=False, events=RunEvents(frame_captured=sent))

        assert seen == [(session.file_io_executor.executor_name, 1)]

    def test_a_still_behind_a_finished_runs_stalled_writer_is_refused_at_the_call(
        self, still_session
    ):
        session, tmp_path = still_session
        # A stand-in by design: a closed batch whose write never runs is the
        # simulator's only drain that stays open, as the build's and the
        # run's own refusal tests hold it.
        runner = session._sequenced_capture_runner
        stalled = _a_closed_batch_still_writing(stuck_write=('frame_0001.tiff', 45.0))
        held, runner._write_batch = runner._write_batch, stalled
        try:
            with pytest.raises(HardwareCommandRefusedError) as refused:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
        finally:
            runner._write_batch = held

        assert refused.value.reason == 'files_writing_stalled'
        assert refused.value.remedy == FileWriterStalledError.recovery(1)
        assert 'Recover the file writer before taking a still' in str(refused.value)
        assert not session.manual_capture.in_flight
        assert not (tmp_path / 'Manual').exists()


class TestTheStillIsMadeAfterThePendingWrites:
    def test_a_still_after_an_led_write_is_drained_past_it(self, still_session):
        """A manual still saves a frame made after every pending change: an
        LED change (the owner's ``invalidate('led')``, which every LED write
        makes) is owed its frames, and the still saves a frame that counts
        for it, as its record says. A still grabbed without the wait (a bare
        capture_image) would save a frame that may have integrated before
        the LED changed. The record, not the frames the drain took: frames
        delivered between the change and the capture count toward it too."""
        session, _ = still_session
        imaging = session.scope.imaging
        # A first still drains whatever bring-up left pending, so the
        # second has the LED change alone to wait out.
        _capture(session, bullseye=False, crosshairs=False)
        imaging._frame_validity.invalidate('led', began_ns=None)

        (still,) = _capture(session, bullseye=False, crosshairs=False)

        led = next(j for j in still.record.judgments if j.change.source == 'led')
        assert led.counts, f'the still was not made past the LED write: {led}'


class TestAStillReturnsItsRecord:
    """A still's result is its file with the instrument's record of it,
    built at the capture, so a JPG -- whose file embeds none of it -- says
    where and how it was taken as a TIFF does."""

    # parametrize-justified: each format is its own writer branch, and a JPG
    # embeds no metadata, so its record is the capture's alone.
    @pytest.mark.parametrize('live_format', ['TIFF', 'OME-TIFF', 'JPG'])
    def test_each_format_returns_its_file_with_the_record(self, tmp_path, live_format):
        with _open_session(_settings(tmp_path, live_format=live_format)) as session:
            well = over_the_first_well(session)
            x_mm, y_mm = session.scope.runtime_state.get_labware().well_position(0, 0)
            objective_id, _ = session.scope.runtime_state.resolve_current_objective()

            (still,) = _capture(session, bullseye=False, crosshairs=False)

        assert still.file.is_file()
        assert still.output_format == live_format
        assert type(still.output_format) is OutputFormat
        assert still.channel == 'BF'
        assert still.objective_id == objective_id
        assert still.well_label == well
        assert still.x_mm == pytest.approx(x_mm, abs=0.01)
        assert still.y_mm == pytest.approx(y_mm, abs=0.01)
        assert still.z_um is not None
        assert still.record.frames_summed == 1
        assert still.significant_bits == 8
        assert 0 <= still.statistics.minimum <= still.statistics.maximum <= 255

    def test_the_statistics_are_the_saved_pixels(self, still_session):
        from _lumascope.modules.image_utils import image_statistics, load_pixels

        session, _ = still_session

        (still,) = _capture(session, bullseye=False, crosshairs=False)

        pixels, bits, _ = load_pixels(still.file)
        assert bits == still.significant_bits
        assert still.statistics == image_statistics(pixels)

    def test_an_overlay_copy_states_its_own_pixels_and_its_frames_record(self, still_session):
        session, _ = still_session

        raw, overlay = _capture(session, bullseye=False, crosshairs=True)

        assert overlay.record == raw.record
        assert overlay.significant_bits == 8
        # The crosshairs are drawn white, so the copy reaches full scale.
        assert overlay.statistics.maximum == 255
        assert overlay.statistics != raw.statistics

    def test_the_record_is_the_jobs_result_on_the_wire(self, still_session):
        from fastapi.testclient import TestClient

        from _lumascope.rest.app import build_app

        session, _ = still_session
        with TestClient(build_app(session)) as client:
            job = client.post(
                '/api/v1/manual_capture/start_save_still',
                json={'bullseye': False, 'crosshairs': False},
            ).json()
            ended = client.get(f'/api/v1/jobs/{job["id"]}', headers={'Prefer': 'wait=30'}).json()

        assert ended['status'] == 'completed', ended
        (still,) = ended['result']
        # The homed stage stands over D6 of the default plate, at the
        # template's stage offset.
        assert still['file']['name'] == 'Manual/live_D6_BF_000001.tiff'
        assert still['channel'] == 'BF'
        assert still['record']['frames_summed'] == 1
        assert set(still['statistics']) == {
            'minimum',
            'maximum',
            'mean',
            'standard_deviation',
            'percentile_1',
            'median',
            'percentile_99',
        }


def _pearson(a, b) -> float:
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


class TestTheObjectiveAStillStates:
    @pytest.mark.slow
    def test_a_turret_change_during_the_still_is_the_objective_its_file_states(self, tmp_path):
        """A still's file states the objective its frame came through.

        A turret change asked while a still's sum is under way is waited out
        by the grab, so the frame comes through the objective the change
        turns in; the file, and the still the operation answers, state that
        one, never the one in the light path when the still was asked. Which
        objective the frame came through is read from its pixels, against a
        still taken through each: the simulator draws the specimen at the
        objective in the light path.
        """
        settings = _settings(tmp_path)
        # Sixteen bits, so ten summed frames keep the specimen's detail; ten
        # frames, so the change, asked once the sum is under way, starts
        # before it ends: the case is a change during the still.
        settings['image_mode'] = image_mode.ImageMode.SCIENTIFIC
        with _open_session(settings) as session:
            _show_summing(session, 10)
            capture = session.manual_capture
            # At the sample, where the two objectives draw different images.
            session.scope.motion.move_z(session.scope._camera_driver.get_nominal_focal_z())
            session.scope.illumination.led_on(LED0, 200.0)
            references = {}
            for objective_id in ('10x Oly', '20x Oly'):
                session.select_objective(objective_id)
                (reference,) = _capture(session, bullseye=False, crosshairs=False)
                references[objective_id] = reference
            session.select_objective('10x Oly')

            operation = capture.start_save_still(bullseye=False, crosshairs=False)
            # The sum's progress is published from before its first frame,
            # after the still has asked which objective is in the light path.
            deadline = time.monotonic() + RESULT_TIMEOUT_S
            while capture.sum_progress is None:
                assert time.monotonic() < deadline, 'the still never began its sum'
                time.sleep(0.005)
            turn = session.start_select_objective('20x Oly')
            (still,) = operation.result(timeout=RESULT_TIMEOUT_S)
            turn.result(timeout=RESULT_TIMEOUT_S)

        image = read_tiff_with_legacy_collapse(still.file)
        likeness = {
            objective_id: _pearson(image, read_tiff_with_legacy_collapse(reference.file))
            for objective_id, reference in references.items()
        }
        came_through = max(likeness, key=likeness.get)
        assert came_through == '20x Oly', f'the change was not during the still: {likeness}'
        assert still.objective_id == came_through, likeness
        assert (
            read_file_record(still.file)['objective']
            == read_file_record(references[came_through].file)['objective']
        )
