# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Contract tests for the manual recording controller.

The controller is the caller-shaped half of manual recording: settings
snapshot, per-leg write edges (real production writes into tmp_path),
typed start refusals, the rolling disk floor, the duration backstop, and the
post-drain finish. The engine underneath is the real one; the camera is
a stub delivering frames straight into the registered listener.
"""

import copy
import itertools
import json
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from _lumascope.modules.activity_claim import ActivityClaim
import _lumascope.modules.manual_recording as manual_recording_module
from _lumascope.drivers import host_clock
import _lumascope.modules.stack_builder as stack_builder_module
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.exceptions import RecordingRefusedError
from _lumascope.modules.image_utils import read_file_record
from _lumascope.modules.channel_record import load_scope_models
from _lumascope.modules.lumascope_api.illumination import LedReading, LedState
from _lumascope.modules.lumascope_api.frame_record import ClockMapping
from _lumascope.modules.manual_recording import ManualRecordingController
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.recording_frames import MANUAL_HYPERSTACK_FILENAME
from _lumascope.modules.scope_capabilities import FrameSize
from _lumascope.modules.video_cadence import stall_threshold_s
import _lumascope.modules.common_utils as common_utils
from tests.disk_fakes import PLENTY_MB, free_space_is, free_space_unreadable, the_start_finds_room
from tests.scope_fakes import identity_with_layers
from tests.settings_fixtures import complete_settings
from tests.video_engine_harness import FakeClock, ManualFireScheduler, NotifyRecorder
from tests.camera_fakes import delivered_frame
from _lumascope.modules.lumascope_api import AxisPosition
from _lumascope.modules.axes import AxisState
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.image_mode import OutputFormat, RecordingFormat
from tests.frame_records import plate
from tests.objective_records import objective
from tests.post_processing_lane import a_post_processing_api
from tests.stock_channels import LED0, LED1, LED2

TICK_HZ = 1_000_000_000

# The layers the stock models carry, read from the units' own rows: the
# release lists keys (Ex550, Ex640) that no stock model has.
_STOCK_LAYERS = tuple(
    dict.fromkeys(
        record.key_name for model in load_scope_models().values() for record in model.channels
    )
)


# The test's own builds, a real lane per test (``_a_lane_of_builds``).
_builds = None


@pytest.fixture(autouse=True)
def _a_lane_of_builds(monkeypatch):
    # make_controller is called inside each test, so the lane is handed to it
    # through the module, set and restored per test, and shut down after.
    with a_post_processing_api() as api:
        monkeypatch.setattr(sys.modules[__name__], '_builds', api)
        yield


@pytest.fixture(autouse=True)
def _healthy_disk(monkeypatch):
    # The disk probe would report this machine's free space; the default
    # here reports ample free disk and the floor tests re-patch.
    free_space_is(monkeypatch, PLENTY_MB)


class _FakeCamera:
    def __init__(self, exposure_ms=100.0, width=32, height=24):
        self.active = True
        self.exposure_ms = exposure_ms
        self._frame_size = FrameSize(width, height)
        # Read at recording start to resolve the frames' image scale.
        self.binning = 1
        # Read as each recorded frame arrives: a camera without the mode.
        self.high_conversion_gain = False

    @property
    def longest_exposure_ms(self):
        # No auto-gain arm in this fake: the exposure in force is the cache.
        return self.exposure_ms

    @property
    def frame_size(self):
        return self._frame_size

    def get_held_channel(self):
        # Read as each recorded frame arrives; this fake holds no layer's
        # settings.
        return None

    def run_auto_gain_for_a_recording(self):
        # No auto-gain arm in this fake: no lock to turn a loop back on from.
        return None

    def refuse_camera_not_connected(self, member):
        # a stand-in by design: this camera is always connected; a start with
        # none is refused on the simulated scope
        # (test_a_camera_command_with_no_camera_is_refused.py).
        return None


class _FakeImaging:
    def __init__(self):
        self.listener = None
        # The camera's clock is the test's clock: ``feed_frames`` stamps a
        # frame's tick as the clock's reading, so this mapping carries a tick
        # to that reading. None is a camera without a latch.
        self.mapping = ClockMapping(
            host_ns=0, camera_ticks=0, tick_hz=TICK_HZ, uncertainty_ns=0, wall_ns=0
        )

    def map_camera_clock(self):
        return self.mapping

    @staticmethod
    def steady_clock(clock):
        """The host's steady clock this mapping is anchored on, read off the
        test's clock: the steady clock at ``clock``'s reading maps through the
        mapping to that same reading, so a start read through the mapping is
        the clock's reading, as a frame's time is."""
        return lambda: round(clock() * 1e9)

    def changes_in_force(self, exclude_sources=()):
        # This scope records no change, so a recording's wait before its
        # first frame ends at once; the wait itself is pinned on the
        # simulated scope (test_a_recording_keeps_no_frame_from_before_a_change.py).
        return True

    def changes_in_force_limit_s(self, exclude_sources=()):
        return 3.0

    def add_frame_listener(self, listener, name=None):
        self.listener = listener

    def remove_frame_listener(self, listener):
        # Equality, not identity. A bound method is a fresh object on every
        # attribute access, so `is` never matches one that was stored
        # earlier; the production API keys its wrapper dict by the callable
        # and removes by equality, and a fake that removes by identity
        # would report a leaked listener the real path does not have.
        if self.listener == listener:
            self.listener = None


class _FakeMotion:
    def __init__(self):
        # Every axis knows its position unless a test loses one.
        self.unknown = {}
        # Stage micrometres; a test moves the stage by writing here.
        self.positions = {'X': 1000.0, 'Y': 2000.0, 'Z': 3.0}
        # 'moving' / 'homing' per axis when a test sets it; idle otherwise.
        self.states = {}

    @property
    def axes_without_position(self):
        return dict(self.unknown)

    def get_current_position(self):
        return dict(self.positions)

    @property
    def axis_positions(self):
        out = {}
        for ax, pos in self.positions.items():
            state = self.unknown.get(ax) or self.states.get(ax, AxisState.IDLE)
            known = state in (AxisState.IDLE, AxisState.MOVING)
            out[ax] = AxisPosition(state, pos if known else None)
        return out

    @property
    def turret_status(self):
        # A scope with no turret.
        return None


class _FakeIllumination:
    """Commanded LED state, the shape led_states returns.

    None models a scope with no LED board installed, which is what the
    real accessor returns in that case.
    """

    def __init__(self, lit=None, board=True):
        self._board = board
        self._lit = lit

    # One reading per board address, address order, each named by the
    # layer the unit's identity gives it; the two trailing addresses are
    # named by no layer, as on an EL-0940 board.
    _NAMES = (LED0, LED1, LED2, 'BF', 'PC', 'DF', None, None)

    @property
    def led_states(self):
        if not self._board:
            return None
        return tuple(
            LedReading(address, name, LedState.LIT, 100.0)
            if name is not None and name == self._lit
            else LedReading(address, name, LedState.DARK, None)
            for address, name in enumerate(self._NAMES)
        )


class _FakeRuntimeState:
    """The objective and plate a recording reads at its start.

    Without an app context these tests resolve to no scale, which is the
    honest-degradation path; the attribute still has to exist because the
    recording start reads it the same way the still-save path does.
    """

    def __init__(self, focal_length=9.0):
        self._objective = objective(focal_length_mm=focal_length)

    def get_labware(self):
        return plate()

    def get_current_objective(self):
        return self._objective

    def resolve_current_objective(self):
        return 'fake', self._objective

    def stage_to_plate(self, x_um, y_um):
        # A stand-in transform, distinct from the identity so a stage number
        # recorded as a plate one shows.
        return PlateLocation(x_mm=x_um / 1000.0 + 0.5, y_mm=y_um / 1000.0 + 0.5, z_um=None)

    def plate_transform(self):
        return self.stage_to_plate


class _FakeScope:
    def __init__(self, lit=None, board=True, **camera_kwargs):
        self.camera = _FakeCamera(**camera_kwargs)
        self.imaging = _FakeImaging()
        self.motion = _FakeMotion()
        self.illumination = _FakeIllumination(lit=lit, board=board)
        self.runtime_state = _FakeRuntimeState()
        # What a frame's file reads of the scope that does not change while it
        # waits to be written: the objective's catalogue entry, and the motor
        # board's identity, which this scope does not report.
        self.objective_helper = SimpleNamespace(
            get_objective_info=lambda objective_id: self.runtime_state.get_current_objective()
        )
        self.diagnostics = SimpleNamespace(motor_info=SimpleNamespace(serial_number=None))
        # Every layer a stock model carries: the recording's start asks the
        # scope has the layer it is named for, and these tests name the
        # LS850's layers and Lumi.
        self.channel_identity = identity_with_layers(_STOCK_LAYERS, model='LS850')
        # A scope that reports no optics: the recording start resolves its
        # scale off these and writes none, the honest-degradation path.
        self.capabilities = SimpleNamespace(
            has_turret=False,
            sensor_pitch_um=None,
            lens_focal_length_mm=None,
            camera_model='testcam-9000',
            camera_serial_number='TC9K-001',
            camera_timestamp_tick_hz=TICK_HZ,
        )


def make_settings(tmp_path, *, recording_format=RecordingFormat.FRAMES, max_fps=0, duration_s=60):
    return complete_settings(
        live_folder=str(tmp_path),
        video_recording_format=recording_format.value,
        video={
            'max_fps': max_fps,
            'max_duration_s': duration_s,
            'timestamp_overlay': True,
        },
    )


def make_controller(
    tmp_path,
    *,
    scope=None,
    clock=None,
    elapsed_clock=None,
    lit=None,
    shown='BF',
    claim=None,
    post_processing=None,
    settings=None,
    on_saved=lambda folder: None,
    false_color=None,
    **settings_kwargs,
):
    # A test outside this module hands its own lane: this module's is set
    # only for its own tests.
    scope = scope or _FakeScope(lit=lit)
    clock = clock or FakeClock()
    store = settings if settings is not None else make_settings(tmp_path, **settings_kwargs)
    if false_color is not None:
        # The shown channel's stored choice, which the recording renders by.
        store[shown]['false_color'] = false_color
    controller = ManualRecordingController(
        on_saved=on_saved,
        scope=scope,
        # A private copy per call, as the session's settings_snapshot
        # answers, so a test writing ``store`` writes the live settings.
        settings_snapshot=lambda: copy.deepcopy(store),
        shown_channel=lambda: shown,
        activity_claim=claim or ActivityClaim(),
        scheduler=ManualFireScheduler(),
        clock=clock,
        steady_clock=scope.imaging.steady_clock(clock),
        elapsed_clock=elapsed_clock or clock,
        channel_colors=release_colors,
        post_processing=post_processing or _builds,
    )
    return controller, scope, clock


def feed_frames(
    scope, clock, n, *, fps=10.0, width=32, height=24, jitter=None, stamped=True, start_id=0
):
    """Deliver n frames through the registered listener at the given rate.

    Ticks advance uniformly at the camera's own clock; the host arrival
    timestamp optionally jitters around the same instants. Unstamped frames
    come without their ``Timestamp`` chunk, as a Basler frame whose chunk
    the driver could not read.
    """
    step = 1.0 / fps
    for i in range(n):
        clock.advance(step)
        listener = scope.imaging.listener
        if listener is None:
            # The recording ended mid-feed and deregistered. Production
            # delivers nothing to a removed listener, so neither does this
            # -- the write lane's own disk-floor breach ends a recording
            # exactly this way, from a thread racing this loop.
            return
        wall_ns = round((clock() + (jitter[i % len(jitter)] if jitter else 0.0)) * 1e9)
        chunks = {'FrameID': start_id + i}
        if stamped:
            chunks['Timestamp'] = int(clock() * TICK_HZ)
        image = np.full((height, width), i % 256, dtype=np.uint8)
        listener(delivered_frame(image, chunks, seq=i + 1, wall_ns=wall_ns))


def finish(controller, timeout=15.0):
    thread = controller._finish_thread
    if thread is not None:
        thread.join(timeout)
        assert not thread.is_alive(), 'finish thread did not complete'


class TestStartRefusals:
    def test_a_recording_starts_with_its_exposure_unknown(self, tmp_path):
        # Its dead-feed bound is the longest exposure the camera may be
        # using, else the floor: an exposure the camera has not reported
        # refuses nothing.
        controller, scope, clock = make_controller(tmp_path)
        scope.camera.exposure_ms = None
        controller.start()
        assert controller.is_recording
        feed_frames(scope, clock, 3)
        controller.stop()
        finish(controller)

    def test_low_disk_refused_as_a_run_is(self, tmp_path, monkeypatch):
        # One fact, one reason and one title: a recording short of disk is
        # refused as a run and a build are, with where and what is needed.
        controller, _, _ = make_controller(tmp_path)
        free_space_is(monkeypatch, 100.0)
        with pytest.raises(RecordingRefusedError) as e:
            controller.start()
        assert e.value.reason == 'disk_space_insufficient'
        assert e.value.title == 'Not Enough Disk Space'
        assert 'not enough room at' in e.value.message, e.value.message
        assert 'needs 2.5 GB' in e.value.message, e.value.message

    def test_a_recording_starts_only_with_the_room_its_frames_keep(self, tmp_path, monkeypatch):
        # Its frames keep 2.5 GB free on every check: 2 GB for what it writes
        # after a stop, plus the headroom every write keeps. A start between
        # 2 and 2.5 GB would be stopped on its first frame, so it is refused.
        controller, _, _ = make_controller(tmp_path)
        free_space_is(monkeypatch, 2300.0)
        with pytest.raises(RecordingRefusedError) as e:
            controller.start()
        assert e.value.reason == 'disk_space_insufficient'
        assert not controller.is_recording

    def test_a_drive_whose_free_space_cannot_be_read_is_refused(self, tmp_path, monkeypatch):
        # The folder is there, and the drive under it does not answer: the
        # save location cannot be used, refused before anything is committed.
        controller, _, _ = make_controller(tmp_path)
        free_space_unreadable(monkeypatch)
        with pytest.raises(RecordingRefusedError) as e:
            controller.start()
        assert e.value.reason == 'capture_location_unusable'
        assert not controller.is_recording

    def test_refusal_commits_nothing(self, tmp_path, monkeypatch):
        controller, scope, _ = make_controller(tmp_path)
        free_space_is(monkeypatch, 100.0)
        with pytest.raises(RecordingRefusedError) as e:
            controller.start()
        assert e.value.reason == 'disk_space_insufficient'
        assert scope.imaging.listener is None
        assert not controller.is_recording and not controller.is_draining


class TestRateLimit:
    def test_no_limit_asks_for_no_rate(self, tmp_path):
        controller, _, _ = make_controller(tmp_path)  # max_fps 0
        controller.start()
        assert controller._config.fps is None
        controller.stop()
        finish(controller)

    def test_user_cap_applies(self, tmp_path):
        controller, _, _ = make_controller(tmp_path, max_fps=5)
        controller.start()
        assert controller._config.fps == pytest.approx(5.0)
        controller.stop()
        finish(controller)

    def test_no_limit_records_every_frame_a_fast_camera_delivers(self, tmp_path):
        # The camera's maximum is whatever it delivers: a fast camera at a
        # short exposure must not be sampled down to any fixed rate.
        scope = _FakeScope(exposure_ms=1.0)
        controller, scope, clock = make_controller(tmp_path, scope=scope)
        controller.start()
        feed_frames(scope, clock, 69, fps=69.0)
        controller.stop()
        finish(controller)
        result = controller._engine.result()
        assert result.frames_selected == 69
        assert result.configured_fps is None
        assert result.measured_fps == pytest.approx(69.0)

    def test_user_limit_samples_a_faster_camera_down(self, tmp_path):
        scope = _FakeScope(exposure_ms=1.0)
        controller, scope, clock = make_controller(tmp_path, scope=scope, max_fps=25)
        controller.start()
        feed_frames(scope, clock, 69, fps=69.0)
        controller.stop()
        finish(controller)
        result = controller._engine.result()
        assert result.configured_fps == pytest.approx(25.0)
        assert result.frames_selected == 25

    def test_uncapped_never_fires_fps_budget_warning(self, tmp_path, center_posts):
        # max_fps == 0 means uncapped: a fresh install must not see the
        # FPS-budget warning at every long exposure (the regression the
        # legacy _user_requested_fps_limit flag closed).
        recorder = NotifyRecorder(center_posts)
        controller, _, _ = make_controller(tmp_path, max_fps=0)
        controller.start()
        assert 'warning' not in recorder.severities()
        controller.stop()
        finish(controller)


class TestFramesLeg:
    def test_end_to_end_frames_and_manifest(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit=LED0, shown=LED0, false_color=True)
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0)
        controller.stop()
        finish(controller)

        folders = list((tmp_path / 'Manual').glob('Video_*'))
        assert len(folders) == 1
        tiffs = sorted(folders[0].glob('ManualVideo_Frame_*.tiff'))
        assert len(tiffs) == 5
        assert tiffs[0].name.startswith('ManualVideo_Frame_0000_')

        manifest = json.loads((folders[0] / 'recording_manifest.json').read_text())
        assert manifest['frames_written'] == 5
        assert manifest['write_failures'] == 0
        assert (manifest['channel'], manifest['false_color']) == (LED0, True)
        assert manifest['camera']['model'] == 'testcam-9000'
        assert manifest['camera']['serial'] == 'TC9K-001'
        assert manifest['camera']['timestamp_tick_hz'] == TICK_HZ
        assert manifest['provenance']['software']['lvp_version'] is not None
        assert manifest['timestamp_source'] == 'camera_frame_start'
        assert all(entry['chunks'] is not None for entry in manifest['frame_index'])

    def test_a_live_folder_moved_while_the_recording_starts_is_the_next_recordings(self, tmp_path):
        # The settings a recording is made with are the ones of the moment its
        # start was asked for: a live folder moved while it starts (here, as
        # it reads the exposure) takes the next recording, not this one's
        # frames.
        store = make_settings(tmp_path)
        moved_to = tmp_path / 'moved'
        moved_to.mkdir()

        class _CameraWhoseReadMovesTheFolder(_FakeCamera):
            # a stand-in by design: a write landing inside start's own reads,
            # a moment no simulated part can place a write at.
            @property
            def exposure_ms(self):
                store['live_folder'] = str(moved_to)
                return self._exposure_ms

            @exposure_ms.setter
            def exposure_ms(self, value):
                self._exposure_ms = value

        scope = _FakeScope()
        scope.camera = _CameraWhoseReadMovesTheFolder()
        controller, scope, clock = make_controller(tmp_path, scope=scope, settings=store)
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)

        assert not list((moved_to / 'Manual').glob('Video_*')), (
            'a folder moved during the start took part of the recording'
        )
        folders = list((tmp_path / 'Manual').glob('Video_*'))
        assert len(folders) == 1
        assert len(list(folders[0].glob('ManualVideo_Frame_*.tiff'))) == 3

    def test_two_recordings_in_one_second_get_their_own_folders(self, tmp_path):
        # The folder name comes from a one-second-resolution timestamp, and a
        # full start-stop-finish-start cycle runs in about 250 ms, so pressing
        # Record twice quickly derived the same name twice. The second used to
        # join the first via mkdir(exist_ok=True): measured on the bench as 19
        # recordings landing in 6 folders, frame numbers restarting per
        # recording so a rebuild interleaved them into one scrambled video.
        controller, scope, clock = make_controller(tmp_path, lit=LED0, shown=LED0)

        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)

        # Same wall-clock second: the derived name collides.
        controller.start()
        feed_frames(scope, clock, 4, fps=10.0)
        controller.stop()
        finish(controller)

        folders = sorted((tmp_path / 'Manual').glob('Video_*'))
        assert len(folders) == 2, f'each recording needs its own folder, got {folders}'

        # Neither recording's frames leaked into the other's folder, and each
        # manifest counts only its own.
        counts = sorted(len(list(f.glob('ManualVideo_Frame_*.tiff'))) for f in folders)
        assert counts == [3, 4], counts
        written = sorted(
            json.loads((f / 'recording_manifest.json').read_text())['frames_written']
            for f in folders
        )
        assert written == [3, 4], written

    def test_camera_ticks_smooth_host_jitter(self, tmp_path):
        # Host arrival stamps jitter around the true instants; the camera
        # ticks are uniform. The manifest timeline must follow the ticks.
        controller, scope, clock = make_controller(tmp_path)
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0, jitter=[0.0, 0.03, -0.02, 0.04, 0.01])
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        manifest = json.loads((folder / 'recording_manifest.json').read_text())
        times = [entry['ts_s'] for entry in manifest['frame_index']]
        intervals = [b - a for a, b in itertools.pairwise(times)]
        assert all(dt == pytest.approx(0.1, abs=1e-6) for dt in intervals)

    def test_a_camera_without_a_latch_states_each_frames_arrival(self, tmp_path):
        jitter = [0.0, 0.03, -0.02]
        controller, scope, clock = make_controller(tmp_path)
        scope.imaging.mapping = None
        controller.start()
        start = clock()
        feed_frames(scope, clock, 3, fps=10.0, jitter=jitter)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        manifest = json.loads((folder / 'recording_manifest.json').read_text())
        assert manifest['timestamp_source'] == 'host_arrival'
        arrivals = [start + 0.1 * (i + 1) + jitter[i] for i in range(3)]
        assert [entry['ts_s'] for entry in manifest['frame_index']] == pytest.approx(
            arrivals, abs=1e-6
        )
        first = read_file_record(sorted(folder.glob('ManualVideo_Frame_*.tiff'))[0])
        assert first['timestamp_source'] == 'host_arrival'


def _hold_the_wall_second(monkeypatch):
    """Stop the wall clock, so every start asks for one name.

    A recording is named for the second it starts in, read from the host's
    wall clock, which the controller's injected clocks do not reach.
    """
    # a stand-in by design: the host's wall clock, which the simulator does not own
    held = host_clock.wall_ns()
    monkeypatch.setattr(host_clock, 'wall_ns', lambda: held)


class TestMp4Leg:
    def test_end_to_end_mp4_and_manifest(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0)
        controller.stop()
        finish(controller)

        manual = tmp_path / 'Manual'
        mp4s = list(manual.glob('Video_*.mp4'))
        assert len(mp4s) == 1
        manifests = list(manual.glob('Video_*_manifest.json'))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text())
        assert manifest['frames_written'] == 5

    def test_a_second_recording_in_one_second_lands_at_the_next_free_name(
        self, tmp_path, monkeypatch
    ):
        _hold_the_wall_second(monkeypatch)
        controller, scope, clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)
        for frames in (3, 5):
            controller.start()
            feed_frames(scope, clock, frames, fps=10.0)
            controller.stop()
            finish(controller)

        manual = tmp_path / 'Manual'
        (first,) = [p for p in manual.glob('Video_*.mp4') if not p.stem.endswith('_001')]
        second = first.with_name(f'{first.stem}_001.mp4')
        assert sorted(manual.glob('Video_*.mp4')) == [first, second]
        for video, frames in ((first, 3), (second, 5)):
            manifest = json.loads((manual / f'{video.stem}_manifest.json').read_text())
            assert manifest['frames_written'] == frames, video.name


def _capture_engine_and_writer(monkeypatch):
    """Hold the per-recording engine and writer the unwind detaches.

    A failed start clears ``_engine`` and ``_writer``, so a test that
    reads them off the controller afterwards sees None and can prove
    nothing about the drain or the container. Both subclass the real
    types, so the production path is unchanged.
    """
    made = {}
    real_engine = manual_recording_module.VideoRecordingEngine
    real_writer = manual_recording_module.VideoWriter

    class _CapturingEngine(real_engine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made['engine'] = self

    class _CapturingWriter(real_writer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            made['writer'] = self
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            super().close()

    monkeypatch.setattr(manual_recording_module, 'VideoRecordingEngine', _CapturingEngine)
    monkeypatch.setattr(manual_recording_module, 'VideoWriter', _CapturingWriter)
    return made


def _fail_the_finish_thread(monkeypatch):
    """Raise at the last statement of start(), after every commit.

    Thread exhaustion at ``_finish_thread.start()`` is the only reachable
    raise site at or after the listener registration, so it is the one
    that exercises the unwind's listener removal. Keyed on the thread's
    production name: the engine's writer lane is constructed in the same
    window and must still start, or the claim could never be released.
    The stand-in is a ``Thread`` subclass, not a function: the patch is the
    process's one ``threading`` module, and a module first imported under
    it evaluates ``threading.Thread | None``.
    """
    real_thread = threading.Thread

    # a stand-in by design: thread exhaustion is the host's, not the simulator's
    class _FinishThreadCannotStart(real_thread):
        def start(self):
            if self.name == 'ManualRecordingFinish':
                raise RuntimeError('scripted thread exhaustion')
            super().start()

    monkeypatch.setattr(manual_recording_module.threading, 'Thread', _FinishThreadCannotStart)


class TestFailedStartUnwind:
    """A start that raises after the engine committed must leave nothing
    behind: no claim, no listener, no open container, no empty artifact.

    These pin the controller half of the unwind. The engine half has its
    own contract tests; the two frames hold different resources, so
    neither set covers the other.
    """

    def test_post_commit_raise_releases_claim(self, tmp_path, monkeypatch):
        made = _capture_engine_and_writer(monkeypatch)
        controller, _scope, _clock = make_controller(tmp_path)
        _fail_the_finish_thread(monkeypatch)

        with pytest.raises(RuntimeError):
            controller.start()

        # The unwind ends the recording without waiting for the drain, so
        # the release lands on the writer lane rather than in start().
        assert made['engine'].wait_for_drain(timeout=5)
        assert controller._claim.owner is None
        assert not controller.is_busy

    def test_post_commit_raise_removes_listener(self, tmp_path, monkeypatch):
        made = _capture_engine_and_writer(monkeypatch)
        controller, scope, _clock = make_controller(tmp_path)
        _fail_the_finish_thread(monkeypatch)

        with pytest.raises(RuntimeError):
            controller.start()

        assert scope.imaging.listener is None
        # The unwind deliberately does not wait for the drain, so the lane
        # outlives start(). Join it here or it runs on into later tests.
        assert made['engine'].wait_for_drain(timeout=5)

    def test_pre_registration_raise_unwinds_without_a_listener(self, tmp_path, monkeypatch):
        # The removal must tolerate a callable that was never added: the
        # registration sits late in start(), so an earlier raise reaches
        # the unwind with nothing to remove.
        made = _capture_engine_and_writer(monkeypatch)
        controller, scope, _clock = make_controller(tmp_path)

        def _explode(*_args, **_kwargs):
            raise ValueError('scripted stall-watch failure')

        monkeypatch.setattr(manual_recording_module, 'StallWatch', _explode)

        with pytest.raises(ValueError):
            controller.start()

        assert scope.imaging.listener is None
        assert made['engine'].wait_for_drain(timeout=5)
        assert controller._claim.owner is None

    def test_failed_start_closes_container(self, tmp_path, monkeypatch):
        made = _capture_engine_and_writer(monkeypatch)
        controller, _scope, _clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)
        _fail_the_finish_thread(monkeypatch)

        with pytest.raises(RuntimeError):
            controller.start()

        assert made['writer'].close_calls == 1
        assert made['engine'].wait_for_drain(timeout=5)

    def test_failed_start_leaves_no_zero_frame_mp4(self, tmp_path, monkeypatch):
        # False color ON is the discriminator, not decoration. The writer
        # eager-opens its container at construction only when the label
        # applies a chromatic map, so this is the configuration where a
        # failed start has a real file to leave behind -- with the toggle
        # off the encoder init defers and the assertion would hold for a
        # reason that has nothing to do with the unwind.
        made = _capture_engine_and_writer(monkeypatch)
        controller, _scope, _clock = make_controller(
            tmp_path, recording_format=RecordingFormat.MP4, lit=LED0, shown=LED0
        )
        _fail_the_finish_thread(monkeypatch)

        with pytest.raises(RuntimeError):
            controller.start()

        # The file existed: close() alone would flush and close it, and
        # leave it on disk for the next recording to rename around.
        assert made['writer'].close_calls == 1
        assert not list((tmp_path / 'Manual').glob('*.mp4'))
        assert made['engine'].wait_for_drain(timeout=5)

    def test_a_failed_start_keeps_an_earlier_recording_of_its_name(self, tmp_path, monkeypatch):
        # False colour off is the discriminator: the grey writer opens its
        # container only at the first frame, so a start that fails before
        # one leaves nothing of its own, and the cleanup must not reach the
        # earlier recording holding the name it asked for.
        _hold_the_wall_second(monkeypatch)
        controller, scope, clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)
        (earlier,) = (tmp_path / 'Manual').glob('Video_*.mp4')
        earlier_bytes = earlier.read_bytes()

        made = _capture_engine_and_writer(monkeypatch)
        _fail_the_finish_thread(monkeypatch)
        with pytest.raises(RuntimeError):
            controller.start()
        assert made['engine'].wait_for_drain(timeout=5)

        assert earlier.is_file() and earlier.read_bytes() == earlier_bytes
        # The same second, so it asked for the earlier one's name.
        assert made['writer'].output_path == earlier.with_name(f'{earlier.stem}_001.mp4')

    def test_read_only_save_location_refuses_before_the_commit(self, tmp_path):
        # Reserving the per-recording folder is what makes two same-second
        # recordings land in two folders, and it happens ahead of the commit
        # point so the config can carry the name actually taken. That moves an
        # unwritable save location from a post-commit raise to a clean refusal:
        # the user gets a message and the button back, with nothing started.
        controller, scope, _clock = make_controller(tmp_path)
        tmp_path.chmod(0o500)
        try:
            with pytest.raises(RecordingRefusedError) as excinfo:
                controller.start()
        finally:
            tmp_path.chmod(0o700)

        assert excinfo.value.reason == 'capture_location_unusable'
        # Nothing was started: no listener, no claim, and the button is free.
        assert scope.imaging.listener is None
        assert controller._claim.owner is None
        assert not controller.is_busy
        # A refused recording leaves no folder behind.
        assert not (tmp_path / 'Manual').exists()

    def test_listener_is_not_registered_before_the_commit_point(self, tmp_path, monkeypatch):
        # Registering the listener ahead of engine.start was proposed and
        # refused: the frame gate reads self._engine, assigned after the
        # commit, so an early listener routes frames into a writer that
        # does not exist yet. Pin the ordering so it cannot return.
        seen = {}
        real_start = manual_recording_module.VideoRecordingEngine.start
        controller, scope, _clock = make_controller(tmp_path)

        def _spy(engine_self, config):
            seen['listener_at_commit'] = scope.imaging.listener
            return real_start(engine_self, config)

        monkeypatch.setattr(manual_recording_module.VideoRecordingEngine, 'start', _spy)

        controller.start()
        assert seen['listener_at_commit'] is None
        assert scope.imaging.listener is not None

        controller.stop()
        finish(controller)


def _block_the_finish(monkeypatch):
    """Park the finish thread inside the hyperstack build.

    This is the window the guard exists for: selection is closed, the
    drain is over and the engine has already released its claim, so the
    engine's own second-capture guard would admit a new recording -- while
    the finish thread is still reading this controller's per-recording
    state.
    """
    entered = threading.Event()
    release = threading.Event()

    class _BlockingBuilder:
        def __init__(self, **kwargs):
            pass

        def create_single_recording_stack(
            self, df, path, output_file_loc, *, save_encoding, channel_colors, on_progress
        ):
            entered.set()
            release.wait(timeout=15)
            return {'status': True, 'error': None, 'metadata': {}}

    monkeypatch.setattr(stack_builder_module, 'StackBuilder', _BlockingBuilder)
    return entered, release


class TestExclusivitySpansTheFinish:
    def test_second_start_during_finish_is_refused(self, tmp_path, monkeypatch):
        entered, release = _block_the_finish(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=LED0, shown=LED0
        )
        try:
            controller.start()
            feed_frames(scope, clock, 3, fps=10.0)
            controller.stop()
            assert entered.wait(timeout=10)

            # The engine would NOT refuse here -- selection is closed, the
            # drain is done and the claim is free. Only the controller
            # knows the recording is not over.
            assert not controller.is_recording
            assert not controller.is_draining
            assert controller._claim.owner is None
            assert controller.is_busy

            with pytest.raises(RecordingRefusedError) as e:
                controller.start()
            assert e.value.reason == 'recording_active'
        finally:
            release.set()
        finish(controller)

    def test_refusal_during_finish_emits_no_fps_warning(self, tmp_path, monkeypatch, center_posts):
        # The guard has to precede the rate clamp, which pops a warning
        # before the last refusal: a refused start that still nags the
        # user about their FPS budget has already run half of start().
        entered, release = _block_the_finish(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=LED0, shown=LED0, max_fps=20
        )
        try:
            controller.start()
            feed_frames(scope, clock, 3, fps=10.0)
            controller.stop()
            assert entered.wait(timeout=10)

            # Installed only now: the first start legitimately warns.
            recorder = NotifyRecorder(center_posts)
            with pytest.raises(RecordingRefusedError):
                controller.start()
            assert recorder.calls == []
        finally:
            release.set()
        finish(controller)


class TestARecordingIsAnOperation:
    """A recording's start returns its Operation: done, with the recording's
    end reason, only once a new recording may start; its stop stops that
    recording and never one started after it."""

    def test_its_operation_is_done_only_when_a_new_start_is_accepted(self, tmp_path, monkeypatch):
        entered, release = _block_the_finish(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=LED0, shown=LED0
        )
        try:
            recording = controller.start()
            feed_frames(scope, clock, 3, fps=10.0)
            recording.stop()
            assert entered.wait(timeout=10)

            # Drained and its claim released, but still finishing: a new
            # start is refused, so the recording is not done.
            assert not recording.done()
            with pytest.raises(RecordingRefusedError):
                controller.start()
        finally:
            release.set()

        assert recording.result(timeout=15).end_reason == 'stopped'
        following = controller.start()
        following.stop()
        assert following.result(timeout=15).end_reason == 'stopped'

    def test_its_stop_leaves_a_recording_started_before_it_is_done(self, tmp_path):
        # A new recording may start from the finish's last announce, before
        # the ended one's Operation is done: the ended one's stop is late
        # there, and the new recording keeps recording.
        held = []

        def on_transition():
            if len(held) == 1 and not controller.is_busy:
                held.append(controller.start())
                held[0].stop()

        controller, scope, clock = make_controller(
            tmp_path, claim=ActivityClaim(on_transition=on_transition)
        )
        held.append(controller.start())
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        held[0].result(timeout=15)

        assert controller.is_recording
        held[1].stop()
        assert held[1].result(timeout=15).end_reason == 'stopped'

    def test_a_stop_while_its_end_is_announced_leaves_its_end_reason(self, tmp_path):
        # The finish's last announce runs the claim's listener once a new
        # recording may start and before the Operation is done: a stop asked
        # there is late, and does not rewrite how the recording ended.
        held = []

        def on_transition():
            if held and not controller.is_busy:
                held[0].stop()

        controller, scope, clock = make_controller(
            tmp_path, duration_s=2, claim=ActivityClaim(on_transition=on_transition)
        )
        held.append(controller.start())
        feed_frames(scope, clock, 30, fps=10.0)  # past its 2 s duration
        controller._scheduler.fire()

        assert held[0].result(timeout=15).end_reason == 'duration_elapsed'
        assert controller.end_reason == 'duration_elapsed'

    def test_one_stopped_through_its_operation_says_so_when_its_finish_fails(
        self, tmp_path, monkeypatch, center_posts
    ):
        # No result is produced, so the reason comes from the engine the
        # operation stopped, not from a latch only the controller's stop sets.
        def _explode(_self, _take):
            raise RuntimeError('scripted finalize failure')

        monkeypatch.setattr(
            manual_recording_module.VideoRecordingEngine, '_finalize_locked', _explode
        )
        controller, scope, clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)
        recording = controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        recording.stop()

        assert recording.result(timeout=15).end_reason == 'stopped'
        assert controller.end_reason == 'stopped'


class TestFinishThreadResilience:
    def test_finish_thread_survives_a_finalize_failure(self, tmp_path, monkeypatch, center_posts):
        # The finish thread must complete even when the engine never
        # produced a result. result() raises in exactly that case, and it
        # used to sit upstream of the container close and the completion
        # callback -- so a failed finalize left an unclosed MP4 and a UI
        # stuck in its recording state, with the drain already over.
        made = _capture_engine_and_writer(monkeypatch)
        recorder = NotifyRecorder(center_posts)
        controller, scope, clock = make_controller(tmp_path, recording_format=RecordingFormat.MP4)

        def _explode(_self, _take):
            raise RuntimeError('scripted finalize failure')

        monkeypatch.setattr(
            manual_recording_module.VideoRecordingEngine, '_finalize_locked', _explode
        )

        recording = controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()

        assert recording.result(timeout=15).end_reason == 'stopped'
        assert made['writer'].close_calls == 1
        assert 'error' in recorder.severities()
        assert not controller.is_busy


class TestTheStopIsTheUsers:
    def test_a_callers_stop_ends_it_as_the_users_and_can_name_no_other_reason(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path)
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)

        with pytest.raises(TypeError):
            controller.stop(reason='disk_space_critical')
        assert controller.is_recording

        controller.stop()
        assert controller.end_reason == 'stopped'
        finish(controller)


def _backstop_s(duration_s, max_fps=None, exposure_ms=100.0):
    """How long the health check waits for a recording's own end: its duration and stall bound."""
    return duration_s + stall_threshold_s(max_fps, exposure_ms / 1000.0)


class TestDurationCap:
    """A recording's content ends on its frames' clock; the cap is a backstop past it.

    The engine ends a recording at its duration on the frames' clock. The
    health check, on the steady clock, ends one whose frames never reach that
    end, a stall bound past the duration, so it never races a frame on its way.
    """

    def test_its_frames_end_it_at_its_duration(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, duration_s=2)
        controller.start()
        feed_frames(scope, clock, 30, fps=10.0)
        assert not controller.is_recording
        assert controller.end_reason == 'duration_elapsed'
        finish(controller)

    def test_its_last_frame_on_its_way_at_the_duration_is_kept(self, tmp_path):
        # 10 fps for 2 s is 20 frames; the 20th, due at 2.0 s, has not yet
        # arrived when the health check first reads the duration as passed.
        controller, scope, clock = make_controller(tmp_path, duration_s=2, max_fps=10)
        controller.start()
        feed_frames(scope, clock, 19, fps=10.0)
        clock.advance(0.15)
        controller._scheduler.fire()
        assert controller.is_recording, 'the cap ended the recording before its last frame'
        feed_frames(scope, clock, 1, fps=10.0, start_id=19)
        finish(controller)
        manifest = json.loads((controller.recording_dir / 'recording_manifest.json').read_text())
        assert (manifest['end_reason'], manifest['frames_written']) == ('frame_budget_filled', 20)

    def test_a_feed_that_never_reaches_its_end_is_ended_at_the_backstop(
        self, tmp_path, center_posts
    ):
        # Unstamped frames are a live feed with no time on the frames' clock:
        # only the backstop can end it.
        controller, scope, clock = make_controller(tmp_path, duration_s=2)
        started = clock()
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        while clock() - started < _backstop_s(2) - 0.5:
            feed_frames(scope, clock, 5, fps=10.0, stamped=False)
            controller._scheduler.fire()
        assert controller.is_recording, 'the backstop fired before its bound'
        clock.advance(1.0)
        controller._scheduler.fire()
        assert not controller.is_recording
        assert controller.end_reason == 'duration_elapsed'
        finish(controller)

    def test_a_wall_clock_step_does_not_end_it(self, tmp_path):
        elapsed = FakeClock()
        controller, scope, wall = make_controller(tmp_path, duration_s=2, elapsed_clock=elapsed)
        controller.start()
        feed_frames(scope, wall, 3, fps=10.0)
        wall.advance(3600.0)  # an NTP correction or a host resume
        controller._scheduler.fire()
        assert controller.is_recording
        elapsed.advance(_backstop_s(2))
        controller._scheduler.fire()
        assert not controller.is_recording
        finish(controller)


class TestLossIsNotified:
    def test_write_failure_notifies_short_video(self, tmp_path, monkeypatch, center_posts):
        # A frame lost to a write error costs that frame and the finish
        # must say so -- the invariant the legacy finalize guards pinned.
        controller, scope, clock = make_controller(tmp_path)
        recorder = NotifyRecorder(center_posts)

        real_write = manual_recording_module.write_frame
        calls = {'n': 0}

        def _flaky_write(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 2:
                raise OSError('scripted write failure')
            return real_write(*args, **kwargs)

        monkeypatch.setattr(manual_recording_module, 'write_frame', _flaky_write)
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        assert len(list(folder.glob('ManualVideo_Frame_*.tiff'))) == 4
        manifest = json.loads((folder / 'recording_manifest.json').read_text())
        assert manifest['write_failures'] == 1
        assert 'error' in recorder.severities()

    def test_finish_failure_notifies(self, tmp_path, monkeypatch, center_posts):
        # A post-drain finish failure (here the hyperstack build) must
        # reach the user, never vanish behind a log line.
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK
        )
        recorder = NotifyRecorder(center_posts)

        class _ExplodingBuilder:
            def __init__(self, **kwargs):
                raise RuntimeError('scripted hyperstack failure')

        monkeypatch.setattr(stack_builder_module, 'StackBuilder', _ExplodingBuilder)
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)
        assert 'error' in recorder.severities()


def _capture_hyperstack_df(monkeypatch):
    """Capture the DataFrame the hyperstack build receives.

    The rows carry channel IDENTITY; asserting on them is what separates
    identity from the false-color toggle, which is the whole defect.
    """
    captured = {}

    class _CapturingBuilder:
        def __init__(self, **kwargs):
            pass

        def create_single_recording_stack(
            self, df, path, output_file_loc, *, save_encoding, channel_colors, on_progress
        ):
            captured['df'] = df
            captured['thread'] = threading.current_thread().name
            return {'status': True, 'error': None, 'metadata': {}}

    monkeypatch.setattr(stack_builder_module, 'StackBuilder', _CapturingBuilder)
    return captured


def test_a_recordings_stack_is_built_on_the_post_processing_lane(tmp_path, monkeypatch):
    # The session's builds own the stack, on their lane, as a run's are: a
    # recording's finish does not build on a thread of its own.
    captured = _capture_hyperstack_df(monkeypatch)
    controller, scope, clock = make_controller(
        tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit='BF'
    )
    controller.start()
    feed_frames(scope, clock, 2, fps=10.0)
    controller.stop()
    finish(controller)

    assert captured['thread'] == _builds.lane.executor_name


def test_only_the_hyperstack_format_builds_a_recordings_stack(tmp_path):
    # The recording format alone decides whether a recording is stacked;
    # the Sequenced format is the stills' choice, so every one of its values
    # is walked under both formats that write frames. The real builder: the
    # stack's file is what a person finds, and the frames stay beside it.
    wrong = []
    for sequenced in OutputFormat:
        for recording_format in (RecordingFormat.FRAMES, RecordingFormat.HYPERSTACK):
            folder = tmp_path / f'{sequenced.name}-{recording_format}'
            folder.mkdir()
            store = make_settings(folder, recording_format=recording_format)
            store['image_output_format']['run'] = sequenced.value
            controller, scope, clock = make_controller(folder, settings=store, lit='BF')
            controller.start()
            feed_frames(scope, clock, 3, fps=10.0)
            controller.stop()
            finish(controller)

            saved = next((folder / 'Manual').glob('Video_*'))
            stacked = (saved / MANUAL_HYPERSTACK_FILENAME).exists()
            frames = sum(1 for f in saved.glob('*.tif*') if f.name != MANUAL_HYPERSTACK_FILENAME)
            if (stacked, frames) != (recording_format.builds_stack, 3):
                wrong.append(
                    f'{sequenced} / {recording_format}: stacked {stacked}, {frames} frames'
                )
    assert not wrong, '\n'.join(wrong)


class TestChannelIdentity:
    """Identity is what was imaged; the false-color toggle is how it is
    displayed. They are independent, and the hyperstack needs identity
    whether or not the toggle is on.
    """

    def test_brightfield_toggle_off_writes_bf_identity(self, tmp_path, monkeypatch):
        # The common case and the default: BF lit, false color off. Every
        # row must carry 'BF', not None -- a null Color makes nunique() 0
        # and the hyperstack never builds.
        captured = _capture_hyperstack_df(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit='BF'
        )
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)

        assert list(captured['df']['channel']) == ['BF', 'BF', 'BF']

    def test_luminescence_records_with_zero_lit_channels(self, tmp_path, monkeypatch):
        # Lumi is legitimately unlit; the shown channel names it.
        captured = _capture_hyperstack_df(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=None, shown='Lumi'
        )
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        assert list(captured['df']['channel']) == ['Lumi', 'Lumi']

    def test_startup_state_records_brightfield(self, tmp_path, monkeypatch):
        # Nothing lit and Brightfield shown is a session's startup state.
        # It records as BF -- it is not refused and never writes a null.
        captured = _capture_hyperstack_df(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=None
        )
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        assert list(captured['df']['channel']) == ['BF', 'BF']

    def test_no_led_board_falls_back_to_the_shown_channel(self, tmp_path, monkeypatch):
        # led_states is None with no board, so the shown channel stands.
        captured = _capture_hyperstack_df(monkeypatch)
        scope = _FakeScope(board=False)
        controller, scope, clock = make_controller(
            tmp_path, scope=scope, recording_format=RecordingFormat.HYPERSTACK, shown=LED1
        )
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        assert list(captured['df']['channel']) == [LED1, LED1]

    def test_brightfield_hyperstack_is_actually_written(self, tmp_path):
        # End to end with the REAL builder: the defect this fix exists for
        # is a brightfield recording producing no hyperstack file at all,
        # and every other test here substitutes the builder. Nothing else
        # exercises _create_stack on manual-shaped rows.
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit='BF'
        )
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        assert (folder / MANUAL_HYPERSTACK_FILENAME).exists()

    def test_a_channel_stored_grey_records_grey(self, tmp_path):
        # REGRESSION PIN. false_color is a RENDERING field: video_builder
        # reads it back to decide whether to colorize a rebuild, so a
        # recording saved mono records that it was, beside its channel. The
        # recording renders by the channel's stored choice, which is off here
        # though this channel ships with it on.
        controller, scope, clock = make_controller(
            tmp_path, lit=LED0, shown=LED0, false_color=False
        )
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        manifest = json.loads((folder / 'recording_manifest.json').read_text())
        assert (manifest['channel'], manifest['false_color']) == (LED0, False)
        assert 'channel_color' not in manifest

    def test_a_channel_stored_in_false_colour_records_in_false_colour(self, tmp_path):
        # The other half of the pin: the channel's stored choice on records the
        # colour, with nothing asked of the caller.
        controller, scope, clock = make_controller(tmp_path, lit=LED0, shown=LED0, false_color=True)
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        manifest = json.loads((folder / 'recording_manifest.json').read_text())
        assert (manifest['channel'], manifest['false_color']) == (LED0, True)


class TestCloseWithProgress:
    def test_is_busy_spans_recording_drain_and_finish(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path)
        assert not controller.is_busy
        controller.start()
        assert controller.is_busy
        feed_frames(scope, clock, 3, fps=10.0)
        controller.stop()
        finish(controller)
        assert not controller.is_busy

    def test_discard_pending_releases_busy(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path)
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        controller.discard_pending()
        finish(controller)
        assert not controller.is_busy

    def test_app_close_offers_the_sessions_discard(self):
        # The window's close shows the Session's close in progress with one
        # escape, the Session's discard of the video frames still queued;
        # kv/Window plumbing has no headless seam, so pin the wiring on
        # source.
        repo = manual_recording_module.Path(__file__).resolve().parent.parent
        app_src = (repo / 'lumaviewpro.py').read_text()
        assert 'discard_pending_video' in app_src
        assert '_close_the_session' in app_src
        assert 'show_blocking_progress_popup' in app_src
        assert 'Discard Remaining Video Frames' in app_src


class TestScratchSweep:
    def test_leftover_scratch_deleted(self, tmp_path):
        scratch = tmp_path / 'recording_temp.dat'
        scratch.write_bytes(b'x' * 4096)
        manual_recording_module.sweep_recording_scratch(tmp_path)
        assert not scratch.exists()

    def test_no_scratch_is_a_quiet_no_op(self, tmp_path):
        manual_recording_module.sweep_recording_scratch(tmp_path)

    @pytest.mark.skipif(
        sys.platform == 'win32', reason='a mode-000 folder still lets Windows look inside it'
    )
    def test_a_live_folder_the_system_will_not_let_us_look_at_still_lets_the_session_come_up(
        self, tmp_path
    ):
        """The sweep runs in every host's bring-up: a live folder the system
        refuses to look at (under a folder this process may not search, a
        share answering access denied) holds no scratch it can reach, and
        the session comes up with it, as for an unplugged drive."""
        from _lumascope.modules.scope_session import ScopeSession

        locked = tmp_path / 'locked'
        live = locked / 'live'
        live.mkdir(parents=True)
        locked.chmod(0)
        try:
            session = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
            session.shutdown()
        finally:
            locked.chmod(0o755)


class TestDiskFloor:
    def test_floor_breach_stops_selection_keeps_frames(self, tmp_path, monkeypatch, center_posts):
        controller, scope, clock = make_controller(tmp_path)
        recorder = NotifyRecorder(center_posts)

        # The start finds room; every rolling probe reports a full disk.
        monkeypatch.setattr(
            common_utils, 'check_disk_space_ok', the_start_finds_room(lambda *_: (False, 100.0))
        )
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0)
        controller._engine.wait_for_drain(timeout=10)
        finish(controller)

        assert not controller.is_recording
        assert 'error' in recorder.severities()
        folder = next((tmp_path / 'Manual').glob('Video_*'))
        assert list(folder.glob('ManualVideo_Frame_*.tiff')), 'drained frames must stay'


class TestD15LiveSettingsBackDoor:
    """Loading a protocol writes video config into LIVE settings while a
    recording can be running (the layer-control load path). The running
    recording is immune by construction: its RecordingConfig snapshot was
    baked at start and neither the controller nor the engine re-reads
    live settings mid-recording."""

    def test_mid_recording_settings_mutation_is_harmless(self, tmp_path):
        store = make_settings(tmp_path, max_fps=0, duration_s=60)
        controller, scope, clock = make_controller(tmp_path, settings=store)
        controller.start()
        baked = controller._config

        # The back door: a protocol load rewrites the live video settings
        # (rate cap, duration, overlay) under the running recording.
        store['video'].update({'max_fps': 1, 'max_duration_s': 1, 'timestamp_overlay': False})
        store['video_recording_format'] = 'mp4'

        feed_frames(scope, clock, 5, fps=10.0)
        clock.advance(2.0)  # past the mutated 1 s duration, far under the baked 60 s
        controller._scheduler.fire()
        assert controller.is_recording, (
            'the duration cap must read the baked snapshot, not the mutated setting'
        )

        controller.stop()
        finish(controller)
        result = controller._engine.result()
        assert controller._config is baked, 'the snapshot object must never be rebuilt mid-run'
        assert result.configured_fps == baked.fps, (
            'the manifest must carry the rate baked at start, not the mutated cap'
        )
        assert result.frames_selected == 5, (
            'every delivered frame within the baked budget must stay selected'
        )


class TestFeedLossDetection:
    """tick() ends a recording whose camera died -- by event or silently.

    The disconnect latch is the fast path; the stall watch catches the
    feed that stops delivering while active stays True. Either
    way the user gets one loss notification and kept frames stay.
    """

    def _recording_controller(self, tmp_path, center_posts):
        notify = NotifyRecorder(center_posts)
        controller, scope, clock = make_controller(tmp_path)  # 100 ms -> 10 fps
        controller.start()
        feed_frames(scope, clock, 3)
        return controller, scope, clock, notify

    def test_silently_stalled_feed_stops_with_a_loss_notification(self, tmp_path, center_posts):
        controller, _scope, clock, notify = self._recording_controller(tmp_path, center_posts)
        # Threshold is the 5 s floor (10 fps, 0.1 s exposure). Ticks
        # before it: recording continues; past it with no new frames:
        # the feed is dead.
        controller._scheduler.fire()
        clock.advance(4.0)
        controller._scheduler.fire()
        assert controller.is_recording
        clock.advance(1.5)
        controller._scheduler.fire()
        assert not controller.is_recording
        errors = [c for c in notify.calls if c[0] == 'error']
        assert len(errors) == 1
        assert 'Recording Stopped' in errors[0][1]
        finish(controller)
        manifest = json.loads(
            next((controller.recording_dir).glob('recording_manifest.json')).read_text()
        )
        assert manifest['end_reason'] == 'camera_stalled'

    def test_an_exposure_raised_mid_recording_is_not_a_dead_feed(self, tmp_path, center_posts):
        controller, scope, clock, _notify = self._recording_controller(tmp_path, center_posts)
        # Started at 100 ms: the bound is the 5 s floor. Raised to 8 s, the
        # next frame is 8 s away; judged by the start exposure, the live
        # feed would be stopped as dead at 5 s.
        scope.camera.exposure_ms = 8000.0
        controller._scheduler.fire()
        clock.advance(7.5)
        controller._scheduler.fire()
        assert controller.is_recording, 'a longer exposure was taken for a dead feed'
        feed_frames(scope, clock, 1, fps=1 / 8.0)
        controller._scheduler.fire()
        assert controller.is_recording
        controller.stop()
        finish(controller)

    def test_a_dead_feed_is_still_caught_at_the_raised_bound(self, tmp_path, center_posts):
        controller, scope, clock, _notify = self._recording_controller(tmp_path, center_posts)
        scope.camera.exposure_ms = 800.0  # bound 10 x 0.8 s = 8 s
        controller._scheduler.fire()
        clock.advance(8.5)
        controller._scheduler.fire()
        assert not controller.is_recording
        finish(controller)
        assert controller.end_reason == 'camera_stalled'

    def test_frames_that_come_without_timestamps_are_a_live_feed(self, tmp_path, center_posts):
        controller, scope, clock, notify = self._recording_controller(tmp_path, center_posts)
        # Past the 5 s floor, frames keep coming, none stamped: the camera
        # is delivering, so the recording runs on.
        for i in range(4):
            controller._scheduler.fire()
            clock.advance(1.5)
            feed_frames(scope, clock, 1, stamped=False, start_id=3 + i)
        controller._scheduler.fire()
        assert controller.is_recording, 'a camera sending unstamped frames was taken for dead'
        controller.stop()
        finish(controller)

        manifest = json.loads(
            next((controller.recording_dir).glob('recording_manifest.json')).read_text()
        )
        assert (manifest['frames_written'], manifest['frames_unstamped']) == (3, 4)
        errors = [c for c in notify.calls if c[0] == 'error']
        assert [title for _, (_, title, _), _ in errors] == ['Video Frames Dropped']
        assert '4 frame(s) came from the camera without their timestamps' in errors[0][1][2]

    def test_a_recording_sent_only_unstamped_frames_says_so(self, tmp_path, center_posts):
        notify = NotifyRecorder(center_posts)
        controller, scope, clock = make_controller(tmp_path)
        controller.start()
        for _ in range(4):
            controller._scheduler.fire()
            clock.advance(1.5)
            feed_frames(scope, clock, 1, stamped=False)
        controller.stop()
        finish(controller)

        assert controller.end_reason == 'stopped'
        errors = [c for c in notify.calls if c[0] == 'error']
        assert [title for _, (_, title, _), _ in errors] == ['Recording Saved No Frames']

    def test_disconnect_stops_immediately_without_waiting_for_the_threshold(
        self, tmp_path, center_posts
    ):
        controller, scope, clock, notify = self._recording_controller(tmp_path, center_posts)
        scope.camera.active = False
        clock.advance(0.2)
        controller._scheduler.fire()
        assert not controller.is_recording
        errors = [c for c in notify.calls if c[0] == 'error']
        assert len(errors) == 1
        finish(controller)

    def test_healthy_feed_keeps_recording_through_ticks(self, tmp_path, center_posts):
        # Preservation guard: frames arriving between ticks never trip
        # the watch.
        controller, scope, clock, notify = self._recording_controller(tmp_path, center_posts)
        for _ in range(4):
            clock.advance(3.0)
            feed_frames(scope, clock, 2)
            controller._scheduler.fire()
        assert controller.is_recording
        assert not [c for c in notify.calls if c[0] == 'error']
        controller.stop()
        finish(controller)


class TestHealthCheckArming:
    def test_start_arms_and_finish_disarms(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, duration_s=2)
        controller.start()
        sched = controller._scheduler
        assert sched.callback is not None, 'start must arm the health check'
        feed_frames(scope, clock, 30, fps=10.0)  # past its 2 s duration
        sched.fire()
        assert not controller.is_recording
        finish(controller)
        assert sched.unscheduled, 'the finish path must disarm the health check'
        assert controller.end_reason == 'duration_elapsed'


class TestTheRecordedPosition:
    """An axis the scope does not know is said once, not per frame; every
    hyperstack row is its own frame's channel, not the recording's first;
    and an unknown turret drops no stage position. Each frame's file states
    its position (TestEachFrameRecordsItsOwnMoment), and the hyperstack
    reads it from there."""

    def test_an_unknown_axis_is_said_once(self, tmp_path, monkeypatch):
        shown = []
        monkeypatch.setattr(
            manual_recording_module.notifications,
            'report_outcome',
            lambda outcome, **kwargs: shown.append((outcome.title, str(outcome))),
        )
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit='BF'
        )
        scope.motion.unknown = {'X': 'unknown'}
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        titles = [title for title, _ in shown]
        assert titles.count('Position Not Recorded') == 1
        (message,) = [m for t, m in shown if t == 'Position Not Recorded']
        assert 'X position' in message and 'once it is known' in message

    def test_each_row_is_its_own_frames_channel(self, tmp_path, monkeypatch):
        captured = _capture_hyperstack_df(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=LED0, shown=LED0
        )
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        scope.motion.positions['X'] = 3000.0
        scope.illumination._lit = LED1
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        assert list(captured['df']['channel']) == [LED0, LED1]

    def test_a_frames_recording_without_a_hyperstack_is_told_too(self, tmp_path, monkeypatch):
        shown = []
        monkeypatch.setattr(
            manual_recording_module.notifications,
            'report_outcome',
            lambda outcome, **kwargs: shown.append(outcome.title),
        )
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        scope.motion.unknown = {'Z': 'homing'}
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        assert shown.count('Position Not Recorded') == 1

    def test_no_labware_is_said_once_and_an_mp4_recording_says_nothing(self, tmp_path, monkeypatch):
        shown = []
        monkeypatch.setattr(
            manual_recording_module.notifications,
            'report_outcome',
            lambda outcome, **kwargs: shown.append(str(outcome)),
        )
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        scope.runtime_state.plate_transform = lambda: None
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)
        assert [m for m in shown if 'No labware' in m] == [
            'No labware or stage offset is selected, so frames record no plate position.'
        ]

        shown.clear()
        controller, scope, clock = make_controller(
            tmp_path, lit='BF', recording_format=RecordingFormat.MP4
        )
        scope.motion.unknown = {'X': 'unknown'}
        scope.runtime_state.plate_transform = lambda: None
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)
        assert shown == [], 'an MP4 recording has no per-frame record to warn about'

    def test_an_unknown_turret_does_not_drop_the_stage_position(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        scope.motion.unknown = {'T': 'unknown'}
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        described = TestEachFrameRecordsItsOwnMoment._described_frames(tmp_path)
        assert [d['plate_pos_mm'] for d in described] == [{'x': 1.5, 'y': 2.5}] * 2


class TestEachFrameRecordsItsOwnMoment:
    """A frames recording writes, into each frame's own file, the stage
    position, the moving flag and the lit channel as the scope tracked them
    when THAT frame arrived -- not what the recording started with. The
    stage and the LEDs are open to other callers while a manual recording
    runs, so the start-time snapshot was a claim about frames it never saw.
    """

    @staticmethod
    def _described_frames(tmp_path):
        from _lumascope.modules.image_utils import read_file_record

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        described = [read_file_record(path) for path in folder.glob('*.tiff')]
        return sorted(described, key=lambda d: d['recording_frame'])

    def test_a_stage_move_between_frames_is_in_each_frames_file(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        scope.motion.positions['X'] = 3000.0
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        first, second = self._described_frames(tmp_path)
        assert first['plate_pos_mm'] == {'x': 1.5, 'y': 2.5}
        assert second['plate_pos_mm'] == {'x': 3.5, 'y': 2.5}

    def test_an_axis_unknown_at_one_frame_is_unknown_on_that_frame_only(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        scope.motion.unknown = {'X': 'unknown'}
        feed_frames(scope, clock, 1, fps=10.0)
        scope.motion.unknown = {}
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        known, lost, regained = self._described_frames(tmp_path)
        assert known['plate_pos_mm'] == {'x': 1.5, 'y': 2.5}
        assert 'plate_pos_mm' not in lost
        assert lost['z_um'] == 3.0, 'Z is independent of the X/Y pair'
        assert regained['plate_pos_mm'] == {'x': 1.5, 'y': 2.5}

    def test_a_moving_stage_is_marked_on_that_frame(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        scope.motion.states = {'Z': AxisState.MOVING}
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        still, moving = self._described_frames(tmp_path)
        assert still['stage_moving'] is False
        assert moving['stage_moving'] is True
        assert moving['z_um'] == 3.0, 'a moving axis still knows its frame of reference'

    def test_the_channel_that_lit_each_frame_is_recorded(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit=LED0, shown=LED0)
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        scope.illumination._lit = LED1
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        blue, green = self._described_frames(tmp_path)
        assert blue['channel'] == LED0
        assert green['channel'] == LED1

    def test_without_labware_frames_record_no_plate_position_but_keep_z(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, lit='BF')
        scope.runtime_state.plate_transform = lambda: None
        controller.start()
        feed_frames(scope, clock, 1, fps=10.0)
        controller.stop()
        finish(controller)

        (only,) = self._described_frames(tmp_path)
        assert 'plate_pos_mm' not in only
        assert only['z_um'] == 3.0


class TestARecordingThatCannotBeOneHyperstackSaysWhy:
    """A channel change during a hyperstack recording leaves frames that no
    single T x C cube can hold. The rows tell the truth, the builder refuses,
    and the user reads the builder's reason, in the builder's words, in its
    own notification -- not a KeyError on a well column a recording never
    had, and not "check the log".
    """

    def test_the_notification_carries_the_builders_reason_and_the_frames_stand(
        self, tmp_path, center_posts
    ):
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK, lit=LED0, shown=LED0
        )
        controller.start()
        feed_frames(scope, clock, 2, fps=10.0)
        scope.illumination._lit = LED1
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        folder = next((tmp_path / 'Manual').glob('Video_*'))
        assert len(list(folder.glob('*.tiff'))) == 4, 'the frames are saved as recorded'
        assert not (folder / MANUAL_HYPERSTACK_FILENAME).exists()
        shown = [(n.title, n.detail) for n in center_posts if n.severity == Severity.ERROR]
        (message,) = [m for t, m in shown if t == 'Hyperstack Not Built']
        assert message.startswith('Cannot build a hyperstack for this recording')
        assert '2 channels' in message
        assert 'Recording Finalize Failed' not in [t for t, _ in shown]


class TestTheEndReason:
    def test_one_stopped_through_its_operation_reads_stopped_while_it_drains(
        self, tmp_path, monkeypatch
    ):
        writing = threading.Event()
        real_write = ManualRecordingController._write_frame

        def _held_write(self, *args):
            writing.wait(timeout=15)
            return real_write(self, *args)

        monkeypatch.setattr(ManualRecordingController, '_write_frame', _held_write)
        controller, scope, clock = make_controller(tmp_path)
        recording = controller.start()
        try:
            feed_frames(scope, clock, 3, fps=10.0)
            recording.stop()

            assert not controller.is_recording
            assert controller.is_draining
            assert controller.end_reason == 'stopped'
        finally:
            writing.set()
        assert recording.result(timeout=15).end_reason == 'stopped'

    def test_a_stop_after_the_duration_ended_it_leaves_duration_elapsed(self, tmp_path):
        controller, scope, clock = make_controller(tmp_path, duration_s=2)
        recording = controller.start()
        feed_frames(scope, clock, 30, fps=10.0)  # past its 2 s duration
        controller._scheduler.fire()
        controller.stop()

        assert controller.end_reason == 'duration_elapsed'
        assert recording.result(timeout=15).end_reason == 'duration_elapsed'


SAVED_SLOWLY = 'Recording Saved Slowly'


class _WriterDied(BaseException):
    """What escapes a write and kills the writer lane: not an Exception, so it
    is not a frame's write failure."""


class TestASlowSaveIsToldOnceItFinishes:
    """A recording whose saving ran on past the 10 s notice bound after it
    ended is told so once its saving finishes, and only when every frame was
    kept; the wait rides the operation's answer and the manifest either way.

    The writes are held on their way to disk while the test's clock moves
    past the bound, so the engine's steady clock, which the test's clock
    drives here, measures the wait without the test waiting it out.
    """

    @staticmethod
    def _hold_writes(monkeypatch, *, dies=False):
        writing = threading.Event()
        real_write = ManualRecordingController._write_frame

        def _held_write(self, *args):
            writing.wait(timeout=15)
            if dies:
                raise _WriterDied
            return real_write(self, *args)

        monkeypatch.setattr(ManualRecordingController, '_write_frame', _held_write)
        return writing

    @staticmethod
    def _manifest(tmp_path):
        (path,) = tmp_path.rglob('*manifest.json')
        return json.loads(path.read_text())

    def test_saving_past_the_bound_is_told_once_after_it_finishes(
        self, tmp_path, monkeypatch, center_posts
    ):
        writing = self._hold_writes(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES
        )
        recording = controller.start()
        feed_frames(scope, clock, 4, fps=10.0)
        recording.stop()
        clock.advance(11.0)
        assert SAVED_SLOWLY not in [n.title for n in center_posts], (
            'told while the recording was still saving'
        )
        writing.set()

        finished = recording.result(timeout=15)

        assert finished.save_wait_s == pytest.approx(11.0)
        assert self._manifest(tmp_path)['save_wait_s'] == pytest.approx(11.0)
        assert self._manifest(tmp_path)['frames_written'] == 4
        (told,) = [n for n in center_posts if n.title == SAVED_SLOWLY]
        assert told.detail.startswith(
            'Every frame was kept, but saving finished 11 s after the recording ended'
        )

    def test_saving_that_keeps_up_is_not_told(self, tmp_path, center_posts):
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES
        )
        recording = controller.start()
        feed_frames(scope, clock, 4, fps=10.0)
        recording.stop()

        finished = recording.result(timeout=15)

        assert finished.save_wait_s is not None and finished.save_wait_s < 10.0
        assert SAVED_SLOWLY not in [n.title for n in center_posts]

    def test_a_backlog_discarded_while_saving_is_not_told_and_states_no_wait(
        self, tmp_path, monkeypatch, center_posts
    ):
        writing = self._hold_writes(monkeypatch)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES
        )
        recording = controller.start()
        feed_frames(scope, clock, 4, fps=10.0)
        recording.stop()
        clock.advance(11.0)
        controller.discard_pending()
        writing.set()

        finished = recording.result(timeout=15)

        assert finished.save_wait_s is None
        assert SAVED_SLOWLY not in [n.title for n in center_posts]

    def test_a_writer_that_died_is_told_as_its_death_not_as_a_slow_save(
        self, tmp_path, monkeypatch, center_posts
    ):
        writing = self._hold_writes(monkeypatch, dies=True)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.FRAMES
        )
        recording = controller.start()
        feed_frames(scope, clock, 4, fps=10.0)
        recording.stop()
        clock.advance(11.0)
        writing.set()

        recording.result(timeout=15)

        titles = [n.title for n in center_posts]
        assert SAVED_SLOWLY not in titles
        assert any(n.severity == Severity.ERROR for n in center_posts), "the writer's death is told"


class TestTheSessionIsToldWhereItSaved:
    """The recording tells ``on_saved`` its folder when its saving ends, once
    a frame was written, so the session's last save folder never names a
    recording that saved nothing, nor one still running."""

    def test_a_recording_that_wrote_frames_tells_its_folder_when_its_saving_ends(self, tmp_path):
        told = []
        controller, scope, clock = make_controller(tmp_path, on_saved=told.append)
        controller.start()
        feed_frames(scope, clock, 5, fps=10.0)
        assert told == [], 'told while still recording'

        controller.stop()
        finish(controller)

        assert told == [controller.recording_dir]

    def test_a_recording_of_no_frames_tells_nothing(self, tmp_path):
        told = []
        controller, _scope, _clock = make_controller(tmp_path, on_saved=told.append)
        controller.start()
        controller.stop()
        finish(controller)

        assert told == []


class TestARecordingsLanesAreItsOwn:
    """A recording as frames writes on several lanes, each handed its own recording."""

    def test_a_write_landing_after_a_discard_stays_in_the_discarded_recording(
        self, tmp_path, monkeypatch
    ):
        captured = _capture_hyperstack_df(monkeypatch)
        real_write = manual_recording_module.write_frame
        entered, release, landed = threading.Event(), threading.Event(), threading.Event()
        held = []

        def _hold_the_first_write(scope, image, file_loc, *args, **kwargs):
            # a stand-in by design: the simulator cannot hold one frame's
            # write open while a discard and a next start happen around it.
            if not held:
                held.append(file_loc)
                entered.set()
                assert release.wait(5), 'the held write was never released'
                real_write(scope, image, file_loc, *args, **kwargs)
                landed.set()
                return
            real_write(scope, image, file_loc, *args, **kwargs)

        monkeypatch.setattr(manual_recording_module, 'write_frame', _hold_the_first_write)
        controller, scope, clock = make_controller(
            tmp_path, recording_format=RecordingFormat.HYPERSTACK
        )
        controller.start()
        feed_frames(scope, clock, 3, fps=10.0)
        assert entered.wait(5)
        controller.discard_pending()
        finish(controller)

        controller.start()
        next_folder = controller.recording_dir
        release.set()
        assert landed.wait(5)
        feed_frames(scope, clock, 2, fps=10.0)
        controller.stop()
        finish(controller)

        assert held[0].parent != next_folder
        assert held[0].exists(), 'the late write lands in its own recording folder'
        rows = list(captured['df']['Filepath'])
        assert len(rows) == 2, rows
        assert all((next_folder / name).exists() for name in rows)

    def test_a_full_disk_is_probed_once_an_interval_whichever_lane_writes(
        self, tmp_path, monkeypatch, center_posts
    ):
        """The probe's interval is the recording's, shared by its lanes."""
        recorder = NotifyRecorder(center_posts)
        probes = []

        def _a_full_disk(path, required_mb):
            probes.append(threading.current_thread().name)
            return (False, 10.0)

        # The start finds room; every rolling probe finds it full.
        monkeypatch.setattr(common_utils, 'check_disk_space_ok', the_start_finds_room(_a_full_disk))
        # One elapsed instant for every probe: the interval admits the first
        # and refuses every later one, whichever lane asks.
        controller, scope, clock = make_controller(tmp_path, elapsed_clock=lambda: 100.0)
        controller.start()
        feed_frames(scope, clock, 8, fps=10.0)
        assert controller._engine.wait_for_drain(timeout=10)
        finish(controller)

        assert len(probes) == 1, probes
        assert recorder.severities().count('error') == 1
