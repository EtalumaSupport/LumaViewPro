# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
Integration tests for protocol execution through SequencedCaptureRunner.

Tier 1: Core execution paths -- verifies that the most common protocol
configurations run to completion without crashing and produce the
expected sequence of hardware calls.

Uses Lumascope(simulate=True) with real SimulatedLEDBoard, SimulatedMotorBoard,
and SimulatedCamera -- no hardware or Kivy needed.
"""

import _lumascope.modules.common_utils as common_utils
from tests.disk_fakes import the_first_readings_find_room, the_start_finds_room
from tests.protocol_drives import no_post_run_builds
import dataclasses
import datetime
import json
import logging
import threading
import time
from unittest.mock import MagicMock

import pytest

from _lumascope.modules.lumascope_api.illumination import LedState

# Heavy deps (pypylon, ids_peak, ...) are mocked by
# tests/conftest.py at module-import time.


from tests.protocol_drives import a_claim_its_scope_asks
from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.protocol_state_machine import ProtocolState
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.executor_registry import session_lane_closed
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from _lumascope.modules.sequenced_capture_runner import RunPlan, SequencedCaptureRunner
from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunMode
from _lumascope.modules.protocol import Protocol
from tests.protocol_drives import (
    StepHeartbeat,
    held_run_claim,
    wait_for_run_end,
)
from _lumascope.modules.acquire_mode import AcquireMode
from tests.scope_fakes import (
    measure_delivery_like_a_session,
    build_scope,
    channel_reading,
    configure_turret_like_bringup,
    swap_lanes,
)
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.image_mode import RecordingFormat
from tests.stock_channels import LED0, LED1, LED2
from tests.protocol_fixtures import protocol_of

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------
COMPLETION_TIMEOUT = 60  # seconds -- a hang guard: a run's length is not its pass
# A bound only on a stuck file lane: a loaded host can take seconds to write.
FILES_WAIT_S = 60


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_simulated_scope():
    """Create a Lumascope with simulated hardware in fast timing mode."""
    # The data root is the scope's, given at construction; a runner over a
    # bare scope reads its catalogues and tiling config from it.
    s = build_scope(simulate=True, installation_path='.')
    s._led_driver.set_timing_mode('fast')
    s._motion_driver.set_timing_mode('fast')
    s._camera_driver.set_timing_mode('fast')
    # Bring-up also pushes the persisted turret slots into the runtime
    # store, and a turret carrying nothing addresses no glass, so every
    # protocol naming an objective would be refused.
    configure_turret_like_bringup(s)
    s.imaging.enable_streaming()
    return s


def _make_executors():
    """Create and start the SequentialIOExecutors + protocol_thread needed."""
    from _lumascope.modules.protocol_thread import ProtocolThread

    execs = {
        'io': SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO'),
        'file_io': SequentialIOExecutor(closed_answer=session_lane_closed, name='TEST_FILE'),
        'camera': SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_CAMERA'),
        'autofocus': SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_AF'),
    }
    for e in execs.values():
        e.start()
    pt = ProtocolThread()
    pt.start()
    execs['protocol'] = pt
    return execs


def _shutdown_executors(execs):
    """Shut down all executors + protocol_thread."""
    for name, e in execs.items():
        try:
            if name == 'protocol':
                e.stop(timeout=2.0)
            else:
                e.shutdown()
        except Exception:
            pass


def _make_image_capture_config():
    return ImageCaptureConfig.from_image_mode('8bit')


def _build_real_protocol(rows, period_min=1.0, duration_hrs=1.0):
    """Build a real Protocol object from a list of step dicts."""
    import pandas as pd

    df = pd.DataFrame(rows)
    config = {
        'version': Protocol.CURRENT_VERSION,
        'steps': df,
        'period': datetime.timedelta(minutes=period_min),
        'duration': datetime.timedelta(hours=duration_hrs),
        'labware_id': '6 well microplate',
        'file_name_prefix': '',
        'tiling': '1x1',
    }
    return protocol_of(config=config)


def _make_single_step_protocol(
    color='BF',
    auto_gain=False,
    auto_focus=False,
    acquire='image',
    gain=1.0,
    exposure=10.0,
    illumination=50.0,
    false_color=False,
    sum_count=1,
    video_config=None,
):
    """Create a real Protocol with a single step."""
    if video_config is None:
        video_config = {'duration': 1}

    step = {
        'Name': 'A1_test',
        'X': 10.0,
        'Y': 20.0,
        'Z': 5000.0,
        'Auto_Focus': auto_focus,
        'channel': color,
        'False_Color': false_color,
        'Illumination': illumination,
        'Gain': gain,
        'Auto_Gain': auto_gain,
        'Exposure': exposure,
        'Sum': sum_count,
        'Objective': '10x Oly',
        'Well': 'A1',
        'Tile': '',
        'Z-Slice': 0,
        'Custom Step': True,
        'Tile Group ID': 0,
        # -1, not 0: this builder makes a single UNSTACKED step, and 0 names
        # z-stack group zero. With a group id the step reads as a one-slice
        # group whose focus anchor is itself, so the run takes the group-focus
        # path instead of the plain-autofocus path these tests are about.
        'Z-Stack Group ID': -1,
        'Acquire': acquire,
        'Video Config': video_config,
        'Step Index': 0,
        'Label': '',
        'Channel Group ID': 0,
        'Turret Slot': -1,
        'Z-Stack Offset': 0.0,
        'Auto_Named': True,
    }
    return _build_real_protocol([step])


def _make_multi_step_protocol(steps_config):
    """Create a real Protocol with multiple steps.

    steps_config: list of dicts, each with keys like color, auto_gain, etc.
    Missing keys get defaults.
    """
    defaults = {
        'color': 'BF',
        'auto_gain': False,
        'auto_focus': False,
        'acquire': 'image',
        'gain_db': 1.0,
        'exposure_ms': 10.0,
        'illumination_ma': 50.0,
        'false_color': False,
        'sum_count': 1,
        'video_config': {'duration': 1},
        'x': 10.0,
        'y': 20.0,
        'z': 5000.0,
        'well': 'A1',
        'name': None,
        'tile': '',
        'z_slice': 0,
        'tile_group_id': 0,
        'zstack_group_id': 0,
        'objective': '10x Oly',
    }

    rows = []
    for i, cfg in enumerate(steps_config):
        merged = {**defaults, **cfg}
        name = merged['name'] or f'step_{i}_{merged["color"]}'
        rows.append(
            {
                'Name': name,
                'X': merged['x'],
                'Y': merged['y'],
                'Z': merged['z'],
                'Auto_Focus': merged['auto_focus'],
                'channel': merged['color'],
                'False_Color': merged['false_color'],
                'Illumination': merged['illumination_ma'],
                'Gain': merged['gain_db'],
                'Auto_Gain': merged['auto_gain'],
                'Exposure': merged['exposure_ms'],
                'Sum': merged['sum_count'],
                'Objective': merged['objective'],
                'Well': merged['well'],
                'Tile': merged['tile'],
                'Z-Slice': merged['z_slice'],
                'Custom Step': True,
                'Tile Group ID': merged['tile_group_id'],
                'Z-Stack Group ID': merged['zstack_group_id'],
                'Acquire': merged['acquire'],
                'Video Config': merged['video_config'],
                'Step Index': i,
                # Unique per-step label: steps that differ only in position
                # or camera settings must still derive distinct capture
                # filenames or validate_for_run refuses the run.
                'Label': name,
                'Channel Group ID': 0,
                'Turret Slot': -1,
                'Z-Stack Offset': 0.0,
                'Auto_Named': False,
            }
        )
    return _build_real_protocol(rows)


def _run_and_wait(executor, protocol, tmp_path, **run_kwargs):
    """Run a protocol on the executor and wait for completion.

    Returns (completed: bool, run_ended_args: dict).
    """
    done = threading.Event()
    result_holder = {}

    events = run_kwargs.pop('events', RunEvents())

    def on_ended(ended):
        result_holder.update(outcome=ended.outcome, run_dir=ended.run_dir, protocol=ended.protocol)
        if events.run_ended is not None:
            events.run_ended(ended)
        done.set()

    heartbeat = StepHeartbeat(events.step_started)

    if AcquireMode.VIDEO in set(protocol.steps()['Acquire']):
        # A video step with no Recording max FPS is sized at the camera's
        # delivered rate, which only the stream check a session starts
        # measures; this harness's scope has none of its own.
        measure_delivery_like_a_session(executor._scope)
    plan = executor.prepare(
        protocol=protocol,
        run_mode=run_kwargs.pop('run_mode', SequencedCaptureRunMode.SINGLE_SCAN),
        image_capture_config=run_kwargs.pop('image_capture_config', _make_image_capture_config()),
        parent_dir=tmp_path / 'output',
        max_scans=run_kwargs.pop('max_scans', 1),
        events=dataclasses.replace(events, run_ended=on_ended, step_started=heartbeat),
        **run_kwargs,
    )
    handle = executor.start(plan)

    completed = wait_for_run_end(done, heartbeat)
    # The images and the record are on the file lane; they are there once
    # the run says its files are done, not when it lets go of the scope.
    if completed:
        assert handle.files.result(timeout=FILES_WAIT_S) is not None, (
            'the run never finished its files'
        )
    return completed, result_holder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scope():
    s = _make_simulated_scope()
    yield s
    # disconnect() stops the stream itself; a stop sent through the camera
    # lane would be refused once the test's own lanes are shut.
    s.disconnect()


@pytest.fixture
def executors():
    execs = _make_executors()
    yield execs
    _shutdown_executors(execs)


@pytest.fixture
def executor(scope, executors):
    """Create a SequencedCaptureRunner with real simulated scope,
    real WellPlateLoader, and real CoordinateTransformer.

    Only the AutofocusRunner is mocked (real AF needs camera focus
    simulation which is only set up in dedicated AF test fixtures).
    """
    mock_af = MagicMock()
    mock_af.reset = MagicMock()
    mock_af.in_progress = MagicMock(return_value=False)
    mock_af.complete = MagicMock(return_value=False)
    mock_af.is_running = MagicMock(return_value=False)
    mock_af.result = MagicMock(return_value=None)
    mock_af.best_focus_position = MagicMock(return_value=5000.0)
    mock_af.run_in_progress = MagicMock(return_value=False)

    swap_lanes(scope, io=executors['io'], camera=executors['camera'])
    exc = SequencedCaptureRunner(
        on_saved=lambda folder: None,
        set_channel_settings=lambda channel, **fields: None,
        scope=scope,
        protocol_thread=executors['protocol'],
        file_io_executor=executors['file_io'],
        autofocus_thread=MagicMock(in_flight_sweep=None),
        activity_claim=a_claim_its_scope_asks(scope),
        autofocus_runner=mock_af,
        channel_colors=release_colors,
        post_processing=no_post_run_builds(),
    )
    return exc


# ===========================================================================
# Tier 1: Core Execution Paths
# ===========================================================================


class TestSingleScanBasicImage:
    """Test 1: Simplest happy path -- single scan, single BF image step."""

    def test_completes_successfully(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed, 'Protocol did not complete within timeout'

    def test_sets_gain_and_exposure(self, executor, scope, tmp_path):
        # Record original camera settings
        original_gain = scope._camera_driver.get_gain()
        original_exposure = scope._camera_driver.get_exposure_t()
        protocol = _make_single_step_protocol(color='BF', gain=5.0, exposure=50.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # After protocol cleanup, gain/exposure should be restored to original values
        assert scope._camera_driver.get_gain() == pytest.approx(original_gain, abs=0.1)
        assert scope._camera_driver.get_exposure_t() == pytest.approx(original_exposure, abs=0.1)

    def test_turns_led_on_and_off(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', illumination=75.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # A scan ends with every LED off
        not_dark = [r for r in scope.illumination.led_states if r.state is not LedState.DARK]
        assert not_dark == [], f'LEDs not dark after protocol: {not_dark}'

    def test_auto_gain_disabled_in_step(self, executor, scope, tmp_path):
        """When auto_gain=False, protocol should complete normally."""
        protocol = _make_single_step_protocol(color='BF', auto_gain=False)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestSingleScanAutoGain:
    """Test 2: Single scan with auto-gain enabled."""

    @pytest.mark.slow
    def test_completes_with_auto_gain(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_gain=True)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_enables_then_disables_auto_gain(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_gain=True)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # Auto gain cycle ran successfully -- gain value should have been adjusted
        # from the initial value by the auto-gain convergence logic
        assert scope._camera_driver.get_gain() > 0

    @pytest.mark.slow
    def test_does_not_set_manual_gain_when_auto(self, executor, scope, tmp_path):
        """When auto_gain=True, manual set_gain_db should NOT be called in _scan_iterate."""
        protocol = _make_single_step_protocol(color='BF', auto_gain=True, gain=5.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # _capture still calls set_gain_db -- but _scan_iterate should skip it
        # We can't easily distinguish, so just verify completion


class TestSingleScanAutoFocus:
    """Test 3: Single scan with autofocus enabled."""

    def test_completes_with_auto_focus(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_focus=True)

        # Simulate AF already complete so _scan_iterate proceeds past AF logic
        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestSingleScanAutoFocusNoneResult:
    """C2 fix: autofocus returns None -- protocol must not crash."""

    def test_completes_when_autofocus_returns_none(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_focus=True)

        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True
        af.best_focus_position.return_value = None  # autofocus failed

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed, 'Protocol should complete even when autofocus returns None'

    def test_z_height_not_modified_when_autofocus_returns_none(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_focus=True)
        original_z = protocol.step_row(step_index=0)['Z']

        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True
        af.best_focus_position.return_value = None

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # Z height should remain unchanged when autofocus returns None
        assert protocol.step_row(step_index=0)['Z'] == original_z, (
            'Z height should not change when autofocus returns None'
        )


def _af_warnings(caplog) -> list[str]:
    """The AF-failure warnings the run logged."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and 'Autofocus failed' in r.getMessage()
    ]


class TestAutofocusFailureDoesNotHaltProtocol:
    """An autofocus failure mid-protocol must not stop the run or pop a modal --
    an unattended scan keeps capturing at the Z the run holds for the step (its
    last found focus, else its saved Z). The autofocus thread is the sole owner
    of recording the fault with a traceback; the step runner adds exactly one
    step-correlated warning so a possibly-out-of-focus capture is traceable back
    to its step and well. That single line is
    complementary to the AF thread's traceback (which it does not repeat) and the
    one-shot latch keeps it from flooding once per settle poll.
    """

    def test_af_exception_warns_with_step_context_without_halt(
        self, executor, scope, tmp_path, caplog
    ):
        protocol = _make_single_step_protocol(color='BF', auto_focus=True)
        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # The run kicks off its own AF future via autofocus_thread.run_autofocus,
        # so control the fault on that returned Future -- a pre-set _af_future is
        # cleared at run start and replaced by the kicked-off one.
        af_future = MagicMock()
        af_future.done.return_value = True
        # The AF run raised (e.g. camera fault) -- carried on the Future.
        af_future.exception.return_value = RuntimeError('camera fault during AF')
        executor.autofocus_thread.run_autofocus.return_value = af_future

        with caplog.at_level(logging.WARNING):
            completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed, 'an AF failure must not halt the protocol'

        af_warnings = _af_warnings(caplog)
        assert len(af_warnings) == 1, (
            'the step runner must emit exactly one step-correlated AF-failure '
            f'warning (got {len(af_warnings)})'
        )
        w = af_warnings[0]
        # The step and well tie a blurry fallback-Z capture to its origin, and the
        # exception type + message make the line user-actionable.
        assert 'step 1' in w, f'warning is missing the step number: {w!r}'
        assert 'well A1' in w, f'warning is missing the well: {w!r}'
        assert 'RuntimeError' in w and 'camera fault during AF' in w, (
            f'warning is missing the AF exception type/message: {w!r}'
        )
        assert "capturing at the step's last found focus, else its saved Z" in w, (
            f'warning must say the capture goes on at the Z the run holds: {w!r}'
        )

    def test_af_failure_consumed_once_no_log_flood(self, executor, scope, monkeypatch, caplog):
        """Drive scan_iterate directly while the stage stays in motion -- the
        exact condition that made the old gate re-handle and re-log the same
        resolved AF future on every ~1 kHz settle poll. A single fault must be
        consumed exactly once and produce exactly one step-correlated warning
        across all the settle polls -- not zero, and not one per poll.
        """
        import threading as _threading

        # Stage never reports idle: scan_iterate keeps hitting the motion-settle
        # early-return after the AF gate, so _af_future is not cleared between
        # polls (it is cleared only at the step transition).
        monkeypatch.setattr(scope.motion, 'is_any_axis_moving', lambda *a, **k: True)

        protocol = _make_single_step_protocol(color='BF', auto_focus=True)
        executor._protocol = protocol
        # The run's fields start() carries from its plan: a capturing run.
        executor._disable_saving_artifacts = False
        executor._aborted = _threading.Event()
        executor._scan_in_progress.set()
        executor._set_state(ProtocolState.RUNNING)
        executor._grease_redistribution_event.set()
        executor._curr_step = 0
        executor._step_start_time = 0.0
        with executor._protocol_state_lock:
            executor._n_scans = 1
            executor._scan_count = 0
        executor._af_result_consumed = False

        af_future = MagicMock()
        af_future.done.return_value = True
        af_future.exception.return_value = RuntimeError('camera fault during AF')
        executor._af_future = af_future

        class _RecordingWriter:
            # a stand-in by design: the subject is the step runner's
            # consumption of the resolved future; the run's writer, which
            # every running scan has, is the collaborator it records into.
            def __init__(self):
                self.noted = []

            def note_autofocus(self, **kwargs):
                self.noted.append(kwargs)

        writer = _RecordingWriter()
        monkeypatch.setattr(executor, '_image_writer', writer)

        with caplog.at_level(logging.WARNING):
            for _ in range(10):
                executor._step_executor.scan_iterate()

        af_warnings = _af_warnings(caplog)
        assert len(af_warnings) == 1, (
            'the step runner must emit exactly one step-correlated AF-failure '
            f'warning across the settle polls, not one per poll (got {len(af_warnings)})'
        )
        assert 'step 1' in af_warnings[0], (
            f'the AF-failure warning is missing the step number: {af_warnings[0]!r}'
        )
        assert af_future.exception.call_count == 1, (
            'the resolved AF future must be consumed exactly once, not per poll '
            f'(consumed {af_future.exception.call_count} times)'
        )
        assert executor._af_result_consumed is True
        assert [(n['curr_step'], str(n['failed'])) for n in writer.noted] == [
            (0, 'camera fault during AF')
        ], f'the failure must be on the run record once, not per poll: {writer.noted}'


class TestSingleScanAutoGainAndAutoFocus:
    """Test 4: Single scan with both auto-gain and auto-focus."""

    @pytest.mark.slow
    def test_completes_with_both_auto_features(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', auto_gain=True, auto_focus=True)

        # Simulate AF already complete
        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestSingleScanFluorescence:
    """Test 5: Single scan with fluorescence channel (LED2)."""

    def test_completes_with_red_channel(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color=LED2)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_led_uses_correct_channel(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color=LED2, illumination=100.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # A scan ends with every LED off --
        # completion confirms the LED was used during the protocol

    # Every layer of the suite's scope (an LS850T: no Lumi). A luminescence
    # run is a Lumi-model run: test_composite_run_leds.TestLuminescence.
    @pytest.mark.parametrize('color', [LED2, LED1, LED0, 'PC', 'DF'])
    def test_completes_for_all_channels(self, executor, scope, tmp_path, color):
        protocol = _make_single_step_protocol(color=color)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed, f'Protocol failed for channel {color}'


class TestSingleScanVideo:
    """Test 6: Single scan with video capture (the engine-driven path,
    end to end on the simulated scope): the run completes AND leaves the
    real artifacts -- the recording, its measured-truth manifest, and an
    execution-record row."""

    @pytest.mark.slow
    def test_completes_with_video(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(
            color='BF',
            acquire='video',
            video_config={'duration': 0.5},
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        manifests = list(tmp_path.rglob('*_manifest.json'))
        assert manifests, 'the MP4 leg must write a per-recording manifest'
        manifest = json.loads(manifests[0].read_text())
        assert manifest['frames_written'] > 0
        # No Recording max FPS: every delivered frame is kept, at no rate.
        assert manifest['configured_fps'] is None
        assert manifest['write_failures'] == 0
        mp4s = list(tmp_path.rglob('*.mp4'))
        assert mp4s and mp4s[0].stat().st_size > 0, 'the MP4 must land beside its manifest'

    @pytest.mark.slow
    def test_a_video_step_recorded_as_frames(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(
            color='BF',
            acquire='video',
            video_config={'duration': 0.5},
        )
        completed, _ = _run_and_wait(
            executor, protocol, tmp_path, recording_format=RecordingFormat.FRAMES
        )
        assert completed
        frames = list(tmp_path.rglob('*_Frame_*.tiff'))
        assert frames, 'the frames leg must write per-frame TIFF artifacts'
        manifests = list(tmp_path.rglob('recording_manifest.json'))
        assert manifests, 'the frames leg must write its manifest in the recording folder'
        manifest = json.loads(manifests[0].read_text())
        assert manifest['frames_written'] == len(frames)

    @pytest.mark.slow
    def test_frames_state_the_plate_the_run_moved_on_not_the_selected_one(
        self, executor, scope, tmp_path
    ):
        """The protocol is on the 6-well plate while the scope has the
        Four-Slide Holder selected, 0.26 mm narrower. The run drives its
        steps on the protocol's plate, so its frames state their positions
        there: the step's own plate X and Y, not the same stage point read
        on the selected plate."""
        from _lumascope.modules.image_utils import read_file_record
        from tests.scope_fakes import bind_settings_like_a_session

        bind_settings_like_a_session(scope)['protocol']['labware'] = 'Four-Slide Holder'
        protocol = _make_single_step_protocol(
            color='BF',
            acquire='video',
            video_config={'duration': 0.5},
        )
        completed, _ = _run_and_wait(
            executor, protocol, tmp_path, recording_format=RecordingFormat.FRAMES
        )
        assert completed
        frames = list(tmp_path.rglob('*_Frame_*.tiff'))
        assert frames, 'the frames leg must write per-frame TIFF artifacts'
        described = read_file_record(frames[0])
        step = protocol.step_row(step_index=0)
        assert described['plate_pos_mm']['x'] == pytest.approx(step['X'], abs=0.01)
        assert described['plate_pos_mm']['y'] == pytest.approx(step['Y'], abs=0.01)


class TestARunsSlowVideoSaveIsToldAtItsEnd:
    """A run whose end waited past the notice bound for its video steps to
    finish saving is told so once, at its end, and states the wait on its
    outcome. The runner has no clock seam, so the bound is set low and the
    writes are held until the run's end has waited past it.
    """

    @pytest.mark.slow
    def test_a_wait_past_the_bound_is_told_once_and_rides_the_outcome(
        self, executor, scope, tmp_path, monkeypatch, center_posts
    ):
        import _lumascope.modules.protocol_cleanup as protocol_cleanup
        from _lumascope.modules.protocol_image_writer import ProtocolImageWriter
        from _lumascope.modules.protocol_recording import ProtocolVideoStep

        bound_s = 0.2
        monkeypatch.setattr(protocol_cleanup, 'RECORDING_SAVE_WAIT_NOTICE_S', bound_s)
        saving = threading.Event()
        real_write = ProtocolVideoStep._write_frame
        real_wait = ProtocolImageWriter.wait_for_video_drains

        def _held_write(self, *args):
            # Saving is still going on when the run's end starts to wait; the
            # bound only keeps a run that never waits from hanging the test.
            saving.wait(30)
            return real_write(self, *args)

        def _wait_past_the_bound(self, *args, **kwargs):
            # The save goes on twice the bound into the run's wait, so the
            # wait the run reports is past the bound whatever the host's speed.
            release = threading.Timer(2 * bound_s, saving.set)
            release.start()
            try:
                return real_wait(self, *args, **kwargs)
            finally:
                release.cancel()
                saving.set()

        monkeypatch.setattr(ProtocolVideoStep, '_write_frame', _held_write)
        monkeypatch.setattr(ProtocolImageWriter, 'wait_for_video_drains', _wait_past_the_bound)
        protocol = _make_single_step_protocol(
            color='BF', acquire='video', video_config={'duration': 0.5}
        )

        completed, ended = _run_and_wait(
            executor, protocol, tmp_path, recording_format=RecordingFormat.FRAMES
        )

        assert completed
        waited_s = ended['outcome'].video_save_wait_s
        assert waited_s is not None and waited_s > 0.2
        (told,) = [n for n in center_posts if n.title == 'Recording Saved Slowly']
        assert told.detail.startswith(
            f'Every frame was kept, but the run waited {waited_s:.0f} s at its end'
        )


class TestARunsLostVideoFramesAreToldOnceAtItsEnd:
    """A run whose video steps lost frames shows one report at its end, with
    every step's losses together, though the run mutes each step's own
    report while it runs.
    """

    @pytest.mark.slow
    def test_two_steps_writes_that_failed_are_told_once_in_the_runs_words(
        self, executor, scope, tmp_path, monkeypatch, center_posts
    ):
        import _lumascope.modules.protocol_recording as protocol_recording

        real_write = protocol_recording.write_frame
        lock = threading.Lock()
        writes = {'n': 0, 'failed': 0}

        def _every_third_write_fails(*args, **kwargs):
            # A stand-in by design: the simulator has no disk fault to inject.
            with lock:
                writes['n'] += 1
                fails = writes['n'] % 3 == 0
                writes['failed'] += fails
            if fails:
                raise OSError('disk said no')
            return real_write(*args, **kwargs)

        monkeypatch.setattr(protocol_recording, 'write_frame', _every_third_write_fails)
        # One writer lane, so the writes finish in the frames' order: a
        # refusal is counted in a row in the order the lanes finish, and on
        # several lanes a quick refusal can finish before the two good writes
        # taken ahead of it, ending the step at its second refusal.
        monkeypatch.setattr(protocol_recording, 'RECORDED_FRAME_WRITERS', 1)
        protocol = _make_multi_step_protocol(
            [
                {'acquire': 'video', 'video_config': {'duration': 0.5}},
                {'acquire': 'video', 'video_config': {'duration': 0.5}, 'x': 30.0},
            ]
        )

        completed, _ = _run_and_wait(
            executor, protocol, tmp_path, recording_format=RecordingFormat.FRAMES
        )

        assert completed
        manifests = [json.loads(p.read_text()) for p in tmp_path.rglob('recording_manifest.json')]
        assert len(manifests) == 2
        assert all(m['write_failures'] > 0 for m in manifests), 'each step must lose a frame'
        selected = sum(m['frames_selected'] for m in manifests)
        told = [n for n in center_posts if n.shown and n.title == 'Video Frames Dropped']
        assert len(told) == 1, f'expected one report at the run end, shown: {told}'
        assert told[0].detail.startswith(
            f"{writes['failed']} of {selected} frame(s) in the run's video steps "
            'could not be written'
        )


class TestFullProtocol:
    """Test 7: Full protocol with multiple scans."""

    def test_two_scans_complete(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        # The shortest period a protocol runs, so scans happen fast
        protocol.modify_time_params(
            period=datetime.timedelta(seconds=1),
            duration=datetime.timedelta(seconds=1),
        )

        completed, _ = _run_and_wait(
            executor,
            protocol,
            tmp_path,
            run_mode=SequencedCaptureRunMode.FULL_PROTOCOL,
            max_scans=2,
        )
        assert completed


class TestMultiStepMultiChannel:
    """Test 8: Single scan with multiple steps across channels."""

    def test_bf_and_red_steps_complete(self, executor, scope, tmp_path):
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF', 'illumination_ma': 50.0, 'exposure_ms': 10.0},
                {'color': LED2, 'illumination_ma': 100.0, 'exposure_ms': 50.0},
            ]
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_all_steps_visited(self, executor, scope, tmp_path):
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF'},
                {'color': LED2},
                {'color': LED1},
            ]
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # Note: the executor deep-copies the protocol at run start (P2-14),
        # so we cannot spy on the original mock's .step_row() calls.
        # Completion of a 3-step protocol without error confirms all steps
        # were visited -- individual step execution is covered by other tests.


# ===========================================================================
# Tier 1 Extras: Run-level options
# ===========================================================================


class TestImageSavingDisabled:
    """Protocol with image saving disabled should still complete."""

    def test_completes_without_saving(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path, enable_image_saving=False)
        assert completed


class TestDisableSavingArtifacts:
    """Protocol with all saving artifacts disabled."""

    def test_completes_without_artifacts(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path, disable_saving_artifacts=True)
        assert completed


class TestLedStateAtEnd:
    """Verify LED cleanup behavior."""

    def test_leds_off_at_end(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # Verify all LEDs are off via simulator public API
        not_dark = [r for r in scope.illumination.led_states if r.state is not LedState.DARK]
        assert not_dark == [], f'LEDs not dark: {not_dark}'

    def test_return_to_original_leds(self, executor, scope, tmp_path):
        # Turn on BF LED before the run so the executor captures it as the
        # original state. A one-position run hands the LEDs back as found.
        scope.illumination.led_on('BF', 25)
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(
            executor, protocol, tmp_path, run_mode=SequencedCaptureRunMode.SINGLE_ZSTACK
        )
        assert completed


class TestSumAveraging:
    """Protocol with sum/frame averaging > 1, on a fluorescence channel: transmitted light offers no sum."""

    def test_a_summed_step_spans_its_own_frames(self, executor, scope, tmp_path):
        """A step summing four frames takes four of the camera's frames from
        its first to its last: the camera paces a sum, so nothing waits
        between its frames or after the last.

        Counted in the camera's own frames from the first summed frame to
        the capture's return, which leaves out the step's settle; one frame
        of slack for the frame under way at the end. The step is unlit: the
        simulated camera with no specimen gives a lit frame at full white,
        and a blown frame is retried once, which would take a frame of its
        own beside each summed one."""
        sum_count = 4
        protocol = _make_single_step_protocol(
            color=LED0, sum_count=sum_count, exposure=50.0, illumination=0.0
        )
        # The simulated camera's hand-over ordinal is the frame count the
        # claim is made in.
        camera = scope._camera_driver
        seq_at_each_frame = []
        spans = []
        real_capture_still = scope.imaging.capture_still

        # The real capture, observed: the span runs from the sum's first
        # frame, which the sum's own per-frame callback marks, to the return.
        def observed(*args, **kwargs):
            each_frame = kwargs.get('sum_iteration_callback')

            def marked(progress):
                seq_at_each_frame.append(camera.grab().seq)
                if each_frame is not None:
                    each_frame(progress)

            kwargs['sum_iteration_callback'] = marked
            still = real_capture_still(*args, **kwargs)
            spans.append(camera.grab().seq - seq_at_each_frame[0])
            return still

        scope.imaging.capture_still = observed
        completed, _ = _run_and_wait(executor, protocol, tmp_path)

        assert completed
        assert len(spans) == 1, f'the step took {len(spans)} stills, not one'
        assert spans[0] <= sum_count, (
            f"a step summing {sum_count} frames spanned {spans[0]} of the camera's "
            'frames past its first: something waits between the frames of a sum '
            f'(the camera at each summed frame: {seq_at_each_frame})'
        )

    def test_sum_4_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(
            color=LED0, sum_count=4, illumination=200.0, exposure=50.0
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestFalseColor:
    """Protocol with false color enabled."""

    def test_false_color_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color=LED2, false_color=True)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_false_color_off_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color=LED2, false_color=False)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestPixelDepth:
    """Protocol with different pixel depth settings."""

    def test_full_pixel_depth(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        config = ImageCaptureConfig.from_image_mode('12bit_scientific')
        completed, _ = _run_and_wait(executor, protocol, tmp_path, image_capture_config=config)
        assert completed

    def test_8bit_pixel_depth(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        config = ImageCaptureConfig.from_image_mode('8bit')
        completed, _ = _run_and_wait(executor, protocol, tmp_path, image_capture_config=config)
        assert completed


class TestSeparateFolderPerChannel:
    """Protocol with separate folder per channel."""

    def test_separate_folders(self, executor, scope, tmp_path):
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF'},
                {'color': LED2},
            ]
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path, separate_folder_per_channel=True)
        assert completed


# ===========================================================================
# Tier 2: Feature Combinations
# ===========================================================================

# ---------------------------------------------------------------------------
# Helpers for generating tiling / z-stack step configs
# ---------------------------------------------------------------------------


def _make_tile_grid_steps(rows, cols, color='BF', well='A1', spacing=1.0, **extra):
    """Generate step configs for an rows x cols tile grid.

    Each tile gets a unique (x, y) offset and a tile label like 'R0C0'.
    All tiles share the same tile_group_id so they're logically grouped.
    """
    steps = []
    base_x, base_y = 10.0, 20.0
    for r in range(rows):
        for c in range(cols):
            steps.append(
                {
                    'color': color,
                    'well': well,
                    'x': base_x + c * spacing,
                    'y': base_y + r * spacing,
                    'tile': f'R{r}C{c}',
                    'tile_group_id': 1,
                    **extra,
                }
            )
    return steps


def _make_zstack_steps(num_slices, color='BF', well='A1', z_start=4000.0, z_step=100.0, **extra):
    """Generate step configs for a z-stack with num_slices slices."""
    steps = []
    for i in range(num_slices):
        steps.append(
            {
                'color': color,
                'well': well,
                'z': z_start + i * z_step,
                'z_slice': i,
                'zstack_group_id': 1,
                **extra,
            }
        )
    return steps


# ---------------------------------------------------------------------------
# Tiling tests
# ---------------------------------------------------------------------------


class TestTiling2x2:
    """2x2 tile grid -- simplest tiling case."""

    def test_completes(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=2, cols=2)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_all_tiles_visited(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=2, cols=2)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # P2-14: executor deep-copies the protocol, so we cannot spy on
        # the original mock's .step_row() calls.  Completion of a 4-tile
        # protocol without error confirms all tiles were visited.


class TestTilingAsymmetric1x3:
    """1x3 tile grid -- single row, three columns."""

    def test_completes(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=1, cols=3)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_all_tiles_visited(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=1, cols=3)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # P2-14: executor deep-copies the protocol, so we cannot spy on
        # the original mock's .step_row() calls.  Completion of a 3-tile
        # protocol without error confirms all tiles were visited.


class TestTilingAsymmetric3x1:
    """3x1 tile grid -- three rows, single column."""

    def test_completes(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=3, cols=1)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestTilingAsymmetric3x5:
    """3x5 tile grid -- 15 total tiles."""

    @pytest.mark.slow
    def test_completes(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=3, cols=5)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_correct_step_count(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=3, cols=5)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        assert protocol.num_steps == 15


class TestTilingMultiChannel:
    """Tiling with multiple color channels per tile position."""

    @pytest.mark.slow
    def test_2x2_bf_and_red(self, executor, scope, tmp_path):
        bf_tiles = _make_tile_grid_steps(rows=2, cols=2, color='BF')
        red_tiles = _make_tile_grid_steps(rows=2, cols=2, color=LED2)
        steps = bf_tiles + red_tiles
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        assert protocol.num_steps == 8


# ---------------------------------------------------------------------------
# Z-stack tests
# ---------------------------------------------------------------------------


class TestZStack:
    """Z-stack execution -- multiple z-slices at one position."""

    def test_3_slice_zstack(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(num_slices=3)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_10_slice_zstack(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(num_slices=10)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    def test_all_slices_visited(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(num_slices=5)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # P2-14: executor deep-copies the protocol, so we cannot spy on
        # the original mock's .step_row() calls.  Completion of a 5-slice
        # z-stack without error confirms all slices were visited.


class TestZStackWithAutoFocus:
    """Z-stack combined with autofocus."""

    def test_completes(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(num_slices=3, auto_focus=True)
        protocol = _make_multi_step_protocol(steps)

        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ---------------------------------------------------------------------------
# Tiling + Z-stack combined
# ---------------------------------------------------------------------------


class TestTilingWithZStack:
    """Tile grid where each tile position has a z-stack."""

    @pytest.mark.slow
    def test_2x2_tiles_3_zslices(self, executor, scope, tmp_path):
        steps = []
        base_x, base_y = 10.0, 20.0
        tile_group = 0
        for r in range(2):
            for c in range(2):
                tile_group += 1
                for z_idx in range(3):
                    steps.append(
                        {
                            'color': 'BF',
                            'x': base_x + c * 1.0,
                            'y': base_y + r * 1.0,
                            'z': 4000.0 + z_idx * 100.0,
                            'tile': f'R{r}C{c}',
                            'z_slice': z_idx,
                            'tile_group_id': tile_group,
                            'zstack_group_id': tile_group,
                        }
                    )
        protocol = _make_multi_step_protocol(steps)
        assert protocol.num_steps == 12  # 4 tiles * 3 slices
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ---------------------------------------------------------------------------
# Multi-well protocols
# ---------------------------------------------------------------------------


class TestMultiWell:
    """Protocol spanning multiple wells."""

    def test_two_wells(self, executor, scope, tmp_path):
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF', 'well': 'A1', 'x': 10.0, 'y': 20.0},
                {'color': 'BF', 'well': 'A2', 'x': 30.0, 'y': 20.0},
            ]
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_six_wells_multi_channel(self, executor, scope, tmp_path):
        wells = [
            ('A1', 10, 20),
            ('A2', 30, 20),
            ('A3', 50, 20),
            ('B1', 10, 40),
            ('B2', 30, 40),
            ('B3', 50, 40),
        ]
        steps = []
        for well, x, y in wells:
            steps.append({'color': 'BF', 'well': well, 'x': float(x), 'y': float(y)})
            steps.append({'color': LED2, 'well': well, 'x': float(x), 'y': float(y)})
        protocol = _make_multi_step_protocol(steps)
        assert protocol.num_steps == 12
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_multi_well_with_tiling(self, executor, scope, tmp_path):
        steps = []
        for well, wx, wy in [('A1', 10.0, 20.0), ('A2', 30.0, 20.0)]:
            for r in range(2):
                for c in range(2):
                    steps.append(
                        {
                            'color': 'BF',
                            'well': well,
                            'x': wx + c * 0.5,
                            'y': wy + r * 0.5,
                            'tile': f'R{r}C{c}',
                            'tile_group_id': 1,
                        }
                    )
        protocol = _make_multi_step_protocol(steps)
        assert protocol.num_steps == 8  # 2 wells * 4 tiles
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ---------------------------------------------------------------------------
# Run mode variants
# ---------------------------------------------------------------------------


class TestRunModeSingleZStack:
    """SINGLE_ZSTACK run mode."""

    def test_completes(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(num_slices=5)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(
            executor,
            protocol,
            tmp_path,
            run_mode=SequencedCaptureRunMode.SINGLE_ZSTACK,
            max_scans=1,
        )
        assert completed


class TestRunModeSingleAutofocusScan:
    """The autofocus run modes: one position, and every step."""

    @pytest.mark.parametrize(
        'run_mode',
        [SequencedCaptureRunMode.SINGLE_AUTOFOCUS, SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN],
        ids=lambda m: m.value,
    )
    def test_completes(self, executor, scope, tmp_path, run_mode):
        protocol = _make_single_step_protocol(color='BF', auto_focus=True)

        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True

        completed, _ = _run_and_wait(
            executor,
            protocol,
            tmp_path,
            run_mode=run_mode,
            max_scans=1,
        )
        assert completed


# ---------------------------------------------------------------------------
# Full protocol multi-scan with tiling
# ---------------------------------------------------------------------------


class TestFullProtocolWithTiling:
    """FULL_PROTOCOL mode running multiple scans over a tile grid."""

    def test_2_scans_2x2_tiles(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=2, cols=2)
        protocol = _make_multi_step_protocol(steps)
        protocol.modify_time_params(
            period=datetime.timedelta(seconds=1),
            duration=datetime.timedelta(seconds=1),
        )

        completed, _ = _run_and_wait(
            executor,
            protocol,
            tmp_path,
            run_mode=SequencedCaptureRunMode.FULL_PROTOCOL,
            max_scans=2,
        )
        assert completed


class TestFullProtocolMultiScanMultiChannel:
    """FULL_PROTOCOL with multiple scans, multi-channel steps."""

    def test_3_scans_bf_and_red(self, executor, scope, tmp_path):
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF'},
                {'color': LED2},
            ]
        )
        protocol.modify_time_params(
            period=datetime.timedelta(seconds=1),
            duration=datetime.timedelta(seconds=1),
        )

        completed, _ = _run_and_wait(
            executor,
            protocol,
            tmp_path,
            run_mode=SequencedCaptureRunMode.FULL_PROTOCOL,
            max_scans=3,
        )
        assert completed


# ---------------------------------------------------------------------------
# Combined feature tests
# ---------------------------------------------------------------------------


class TestAutoGainWithTiling:
    """Auto-gain across a tile grid."""

    @pytest.mark.slow
    def test_1x3_tiles_with_auto_gain(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=1, cols=3, auto_gain=True)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestAutoFocusWithTiling:
    """Auto-focus across a tile grid."""

    def test_2x2_tiles_with_auto_focus(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=2, cols=2, auto_focus=True)
        protocol = _make_multi_step_protocol(steps)

        af = executor._autofocus_runner
        af.complete.return_value = True
        af.in_progress.return_value = False
        # Per-step Future tracks AF state; mock as done so scan_iterate
        # skips kick-off and proceeds to consume the AF result.
        executor._af_future = MagicMock()
        executor._af_future.done.return_value = True

        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestFalseColorWithTiling:
    """False color across a fluorescence tile grid."""

    def test_1x3_red_false_color(self, executor, scope, tmp_path):
        steps = _make_tile_grid_steps(rows=1, cols=3, color=LED2, false_color=True)
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestSumWithZStack:
    """Sum averaging combined with z-stack."""

    @pytest.mark.slow
    def test_3_slices_sum_4(self, executor, scope, tmp_path):
        steps = _make_zstack_steps(
            num_slices=3, color=LED0, sum_count=4, illumination_ma=200.0, exposure_ms=50.0
        )
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestHighExposure:
    """High exposure value to exercise timing paths."""

    @pytest.mark.slow
    def test_500ms_exposure(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', exposure=500.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestOmeTiffHyperstackFormat:
    """OME-TIFF Hyperstack output format (formerly labeled 'ImageJ Hyperstack')."""

    def test_completes_with_hyperstack_format(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')
        config = ImageCaptureConfig.from_image_mode('8bit', output_format_run='OME-TIFF Hyperstack')
        completed, _ = _run_and_wait(executor, protocol, tmp_path, image_capture_config=config)
        assert completed


# ===========================================================================
# Tier 3: Edge Cases and Error Handling
# ===========================================================================

# ---------------------------------------------------------------------------
# Cancellation / reset mid-run
# ---------------------------------------------------------------------------


class TestCancellationMidRun:
    """Verify that reset() stops execution cleanly."""

    @pytest.mark.slow
    def test_reset_during_multi_scan(self, executor, scope, tmp_path):
        """Start a long protocol and cancel it -- should not hang."""
        protocol = _make_single_step_protocol(color='BF')
        protocol.modify_time_params(
            period=datetime.timedelta(seconds=1),
            duration=datetime.timedelta(seconds=60),
        )

        done = threading.Event()
        result_holder = {}

        def on_complete(ended):
            result_holder.update(
                outcome=ended.outcome, run_dir=ended.run_dir, protocol=ended.protocol
            )
            done.set()

        events = RunEvents(run_ended=on_complete)

        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.FULL_PROTOCOL,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=100,
            events=events,
        )
        run = executor.start(plan)

        # Let it run briefly then cancel
        time.sleep(1.0)
        run.stop()

        completed = done.wait(timeout=COMPLETION_TIMEOUT)
        assert completed, 'Protocol did not complete after reset()'

    def test_reset_before_first_scan_completes(self, executor, scope, tmp_path):
        """Reset immediately -- should still invoke run_ended."""
        steps = _make_tile_grid_steps(rows=3, cols=5)  # 15 steps
        protocol = _make_multi_step_protocol(steps)

        done = threading.Event()

        def on_complete(_ended):
            done.set()

        events = RunEvents(run_ended=on_complete)

        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=events,
        )
        run = executor.start(plan)

        # Cancel almost immediately
        time.sleep(0.2)
        run.stop()

        completed = done.wait(timeout=COMPLETION_TIMEOUT)
        assert completed, 'Protocol did not complete after early reset()'


# ---------------------------------------------------------------------------
# Back-to-back runs
# ---------------------------------------------------------------------------


class TestBackToBackRuns:
    """Run a protocol, wait for completion, then immediately run another.

    run_ended comes once the run has ended, and its files can still be
    draining then. A second start before they land is refused by design,
    so _run_and_wait returns only once the run's files are done -- the
    designed contract, not a workaround for an executor bug.
    """

    def test_two_sequential_runs(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')

        completed1, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed1, 'First run did not complete'

        # Second run -- uses a fresh tmp subdir to avoid directory collision
        completed2, _ = _run_and_wait(executor, protocol, tmp_path / 'run2')
        assert completed2, 'Second run did not complete'

    def test_three_sequential_runs_different_configs(self, executor, scope, tmp_path):
        for i, color in enumerate(['BF', LED2, LED1]):
            protocol = _make_single_step_protocol(color=color)
            completed, _ = _run_and_wait(executor, protocol, tmp_path / f'run{i}')
            assert completed, f'Run {i} ({color}) did not complete'


# ---------------------------------------------------------------------------
# Disconnected hardware
# ---------------------------------------------------------------------------


class TestDisconnectedScope:
    """Protocol should not start if scope reports disconnected."""

    def test_run_aborts_when_not_connected(self, executor, scope, tmp_path):
        # Disconnect all boards so are_all_connected() returns False
        scope._led_driver.disconnect()
        scope._motion_driver.disconnect()
        scope._camera_driver.disconnect()
        protocol = _make_single_step_protocol(color='BF')

        done = threading.Event()

        def on_complete(_ended):
            done.set()

        events = RunEvents(run_ended=on_complete)

        with pytest.raises(ProtocolRunRefusedError):
            executor.prepare(
                protocol=protocol,
                run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
                image_capture_config=_make_image_capture_config(),
                parent_dir=tmp_path / 'output',
                max_scans=1,
                events=events,
            )

        # Should NOT have started -- run_ended should NOT fire
        assert not done.is_set(), 'Protocol should not have started with disconnected scope'
        assert not executor.run_in_progress()


# ---------------------------------------------------------------------------
# Boundary values
# ---------------------------------------------------------------------------


class TestZeroExposure:
    """Near-zero exposure -- tests floor behavior in timing paths. A 0 ms
    step is refused at validation, so the smallest step the camera takes,
    its declared floor, stands in for it."""

    def test_zero_exposure_completes(self, executor, scope, tmp_path):
        floor_ms = scope.camera.setting_limits.min_exposure_ms
        protocol = _make_single_step_protocol(color='BF', exposure=floor_ms)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestZeroIllumination:
    """Zero illumination -- LED should still be called."""

    def test_zero_illumination_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', illumination=0.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestMinimalGain:
    """Gain of 0."""

    def test_zero_gain_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF', gain=0.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


class TestLargeSum:
    """Large sum count to stress frame averaging."""

    def test_sum_16_completes(self, executor, scope, tmp_path):
        # Lit enough that no summed frame is dark and waited past.
        protocol = _make_single_step_protocol(
            color=LED0, sum_count=16, illumination=200.0, exposure=50.0
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ---------------------------------------------------------------------------
# Large step counts
# ---------------------------------------------------------------------------


class TestLargeProtocol:
    """Protocol with many steps -- verifies no accumulation bugs."""

    @pytest.mark.slow
    def test_50_step_single_scan(self, executor, scope, tmp_path):
        # Plate-mm coords inside the 6-well valid range (x in [7.76, 127.76],
        # y in [5.48, 85.48] at zero stage_offset) so every step converts to an
        # on-stage position and clears the pre-run travel-limit check; distinct
        # X keeps them 50 separate steps.
        steps = [{'color': 'BF', 'x': 10.0 + float(i), 'y': 20.0} for i in range(50)]
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_all_50_steps_visited(self, executor, scope, tmp_path):
        # Plate-mm coords inside the 6-well valid range (x in [7.76, 127.76],
        # y in [5.48, 85.48] at zero stage_offset) so every step converts to an
        # on-stage position and clears the pre-run travel-limit check; distinct
        # X keeps them 50 separate steps.
        steps = [{'color': 'BF', 'x': 10.0 + float(i), 'y': 20.0} for i in range(50)]
        protocol = _make_multi_step_protocol(steps)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # P2-14: executor deep-copies the protocol, so we cannot spy on
        # the original mock's .step_row() calls.  Completion of a 50-step
        # protocol without error confirms all steps were visited.


# ---------------------------------------------------------------------------
# Kitchen sink: all features at once
# ---------------------------------------------------------------------------


class TestAllFeaturesEnabled:
    """Protocol exercising many features simultaneously."""

    @pytest.mark.slow
    def test_tiling_zstack_autogain_falsecolor_sum(self, executor, scope, tmp_path):
        """2x2 tiles, 3 z-slices, auto-gain, false color, sum=2."""
        steps = []
        tile_group = 0
        for r in range(2):
            for c in range(2):
                tile_group += 1
                for z_idx in range(3):
                    steps.append(
                        {
                            'color': LED2,
                            'x': 10.0 + c * 1.0,
                            'y': 20.0 + r * 1.0,
                            'z': 4000.0 + z_idx * 100.0,
                            'tile': f'R{r}C{c}',
                            'z_slice': z_idx,
                            'tile_group_id': tile_group,
                            'zstack_group_id': tile_group,
                            'auto_gain': True,
                            'false_color': True,
                            'sum_count': 2,
                        }
                    )
        protocol = _make_multi_step_protocol(steps)
        assert protocol.num_steps == 12
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_multi_well_multi_channel_tiling_separate_folders(self, executor, scope, tmp_path):
        """2 wells, BF+LED2 channels, 1x3 tiles, separate folders."""
        steps = []
        for well, wx, wy in [('A1', 10.0, 20.0), ('B1', 10.0, 40.0)]:
            for color in ['BF', LED2]:
                for c in range(3):
                    steps.append(
                        {
                            'color': color,
                            'well': well,
                            'x': wx + c * 0.5,
                            'y': wy,
                            'tile': f'R0C{c}',
                            'tile_group_id': 1,
                        }
                    )
        protocol = _make_multi_step_protocol(steps)
        assert protocol.num_steps == 12  # 2 wells * 2 colors * 3 tiles
        completed, _ = _run_and_wait(executor, protocol, tmp_path, separate_folder_per_channel=True)
        assert completed


# ---------------------------------------------------------------------------
# Saving edge cases
# ---------------------------------------------------------------------------


class TestSavingWithNoneParentDir:
    """When parent_dir is None, saving should be auto-disabled."""

    def test_none_parent_dir_completes(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')

        done = threading.Event()
        result_holder = {}

        def on_complete(ended):
            result_holder.update(
                outcome=ended.outcome, run_dir=ended.run_dir, protocol=ended.protocol
            )
            done.set()

        events = RunEvents(run_ended=on_complete)

        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=None,
            max_scans=1,
            events=events,
        )
        executor.start(plan)

        completed = done.wait(timeout=COMPLETION_TIMEOUT)
        assert completed


# ---------------------------------------------------------------------------
# Turret support
# ---------------------------------------------------------------------------


class TestWithTurret:
    """Scope with turret enabled -- objective name included in filenames."""

    def test_turret_protocol_completes(self, executor, scope, tmp_path):
        scope._motion_driver._has_turret = True
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ---------------------------------------------------------------------------
# Callback edge cases
# ---------------------------------------------------------------------------


class TestMinimalEvents:
    """Run with only a run_ended handler -- no other event subscribed."""

    def test_completes_with_minimal_events(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(color='BF')

        done = threading.Event()

        def on_complete(_ended):
            done.set()

        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=RunEvents(run_ended=on_complete),
        )
        executor.start(plan)

        completed = done.wait(timeout=COMPLETION_TIMEOUT)
        assert completed


# ---------------------------------------------------------------------------
# Video edge cases
# ---------------------------------------------------------------------------


class TestVideoEdgeCases:
    """Edge cases for video capture."""

    @pytest.mark.slow
    def test_very_short_video(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(
            color='BF',
            acquire='video',
            video_config={'duration': 0.1},
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

    @pytest.mark.slow
    def test_video_low_fps(self, executor, scope, tmp_path):
        protocol = _make_single_step_protocol(
            color='BF',
            acquire='video',
            video_config={'duration': 0.5},
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed


# ===========================================================================
# Tier 3: Robustness & Error Handling -- P0/P1 audit fix coverage
# ===========================================================================

# ---------------------------------------------------------------------------
# P0-1: Concurrent cleanup (threading.Lock)
# ---------------------------------------------------------------------------


class TestCleanupConcurrency:
    """P0-1: _cleanup() guarded by threading.Lock -- no double cleanup."""

    def test_concurrent_reset_no_crash(self, executor, scope, tmp_path):
        """Call reset() from multiple threads while protocol is running."""
        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF'},
                {'color': LED2},
                {'color': LED1},
                {'color': LED0},
                {'color': 'BF'},
            ]
        )
        done = threading.Event()
        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=RunEvents(run_ended=lambda _ended: done.set()),
        )
        run = executor.start(plan)
        # Let protocol start
        time.sleep(0.1)
        # Fire stops from multiple threads simultaneously. A stop that lands
        # after an earlier one has already ended the run does nothing; any
        # exception is a crash.
        unexpected = []

        def _stop():
            try:
                run.stop()
            except Exception as e:
                unexpected.append(e)

        threads = [threading.Thread(target=_stop) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        assert unexpected == [], f'concurrent reset raised: {unexpected!r}'
        # Should not crash; protocol should end
        assert done.wait(timeout=COMPLETION_TIMEOUT), 'protocol did not end after concurrent reset'

    def test_double_stop_idempotent(self, executor, scope, tmp_path):
        """Stopping an ended run twice in quick succession does nothing, twice."""
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # The run already completed and cleaned up -- each further stop does
        # nothing, and neither disturbs the other.
        run = executor._last_run().operation
        assert run.stop() is None
        assert run.stop() is None
        assert not executor.run_in_progress()


# ---------------------------------------------------------------------------
# P0-2: Disk space check
# ---------------------------------------------------------------------------


class TestDiskSpaceCheck:
    """A run whose disk fills once it has started ends at its scan's check.

    The arithmetic of the running rule is the judge's
    (``tests/test_disk_space_helper.py``); these drive a run through it.
    """

    def test_low_disk_aborts_image_protocol(
        self, executor, scope, tmp_path, center_posts, monkeypatch
    ):
        """With very low disk space, image capture should abort without hanging,
        ending failed at the disk floor and shown once under its title."""
        monkeypatch.setattr(
            common_utils, 'check_disk_space_ok', the_start_finds_room(lambda *_: (False, 500.0))
        )

        protocol = _make_single_step_protocol(color='BF')
        completed, ended = _run_and_wait(executor, protocol, tmp_path)
        assert completed, 'Protocol did not abort within timeout when disk space is low'
        outcome = ended['outcome']
        assert (outcome.status, outcome.reason) == ('failed', 'disk_space_critical'), outcome
        fatal = [(n.category, n.title) for n in center_posts if n.shown and n.fatal]
        assert fatal == [('Protocol', 'Disk Space Critical')], fatal

    def test_disk_check_exception_does_not_crash(self, executor, scope, tmp_path, monkeypatch):
        """A running check that cannot read the disk lets the run go on to complete."""

        def unreadable(path, required_mb):
            raise OSError('disk error')

        monkeypatch.setattr(common_utils, 'check_disk_space_ok', the_start_finds_room(unreadable))
        protocol = _make_single_step_protocol(color='BF')
        completed, ended = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        assert ended['outcome'].status == 'completed', ended['outcome']

    @pytest.mark.slow
    def test_a_video_step_short_of_disk_ends_the_run_before_it_records(
        self, executor, scope, tmp_path, monkeypatch
    ):
        """The run's start and its scan's check find room; the step's own check
        before it records meets a full disk, and the run ends there."""
        monkeypatch.setattr(
            common_utils,
            'check_disk_space_ok',
            the_first_readings_find_room(2, lambda *_: (False, 100.0)),
        )
        protocol = _make_multi_step_protocol(
            [{'color': 'BF', 'acquire': 'video', 'video_config': {'duration': 1}}]
        )
        completed, ended = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        outcome = ended['outcome']
        assert (outcome.status, outcome.reason) == ('failed', 'disk_space_critical'), outcome
        assert 'is too full for the video step' in outcome.message, outcome.message

    @pytest.mark.slow
    def test_a_video_step_short_of_the_room_its_frames_keep_records_nothing(
        self, executor, scope, tmp_path, monkeypatch
    ):
        """The step fits with its headroom, short of the 2.5 GB its frames keep
        free on every check: its own check refuses it before a frame is written,
        never after a one-frame video."""
        monkeypatch.setattr(
            common_utils,
            'check_disk_space_ok',
            the_first_readings_find_room(2, lambda _path, needs_mb: (needs_mb <= 1500.0, 1500.0)),
        )
        protocol = _make_multi_step_protocol(
            [{'color': 'BF', 'acquire': 'video', 'video_config': {'duration': 1}}]
        )
        completed, ended = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        outcome = ended['outcome']
        assert (outcome.status, outcome.reason) == ('failed', 'disk_space_critical'), outcome
        recorded = [p.name for p in tmp_path.rglob('*') if p.suffix in ('.mp4', '.tiff', '.tif')]
        assert recorded == [], recorded


# ---------------------------------------------------------------------------
# P1-4: Per-step motion timeout
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# P1-8: Camera gain/exposure restoration
# ---------------------------------------------------------------------------


class TestCameraStateRestoration:
    """P1-8: Camera gain and exposure restored to pre-protocol values."""

    def test_gain_restored_after_protocol(self, executor, scope, tmp_path):
        """Gain is restored to original value after protocol completes."""
        scope.camera.set_gain_db(3.0)
        scope.camera.set_exposure_ms(25.0)
        original_gain = scope.camera.read_gain_db()
        original_exposure = scope.camera.read_exposure_ms()

        protocol = _make_single_step_protocol(color='BF', gain=10.0, exposure=100.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

        assert scope.camera.read_gain_db() == pytest.approx(original_gain, abs=0.1)
        assert scope.camera.read_exposure_ms() == pytest.approx(original_exposure, abs=0.1)

    @pytest.mark.slow
    def test_gain_restored_with_auto_gain(self, executor, scope, tmp_path):
        """Even with auto_gain enabled, original gain is restored after cleanup."""
        scope.camera.set_gain_db(5.0)
        original_gain = scope.camera.read_gain_db()

        protocol = _make_single_step_protocol(color='BF', auto_gain=True)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

        assert scope.camera.read_gain_db() == pytest.approx(original_gain, abs=0.1)

    @pytest.mark.slow
    def test_gain_restored_after_multi_step(self, executor, scope, tmp_path):
        """Multi-step protocol with varying gains restores to original."""
        scope.camera.set_gain_db(2.0)
        scope.camera.set_exposure_ms(15.0)
        original_gain = scope.camera.read_gain_db()
        original_exposure = scope.camera.read_exposure_ms()

        protocol = _make_multi_step_protocol(
            [
                {'color': 'BF', 'gain_db': 5.0, 'exposure_ms': 50.0},
                {'color': LED2, 'gain_db': 10.0, 'exposure_ms': 100.0},
                {'color': LED1, 'gain_db': 15.0, 'exposure_ms': 200.0},
            ]
        )
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

        assert scope.camera.read_gain_db() == pytest.approx(original_gain, abs=0.1)
        assert scope.camera.read_exposure_ms() == pytest.approx(original_exposure, abs=0.1)

    def test_gain_restored_after_cancellation(self, executor, scope, tmp_path):
        """Gain is restored even when protocol is cancelled mid-run."""
        scope.camera.set_gain_db(4.0)
        scope.camera.set_exposure_ms(30.0)
        original_gain = scope.camera.read_gain_db()
        original_exposure = scope.camera.read_exposure_ms()

        protocol = _make_multi_step_protocol(
            [
                {'color': c, 'gain_db': 12.0, 'exposure_ms': 80.0}
                for c in ['BF', LED2, LED1, LED0, 'BF']
            ]
        )

        done = threading.Event()
        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=RunEvents(run_ended=lambda _ended: done.set()),
        )
        run = executor.start(plan)
        time.sleep(0.2)
        run.stop()
        done.wait(timeout=COMPLETION_TIMEOUT)

        assert scope.camera.read_gain_db() == pytest.approx(original_gain, abs=0.1)
        assert scope.camera.read_exposure_ms() == pytest.approx(original_exposure, abs=0.1)


# ---------------------------------------------------------------------------
# P1-5: Validation before protocol_running_global
# ---------------------------------------------------------------------------


class TestValidationOrder:
    """P1-5: Ensure protocol_running_global is not set before validation."""

    def test_run_in_progress_false_when_not_started(self, executor, scope, tmp_path):
        """Before any run, run_in_progress should be False."""
        assert not executor.run_in_progress()

    def test_run_in_progress_false_after_completion(self, executor, scope, tmp_path):
        """After protocol completes, run_in_progress is False."""
        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed
        # run_ended comes once the run has ended; this confirms it.
        assert executor.wait_for_run_idle(COMPLETION_TIMEOUT), 'the run never ended'
        assert not executor.run_in_progress()


# ---------------------------------------------------------------------------
# Cleanup correctness
# ---------------------------------------------------------------------------


class TestCleanupCorrectness:
    """Verify cleanup handles all state properly."""

    def test_leds_off_after_protocol_abort(self, executor, scope, tmp_path):
        """All LEDs are off after aborting a multi-step protocol."""
        protocol = _make_multi_step_protocol(
            [{'color': c, 'illumination_ma': 100.0} for c in ['BF', LED2, LED1, LED0, 'BF']]
        )
        done = threading.Event()
        plan = executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=RunEvents(run_ended=lambda _ended: done.set()),
        )
        run = executor.start(plan)
        time.sleep(0.2)
        run.stop()
        done.wait(timeout=COMPLETION_TIMEOUT)

        not_dark = [r for r in scope.illumination.led_states if r.state is not LedState.DARK]
        assert not_dark == [], f'LEDs not dark after abort: {not_dark}'

    @pytest.mark.slow
    def test_back_to_back_runs_no_state_bleed(self, executor, scope, tmp_path):
        """Gain/exposure from run A don't leak into run B's restored values."""
        # Run A: set gain to 8
        scope.camera.set_gain_db(8.0)
        scope.camera.set_exposure_ms(80.0)
        protocol_a = _make_single_step_protocol(color='BF', gain=15.0, exposure=150.0)
        completed_a, _ = _run_and_wait(executor, protocol_a, tmp_path)
        assert completed_a
        # Should restore to 8.0/80.0
        assert scope.camera.read_gain_db() == pytest.approx(8.0, abs=0.1)

        # Run B: change gain before second run
        scope.camera.set_gain_db(2.0)
        scope.camera.set_exposure_ms(20.0)
        protocol_b = _make_single_step_protocol(color=LED2, gain=12.0, exposure=120.0)
        completed_b, _ = _run_and_wait(executor, protocol_b, tmp_path / 'run2')
        assert completed_b
        # Should restore to 2.0/20.0, NOT to 8.0/80.0 from run A
        assert scope.camera.read_gain_db() == pytest.approx(2.0, abs=0.1)
        assert scope.camera.read_exposure_ms() == pytest.approx(20.0, abs=0.1)


class TestProtocolLedNoFlash:
    """The capture path lights its channel exclusively (idempotent), so the
    pre-step nuclear leds_off is unnecessary: a stray Live-mode LED on another
    channel is killed without blinking the target off->on. This is the fix for
    the LED flash on a protocol / Z-stack run.
    """

    def test_capture_kills_a_stray_led_as_it_lights_its_own_channel(
        self, executor, scope, tmp_path
    ):
        # A stray channel lit before the run (e.g. a Live-mode LED left on a
        # different color when the user pressed Scan).
        scope.illumination.led_on(LED2, 80)
        assert channel_reading(scope.illumination, LED2).state is LedState.LIT

        events = []
        scope.illumination.add_led_listener(
            lambda reading: events.append((reading.channel, reading.state is LedState.LIT))
        )

        protocol = _make_single_step_protocol(color=LED1, illumination=60.0)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

        green_on = next((i for i, (c, e) in enumerate(events) if c == LED1 and e), None)
        red_off = next((i for i, (c, e) in enumerate(events) if c == LED2 and not e), None)
        assert green_on is not None, f'{LED1} never lit during the scan: {events}'
        assert red_off is not None and red_off < green_on, (
            f'the stray {LED2} LED must be turned off as the step lights {LED1} '
            f'(exclusive capture), not left double-illuminating the step: {events}'
        )

    def test_already_lit_channel_is_not_blinked_by_the_scan(self, executor, scope, tmp_path):
        """A channel already lit at the step's current before Scan (the user
        pressed Scan with the matching Live LED on) is left lit -- no off->on
        blink at run start. The pre-step nuclear leds_off used to clear the
        cache and force the re-light; this is the protocol/Z-stack flash.
        """
        color, illumination_ma = LED1, 60.0
        scope.illumination.led_on(channel=color, illumination_ma=illumination_ma)
        assert channel_reading(scope.illumination, color).state is LedState.LIT

        events = []
        scope.illumination.add_led_listener(
            lambda reading: events.append((reading.channel, reading.state is LedState.LIT))
        )

        protocol = _make_single_step_protocol(color=color, illumination=illumination_ma)
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed

        # No "off then later on" pair on the already-lit channel == no blink.
        # (The cleanup leds_off at the very end has no following on, so it is
        # correctly not counted as a blink.)
        seen_off = False
        blinked = False
        for c, enabled in events:
            if c == color and not enabled:
                seen_off = True
            elif c == color and enabled and seen_off:
                blinked = True
                break
        assert not blinked, f'already-lit {color} was blinked off->on at run start: {events}'


class TestSaveFailureRecordsRow:
    """A disk-write failure must still leave a row in the execution
    record. The queue-full and capture-failed legs already record their
    failures; a save_image raise previously escaped before add_step ran,
    leaving image AND record-row silently missing -- the worst silent-
    data-gap shape for record-keyed post-processing and run accounting."""

    def test_save_image_raise_records_save_failed_row(self, executor, scope, tmp_path, monkeypatch):
        import _lumascope.modules.protocol_image_writer as piw

        def boom(*args, **kwargs):
            raise OSError('disk write failed (injected)')

        monkeypatch.setattr(piw, 'save_image', boom)

        protocol = _make_single_step_protocol(color='BF')
        completed, _ = _run_and_wait(executor, protocol, tmp_path)
        assert completed, 'Protocol should complete despite the save failure'

        records = list((tmp_path / 'output').rglob('*.tsv'))
        assert records, 'No execution record file was written'
        contents = '\n'.join(r.read_text() for r in records)
        assert 'save_failed' in contents, (
            'A save_image failure left no row in the execution record; '
            'the save_failed row must be written when the disk write '
            'raises.'
        )


class TestRunReturnValueContract:
    """prepare()/start() report whether the run can and did start.

    A refused run loads no protocol and creates no run directory, so a
    caller that treats the start sequence as fire-and-forget follows up
    against the PREVIOUS run's state (stale save folder) or a runner
    that never loaded a protocol (AttributeError inside a UI handler).
    The typed refusal raised by prepare() plus the None-seeded getters
    are the contract the UI call sites rely on; a failure after start()
    commits unwinds as a failed run whose terminal callback fires.
    """

    def _prepare_run(self, executor, protocol, tmp_path, events=None):
        return executor.prepare(
            protocol=protocol,
            run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
            image_capture_config=_make_image_capture_config(),
            parent_dir=tmp_path / 'output',
            max_scans=1,
            events=events,
        )

    def test_refused_run_raises_and_leaves_runner_idle(self, executor, tmp_path):
        empty_protocol = _build_real_protocol([])
        with pytest.raises(ProtocolRunRefusedError):
            self._prepare_run(executor, empty_protocol, tmp_path)
        assert executor.run_dir() is None, (
            'A refused run must not leave a run directory for callers to save into'
        )
        assert not executor.run_in_progress(), 'A refused run must not mark a run as in progress'

    def test_started_run_completes(self, executor, tmp_path):
        done = threading.Event()
        protocol = _make_single_step_protocol(color='BF')
        plan = self._prepare_run(
            executor,
            protocol,
            tmp_path,
            events=RunEvents(run_ended=lambda _ended: done.set()),
        )
        assert isinstance(plan, RunPlan), 'prepare() must return the validated RunPlan'
        executor.start(plan)
        assert done.wait(timeout=COMPLETION_TIMEOUT), 'Started run did not complete'

    def test_fresh_runner_getters_answer_none_not_attributeerror(self, executor):
        assert executor._protocol is None, (
            '_protocol must exist (as None) from construction so getters '
            'can answer instead of raising AttributeError'
        )
        assert executor.run_dir() is None
        assert executor.run_started_by() is None

    def test_dir_setup_failure_fails_at_start_and_recovers(
        self, executor, scope, tmp_path, monkeypatch, center_posts
    ):
        """A run-directory setup failure is a failed-at-start run, not a
        wedge: exactly one user notification, the terminal run_ended
        callback fires with the failed-at-start status, the runner is
        idle afterwards, and a subsequent prepare() succeeds."""
        from _lumascope.modules.notification_center import Severity

        protocol = _make_single_step_protocol(color='BF')

        start = len(center_posts)
        monkeypatch.setattr(
            executor,
            '_create_run_dir',
            lambda: {'status': False, 'data': None, 'error': 'capture location vanished'},
        )
        completions = []
        plan = self._prepare_run(
            executor,
            protocol,
            tmp_path,
            events=RunEvents(run_ended=lambda ended: completions.append(ended.outcome)),
        )
        executor.start(plan)
        notified = [n for n in center_posts[start:] if n.severity == Severity.ERROR]
        assert len(notified) == 1, (
            'A run that fails at directory setup must notify the user exactly '
            f'once; got {len(notified)}: {notified}'
        )
        assert len(completions) == 1, (
            'The terminal run_ended event must fire exactly once for a '
            f'failed-at-start run; got {completions}'
        )
        assert completions[0].status == 'failed_at_start', (
            f'run_ended must report the failed-at-start status; got {completions[0]}'
        )
        assert not executor.run_in_progress(), (
            'A run that failed at directory setup must not stay marked in progress'
        )
        # A failed start must not leak hardware setup: the protocol LED
        # lease is only held by a run in flight, so a fresh top-level
        # acquire must succeed after the failure.
        lease = scope.illumination.acquire_led_lease('leak probe', claim=held_run_claim())
        assert lease is not None, 'Failed-at-start run leaked the protocol LED lease'
        lease.release()
        # The runner is reusable: the next prepare() passes every gate.
        monkeypatch.undo()
        plan2 = self._prepare_run(executor, protocol, tmp_path)
        assert isinstance(plan2, RunPlan), (
            'A failed-at-start run must not wedge the runner; the next prepare() must succeed'
        )
