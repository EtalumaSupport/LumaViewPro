# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Builders that drive the protocol stack headlessly on a real
SequencedCaptureRunner with MagicMock deps.

Three layers of readiness:
- bare_capture_runner(): a constructed runner; enough for prepare()'s
  refusal gates and start()'s snapshot phase.
- scan_ready_runner(): the scan-ready state prepare()+start() normally
  establish, with a single-step protocol mock -- drive
  runner._step_executor.scan_iterate() / scan_loop() directly.
- run_loop_ready_runner(): additionally RUNNING state, zero period,
  go_to_step callback, and a mocked _cleanup -- drive
  runner._run_loop_executor.run_loop(runner.run_outcome()) synchronously
  on the test thread (cleanup behavior is covered separately on
  run_cleanup).
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from unittest.mock import MagicMock

from _lumascope.modules.activity_claim import ActivityClaim, RunIdentity, acting
from _lumascope.modules.caller import Caller
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules.lumascope_api.camera import AutoGainSettings
from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
from _lumascope.modules.run_outcome import CaptureTally, RunEnding, RunStatus
from tests.scope_fakes import swap_lanes

# Auto-gain settings as an arm takes them, at the shipped transmitted target.
STOCK_AUTO_GAIN = AutoGainSettings(target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0)
from tests.settings_fixtures import complete_settings
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.image_mode import RecordingFormat


def held_run_claim():
    """A run's activity claim, as the run holds it: what a top-level LED
    lease is taken under. Each call is a fresh claim, so two leases never
    share one; release() it to strand a lease taken under it."""
    return ActivityClaim().try_claim('protocol', run=run_identity())


def a_claim_its_scope_asks(scope) -> ActivityClaim:
    """The claim a runner takes, given to its scope too, as a session composes them.

    A session hands its scope and its runner one claim, so the run's taking
    acts for the scope's holder: the members only the holder may call (the
    scope's ``halt``, its ``force_off``) admit the run's own threads. A rig
    that gave the runner a claim its scope never asked built a pairing no
    session builds, and the run's fault paths were refused.
    """
    claim = ActivityClaim()
    scope.set_activity_claim(claim)
    return claim


def fault_the_live_run(session, reason: str, message: str) -> None:
    """Meet a fatal fault in the session's live run, as the run's own threads meet one.

    The run loop and the run's writer reach the fatal funnel acting under
    the run's taking; the funnel's off is the holder's alone, so a fault
    injected from the test thread acts under the same taking.
    """
    runner = session._sequenced_capture_runner
    with acting(runner._held_claim):
        runner.abort_run_fatal(RunEnding(RunStatus.FAILED, reason, message))


def lent_run_claim():
    """A run's activity claim, lent: what the run's writer and its video
    steps receive, so they record under the run's claim."""
    return held_run_claim().lend()


def wait_until_not_running(session, timeout: float = 5.0) -> bool:
    """Wait for a finished run to release the activity claim.

    `run_ended` and `handle.wait()` come only once the claim's run --
    `session._activity_claim.run_holder` -- is released, so after either
    this returns at once; it confirms the release for a test that asserts
    the state without having waited on the run itself.

    Shared because two test modules assert this same state after a
    completed run, and a second copy is a second thing to drift.
    """
    deadline = time.monotonic() + timeout
    while session._activity_claim.run_holder is not None:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


# The longest a run may go without starting a step before it is called
# stalled. One simulated step takes about 150 ms alone; this is far past a
# step slowed by a loaded host, and short enough that a hang fails promptly.
STEP_STALL_S = 15.0


class StepHeartbeat:
    """A run's step_started handler that also notes when each step starts.

    The runner sends step_started once per step, so the time since the last
    one says whether the run is still moving. Wraps the test's own handler,
    if it has one.
    """

    def __init__(self, inner=None):
        self._inner = inner
        self._last = time.monotonic()

    def __call__(self, started):
        self._last = time.monotonic()
        if self._inner is not None:
            self._inner(started)

    def idle_s(self) -> float:
        return time.monotonic() - self._last


def wait_for_run_end(done: threading.Event, heartbeat: StepHeartbeat) -> bool:
    """Wait for a run to end; False only when it stopped starting steps.

    A bound on the whole run fails a long run on a loaded host: the 50-step
    runs take about 8 s alone and failed their 15 s bound whenever another
    suite shared the machine. A run that keeps starting steps is not hung,
    however slowly it goes, so only a stall of STEP_STALL_S fails it.
    """
    while not done.wait(timeout=0.25):
        if heartbeat.idle_s() > STEP_STALL_S:
            return done.is_set()
    return True


def a_frame_sizing(**overrides):
    """A run's frame sizing, as ``prepare()`` reads it from a brought-up
    scope: a 1400x1400 frame from a mono camera that keeps 12 bits at full
    depth, saved in the 8-bit mode, in the release's colours, as plain TIFFs."""
    from _lumascope.modules.scope_capabilities import FrameSize
    from _lumascope.modules.write_size import FrameSizing

    fields = {
        'frame': FrameSize(1400, 1400),
        'full_depth_bits': 12,
        'color_native': False,
        'capture_depth': 8,
        'save_encoding': '8bit',
        'channel_colors': release_colors(),
        'stacked': False,
    }
    fields.update(overrides)
    return FrameSizing(**fields)


def protocol_step(**overrides):
    """A scan_iterate-shaped step dict (plain dict, not pandas Series)."""
    step = {
        'Auto_Focus': False,
        'Auto_Gain': False,
        'channel': 'BF',
        'Illumination': 50.0,
        'Gain': 2.0,
        'Exposure': 10.0,
        'Z': 100.0,
        'X': 1.0,
        'Y': 2.0,
        'Sum': 1,
        'Objective': 'objective-under-test',
        # scan_iterate is handed a full schema row in production and reads the
        # grouping to decide both LED hold and z-stack focus; -1 is the
        # not-part-of-a-stack sentinel, so an unstacked step is the default.
        'Z-Stack Group ID': -1,
    }
    step.update(overrides)
    return step


def run_identity(
    started_by: Caller = Caller.API,
    mode: SequencedCaptureRunMode = SequencedCaptureRunMode.SINGLE_SCAN,
) -> RunIdentity:
    """A run's identity for a test that takes or dispatches as a run."""
    return RunIdentity(started_by=started_by, mode=mode, keeps_captures=not mode.is_autofocus)


def no_post_run_builds() -> MagicMock:
    """The session's builds for an engine whose test drives no post-run build.

    Each build a run's end puts on the lane is answered at once, having made
    nothing, so the run's end settles as it would.
    """
    # a stand-in by design: the engine's own tests build its runs; the builds a
    # run's end hands on are pinned through the Session's real lane.
    builds = MagicMock()

    def built_nothing(*_args, **_kwargs):
        settled = concurrent.futures.Future()
        settled.set_result(
            {
                'message': 'Nothing was built.',
                'degraded': False,
                'nothing_to_combine': False,
                'output_folder': '',
                'accounting_note': '',
                'artifact_paths': [],
            }
        )
        return settled

    builds.run_hyperstack.side_effect = built_nothing
    builds.run_composite.side_effect = built_nothing
    # Nothing is on the lane, so a run is never refused for a build.
    builds.has_work.return_value = False
    return builds


def bare_capture_runner(**overrides):
    """SequencedCaptureRunner with MagicMock deps."""
    from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunner

    kwargs = {
        'scope': MagicMock(),
        'protocol_thread': MagicMock(),
        'file_io_executor': MagicMock(),
        'autofocus_thread': MagicMock(in_flight_sweep=None),
        'activity_claim': ActivityClaim(),
        'autofocus_runner': MagicMock(),
        'post_processing': no_post_run_builds(),
    }
    kwargs.update(overrides)
    # The scope asks the runner's claim, as a session composes them.
    kwargs['scope'].set_activity_claim(kwargs['activity_claim'])
    if 'scope' not in overrides:
        # A run is refused, and a capture raises, while any axis position is
        # unknown; a bare mock answers that question with a truthy mock, so
        # the default scope states the homed answer. A test about position
        # passes its own scope.
        kwargs['scope'].motion.axes_without_position = {}
        # The run loop asks which parts are not connected; a bare mock's
        # truthy answer would end every run as a disconnect.
        kwargs['scope'].unconnected_parts = ()
    # The engine reads IO and CAMERA from its scope; a test that passes its
    # own lane puts it there.
    swap_lanes(
        kwargs['scope'],
        io=kwargs.pop('io_executor', None),
        camera=kwargs.pop('camera_executor', None),
    )
    runner = SequencedCaptureRunner(
        **kwargs,
        on_saved=lambda folder: None,
        set_channel_settings=lambda channel, **fields: None,
        channel_colors=release_colors,
    )
    # A run takes the camera only once the camera lane is idle; a bare mock
    # answers "busy" and "stalled" with truthy mocks, so the default lane
    # states the idle answer. A test about the lane passes its own executor.
    runner.camera_executor.is_busy.return_value = False
    runner.camera_executor.in_flight_task_stalled.return_value = False
    if 'file_io_executor' not in overrides:
        # It waits out a still's save on the file lane too, likewise.
        runner.file_io_executor.is_busy.return_value = False
        runner.file_io_executor.in_flight_task_stalled.return_value = False
    return runner


def scr_run_kwargs(**overrides):
    """Keyword args for SequencedCaptureRunner.prepare() with a protocol
    mock that passes every refusal gate; tests override the gate or
    snapshot under test."""
    from _lumascope.modules.sequenced_capture_runner import SequencedCaptureRunMode

    protocol = MagicMock()
    protocol.num_steps = 1
    protocol.validate_for_run.return_value = []
    # Floats, as Protocol.period_s answers; period 0 is one scan.
    protocol.period_s = 0.0
    protocol.duration_s = 3600.0
    protocol.num_scans = 1
    protocol.copy_for_run.return_value = protocol
    # The run hands its writer the plate the protocol names, so the plate
    # is a catalogue name, as a real protocol's is after validate_for_run.
    protocol.labware_id = '96 well microplate'
    kwargs = {
        'protocol': protocol,
        'run_mode': SequencedCaptureRunMode.FULL_PROTOCOL,
        'image_capture_config': ImageCaptureConfig.from_image_mode('8bit'),
        'parent_dir': None,
        'disable_saving_artifacts': True,
    }
    kwargs.update(overrides)
    return kwargs


def stand_in_step_targets(scope, *, plate_to_stage=(0.0, 0.0)):
    """Answer ``scope.protocols``' step conversion from the protocol's own rows.

    A mock scope's protocols API cannot convert a plate position (its plate
    catalogue is a mock); this answers every step's X/Y with
    *plate_to_stage* and its Z from the step, with no turret slot, and the
    plate-position conversion the between-scan return to the first step
    asks (``stage_targets``) the same way.
    """
    from _lumascope.modules.lumascope_api.protocols import StepTargets

    scope.protocols.stage_targets.side_effect = lambda protocol, px, py, z, stage_offset=None: (
        plate_to_stage[0],
        plate_to_stage[1],
        z,
    )

    scope.protocols.step_targets.side_effect = lambda protocol, step_index, stage_offset=None: (
        StepTargets(
            turret_slot=None,
            x_um=plate_to_stage[0],
            y_um=plate_to_stage[1],
            z_um=protocol.step_row(step_index=step_index)['Z'],
        )
    )


def scan_ready_runner(step, **state):
    """Runner advanced to the scan-ready state prepare()+start()
    normally establish, with a single-step protocol mock returning *step*.
    Keyword args land as runner attributes (e.g. _n_scans=2)."""
    from _lumascope.modules.protocol_state_machine import ProtocolState, SequencedCaptureRunMode

    runner = bare_capture_runner()
    runner._scope.motion.is_any_axis_moving.return_value = False
    runner._scope.led_connected = False
    protocol = MagicMock()
    protocol.step_row.return_value = step
    protocol.num_steps = 1
    # a stand-in by design: the one step is in no z-stack, where a step
    # sweeps in its own light when its Auto_Focus is on.
    protocol.focus_sweep_step.side_effect = lambda step_index: (
        step_index if step.get('Auto_Focus') else None
    )
    runner._protocol = protocol
    runner._n_scans = 1
    runner._scan_in_progress.set()
    runner._state = ProtocolState.RUNNING
    runner._image_writer = MagicMock()
    # This drive saves nothing, so its run is asked for no captures.
    runner._image_writer.capture_tally = CaptureTally(
        asked=0, captured=0, failed=(), saturated=(), dark=()
    )
    runner._disable_saving_artifacts = True
    runner._enable_image_saving = False
    runner._image_capture_config = ImageCaptureConfig.from_image_mode('8bit')
    runner._separate_folder_per_channel = False
    runner._recording_format = RecordingFormat.MP4
    runner._run_mode = SequencedCaptureRunMode.FULL_PROTOCOL
    runner._keep_led_between_steps = False
    # prepare() always carries the stored block each step's arm is composed from.
    runner._auto_gain = complete_settings()['auto_gain']
    runner._write_focus_to = None
    runner._save_autofocus_data = False
    runner._parent_dir = None
    runner._run_identity = run_identity()
    for key, value in state.items():
        setattr(runner, key, value)
    return runner


def run_loop_ready_runner(step, n_scans=1, **state):
    """Runner ready for a synchronous run_loop() drive: RUNNING state,
    zero-period protocol, step_started handled by a mock, and
    _cleanup mocked out (its behavior is covered on run_cleanup)."""
    from _lumascope.modules.run_events import RunEvents
    from _lumascope.modules.protocol_state_machine import ProtocolState
    from _lumascope.modules.run_outcome import PendingRunOutcome

    runner = scan_ready_runner(step, **state)
    runner._scan_in_progress.clear()
    runner._n_scans = n_scans
    runner._protocol.period_s = 0.0
    # _start_t is a monotonic timestamp (seconds), matching the run loop's pacing.
    runner._start_t = time.monotonic()
    runner._events = RunEvents(step_started=MagicMock())
    # The run moves every step itself: a turretless scope on a flat plate
    # frame, its moves queued on the io executor mock.
    runner._scope.capabilities.has_turret = False
    stand_in_step_targets(runner._scope, plate_to_stage=(0.0, 0.0))
    # Every move the run starts arrives: the move back to the first step
    # between scans is waited and judged, and a bare mock's operation
    # answers its exception() with a mock, a failure.
    arrived = concurrent.futures.Future()
    arrived.set_result(None)
    runner._scope.motion.start_move_xy.return_value = arrived
    runner._scope.motion.start_move_z.return_value = arrived
    runner._cleanup = MagicMock()
    # The loop's first act takes the camera: it snapshots the camera and
    # takes the auto-gain arm out of that snapshot. A bare mock snapshot
    # answers the arm with a mock, which the arm take cannot apply, so the
    # default snapshot states the common case: no standing arm.
    runner._scope.camera.save_camera_state.return_value = {'auto_gain_arm': None}
    # The run the loop is dispatched for: every cleanup it asks for names it.
    runner._run_outcome = PendingRunOutcome()
    runner._set_state(ProtocolState.RUNNING)
    return runner
