# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import concurrent.futures
import logging
import math
import pathlib
import threading
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from _lumascope.lib.lumascope_error import LumascopeError
from _lumascope.lvp_logger import logger

import _lumascope.modules.path_utils as path_utils
import _lumascope.modules.wall_time as wall_time
import _lumascope.modules.autofocus_functions as autofocus_functions
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.lumascope_api as lumascope_api
from _lumascope.modules.activity_claim import activity_taking, current_taking
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    AutofocusAborted,
    AutofocusFailedError,
    AutofocusLedsHeldError,
    AutofocusOutOfTravelError,
    AutofocusRunEnded,
    AutofocusStopped,
    AutofocusZNotRestoredError,
    CameraSettingFailedError,
    CaptureFailedError,
    FileWriterReplacedError,
    Holder,
    MoveStoppedError,
    ProtocolRunRefusedError,
    SessionClosingError,
)
from _lumascope.modules.lumascope_api.illumination import (
    LedTransition,
    LedTransitionCtx,
    snapshot_lit_pairs,
)
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.exceptions import RunWriteRefusedError

if TYPE_CHECKING:
    from _lumascope.modules.lumascope_api.illumination import LedLease
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol_image_writer import RunWriteBatch
    from _lumascope.modules.run_outcome import EndingLatch

_af_log = logging.getLogger('LVP.autofocus')

# How long a sweep waits for its queued characterization write to reach disk
# before reporting that it wrote nothing. Budget row: af_data_write_wait_s in
# PERFORMANCE_BUDGETS.md. Only a sweep that ASKED to save waits at all -- an
# aborting run's included, since a run writes what it produced however it
# ends -- so this bound is paid only by a save that is genuinely slow.
AF_DATA_WRITE_WAIT_S = 5.0


# The final pass sweeps this many of its steps either side of the earlier
# passes' best: 7 points, enough for the four-parameter fit that places the
# focus. Whether each objective needs that many is a parameter to tune on
# real images, not a property of the step table.
FINAL_PASS_STEPS_EACH_SIDE = 3

# A Find focus run's first window after its long sweep is this many of the
# objective's half-ranges either side of the sweep's best. Two surfaces
# closer than about two of the sweep's steps (a coverslip's top and the
# sample under it, about 110 um apart) merge into one plateau whose best
# target can sit beside the lower-scoring one, the other a step and a half
# away: one half-range either side would never reach it.
FIND_FOCUS_WINDOW_HALF_RANGES = 2


def _is_usable(score: float) -> bool:
    """Whether a focus score says anything about where the focus is.

    A NaN is a frame with nothing in it; a zero is a frame with no
    detail at all. Neither can aim a pass, and a final pass with only
    those has no focus to give.
    """
    return bool(np.isfinite(score)) and score > 0


def _steps_in(span_um: float, step_um: float) -> int:
    """How many targets ``step_um`` apart fit in ``span_um``, both ends counted.

    ``floor``, not ``round``: a window that is not a whole number of
    steps (2x's first, 2000 / 350) would otherwise ask a target past the
    window its travel was checked for. The tolerance keeps a window that
    is a whole number of steps from losing its last target to float
    division.
    """
    return math.floor(span_um / step_um + 1e-6) + 1


class SweepBounds(NamedTuple):
    """The heights a Find focus run's moves stay between, in um.

    The floor is where the optics focus on the stage floor: nothing to
    focus on lies below it. The ceiling is the objective's safe maximum Z,
    the highest LVP drives it on its own.
    """

    floor_um: float
    ceiling_um: float


class SweepPass(NamedTuple):
    """One pass of an autofocus sweep: the half-width of its window and its step."""

    half_window_um: float
    step_um: float

    @property
    def targets(self) -> int:
        """The targets the pass asks for in a window no bound cuts."""
        return _steps_in(2 * self.half_window_um, self.step_um)

    def targets_about(self, center_um: float, bounds: SweepBounds | None) -> list[float]:
        """The Z of each target of the pass, its window centered on ``center_um``.

        Each target is counted from the window's start, never added to the
        last one: the stage's target carries the motor's microstep
        rounding, and a sum of them drifted past the window's top and lost
        the pass's last point.

        Within ``bounds``, a window reaching past the floor or the ceiling
        is cut there, the floor its first target or the ceiling its last,
        so a cut window sweeps up to the ceiling itself, never stops a
        part-step below it.
        """
        low = center_um - self.half_window_um
        high = center_um + self.half_window_um
        if bounds is None:
            return [low + i * self.step_um for i in range(self.targets)]
        low = max(low, bounds.floor_um)
        cut_at_the_ceiling = high >= bounds.ceiling_um
        high = min(high, bounds.ceiling_um)
        targets = [low + i * self.step_um for i in range(_steps_in(high - low, self.step_um))]
        if cut_at_the_ceiling:
            if bounds.ceiling_um - targets[-1] > 1e-6:
                targets.append(bounds.ceiling_um)
            else:
                targets[-1] = bounds.ceiling_um
        return targets


def sweep_passes(
    half_range_um: float, step_max_um: float, step_min_um: float
) -> tuple[SweepPass, ...]:
    """Every pass an autofocus with an objective's three numbers makes, in order.

    The first pass sweeps the whole range at the coarse step; each later one
    sweeps the previous step either side of the best so far at a third of
    it, until the step reaches ``step_min_um``; the final pass sweeps
    ``FINAL_PASS_STEPS_EACH_SIDE`` fine steps either side. The runner sweeps
    these and the time estimator counts them, so the two cannot disagree.

    Raises:
        ArgumentRefusedError: ``'out_of_range'``, a number that is not
            positive, which sweeps no window or never reaches the fine step.
    """
    for name, value in (
        ('AF_range', half_range_um),
        ('AF_max', step_max_um),
        ('AF_min', step_min_um),
    ):
        if value <= 0:
            raise ArgumentRefusedError('out_of_range', argument=name, value=value, takes='above 0')
    passes = [SweepPass(half_range_um, step_max_um)]
    step = step_max_um
    while True:
        previous = step
        step = max(step_min_um, previous / 3)
        if step == step_min_um:
            passes.append(SweepPass(FINAL_PASS_STEPS_EACH_SIDE * step_min_um, step_min_um))
            return tuple(passes)
        passes.append(SweepPass(previous, step))


def find_focus_passes(
    bounds: SweepBounds, half_range_um: float, step_max_um: float, step_min_um: float
) -> tuple[SweepPass, ...]:
    """Every pass a Find focus run makes, in order.

    The first sweeps the whole of ``bounds``, floor to ceiling, at the
    objective's half-range, centered halfway between them; the rest are the
    usual autofocus's passes (``sweep_passes``), the first of them centered
    on the best of that sweep and widened to
    ``FIND_FOCUS_WINDOW_HALF_RANGES`` half-ranges either side, so a second
    surface the sweep merged with the first lies inside it.

    Raises:
        ValueError: as ``sweep_passes``.
    """
    first_usual, *later = sweep_passes(half_range_um, step_max_um, step_min_um)
    widened = first_usual._replace(half_window_um=FIND_FOCUS_WINDOW_HALF_RANGES * half_range_um)
    return (SweepPass((bounds.ceiling_um - bounds.floor_um) / 2, half_range_um), widened, *later)


def _floor_gaussian(z, floor, height, mu, sigma):
    return floor + height * np.exp(-((z - mu) ** 2) / (2 * sigma**2))


def focus_of_the_final_pass(
    positions: Sequence[float], scores: Sequence[float], step_um: float
) -> float:
    """Where the final pass's own points put the focus.

    The center of a Gaussian on a floor fitted to that pass alone: points
    at one Z in different passes disagree by a few percent of the peak, and
    a curve's tails sit on a floor, so one model across every pass wanders
    from run to run on the same field where this one holds. A fit that
    cannot run or does not converge leaves the pass's raw maximum, logged
    as such. The log line says when that raw maximum is the pass's first or
    last point: the summit may then lie outside the window, and the fit is
    held to it.
    """
    z = np.asarray(positions, dtype=float)
    s = np.asarray(scores, dtype=float)
    finite = np.isfinite(s)
    z, s = z[finite], s[finite]
    order = np.argsort(z)
    z, s = z[order], s[order]
    peak = int(np.argmax(s))
    raw = float(z[peak])
    at_edge = (
        ", the pass's first point: the summit may lie below the window"
        if peak == 0
        else ", the pass's last point: the summit may lie above the window"
        if peak == len(z) - 1
        else ''
    )
    if len(z) < 4:
        _af_log.info(f'  FINAL FIT: {len(z)} finite points, too few; raw max {raw:.2f}um{at_edge}')
        return raw
    span = float(z[-1] - z[0])
    lower = [0.0, 0.0, float(z[0]), step_um / 4]
    upper = [np.inf, np.inf, float(z[-1]), span]
    # The optimizer starts inside its bounds: a score below zero would put
    # the floor's start outside them.
    start = np.clip([s.min(), s.max() - s.min(), raw, span / 6], lower, upper)
    # Imported at its one use: the API's class table loads this module in
    # every process, and scipy is a heavy import that no launch uses.
    from scipy.optimize import curve_fit

    try:
        (floor, height, mu, sigma), _ = curve_fit(
            _floor_gaussian, z, s, p0=start, bounds=(lower, upper), maxfev=5000
        )
    except RuntimeError as ex:
        _af_log.info(f'  FINAL FIT: did not converge ({ex}); raw max {raw:.2f}um{at_edge}')
        return raw
    _af_log.info(
        f'  FINAL FIT: {mu:.2f}um floor={floor:.1f} height={height:.1f} '
        f'sigma={sigma:.2f}um (raw max {raw:.2f}um{at_edge})'
    )
    return float(mu)


def _describe_restore(restore: dict) -> str:
    """The restore dict for the log, the arm as a flag rather than its repr."""
    if not restore:
        return 'nothing'
    shown = {k: (v is not None) if k == 'auto_gain_arm' else v for k, v in restore.items()}
    return str(shown)


def _its_run_has_ended() -> bool:
    """Whether the run this sweep acts under has let go of the scope.

    A sweep that outlives its run -- stuck past cleanup's bound -- wakes into
    refusals and timeouts that are the stuck sweep itself, already told once
    in the run's cleanup summary. Told again, they would report a fault to a
    person whose run is over; a refused LED lease is kept quiet for the same
    reason.
    """
    activity = activity_taking(current_taking())
    return activity is not None and not activity.holds


class AutofocusRunner:
    def __init__(self, scope: lumascope_api.Lumascope):
        self._scope = scope

        # Set by run() before the loop starts; consulted by _iterate
        # each iteration. AutofocusThread owns the actual Event.
        self._abort_event: threading.Event | None = None
        # Set by run(); AutofocusThread owns it. Set with an abort that is a
        # person's stop, so the sweep leaves Z where the stop left it.
        self._stay_put: threading.Event | None = None
        # Whether the sweep ended on a person's stop, read where it is
        # aborted: the restore then leaves Z where the stop left it.
        self._ended_by_a_stop = False
        # Set by run(): the sweep's last move, and its run's ending, which
        # together say whether a STOP that cut the move was the run's own.
        self._last_move: Operation[None] | None = None
        self._run_ending: EndingLatch | None = None

        self._af_in_progress = threading.Event()

        self._reset_state()

    def reset(self) -> None:
        # Skip if a run is in flight: _reset_state() would wipe _params
        # while AFE.run() reads it on the AF thread. AFE.run()'s own
        # _reset_state() on entry covers deferred cleanup. Callers that
        # need to stop the in-flight run should call
        # autofocus_thread.abort() first; reset() succeeds once the AF
        # thread's finally block clears _af_in_progress.
        if self._af_in_progress.is_set():
            logger.debug(
                '[AF] reset() skipped: AF run in flight; '
                'call autofocus_thread.abort() to unwind first'
            )
            return
        # Restore Z precision mode to the resting default (ON). AF
        # temporarily disables precision during coarse passes for speed
        # and re-enables for the fine pass; this restores ON regardless
        # of which AF phase was interrupted so subsequent protocol Z
        # moves stop accurately.
        try:
            self._scope.motion.set_precision_mode(True)
        except Exception as e:
            logger.debug(
                f'[AF] Could not restore precision mode during reset (scope may be unavailable): {e}'
            )
        self._reset_state()

    def _calculate_params(self, objective_id: str, center: float, from_the_floor: bool):
        # Where the run found the stage, which a sweep that chooses no focus
        # puts it back to. Not the center: a z-stack sweeps from its first
        # slice, centered on its reference slice.
        found_z = self._scope.motion.get_current_position('Z')

        numbers = (
            self._objective.autofocus_half_range_um,
            self._objective.max_autofocus_step_um,
            self._objective.min_autofocus_step_um,
        )
        if from_the_floor:
            # A Find focus run sweeps from the floor to the objective's safe
            # maximum, whatever Z the stage stands at; the run's start
            # refused an objective with no room between them.
            motion = self._scope.motion
            self._bounds = SweepBounds(motion.floor_focus_z_um, motion.max_safe_z_um(objective_id))
            self._passes = find_focus_passes(self._bounds, *numbers)
            center = (self._bounds.floor_um + self._bounds.ceiling_um) / 2
        else:
            self._bounds = None
            self._passes = sweep_passes(*numbers)
        first = self._passes[0]
        targets = first.targets_about(center, self._bounds)
        if self._past_travel(targets[0], targets[-1], 'the first window'):
            raise AutofocusOutOfTravelError()
        exposure = self._scope.camera.exposure_ms

        self._params = {
            'center': center,
            'found_z': found_z,
            'range': first.half_window_um,
            'z_min': targets[0],
            'z_max': targets[-1],
            'resolution': first.step_um,
            'targets': targets,
            'exposure': exposure,
        }
        # Which of the pass's targets the stage was last sent to.
        self._target_index = 0

    def _past_travel(self, low: float, high: float, what: str) -> bool:
        """Whether a sweep window reaches past Z's travel, judged before any move into it.

        A move past the travel is refused mid-sweep, which ended the
        autofocus as an unexpected error. A window is never narrowed to fit:
        a focus beyond the travel would come back as the travel's edge, a
        plausible wrong result. An axis with no configured limits has no
        bound, as the move itself has none. The caller raises: the first
        window is refused before the stage has moved, any later one fails a
        sweep that has.
        """
        limits = self._scope.motion.axis_limits('Z')
        if limits is None or (limits.min_um <= low and high <= limits.max_um):
            return False
        _af_log.warning(
            f'--- AF REFUSED: {what} [{low:.1f}, {high:.1f}] reaches past '
            f'Z travel [{limits.min_um:.1f}, {limits.max_um:.1f}] ---'
        )
        return True

    def run(
        self,
        objective_id: str,
        save_results_to_file: bool = False,
        results_dir: pathlib.Path | None = None,
        camera_gain: float | None = None,
        camera_exposure: float | None = None,
        keep_led_on: bool = False,
        *,
        abort_event: threading.Event,
        center_um: float,
        from_the_floor: bool,
        stay_put: threading.Event | None = None,
        led_color: str | None,
        led_illumination: float,
        led_lease: 'LedLease',
        write_batch: 'RunWriteBatch | None' = None,
        ends_its_run: bool = False,
        run_ending: 'EndingLatch',
    ) -> float | None:
        """Run autofocus to completion synchronously on the caller's thread.

        Intended to be called by AutofocusThread; the abort_event ties
        the AF loop to the thread's per-run abort signal.

        Args:
            objective_id: which objective profile to use.
            center_um: the Z the first pass is centered on: the Z of the
                step whose light the sweep runs in, which for a z-stack is
                its reference slice, the slice built at the user's focus,
                not the first slice, where the stage stands when the sweep
                starts. Unused when ``from_the_floor``.
            from_the_floor: True for a Find focus run: its first pass sweeps
                from the floor focus to the objective's safe maximum Z at
                the objective's autofocus half-range, the usual passes
                follow centered on its best, the first of them twice as
                wide (``find_focus_passes``), and every move the sweep
                chooses stays between those two heights.
            save_results_to_file: if True, save the AF results to
                results_dir at AF end, as one of the run's writes.
            results_dir: required when save_results_to_file=True.
            led_color, led_illumination, camera_gain, camera_exposure:
                AF-scan settings applied at start, restored at end. Under
                a live-view auto-gain arm the sweep scans at the values
                the lock read from the camera instead of camera_gain /
                camera_exposure (see _apply_sweep_camera_targets).
            abort_event: signaled by caller to abort the run.
            stay_put: set with an abort that is a person's stop; the sweep
                then leaves Z where the stop left it.
            led_lease: the LED lease of the run AF executes inside -- AF
                takes a child lease under it. Every AF runs inside a run,
                an interactive one as a one-step run.
            write_batch: the write batch of that run; required when
                save_results_to_file, so the save is counted among the run's
                writes and lands before the run says its files are written.
            ends_its_run: True when the sweep is its run's whole job, the
                Autofocus button's run, so its failure is how that run ended
                and is reported as the run's ending. A scan step's sweep
                failing is a step's failure; the run goes on.
            run_ending: the ending of the run the sweep acts in. A STOP
                that cuts a move of the sweep before it is recorded ends the
                sweep as a person's stop does; one after it is the run's own
                halt.

        Returns:
            best_focus_position (float): the focus the sweep chose, where the
                final pass's own points put it; the earlier passes only aim
                that pass. A field with nothing to focus on focuses where its
                final pass scored highest: no curve's shape is refused.

        Raises:
            AutofocusFailedError: the sweep chose no focus -- no usable focus
                score, none at a pass's end so far or none in the final pass
                ('no_focus_scores'), a window past Z's travel
                after the stage moved ('travel_exhausted'), a Find focus
                run's final pass scoring highest at its safe maximum Z
                ('best_at_safe_max'), or an unexpected error
                ('unexpected_error', its cause chained).
            AutofocusStopped: abort_event was set during the run.
            MoveStoppedError: a STOP or the lid cut a move of the sweep
                before its run's ending was recorded; not reported here,
                since the run ends on it and tells it.
            AutofocusRunEnded: the run it belongs to had ended before it
                took its LEDs.
            AutofocusLedsHeldError: another lease on top of the run's holds
                the LEDs.
            AutofocusOutOfTravelError: the first window reaches past Z's
                travel; nothing moved.
            CaptureFailedError, HardwareCommandRefusedError: a capture that
                got no frame after its retries, or a command the hardware
                refused, raised as itself.
            ProtocolRunRefusedError: ``'autofocus_running'``, a sweep already
                running on this runner.
            ArgumentRefusedError: ``'missing_key'``, ``results_dir`` or
                ``write_batch`` not given with ``save_results_to_file``.

            The two refusals are raised before anything is done and are not
            reported here: the caller that asked tells them. Every failure is
            reported once (only logged when its run had already ended) and
            puts the stage back at the pre-AF Z.
        """
        self._refuse_a_sweep_that_cannot_start(save_results_to_file, results_dir, write_batch)

        self._reset_state()
        self._abort_event = abort_event
        self._stay_put = stay_put
        self._run_ending = run_ending
        self._led_color = led_color
        self._led_illumination = led_illumination
        self._camera_gain = camera_gain
        self._camera_exposure = camera_exposure
        # When the protocol step that triggered AF will capture on the
        # same channel + illumination as the AF scan, skip the AF-end
        # LED off + state restore so the capture inherits the LED state
        # already established by AF (#612). Saves the redundant
        # off-on cycle (~50-200 ms + an extra LED mechanical cycle per
        # AF-every-N step). Caller (protocol_step_runner) sets this;
        # interactive AF runs default to False so pre-AF state is
        # restored as before.
        self._keep_led_on = keep_led_on

        self._save_results_to_file = save_results_to_file
        self._write_batch = write_batch
        # Per-run timestamped subdir under the caller's results_dir.
        # Eager mkdir so aborted runs still leave a directory marker
        # and successive runs do not collide on filenames.
        if save_results_to_file:
            self._results_dir = self._allocate_results_dir(results_dir)
        else:
            self._results_dir = None
        self._is_focusing_event.set()
        self._af_in_progress.set()
        # Mirror to the public ImagingAPI surface so callers can ask
        # scope.imaging.is_focusing and get the right answer during AF.
        # Tracks _af_in_progress (cleared LAST in the finally block) rather
        # than _is_focusing_event (cleared mid-flight in _iterate before
        # camera-state restore).
        self._scope.imaging.is_focusing = True

        completed_successfully = False
        auto_gain_lock = None
        try:
            # Setup runs INSIDE the bracket, not above it. The objective
            # load, the parameter calculation and the two hardware snapshots
            # can all raise; above the try, any of them latched
            # _af_in_progress forever -- reset() refuses on that same flag,
            # so every later run raised 'Autofocus already in progress' and
            # is_focusing answered True until the app restarted. One bad
            # objective config killed autofocus for the session.
            self._objective = self._scope.objective_helper.get_objective_info(
                objective_id=objective_id
            )

            self._calculate_params(objective_id, center_um, from_the_floor)
            self._af_start_time = time.monotonic()
            self._af_pass_num = 0
            _af_log.info(
                f'--- AF START objective={objective_id} '
                f'{"find focus " if from_the_floor else ""}'
                f'center={self._params["center"]:.1f} '
                f'range={self._params["range"]:.1f} '
                f'step={self._params["resolution"]:.1f} '
                f'z=[{self._params["z_min"]:.1f}, {self._params["z_max"]:.1f}] ---'
            )
            # The camera snapshot must precede the auto-gain lock below: it
            # records a live-view arm BEFORE the lock consumes it, and the
            # restore in the finally is what puts that arm back.
            self._saved_led_state = self._scope.illumination.led_states
            self._saved_camera_state = self._scope.camera.save_camera_state('autofocus')
            # A live-view auto-gain arm is locked ONCE for the whole sweep
            # and resumed in the finally below. Left standing, every sweep
            # capture would lock and re-arm on its own -- paying the
            # auto-gain settle at every position -- and the step's gain
            # and exposure written next would be overridden by the loop.
            auto_gain_lock = self._scope.camera.lock_auto_gain()
            self._sweep_targets_source = self._apply_sweep_camera_targets(auto_gain_lock)
            _af_log.info(
                f'[AF DIAG] Saved pre-AF camera state: '
                f'gain={self._saved_camera_state["gain_db"]} '
                f'exp={self._saved_camera_state["exposure_ms"]} '
                f'(sweep at gain={self._camera_gain} exp={self._camera_exposure} '
                f'source={self._sweep_targets_source})'
            )
            # Acquire the LED lease BEFORE driving illumination below. AF
            # illuminates by calling apply(AF_ENTER) ON this lease; issued
            # before AF holds a lease, a protocol's already-held lease would
            # refuse the out-of-turn write and the AF channel never lights --
            # AF would then scan an unlit field. The run passes its lease and
            # AF nests as a child it must outlive. The acquire sits inside the
            # try so a refused acquire unwinds through the finally (camera/Z
            # restore, in-progress flags cleared) instead of latching
            # is_focusing.
            self._led_lease = led_lease.acquire_child('autofocus')
            if self._led_lease is None:
                # AF without the lease would sweep an unlit field and commit
                # a garbage Z, so it does not start. Refused with the lease
                # it was handed released, the run this sweep belongs to has
                # ended, and whatever holds the LEDs now is not it; with that
                # lease still held, a lease left on top of the run's holds
                # them while the run goes on.
                if not led_lease.held:
                    raise AutofocusRunEnded()
                raise AutofocusLedsHeldError(self._scope.illumination.led_lease_purpose)
            # Make the AF channel the only lit one before scanning, confirmed
            # on (AF_ENTER blocks) so the focus metric never reads a dark or
            # mixed-illumination frame: a Live-mode LED on another channel
            # would otherwise stay lit alongside the AF channel and bias the
            # metric. The authority diff offs every non-target channel and
            # leaves an AF channel already at target untouched (no off->on
            # blink). No AF color means an empty target, so ambient AF clears
            # every channel. Pre-AF state was snapshotted into
            # self._saved_led_state above; the exit restores it via
            # AF_TO_CAPTURE.
            af_address = (
                self._scope.illumination.led_address_of(self._led_color)
                if self._led_color is not None
                else None
            )
            if af_address is None and self._led_color is not None and self._scope.led_connected:
                # A named AF channel that resolves to no LED address on a
                # connected board means this unit's identity has no such
                # channel: the metric would scan an ambient field and focus
                # on the wrong thing. Loud, then proceed ambient -- an
                # in-flight run gets logs, not popups.
                logger.error(
                    f"[AF        ] This scope has no '{self._led_color}' LED "
                    f'channel; autofocus will scan ambient light.'
                )
            self._led_lease.apply(
                LedTransition.AF_ENTER,
                LedTransitionCtx(led_address=af_address, illumination_ma=self._led_illumination),
            )
            # Drop Z precision for the coarse passes; the fine pass restores
            # precision ON, and all exit paths (success, abort, exception)
            # also restore ON via the finally block and reset().
            try:
                self._scope.motion.set_precision_mode(False)
            except Exception as e:
                logger.debug(f'[AF] Could not drop precision mode for coarse passes: {e}')
            self._move_absolute_position(position=self._params['z_min'])

            while (
                self._af_in_progress.is_set()
                and self._is_focusing_event.is_set()
                and not abort_event.is_set()
            ):
                self._iterate()

                # Small inter-iteration delay; wake early on abort.
                if abort_event.wait(timeout=0.01):
                    break

            if abort_event.is_set() and not self._is_complete_event.is_set():
                _af_log.info('--- AF ABORTED ---')
                self._ended_by_a_stop = self._stay_put is not None and self._stay_put.is_set()
                raise AutofocusStopped()

            # The final move to the focus is started, not waited, in the
            # sweep's last iteration; it is judged here, where the sweep
            # returns the focus the step captures at.
            self._raise_if_cut_by_a_stop()
            completed_successfully = True
            return self._best_focus_position

        except AutofocusAborted as ex:
            # Cut short, not failed: reported here, where its flight stops,
            # as its type says -- recorded when stopped or its run had ended,
            # shown when another lease holds the LEDs under a live run.
            notifications.report_outcome(ex, solicited=False, category='Autofocus')
            raise
        except Exception as ex:
            # Restore Z precision ON before propagating so the next
            # protocol Z move stops accurately even if AF threw mid-
            # coarse-pass with precision OFF.
            try:
                self._scope.motion.set_precision_mode(True)
            except Exception:
                logger.debug('[AF] precision restore in error path failed', exc_info=True)
            self._is_focusing_event.clear()
            self._is_complete_event.clear()
            if isinstance(ex, LumascopeError):
                # An outcome with a kind is reported as itself: a refusal the
                # sweep decided, already logged with its numbers; a command
                # the hardware refused -- the light that could not go on names
                # the missing LED controller, not an unexpected error; a
                # capture that got no frame after its retries; a move fault
                # the motion monitor reported as it gave the axis up. An
                # outcome is told once per object, so one already told is
                # not told again, where a new object around it would be.
                failed = ex
            else:
                params_repr = repr(getattr(self, '_params', None))[:500]
                _af_log.exception(
                    f'AF loop raised: {type(ex).__name__}: {ex} | _params={params_repr}'
                )
                # Chained, so the one report logs the traceback.
                failed = AutofocusFailedError('unexpected_error')
                failed.__cause__ = ex
            # A sweep that ended on a lost Z tells nothing: the fault that
            # lost it was told where it was found, a move asked after it is
            # refused on that loss alone, and the run's position check ends
            # the run on it, sending the user to home. An unattended run's
            # mute keeps the rest off the screen; the run captures at its
            # fallback Z and the report is the record.
            if 'Z' in self._scope.motion.axes_without_position:
                _af_log.info(f'[AF] {failed} -- on a lost Z, which was told, so not reported')
            elif self._scope.unconnected_parts:
                # A part gone under the sweep: its run ends on the loss and
                # tells it there, once, naming the part. Asked of the scope,
                # not of the failure: the sweep's capture meets a removed
                # camera as a refusal, a feed not delivering or a frame not
                # read, depending on when it looked.
                _af_log.info(
                    f'[AF] {failed} -- a part is lost; its run ends on it, so not reported here'
                )
            elif isinstance(failed, MoveStoppedError):
                # A STOP cut the sweep's move: its run ends on it, as a
                # person's Stop ends it, and tells it there, once.
                _af_log.info(f'[AF] {failed} -- its run ends on it, so not reported here')
            elif _its_run_has_ended():
                logger.warning(f'[AF] {failed} -- after its run ended, so not reported')
            else:
                notifications.report_outcome(
                    failed, solicited=False, category='Autofocus', once_per_run=ends_its_run
                )
            # The object reported is the object raised, so whoever reads the
            # future holds what the one report named.
            if failed is ex:
                raise
            raise failed from ex

        finally:
            # The restore chain is best-effort; the release below is not.
            # Three of these restores reach hardware that can vanish mid-run,
            # and a raise from any of them used to skip the release entirely:
            # the in-progress flag stayed set, reset() refuses on that same
            # flag, and every later run raised "Autofocus already in progress"
            # until the app restarted -- on a run that had SUCCEEDED. Nesting
            # the release in its own finally makes it unreachable-past, so a
            # restore added here later cannot reintroduce the latch.
            try:
                # Save AF characterization data on EVERY exit path (success,
                # abort, exception, degenerate-curve). Queued before the
                # restore chain so the partial-pass data isn't lost if any
                # restore step raises. _save_autofocus_data early-returns
                # when both data lists are empty (true no-data abort).
                if self._save_results_to_file:
                    # Promote any unpromoted in-pass samples so a mid-pass
                    # abort still leaves diagnostic data on disk.
                    if self._af_data_pass:
                        self._af_data_full.extend(self._af_data_pass)
                        self._af_data_pass = []
                    try:
                        # Keep the waiter: the sweep reports what it WROTE, so
                        # it has to outlive the queueing and be awaited before
                        # run() returns (see _await_data_write below). Never
                        # paced: a full backlog must not delay the restore
                        # below, which puts the LED, camera and Z back.
                        self._data_write_future = self._write_batch.submit(
                            self._save_autofocus_data,
                            {},
                            what='The autofocus data',
                            image=False,
                            pace_until=None,
                            return_future=True,
                        )
                    except RunWriteRefusedError as ex:
                        logger.warning(f'[AF] Autofocus data not saved: {ex}')
                    except Exception:
                        # Broad on purpose: the restore chain below must run.
                        logger.exception(
                            "[AF] Autofocus data not saved: handing it to the run's writes failed"
                        )

                # Restore LED + camera + Z precision regardless of exit path
                # so the invariant "Z precision ON + pre-AF camera + LED off
                # outside of AF" holds for abort, exception, and success.
                # On non-success exits, also restore Z to the pre-AF position
                # so the user / protocol sees the state they started from.
                # _af_in_progress clears LAST so any caller polling
                # AFE.in_progress() does not race ahead before restoration
                # finishes. Asked first: a controller lost mid-sweep has no
                # precision to restore.
                try:
                    if self._scope.motor_connected:
                        self._scope.motion.set_precision_mode(True)
                except Exception:
                    logger.debug('[AF] precision restore in finally failed', exc_info=True)
                # A run that chose a focus leaves the stage standing there; one
                # that chose none -- degenerate curve, abort, exception, refused
                # lease -- puts the stage back where the run found it. The result
                # IS that question, so the restore asks it rather than a separate
                # flag, and reads the pre-AF Z, written once with the sweep's
                # parameters and never mutated, so there is no absent value to
                # guard against.
                # A person's stop leaves Z where it stopped it: putting it back
                # is a move made after they pressed STOP.
                if self._best_focus_position is None and self._params and not self._ended_by_a_stop:
                    pre_af_z = self._params['found_z']
                    try:
                        self._scope.motion.move_z(pre_af_z)
                        _af_log.info(
                            f'[AF DIAG] Non-success exit: restored Z to pre-AF position {pre_af_z:.2f}'
                        )
                    except Exception as restore_ex:
                        # A lost Z is not this restore's news: the fault that
                        # lost it -- in the sweep or in this move -- was told
                        # where it was found, no move is accepted on it until
                        # a home, and the run's position check ends the run on
                        # it, sending the user to home. A refused target left
                        # Z known, where the sweep parked it, and only this
                        # tells that. A part gone under the sweep ends its run,
                        # which tells the loss, and the run's halt then cuts
                        # this move when it is already driving: Z stays known,
                        # and the loss is the news. A STOP that cut it while
                        # nothing is lost and the run is live is still told,
                        # since the step would then capture at the wrong Z.
                        # Chained, so the one report logs the restore's
                        # traceback.
                        not_restored = AutofocusZNotRestoredError()
                        not_restored.__cause__ = restore_ex
                        if 'Z' in self._scope.motion.axes_without_position:
                            _af_log.info(
                                f'[AF DIAG] Non-success exit: Z not restored, its position '
                                f'is lost ({type(restore_ex).__name__}: {restore_ex})'
                            )
                        elif self._scope.unconnected_parts:
                            _af_log.info(
                                f'[AF] {not_restored} -- a part is lost; its run ends on it, '
                                f'so not reported here ({type(restore_ex).__name__}: {restore_ex})'
                            )
                        elif _its_run_has_ended():
                            logger.warning(
                                f'[AF] {not_restored} -- after its run ended, so not reported'
                            )
                        else:
                            notifications.report_outcome(
                                not_restored, solicited=False, category='Autofocus'
                            )
                # The AF-end LED state is the authority's AF_TO_CAPTURE decision:
                # hold the AF channel for the following capture, or restore the
                # pre-AF snapshot. Hold only on success -- after an abort or error
                # the capture is not this sweep's to light for (it may not run at
                # all, and the step re-lights its own channel if it does), so
                # inheriting could leave the LED lit with no owner to turn it off
                # (overnight sample damage); a non-success exit always restores.
                # The authority's diff is idempotent (a
                # channel already at its target is left untouched, so no off->on
                # blink) and offs whatever is lit but not in the target.
                keep_for_capture = self._keep_led_on and completed_successfully
                illumination = self._scope.illumination
                if self._led_lease is not None:
                    # Best-effort, like the precision and Z restores above: a
                    # cleanup failure must not become the run's answer. The
                    # sweep's result is already decided by the time this runs,
                    # and the capture that follows reads that result, not this
                    # transition. Failing here leaves the LED wherever the
                    # sweep left it; the run-end diff in protocol cleanup is
                    # unconditional and darkens whatever is still lit.
                    try:
                        af_address = (
                            illumination.led_address_of(self._led_color)
                            if self._led_color is not None
                            else None
                        )
                        snapshot_lit = snapshot_lit_pairs(self._saved_led_state)
                        self._led_lease.apply(
                            LedTransition.AF_TO_CAPTURE,
                            LedTransitionCtx(
                                led_address=af_address,
                                illumination_ma=self._led_illumination,
                                keep_led_on=keep_for_capture,
                                snapshot_lit=snapshot_lit,
                            ),
                        )
                    except Exception:
                        logger.exception(
                            '[AF] AF-end LED transition failed; the channel is left '
                            'as the sweep set it until the next transition claims it'
                        )
                # No lease means the acquire was refused and the run aborted
                # before AF lit anything: there is no AF LED state to restore,
                # and writing here would fight the live holder's lease.
                if self._saved_camera_state:
                    restore = self._camera_state_to_restore()
                    _af_log.info(
                        f'[AF DIAG] Post-AF camera: keeping sweep targets '
                        f'gain={self._camera_gain} exp={self._camera_exposure} '
                        f'source={self._sweep_targets_source}; '
                        f'restoring {_describe_restore(restore)} from pre-AF snapshot'
                    )
                    # The restore also puts a live-view auto-gain arm back: the
                    # snapshot above recorded it before the lock consumed it, so
                    # every exit -- abort, raise, completion -- re-arms the view.
                    # Guarded for the same reason as the LED step, and reached
                    # even when that one failed -- this is the ONLY thing that
                    # re-arms the view, so an earlier cleanup failure must not
                    # cost the user their live-view auto gain. The restore can
                    # still fail PART WAY through on its own, which is the
                    # imaging API's contract and not this runner's to change.
                    try:
                        self._scope.camera.restore_camera_state(restore)
                    except Exception:
                        logger.exception(
                            '[AF] post-AF camera restore failed; the camera may be '
                            'left at the sweep targets and a live-view auto-gain '
                            'arm may not have been put back'
                        )
                _af_log.info(
                    f'[AF DIAG] Clearing _af_in_progress -- '
                    f'camera now at gain={self._scope.camera.gain_db} '
                    f'exp={self._scope.camera.exposure_ms}'
                )
            finally:
                self._af_in_progress.clear()
                # Clear the public ImagingAPI mirror AFTER camera/LED/Z restore
                # finishes, matching _af_in_progress lifecycle.
                self._scope.imaging.is_focusing = False
                # Release the LED lease last. leave_on: the lease does not drive
                # the LEDs yet -- the restore chain above already set the
                # end-state -- so releasing must not turn anything off here.
                if self._led_lease is not None:
                    self._led_lease.release(leave_on=True)
                    self._led_lease = None
                self._abort_event = None
                # Last, after every flag is cleared and the lease is released:
                # the wait must not hold the LED lease or the in-progress flag
                # that gates the next run, and by here it holds neither.
                self._await_data_write()

    def _apply_sweep_camera_targets(self, lock) -> str:
        """Choose what the sweep scans at and write it if the lock has not.

        A live-view arm's stored gain and exposure are stale by
        construction: the slider poll reads a cache the arm invalidates,
        so the channel keeps whatever it held before auto-gain was switched
        on. When the lock consumed an arm and read usable values it has
        already written them through the setters; the sweep keeps them
        (and the end-of-run trim keeps them on the camera, as it keeps a
        step's explicit targets). Writing the step's values over the lock
        scanned a dark field. With no arm, or a lock that read nothing
        usable, the step's values are written as they always were.

        Returns the source of the sweep's targets for the log: 'lock' or
        'step'.
        """
        if lock.exposure_ms is not None:
            self._camera_gain = lock.gain_db
            self._camera_exposure = lock.exposure_ms
            return 'lock'
        # A target the camera rejects ends its flight here: it is reported
        # once and the sweep scans at the value the camera holds -- one
        # refused gain is not a reason to abandon the focus.
        camera = self._scope.camera
        for setter, value in (
            (camera.set_gain_db, self._camera_gain),
            (camera.set_exposure_ms, self._camera_exposure),
        ):
            if value is None:
                continue
            try:
                setter(value)
            except CameraSettingFailedError as rejected:
                notifications.report_outcome(rejected, solicited=False, category='Camera')
        return 'step'

    def _camera_state_to_restore(self) -> dict:
        """Pre-AF snapshot minus the fields this run explicitly targeted.

        The gain/exposure targets handed to AF are the committed channel or
        step values; the camera must keep them after AF ends. Reverting
        them to the pre-AF snapshot silently undid an exposure the user
        committed by clicking away from the text box just before starting
        AF, leaving the widget and the camera disagreeing. Only fields AF
        never explicitly set fall back to the snapshot.
        """
        restore = dict(self._saved_camera_state or {})
        if self._camera_gain is not None:
            restore.pop('gain_db', None)
        if self._camera_exposure is not None:
            restore.pop('exposure_ms', None)
        return restore

    def get_status(self) -> dict:
        """Get current autofocus status.

        Returns:
            dict with keys: 'state' (idle/focusing/complete), 'best_position',
                  'in_progress'.
        """
        if self._is_complete_event.is_set():
            state = 'complete'
        elif self._is_focusing_event.is_set():
            state = 'focusing'
        else:
            state = 'idle'

        return {
            'state': state,
            'in_progress': self._af_in_progress.is_set(),
            'best_position': self._best_focus_position,
        }

    def run_in_progress(self) -> bool:
        return self._af_in_progress.is_set()

    def _iterate(self) -> None:
        if not self._is_focusing_event.is_set():
            return

        if not self._af_in_progress.is_set():
            return

        # Check if Z is still moving (in-memory state check, zero serial I/O
        # when IDLE). Covers both target arrival and overshoot.
        if self._scope.motion.is_any_axis_moving():
            return

        if self._abort_event is not None and self._abort_event.is_set():
            self._is_focusing_event.clear()
            return

        self._raise_if_cut_by_a_stop()

        num_retries = 5
        for attempt in range(1, num_retries + 1):
            # accept_dark: AF consumes focus scores, not saved truth,
            # and a hard dark-reject mid-sweep would stall the scan; a dark
            # frame is scored as it is, below. The Z move is
            # waited out like any other change: a frame already on its way
            # when the move went out shows the previous step's Z, and its
            # score would be recorded at this one. A capture that got no
            # frame is tried again; the last failure is the sweep's, raised
            # as itself. A camera that is gone is refused, and stops the
            # sweep at once. measure_saturation: every point logs the frame's
            # saturated share, since a clipped frame scores differently.
            try:
                still = self._scope.imaging.capture_still(accept_dark=True, measure_saturation=True)
                break
            except CaptureFailedError as failed:
                if attempt == num_retries:
                    raise
                _af_log.debug(f'  NO FRAME ({failed.reason}), try {attempt}/{num_retries}')

        if self._abort_event is not None and self._abort_event.is_set():
            self._is_focusing_event.clear()
            return

        # A dark frame is the sample's: the capture waited out the light's
        # change (frame_validity), so it is no frame taken before the light
        # came up. It is scored as it is; one with nothing in it scores NaN,
        # no point. The point's one line says so, never a warning of its own:
        # a dim sweep is dark at every point.
        mean_intensity = float(np.mean(still.image))
        dark = f'DARK mean={mean_intensity:.2f} ' if mean_intensity < 1.0 else ''
        tries = f'frame on try {attempt} ' if attempt > 1 else ''

        focus_score = autofocus_functions.autofocus_score(image=still.image)
        current_pos = round(
            self._scope.motion.get_current_position('Z'), common_utils.max_decimal_precision('z')
        )

        self._af_data_pass.append(
            {
                'position': current_pos,
                'score': focus_score,
            }
        )
        _af_log.info(
            f'  Z={current_pos:.2f} score={focus_score:.1f} {dark}{tries}'
            f'sat={still.record.saturated_fraction * 100.0:.1f}% '
            f'masked={autofocus_functions.masked_fraction(still.image) * 100.0:.1f}%'
        )

        if self._abort_event is not None and self._abort_event.is_set():
            self._is_focusing_event.clear()
            return

        resolution = self._params['resolution']
        targets = self._params['targets']
        next_index = self._target_index + 1

        # INTENTIONAL: No early termination on the coarse pass. Real
        # samples have multiple focal planes (cells + debris, thick
        # tissue). Early stop could miss the global peak. The full
        # range must always be swept.

        # A peak at the top of the window extends the sweep upward, one
        # step at a time, until two points lie past it: the fit needs
        # both sides of the peak. Nothing extends downward: the sample
        # lies on the glass, and below the glass there is no sample to find.
        # The pass holds one point per target, so a point's place in it is
        # its target: the peak is placed by its target, never by its place
        # among the finite scores, which NaN frames shorten. A Find focus
        # run never extends: its windows stop at the objective's safe
        # maximum, and a final peak there fails the run below.
        if self._bounds is None and next_index >= len(targets) and len(self._af_data_pass) >= 3:
            finite = [
                (target, d['score'])
                for target, d in enumerate(self._af_data_pass)
                if np.isfinite(d['score'])
            ]
            if finite:
                peak_target, pass_max = max(finite, key=lambda point: point[1])
                if peak_target >= len(targets) - 2 and pass_max > 0:
                    # Counted from the window's start, as its targets are.
                    next_target = self._params['z_min'] + next_index * resolution
                    if self._past_travel(
                        self._params['z_min'],
                        next_target,
                        'the extended window',
                    ):
                        raise AutofocusFailedError('travel_exhausted')
                    targets.append(next_target)
                    self._params['z_max'] = next_target
                    _af_log.info(
                        f'  EXTEND: peak at edge, extending z_max to {self._params["z_max"]:.1f}'
                    )
                    self._target_index = next_index
                    self._move_absolute_position(position=next_target)
                    return

        # Measure next step?
        if next_index < len(targets):
            self._target_index = next_index
            self._move_absolute_position(position=targets[next_index])
            return

        # Pass is complete
        self._af_pass_num += 1
        n_pts = len(self._af_data_pass)
        pass_scores = [d['score'] for d in self._af_data_pass if np.isfinite(d['score'])]
        peak = max(pass_scores) if pass_scores else 0
        _af_log.info(
            f'  PASS {self._af_pass_num} complete: {n_pts} pts, '
            f'step={resolution:.2f}, peak={peak:.1f}'
        )
        last_pass = self._af_pass_num == len(self._passes)
        final_pass_points = self._af_data_pass

        # Add the scores for the pass to the full dataset and then reset
        # the pass list
        self._af_data_full.extend(self._af_data_pass)
        self._af_data_pass = []

        if last_pass:
            # The focus is the final pass's alone: the coarse passes only
            # aimed it, their points taken while Z may still move, and no
            # shape a curve has tells reliably that it has no focus. A final
            # pass with no usable score of its own has none to give, whatever
            # the earlier passes scored. A failure like every other: run()'s
            # failure path reports it once and takes the stage back to where
            # the sweep started.
            if not any(_is_usable(d['score']) for d in final_pass_points):
                _af_log.warning('--- AF ABORT: the final pass has no usable focus score ---')
                raise AutofocusFailedError('no_focus_scores')
            # A Find focus run's final pass scoring highest at the safe
            # maximum is a focus above it, a curve still climbing or an empty
            # field's noise, and nothing tells them apart; answered as a focus
            # it would be a plausible wrong one. Judged by the target, not the
            # stage's read-back, which carries the motor's microstep rounding.
            if self._bounds is not None and targets[-1] == self._bounds.ceiling_um:
                peak_target = max(
                    (t for t, d in enumerate(final_pass_points) if _is_usable(d['score'])),
                    key=lambda t: final_pass_points[t]['score'],
                )
                if peak_target == len(targets) - 1:
                    _af_log.warning(
                        f'--- AF ABORT: the final pass scored highest at the safe maximum '
                        f'Z {self._bounds.ceiling_um:.1f}um ---'
                    )
                    raise AutofocusFailedError('best_at_safe_max')
            best_focus_position = focus_of_the_final_pass(
                [d['position'] for d in final_pass_points],
                [d['score'] for d in final_pass_points],
                resolution,
            )
            # Move just below the best position so the final approach
            # is upward; this side of the curve is the one the fine
            # pass measured most densely.
            approach = best_focus_position - self._params['resolution']
            if self._bounds is not None:
                approach = max(approach, self._bounds.floor_um)
            if self._past_travel(approach, best_focus_position, 'the final approach'):
                raise AutofocusFailedError('travel_exhausted')
            self._move_absolute_position(position=approach)

            af_elapsed = (time.monotonic() - self._af_start_time) * 1000
            _af_log.info(
                f'--- AF DONE best={best_focus_position:.2f}um '
                f'passes={self._af_pass_num} '
                f'total={len(self._af_data_full)} pts '
                f'({af_elapsed:.0f}ms) ---'
            )

            self._move_absolute_position(position=best_focus_position)

            # Data save is queued from run()'s finally block so abort,
            # exception, and degenerate-curve exits also produce a CSV
            # + plot in the per-run subdir. AF Characterization is a
            # diagnostic tool; the failure data is the whole point.

            # Restore Z precision ON as the explicit AF-exit handoff
            # so the invariant "Z precision ON outside of AF" holds
            # regardless of exit path. Idempotent when the fine pass
            # already set it.
            self._scope.motion.set_precision_mode(True)

            self._is_focusing_event.clear()
            self._is_complete_event.set()

            # _af_in_progress is cleared in run()'s finally block
            # after camera state is restored, so callers polling
            # in_progress() do not race ahead before restoration.

            # Stored as a plain float: the fit hands back a numpy/pandas
            # scalar, and this value reaches callers that serialize it (a
            # run's outcome, a script's JSON), where a numpy type does not
            # round-trip.
            self._best_focus_position = float(best_focus_position)
            return

        # The next window is centered on the highest usable score so far, a
        # tie going to the earliest point swept. A pass that ends with no
        # usable score anywhere has nothing to aim the next one with.
        usable = [d for d in self._af_data_full if _is_usable(d['score'])]
        if not usable:
            _af_log.warning('--- AF ABORT: no usable focus score to aim the next pass ---')
            raise AutofocusFailedError('no_focus_scores')
        best_focus_position = float(max(usable, key=lambda d: d['score'])['position'])
        _af_log.info(
            f'  NEXT WINDOW: centered on {best_focus_position:.2f}um, '
            f'the raw maximum of the usable points so far'
        )

        following = self._passes[self._af_pass_num]
        following_targets = following.targets_about(best_focus_position, self._bounds)
        if self._past_travel(following_targets[0], following_targets[-1], 'the refined window'):
            raise AutofocusFailedError('travel_exhausted')
        self._params['z_min'] = following_targets[0]
        self._params['z_max'] = following_targets[-1]
        self._params['resolution'] = following.step_um
        self._params['targets'] = following_targets
        self._target_index = 0

        self._move_absolute_position(position=self._params['z_min'])

        if self._af_pass_num == len(self._passes) - 1:
            # Enable precision mode for the fine pass -- accurate
            # motor stopping for reliable focus measurements.
            self._scope.motion.set_precision_mode(True)
            _af_log.info('  PRECISION MODE ON for fine pass')

    def best_focus_position(self) -> float | None:
        return self._best_focus_position

    def saved_data_path(self) -> pathlib.Path | None:
        """The characterization file THIS run wrote, or None if none was.

        None covers every way there is nothing to point at: the sweep was
        not asked to save, it collected no data, or its queued save was
        dropped by an aborting run. The results directory cannot stand in
        for this -- it is allocated before the sweep starts and survives
        all three -- so a caller that needs to know the data landed reads
        this and not the folder.
        """
        return self._saved_data_path

    def clear_result(self) -> None:
        """Drop the last run's results so they cannot outlive it.

        The results answer one question -- what did THIS run's autofocus
        find, and what did it write -- but the attributes are reset only
        at run() entry, so a value stayed valid from one autofocus's start
        to the NEXT autofocus's start. A run therefore clears them before
        producing any.

        Deliberately NOT guarded on _af_in_progress the way reset() is. A
        prior autofocus can still be unwinding when the next run starts,
        because run cleanup proceeds once its wait times out, and that is
        exactly the case where a stale value would be read; a guard would
        make the clear a no-op precisely there. The guard reset() carries
        protects _params, which run() reads on the AF thread -- the results
        are only ever WRITTEN there, so clearing them alone races nothing.
        """
        self._best_focus_position = None
        self._saved_data_path = None

    def _move_absolute_position(self, position):
        # Started, not waited: _iterate holds the next frame while the
        # scope reports motion, then judges the move (_raise_if_cut_by_a_stop).
        self._last_move = self._scope.motion.start_move_z(position)

    def _raise_if_cut_by_a_stop(self) -> None:
        """Raise the error of the sweep's last move when a STOP or the lid cut it and its run had not ended.

        A move a STOP cut stands still with its position known, so the motion
        gate cannot tell it from one that arrived: a cut final move framed
        the step a few microns off the focus the sweep found. The STOP may
        be one the run never heard (a client's stop of its own move, a press
        whose tell found no run yet), or the stage's own when the lid opened,
        so the sweep ends as a person's stop ends it, Z left where the stop
        left it, and its run ends on the raise, naming the lid when it was
        the lid. Once the run's ending is recorded, the STOP is the run's own
        halt, and the abort that follows unwinds the sweep. Waited, not
        polled: the move's operation settles after its axis reads idle.
        """
        move = self._last_move
        if move is None:
            return
        failure = move.exception()
        if isinstance(failure, MoveStoppedError) and self._run_ending.get() is None:
            self._ended_by_a_stop = True
            raise failure

    def in_progress(self) -> bool:
        # Use _af_in_progress, not _is_focusing_event. _is_focusing_event
        # is cleared in _iterate() when AF finds the best focus, but the
        # finally block still needs to restore camera state. _af_in_progress
        # is cleared at the END of the finally block, so callers (protocol
        # capture) won't proceed until restore is done.
        return self._af_in_progress.is_set()

    def complete(self) -> bool:
        return self._is_complete_event.is_set()

    def _save_autofocus_data(self):
        if len(self._af_data_full) == 0:
            # No data to save
            return

        ts = self._init_results_dir_and_ts(results_dir=self._results_dir)
        results_file_loc = self._results_dir / f'autofocus_data_{ts}.csv'

        df = pd.DataFrame(self._af_data_full)
        df.to_csv(results_file_loc, header=True, index=False)
        # Recorded HERE, after the write returns, because every earlier
        # point can be true while the file never appears: the results dir
        # is allocated eagerly at AF start, this save is queued rather
        # than performed, the queue is dropped wholesale on an error
        # abort, and the early return above fires when the sweep
        # collected nothing. A caller asking "did the characterization
        # data land" can only be answered honestly by the write itself.
        # The plot below is diagnostic garnish and may fail on its own;
        # the CSV is the data, so it alone decides the answer.
        self._saved_data_path = results_file_loc

        plot_filename = f'autofocus_plot_{ts}.png'
        plot_outfile_loc = self._results_dir / plot_filename

        fig = Figure(figsize=(12, 12))
        axs = fig.add_subplot(111)
        df.reset_index().plot.scatter(x='position', y='score', ax=axs)

        axs.set_title(
            f"""
            Autofocus Characterization
            {plot_filename}
        """,
            fontsize=10,
        )

        axs.set_xlabel('Position (um)')
        axs.set_ylabel('Focus Score')
        axs.grid()

        try:
            fig.savefig(str(plot_outfile_loc), backend='agg')
        except Exception as ex:
            logger.warning(f'[AF] Failed to save autofocus plot: {ex}')
        finally:
            fig.clear()
            del fig

    def _refuse_a_sweep_that_cannot_start(
        self,
        save_results_to_file: bool,
        results_dir: pathlib.Path | None,
        write_batch: 'RunWriteBatch | None',
    ) -> None:
        """Raise the refusal of a sweep asked for while one runs, or a save with nowhere to go.

        Raised, never reported: the caller that asked tells it.

        Raises:
            ProtocolRunRefusedError: ``'autofocus_running'``.
            ArgumentRefusedError: ``'missing_key'``, naming ``results_dir``
                or ``write_batch``.
        """
        if self._af_in_progress.is_set():
            raise ProtocolRunRefusedError(
                'autofocus_running',
                'An autofocus sweep is already running; please wait for it to end.',
                holder=Holder.AUTOFOCUS,
            )
        if save_results_to_file and results_dir is None:
            raise ArgumentRefusedError('missing_key', argument='results_dir', value=None)
        # A save that belongs to no run could land after its run said its
        # files were written.
        if save_results_to_file and write_batch is None:
            raise ArgumentRefusedError('missing_key', argument='write_batch', value=None)

    def _reset_state(self):
        self._objective = None
        self._ended_by_a_stop = False
        self._last_move = None
        # Events are recreated each reset so a fresh AF run starts from
        # a known-clear state regardless of how the prior run exited.
        self._is_focusing_event = threading.Event()
        self._is_complete_event = threading.Event()
        self._saved_led_state = None
        self._led_lease = None
        self._saved_camera_state = None
        self._camera_gain = None
        self._camera_exposure = None
        self._sweep_targets_source = 'step'
        self._af_in_progress.clear()
        self._af_data_pass = []
        self._af_data_full = []
        self._best_focus_position = None
        self._saved_data_path = None
        self._data_write_future = None
        self._write_batch = None
        self._passes = ()
        # The floor and ceiling a Find focus run's moves stay between; None
        # for the usual autofocus, bounded by Z's travel alone.
        self._bounds = None
        self._target_index = 0
        self._params = {}
        self._led_color = None
        self._led_illumination = 0

    def _await_data_write(self) -> None:
        """Block until the queued characterization save has actually run.

        A sweep answers "what did I write" through saved_data_path(), and
        that answer is read after the sweep ends -- by the run that settles
        its outcome, among others. Queueing the save is not writing it: the
        file lane is sequential and the run's cleanup does not wait for it
        (it hands the caller a deferred files-complete callback instead), so
        without this a reader is told nothing was written by a sweep whose
        CSV lands moments later.

        Bounded, and a bound that expires is not silent: the answer then
        stays None, which is wrong-but-honest in the safe direction, and
        the log says a write outlived its window rather than leaving a
        reader to wonder. A save the run's writes gave up on resolves the
        waiter with no result; a save LumaViewPro's close finds unstarted
        answers ``SessionClosingError``, and one still running when its stuck
        writer is replaced answers ``FileWriterReplacedError``. Each resolves
        this wait at once.

        A refused submit returns no waiter at all, which needs no wait:
        nothing was queued, and saved_data_path() correctly stays None.
        """
        fut = self._data_write_future
        self._data_write_future = None
        if fut is None:
            return
        try:
            fut.result(timeout=AF_DATA_WRITE_WAIT_S)
        except SessionClosingError:
            logger.warning(
                '[AF] autofocus characterization write was not done: LumaViewPro is closing; '
                'this sweep reports no data file'
            )
        except FileWriterReplacedError:
            logger.warning(
                '[AF] autofocus characterization write was still running when the file writer '
                'was replaced; this sweep reports no data file, and one may still appear on '
                'disk afterwards'
            )
        except concurrent.futures.TimeoutError:
            logger.warning(
                f'[AF] autofocus characterization write did not finish within '
                f'{AF_DATA_WRITE_WAIT_S}s; this sweep reports no data file, and '
                f'one may still appear on disk afterwards'
            )
        except Exception:
            # The write itself failed -- a full disk, a vanished drive. Said
            # as that, not as a timeout: a caller reading the log has to be
            # able to tell a slow write from a failed one.
            logger.warning(
                '[AF] autofocus characterization write failed; this sweep reports no data file',
                exc_info=True,
            )

    def _init_results_dir_and_ts(self, results_dir: pathlib.Path) -> str:
        results_dir.mkdir(exist_ok=True, parents=True)
        now = wall_time.now()
        return now.strftime('%Y%m%d_%H%M%S')

    def _allocate_results_dir(self, parent_dir: pathlib.Path) -> pathlib.Path:
        """Allocate a per-run timestamped subdir under parent_dir.

        Eager mkdir so aborted runs still leave a directory marker.
        Same-second collisions retry with `_001`...`_999` suffixes so
        two AF runs in the same wall-clock second do not collide.
        """
        parent_dir = pathlib.Path(parent_dir)
        # The parent is created here and not by the allocator below: the
        # allocator REFUSES a missing parent on purpose, because a missing
        # capture location usually means an unplugged drive. An autofocus
        # results folder is ours to make under a location the caller chose.
        parent_dir.mkdir(parents=True, exist_ok=True)
        base = wall_time.now().strftime('%Y%m%d_%H%M%S')
        return path_utils.allocate_directory(parent_dir / base)
