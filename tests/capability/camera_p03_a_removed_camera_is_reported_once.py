"""Camera P03: a camera removed during a capture under a live-view auto-gain arm is told once, as the removal.

W2d's bench row B3. A manual still and an autofocus each meet the camera
leaving partway through, with live-view auto-gain armed. A still raises the
`not_connected` refusal and the API posts nothing beside it: the raise is
the report, made once by the caller's boundary. An autofocus is a run: it
ends `failed`, `camera_disconnected`, reported once by its ending, in words
naming the camera. Neither is told again by the auto-gain arm's re-arm.

On hardware each phase is its own run, since the camera has to be plugged
back in between; on the simulator a run with no phase runs both, each in its
own session:

    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py                   # simulated LS850T
    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py still
    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py autofocus
    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py autofocus blank  # nothing to focus on
    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py still --hardware  # the connected scope
    python tests/capability/camera_p03_a_removed_camera_is_reported_once.py autofocus --hardware

After the still that met the removal, the probe watches the driver's
removal latch (`camera_removed`) for up to LATCH_WATCH_S and records when it
was set, from the start of that still, beside when each outcome was
reported. The first IDS runs (U3-34L, 2026-10-20) answered `no_frame` and a
stall at about 5 s, before the driver's bus checks (6 s and 11 s, a 30 s
ceiling for a camera still listed) could set the latch; the latch's time,
and the driver's camera.log line that set it, tell whether the camera leaves
the bus.

On hardware the probe prints `UNPLUG NOW` and captures back to back for up
to WINDOW_S; the camera's USB cable is pulled at any moment in that window.
The camera's own cable: on a scope whose main cable carries the motor board
too, pulling that removes the stage as well, and the autofocus meets both.
On the simulator `simulation.remove_camera()` stands in for the hand: at a
random moment among the stills, and partway into an autofocus run's sweep,
since a hand that lands between two runs tests nothing. A still that is refused at its entry, before it reached the
camera, is recorded as such: the question is what a capture under way does.
An autofocus moves only Z, at the stage's home position.
"""

import contextlib
import logging
import random
import sys
import threading
import time
import traceback

from harness import HARDWARE, check, figure, hardware_session, make_session, report
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode

WINDOW_S = 300.0
AUTO_GAIN = AutoGainSettings(
    target_brightness=0.5,
    min_gain_db=0.0,
    max_gain_db=20.0,
    max_exposure_ms=100.0,
    min_exposure_ms=0.1,
)
# A light the loop meets inside its bounds: a field bright enough to hold it at
# its shortest exposure is told of at every still, and that is not the removal.
BF_MA = 5.0
# Past the IDS driver's 30 s ceiling for a stall with the camera still listed.
LATCH_WATCH_S = 40.0
# A capture refused this soon after it was asked never reached the camera.
AT_ENTRY_S = 0.005


# When each outcome was reported, for the removal's timeline.
OUTCOME_TIMES: list[tuple[float, str]] = []


class _FaultCauses(logging.Handler):
    """What each fault reported while the block runs was raised from.

    A notification carries an outcome's words, not its chain; the one log
    record a reported fault writes carries the exception, and so its cause.
    An autofocus whose Z restore is refused reports what refused it only
    there, so the report names it beside the outcomes it judges.
    """

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.causes = []

    def emit(self, record):
        fault = record.exc_info[1] if record.exc_info else None
        cause = getattr(fault, '__cause__', None)
        if cause is None:
            return
        frames = traceback.extract_tb(cause.__traceback__)
        where = (
            f' at {frames[-1].filename.rsplit("/", 1)[-1]}:{frames[-1].lineno}' if frames else ''
        )
        self.causes.append(
            f'{getattr(fault, "reason", type(fault).__name__)} from '
            f'{type(cause).__name__}: {cause}{where}'
        )


@contextlib.contextmanager
def _told(session):
    """Every notification posted and every outcome reported while the block runs.

    The causes of the faults among them are figured when the block ends.
    """
    from _lumascope.modules.notification_center import Severity, notifications

    posted, outcomes = [], []
    lock = threading.Lock()

    def post(notification):
        with lock:
            posted.append(f'{notification.severity.name} {notification.title}')

    def outcome(notification):
        with lock:
            outcomes.append(f'{notification.reason} shown={notification.shown}')
            OUTCOME_TIMES.append((time.monotonic(), notification.reason))

    causes = _FaultCauses()
    outcome_log = logging.getLogger('LVP.outcomes')
    outcome_log.addHandler(causes)
    notifications.add_listener(post, min_severity=Severity.DEBUG)
    session.add_outcome_listener(outcome)
    try:
        yield posted, outcomes
    finally:
        notifications.remove_listener(post)
        outcome_log.removeHandler(causes)
        figure('the reported faults were raised from', causes.causes)


# How far into an autofocus run the simulator removes the camera: inside
# its sweep, which takes over a second on the simulated scope.
SIM_REMOVAL_INTO_RUN_S = 0.5


def _the_hand(session, delay=None):
    """Remove the camera: the operator's hand on hardware, the simulator's after ``delay`` s."""
    if HARDWARE:
        print(f'UNPLUG NOW: pull the camera USB cable within {WINDOW_S:.0f} s', flush=True)
        return
    if delay is None:
        delay = random.uniform(0.5, 3.0)
    figure('simulated removal after s', round(delay, 2))
    threading.Timer(delay, session.scope.simulation.remove_camera).start()


def _arm(session):
    # Auto-gain is armed where the camera has it (a Basler); a camera without
    # it (the IDS U3-34L) refuses the arm, and its removal is met unarmed.
    scope = session.scope
    scope.illumination.led_on('BF', BF_MA)
    armed = scope.capabilities.camera_supports_auto_gain
    figure('live-view auto-gain armed', armed)
    if armed:
        scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, AUTO_GAIN)
    scope.imaging.capture_still()


def _still(session, runner):
    _arm(session)
    with _told(session) as (posted, outcomes):
        _the_hand(session)
        until = time.monotonic() + WINDOW_S
        stills = 0
        while time.monotonic() < until:
            asked = time.monotonic()
            try:
                session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
                    timeout=60
                )
                stills += 1
            except Exception as e:
                took = time.monotonic() - asked
                answer = f'{type(e).__name__}: {getattr(e, "reason", e)}'
                break
        else:
            answer, took, asked = 'no removal in the window', 0.0, None
        latched_s = _watch_the_latch(session, asked) if asked is not None else None
        time.sleep(1.0)
    figure('the removal latch set, s from the failing still', latched_s)
    if asked is not None:
        figure(
            'outcomes reported, s from the failing still',
            [(round(t - asked, 2), reason) for t, reason in OUTCOME_TIMES if t >= asked],
        )
    figure('stills saved before the removal', stills)
    figure('the still answered', answer)
    figure('the failing still took s', round(took, 3))
    figure('met the removal', 'at its entry' if took < AT_ENTRY_S else 'under way')
    figure('posted', posted)
    figure('outcomes reported', outcomes)
    check('the still raised the not_connected refusal', answer.endswith('not_connected'), answer)
    check('the API posted nothing beside the raise', posted == [], posted)


def _watch_the_latch(session, asked):
    """Seconds from ``asked`` until the driver latched the removal; None within LATCH_WATCH_S."""
    camera = session.scope.camera
    until = asked + LATCH_WATCH_S
    while time.monotonic() < until:
        if camera.camera_removed:
            return round(time.monotonic() - asked, 2)
        time.sleep(0.1)
    return None


def _autofocus(session, runner):
    # The home leaves Z at the end of its travel, where an autofocus refuses
    # to search; from the middle each run sweeps, capturing as it goes.
    motion = session.scope.motion
    z = motion.axis_limits('Z')
    motion.start_move_z((z.min_um + z.max_um) / 2).result(timeout=60)
    _arm(session)
    runs = 0
    outcome, met = None, 'no removal in the window'
    # A run before the removal may end on its own (a field with nothing to
    # focus on), so runs follow one another with no pause until one meets the
    # removal, and only what is told from that run's start on is judged.
    with _told(session) as (all_posted, all_outcomes):
        if HARDWARE:
            _the_hand(session)
        until = time.monotonic() + WINDOW_S
        while time.monotonic() < until:
            seen = (len(all_posted), len(all_outcomes))
            if not HARDWARE and runs == 0:
                _the_hand(session, SIM_REMOVAL_INTO_RUN_S)
            try:
                outcome = runner.start_autofocus('BF').result(timeout=120)
            except Exception as e:
                # The removal landed between two runs: the start is refused.
                met = f'between runs: {type(e).__name__}: {getattr(e, "reason", e)}'
                outcome = None
                break
            if outcome.reason == 'camera_disconnected':
                met = 'under way'
                break
            runs += 1
        time.sleep(1.0)
        posted, outcomes = all_posted[seen[0] :], all_outcomes[seen[1] :]
    figure('autofocus runs before the removal', runs)
    figure('met the removal', met)
    if outcome is not None:
        figure('the run ended', (outcome.status, outcome.reason))
        figure('its message', outcome.message)
    figure('posted', posted)
    figure('outcomes reported', outcomes)
    check('the removal met a run under way', met == 'under way', met)
    check('the autofocus ended failed', outcome is not None and outcome.status == 'failed')
    check(
        'the message names the camera',
        outcome is not None and 'camera' in outcome.message.lower(),
        outcome and outcome.message,
    )
    # What the run told before the removal is its own (a field too dark for
    # the auto-gain arm reports exposure_at_maximum at each run's start); the
    # removal is told once, and nothing is told after it.
    reasons = [o.split()[0] for o in outcomes]
    check(
        "the removal was reported once, as the run's camera_disconnected ending, and nothing after it",
        reasons.count('camera_disconnected') == 1
        and reasons[-1] == 'camera_disconnected'
        and 'not_connected' not in reasons,
        outcomes,
    )


PHASES = {'still': _still, 'autofocus': _autofocus}


def main():
    asked = [a for a in sys.argv[1:] if a in PHASES]
    if not asked and HARDWARE:
        print(f'usage: {sys.argv[0]} {{{"|".join(PHASES)}}} --hardware')
        sys.exit(2)
    for phase in asked or list(PHASES):
        _phase(phase)


def _phase(phase):
    figure('phase', phase)
    # A simulated field with nothing to focus on, as a scope with no sample sees.
    blank = 'blank' in sys.argv[1:]
    if HARDWARE:
        session_cm = hardware_session(needs=(Board.CAMERA,))
    else:

        @contextlib.contextmanager
        def _sim():
            from tests.scope_fakes import TEST_TURRET_OBJECTIVES

            session, _live = make_session(
                'probe_removed_camera',
                home=True,
                microscope='LS850T',
                turret_objectives=dict(TEST_TURRET_OBJECTIVES),
            )
            # The hardware bring-up turns the turret to slot 1; the simulated
            # session's home leaves it in no known slot.
            session.scope.motion.home('T')
            session.scope.motion.move_turret(1)
            if blank:
                session.scope._camera_driver.set_test_pattern(enabled=True, pattern='white')
            try:
                yield session, session.protocol_runner
            finally:
                session.shutdown()

        session_cm = _sim()
    with session_cm as (session, runner):
        PHASES[phase](session, runner)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
