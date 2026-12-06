# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Lifecycle LED-sequence test -- the end-to-end guard the LED cluster lacked.

Every prior LED regression test (test_issue_612/_671/_695/_696,
test_led_idempotent_handoff, test_led_lease) is a per-issue lock pinning ONE
mechanism at ONE site. None drives the run/AF/step/manual lifecycle end to end
and asserts the LED command stream at every transition -- which is exactly why
each fix regressed the next transition.

This test builds that missing guard. It runs real protocol / autofocus /
manual-nav paths on a real ``Lumascope(simulate=True)`` with real
``SequentialIOExecutor`` workers and asserts the **LED-only command substream**
recorded by a driver listener. The substream is the sequence of
``(layer, lit, mA)`` readings the LED listener was told, in
order. Because a no-op (a channel already at target) emits no driver command,
the listener is a direct measure of "did the LED blink / hold / switch".

Why the LED-only substream and not the whole api-log stream: the absolute
interleaving of LED-vs-capture-vs-file-save events crosses several executors and
is not deterministic. LED writes for one run serialize through a single worker,
so the LED substream IS deterministic in order; the test asserts on it with
relative anchors (this color on, then off, then that color on), not on absolute
positions in a whole-run stream.

The test is GREEN against today's shipped behavior. It is the safety net for the
LED State Authority migration (LED_STATE_AUTHORITY_PLAN.md): the emitted LED
stream is invariant as each decider moves into the authority, so a migration that
changes any transition's LED behavior fails here on the same commit.

Move-ordering note: the listener records LED ops only, not move order, so the
#671 member (leds_off must precede move_abs at a well boundary) is NOT covered
here -- it stays pinned by test_issue_671_added_location_led_ordering.py.
"""

from __future__ import annotations
from tests.protocol_drives import a_claim_its_scope_asks, no_post_run_builds

import datetime
import logging
import threading
import time
from unittest.mock import MagicMock

import pytest

from _lumascope.modules.lumascope_api.illumination import LedState


from _lumascope.modules.exceptions import HardwareCommandRefusedError
from _lumascope.modules.image_mode import ImageCaptureConfig
from _lumascope.modules import common_utils
from tests.af_drives import park_z
from tests.scope_fakes import build_scope, channel_reading, home_sim_scope, swap_lanes
from _lumascope.modules.lumascope_api.illumination import LedTransition, LedTransitionCtx
from _lumascope.modules.protocol import Protocol
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.sequenced_capture_runner import (
    SequencedCaptureRunner,
    SequencedCaptureRunMode,
)
from _lumascope.modules.lumascope_api._lumascope import scope_lane_closed
from _lumascope.modules.executor_registry import session_lane_closed
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from tests.protocol_drives import held_run_claim
from tests.scope_fakes import configure_turret_like_bringup
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.run_outcome import EndingLatch
from tests.objective_records import objective
from tests.stock_channels import LED0, LED1, LED2
from tests.protocol_fixtures import protocol_of
from _lumascope.modules.lumascope_api.camera import AutoGainSettings


# Plate coordinates in mm for distinct well positions.
WELL_COORDS = {
    'A1': (24.55, 24.0),
    'A2': (63.75, 24.0),
    'A3': (103.0, 24.0),
}
DEFAULT_Z = 6247.3684

CHANNEL_ILLUMINATION = {'BF': 5.0, LED0: 250.0, LED1: 250.0, LED2: 350.0}
CHANNEL_EXPOSURE = {'BF': 0.1, LED0: 1.0, LED1: 6.76, LED2: 600.0}
CHANNEL_GAIN = {'BF': 14.4, LED0: 20.0, LED1: 20.0, LED2: 20.0}


def _step_dict(name, x, y, z, color, idx, *, auto_focus=False, zstack_group=-1, z_slice=-1):
    return {
        'Name': name,
        'X': x,
        'Y': y,
        'Z': z,
        'Auto_Focus': auto_focus,
        'channel': color,
        'False_Color': color != 'BF',
        'Illumination': CHANNEL_ILLUMINATION[color],
        'Gain': CHANNEL_GAIN[color],
        'Auto_Gain': False,
        'Exposure': CHANNEL_EXPOSURE[color],
        'Sum': 1,
        'Objective': '4x Oly',
        'Well': name.split('_')[0] if '_' in name else 'A1',
        'Tile': '',
        'Z-Slice': z_slice,
        'Custom Step': False,
        'Tile Group ID': -1,
        'Z-Stack Group ID': zstack_group,
        'Acquire': 'image',
        'Video Config': {'duration': 5},
        'Step Index': idx,
        'Label': '',
        'Channel Group ID': 0,
        'Turret Slot': -1,
        'Z-Stack Offset': 0.0,
        'Auto_Named': True,
    }


def _build_protocol(step_specs):
    """Build a Protocol from a list of (well, color, kwargs) specs.

    Each spec becomes one step at the well's X/Y. kwargs pass through to
    _step_dict (auto_focus, zstack_group), except 'fields', which overwrite
    the step's columns (an autofocus step's objective, Z and exposure).
    """
    import pandas as pd

    pytest.importorskip('_lumascope.modules.tiling_config')

    rows = []
    for idx, (well, color, kwargs) in enumerate(step_specs):
        x, y = WELL_COORDS[well]
        kwargs = dict(kwargs)
        fields = kwargs.pop('fields', {})
        row = _step_dict(f'{well}_{color}', x, y, DEFAULT_Z, color, idx, **kwargs)
        row.update(fields)
        rows.append(row)
    df = pd.DataFrame(rows)
    config = {
        'version': Protocol.CURRENT_VERSION,
        'steps': df,
        'period': datetime.timedelta(minutes=20.0),
        'duration': datetime.timedelta(hours=48.0),
        'labware_id': '6 well microplate',
        'file_name_prefix': '',
        'tiling': '1x1',
    }
    return protocol_of(config=config)


class LedSubstream:
    """Thread-safe recorder of the LED-only command substream.

    Records (layer name, lit, mA) for every LED reading the listener is told,
    in order; an address the identity names no layer for is recorded as None.
    The listener fires from whichever worker thread issued the command, so the
    append is locked.
    """

    def __init__(self):
        self._events: list[tuple] = []
        self._lock = threading.Lock()

    def __call__(self, reading):
        with self._lock:
            self._events.append(
                (reading.channel, reading.state is LedState.LIT, reading.illumination_ma)
            )

    @property
    def events(self) -> list[tuple]:
        with self._lock:
            return list(self._events)

    def transitions(self, color: str) -> list[bool]:
        """The enabled (True/False) sequence for one color, with consecutive
        duplicates collapsed. This is the migration-invariant view: it ignores
        whether an off was emitted as a per-channel command or as part of a
        nuclear leds_off. A regression that fails to turn
        a color off (or blinks it) still changes this sequence."""
        out: list[bool] = []
        for c, e, _m in self.events:
            if c != color:
                continue
            if not out or out[-1] != e:
                out.append(e)
        return out

    def lit_transitions(self, color: str) -> list[bool]:
        """transitions(color) with a leading False stripped.

        A leading False is an "off while already dark" -- a channel commanded
        off before it was ever lit (shipped leds_off nukes all channels). That
        no-op vanishes under the diff-based authority (it emits no command for a
        dark channel), so it must not be part of the asserted invariant. A
        channel's meaningful lifecycle starts at its first ON. A never-lit
        channel reduces to [].

        Caveat for future test authors: this view collapses an ON->ON
        re-assert at a DIFFERENT mA to a single True (no intervening OFF), so a
        brightness-drift regression is invisible here. Always pair it with an
        on_events() assertion (which preserves mA) -- every scenario below does."""
        trans = self.transitions(color)
        while trans and trans[0] is False:
            trans.pop(0)
        return trans

    def on_events(self) -> list[tuple]:
        """(color, mA) for every ON command, in order -- the lit sequence.
        Never-lit channels and offs do not appear. mA is preserved because the
        authority migration preserves the (op, channel, mA) target stream."""
        return [(c, m) for c, e, m in self.events if e]

    def final_lit(self) -> set:
        """The set of colors lit at the end of the stream (the run end-state)."""
        lit: set[str] = set()
        for c, e, _m in self.events:
            if e:
                lit.add(c)
            else:
                lit.discard(c)
        return lit

    def lit_at_most_one(self) -> bool:
        """Replay the stream; assert at most one color is ever lit at a time
        (the mutual-exclusion invariant -- no double illumination)."""
        lit: set[str] = set()
        for c, e, _m in self.events:
            if e:
                lit.add(c)
            else:
                lit.discard(c)
            if len(lit) > 1:
                return False
        return True

    def render(self) -> str:
        lines = []
        for c, e, m in self.events:
            verb = 'ON ' if e else 'OFF'
            lines.append(f'  {verb} {c!s:<6} mA={m}')
        return '\n'.join(lines) if lines else '  (no LED events)'


@pytest.fixture
def scope():
    # The data root is the scope's, given at construction; a runner over a
    # bare scope reads its catalogues and tiling config from it.
    s = build_scope(simulate=True, source_path='.')
    # A bare scope skipped bring-up, which fills the turret from the
    # persisted slots; an empty turret addresses no glass at all.
    configure_turret_like_bringup(s)
    s._led_driver.set_timing_mode('fast')
    s._motion_driver.set_timing_mode('fast')
    s._camera_driver.set_timing_mode('fast')
    s._camera_driver.start_grabbing()
    home_sim_scope(s)
    yield s
    s._camera_driver.stop_grabbing()
    s.disconnect()


def _make_executors():
    """Set up + tear down the executor set (a generator: ``yield from`` it).

    No 'autofocus' executor: the AF-off protocol path uses a mocked AF runner
    (autofocus_thread / autofocus_runner below), so a real AF worker would be
    dead state. The AF-on lifecycle tests (s5-s7) build their own runner.
    """
    from _lumascope.modules.protocol_thread import ProtocolThread

    execs = {
        'io': SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO'),
        'file_io': SequentialIOExecutor(closed_answer=session_lane_closed, name='TEST_FILE'),
        'camera': SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_CAMERA'),
    }
    for e in execs.values():
        e.start()
    pt = ProtocolThread()
    pt.start()
    execs['protocol'] = pt
    try:
        yield execs
    finally:
        for name, e in execs.items():
            try:
                if name == 'protocol':
                    e.stop(timeout=2.0)
                else:
                    e.shutdown()
            except Exception:
                pass


@pytest.fixture
def executors():
    yield from _make_executors()


def _mock_af_runner():
    mock_af = MagicMock()
    mock_af.reset = MagicMock()
    mock_af.in_progress = MagicMock(return_value=False)
    mock_af.complete = MagicMock(return_value=False)
    mock_af.is_running = MagicMock(return_value=False)
    mock_af.result = MagicMock(return_value=None)
    mock_af.best_focus_position = MagicMock(return_value=DEFAULT_Z)
    mock_af.run_in_progress = MagicMock(return_value=False)
    return mock_af


def _make_runner(scope, execs):
    """A real SequencedCaptureRunner with real executors and a mocked AF
    runner -- faithful for AF-off scenarios (production does not invoke the AF
    runner when Auto_Focus is False). Takes the executor set as an argument so
    a test can substitute its own."""
    swap_lanes(scope, io=execs['io'], camera=execs['camera'])
    exc = SequencedCaptureRunner(
        on_saved=lambda folder: None,
        set_channel_settings=lambda channel, **fields: None,
        scope=scope,
        protocol_thread=execs['protocol'],
        file_io_executor=execs['file_io'],
        autofocus_thread=MagicMock(in_flight_sweep=None),
        activity_claim=a_claim_its_scope_asks(scope),
        autofocus_runner=_mock_af_runner(),
        channel_colors=release_colors,
        post_processing=no_post_run_builds(),
    )
    return exc


@pytest.fixture
def runner(scope, executors):
    return _make_runner(scope, executors)


def _run_protocol(
    runner,
    protocol,
    tmp_path,
    *,
    run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
    keep_led_between_steps=False,
    max_scans=1,
    timeout=30,
    saves=True,
    step_started=None,
):
    """Run a protocol to completion (a scan by default) and block on the done Event.

    max_scans > 1 runs a multi-scan (timelapse-shaped) session; pair it with
    _build_two_scan_protocol's near-zero period so it finishes in test time.
    saves=False runs it as an autofocus run is started: no images, no
    artifacts.
    """
    done = threading.Event()
    ended: list = []

    def on_ended(run_ended):
        ended.append(run_ended.outcome)
        done.set()

    plan = runner.prepare(
        keep_led_between_steps=keep_led_between_steps,
        protocol=protocol,
        run_mode=run_mode,
        sequence_name='led_lifecycle',
        image_capture_config=ImageCaptureConfig.from_image_mode('8bit'),
        autogain_settings=AutoGainSettings(
            target_brightness=0.3, min_gain_db=0.0, max_gain_db=20.0
        ),
        parent_dir=tmp_path / 'output',
        max_scans=max_scans,
        enable_image_saving=saves,
        disable_saving_artifacts=not saves,
        events=RunEvents(run_ended=on_ended, step_started=step_started),
    )
    runner.start(plan)

    completed = done.wait(timeout=timeout)
    return completed, ended[0] if ended else None


# ---------------------------------------------------------------------------
# Protocol-path scenarios (AF off) -- a mocked AF runner is faithful here
# because production never invokes the AF runner when Auto_Focus is False.
# ---------------------------------------------------------------------------

ALL_COLORS = common_utils.get_channels_with_led()


def _recorded_run(
    scope,
    runner,
    tmp_path,
    specs,
    *,
    keep_led_between_steps=False,
    run_mode=SequencedCaptureRunMode.SINGLE_SCAN,
    prelit=None,
    saves=True,
    ends='completed',
    step_started=None,
):
    sub = LedSubstream()
    if prelit:
        # A pre-run Live LED so a one-position run has something to
        # restore (the snapshot is taken at lease acquire).
        scope.illumination.led_on(channel=prelit[0], illumination_ma=prelit[1])
    scope.illumination.add_led_listener(sub)
    protocol = _build_protocol(specs)
    completed, outcome = _run_protocol(
        runner,
        protocol,
        tmp_path,
        run_mode=run_mode,
        keep_led_between_steps=keep_led_between_steps,
        saves=saves,
        step_started=step_started,
    )
    assert completed, f'protocol did not complete in time\n{sub.render()}'
    # The run ended the way the scenario says, so its stream is that
    # ending's and not another road to dark.
    assert outcome.status == ends, f'{outcome.status}: {outcome.message}\n{sub.render()}'
    return sub


def _assert_only_lit(sub, *colors):
    """No color outside *colors* is ever meaningfully lit."""
    for color in ALL_COLORS:
        if color not in colors:
            assert sub.lit_transitions(color) == [], (
                f'{color} was lit but should never be\n{sub.render()}'
            )


def test_s1_single_channel_keep_off_offs_between_each_step(scope, runner, tmp_path):
    """3 same-color steps, keep_led_between_steps=False: the LED lights once per
    step and goes off at every step boundary -- one on + one off per step, no
    off->on blink within a step (pins #696 default-off and #697)."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [('A1', LED1, {}), ('A2', LED1, {}), ('A3', LED1, {})],
        keep_led_between_steps=False,
    )
    assert sub.on_events() == [(LED1, 250.0)] * 3, sub.render()
    assert sub.lit_transitions(LED1) == [True, False, True, False, True, False], sub.render()
    _assert_only_lit(sub, LED1)
    assert sub.lit_at_most_one()
    assert sub.final_lit() == set(), sub.render()


def test_s2_single_channel_keep_on_holds_across_boundaries(scope, runner, tmp_path):
    """3 same-color steps, keep_led_between_steps=True: the LED lights once and
    is HELD across every same-color boundary (zero commands at the boundary --
    the idempotent skip), off only at run end (pins #696 opt-in hold)."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [('A1', LED1, {}), ('A2', LED1, {}), ('A3', LED1, {})],
        keep_led_between_steps=True,
    )
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    _assert_only_lit(sub, LED1)
    assert sub.final_lit() == set(), sub.render()


def test_s3_zstack_holds_across_slices_regardless_of_flag(scope, runner, tmp_path):
    """3-slice z-stack, keep_led_between_steps=False: the LED stays lit across
    all slices REGARDLESS of the flag (z-stack is a single acquisition), off
    only after the last slice (pins the #696/304fedce z-stack regression)."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [
            # Distinct Z-Slice indices, as a real z-stack expansion assigns
            # them -- identical slices would render one capture filename and
            # the run would be refused at validation.
            ('A1', LED1, {'zstack_group': 5, 'z_slice': 0}),
            ('A1', LED1, {'zstack_group': 5, 'z_slice': 1}),
            ('A1', LED1, {'zstack_group': 5, 'z_slice': 2}),
        ],
        keep_led_between_steps=False,
    )
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    _assert_only_lit(sub, LED1)
    assert sub.final_lit() == set(), sub.render()


def test_s4_two_color_one_lit_at_a_time(scope, runner, tmp_path):
    """LED 1 then LED 2: exactly one channel lit at a time; LED 1 off + LED 2 on at
    the color boundary, no double illumination."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [('A1', LED1, {}), ('A1', LED2, {})],
        keep_led_between_steps=False,
    )
    assert sub.on_events() == [(LED1, 250.0), (LED2, 350.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.lit_transitions(LED2) == [True, False], sub.render()
    _assert_only_lit(sub, LED1, LED2)
    assert sub.lit_at_most_one(), f'double illumination\n{sub.render()}'
    assert sub.final_lit() == set(), sub.render()


def test_s10_run_end_off_leaves_all_dark(scope, runner, tmp_path):
    """A scan: every channel dark at run end."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [('A1', LED1, {})],
    )
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.final_lit() == set(), sub.render()


def test_s10_run_end_return_to_original_relights_prerun_channel(scope, runner, tmp_path):
    """A one-position run (a z-stack): a pre-run Live channel is re-lit at
    the final boundary (no blink), distinct from a scan's dark end."""
    sub = _recorded_run(
        scope,
        runner,
        tmp_path,
        [('A1', LED1, {})],
        run_mode=SequencedCaptureRunMode.SINGLE_ZSTACK,
        prelit=(LED0, 120.0),
    )
    assert sub.on_events() == [(LED1, 250.0), (LED0, 120.0)], sub.render()
    assert sub.final_lit() == {LED0}, sub.render()
    # The run's LED 1 must be off before LED 0 is restored -- never two lit at once.
    assert sub.lit_at_most_one(), f'double illumination at the run-end restore\n{sub.render()}'


@pytest.fixture
def af_run_runner_on(scope, executors):
    """A runner whose autofocus is a real sweep on its own thread, by field.

    The simulated camera shows ``pattern``: the focus target, where the
    sweep focuses, or ``'white'``, where every frame scores zero and the
    sweep fails.
    """
    from _lumascope.modules.autofocus_thread import AutofocusThread
    from tests.af_drives import af_runner_on

    threads = []

    def build(pattern):
        af = af_runner_on(scope, pattern=pattern)
        af_thread = AutofocusThread(afe=af)
        af_thread.start()
        threads.append(af_thread)
        swap_lanes(scope, io=executors['io'], camera=executors['camera'])
        return SequencedCaptureRunner(
            on_saved=lambda folder: None,
            set_channel_settings=lambda channel, **fields: None,
            scope=scope,
            protocol_thread=executors['protocol'],
            file_io_executor=executors['file_io'],
            autofocus_thread=af_thread,
            activity_claim=a_claim_its_scope_asks(scope),
            autofocus_runner=af,
            channel_colors=release_colors,
            post_processing=no_post_run_builds(),
        )

    yield build
    for af_thread in threads:
        af_thread.stop()


def _standalone_autofocus_on_lit_bf(scope, runner, tmp_path, *, ends):
    """The Autofocus button's run on BF, with BF already lit at the step's current."""
    from tests.af_drives import AF_OBJECTIVE, FOCUS_TARGET_BF_MA, PARKED_Z_UM

    return _recorded_run(
        scope,
        runner,
        tmp_path,
        [
            (
                'A1',
                'BF',
                {
                    'auto_focus': True,
                    'fields': {
                        'Objective': AF_OBJECTIVE,
                        'Z': PARKED_Z_UM,
                        # af_runner_on's light: the focus target unsaturated.
                        'Illumination': FOCUS_TARGET_BF_MA,
                        'Exposure': 2.0,
                        'Gain': 1.0,
                    },
                },
            )
        ],
        run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS,
        saves=False,
        prelit=('BF', FOCUS_TARGET_BF_MA),
        ends=ends,
    )


def _assert_never_darkened_and_handed_back(scope, sub):
    offs = [(c, m) for c, lit, m in sub.events if not lit]
    assert offs == [], f'the run darkened a light its end relights\n{sub.render()}'
    lit = {r.channel for r in scope.illumination.led_states if r.state is LedState.LIT}
    assert lit == {'BF'}, sub.render()


def test_s13_a_standalone_autofocus_never_darkens_the_light_its_run_end_relights(
    scope, af_run_runner_on, tmp_path
):
    """The Autofocus button's run on the channel already lit: no off is sent.

    A one-position run hands the light back as it found it, so the run-end
    boundary holds a channel the run end lights again; an off there and the
    relight after it is a visible blink (LS850T SN 12075, 2026-10-05:
    LEDS_OFF, then LED3_1 33 ms later).
    """
    runner = af_run_runner_on('focus_target')
    sub = _standalone_autofocus_on_lit_bf(scope, runner, tmp_path, ends='completed')
    _assert_never_darkened_and_handed_back(scope, sub)


def test_s13_a_failed_standalone_autofocus_never_darkens_the_light_its_run_end_relights(
    scope, af_run_runner_on, tmp_path
):
    """The same run when the sweep finds no focus: still no off is sent.

    The failed sweep puts back the light it found, the run ends failed, and
    its end hands that light back again; nothing between turns it off.
    """
    runner = af_run_runner_on('white')
    sub = _standalone_autofocus_on_lit_bf(scope, runner, tmp_path, ends='failed')
    _assert_never_darkened_and_handed_back(scope, sub)


def _lit_as_each_autofocus_scan_step_starts(scope, runner, tmp_path, specs, **kwargs):
    """Which LEDs are lit as each step of an autofocus scan begins, by step.

    ``step_started`` is sent on the run's thread before the step's move,
    after the previous step's boundary has been applied, so what is lit then
    is what that boundary left lit through the move.
    """
    from tests.af_drives import AF_OBJECTIVE, FOCUS_TARGET_BF_MA, PARKED_Z_UM

    lit_at = {}

    def seen(started):
        lit_at[started.step_index] = {
            r.channel for r in scope.illumination.led_states if r.state is LedState.LIT
        }

    # af_runner_on's light: the focus target unsaturated.
    af_fields = {
        'Objective': AF_OBJECTIVE,
        'Z': PARKED_Z_UM,
        'Illumination': FOCUS_TARGET_BF_MA,
        'Exposure': 2.0,
        'Gain': 1.0,
    }
    _recorded_run(
        scope,
        runner,
        tmp_path,
        [
            (well, color, {**spec, 'auto_focus': True, 'fields': af_fields})
            for well, color, spec in specs
        ],
        run_mode=SequencedCaptureRunMode.SINGLE_AUTOFOCUS_SCAN,
        saves=False,
        step_started=seen,
        **kwargs,
    )
    return lit_at


def test_s14_an_autofocus_scan_holds_no_light_across_its_z_stack_slices(
    scope, af_run_runner_on, tmp_path
):
    """A step that captures nothing holds no light, even within a z-stack group.

    A capture run holds its channel across the slices of a group; an
    autofocus scan captures none of them, so a held light would only bleach
    the sample through the next slice's move.
    """
    lit_at = _lit_as_each_autofocus_scan_step_starts(
        scope,
        af_run_runner_on('focus_target'),
        tmp_path,
        [
            ('A1', 'BF', {'zstack_group': 5, 'z_slice': 0}),
            ('A1', 'BF', {'zstack_group': 5, 'z_slice': 1}),
        ],
    )
    assert lit_at[1] == set(), f'lit through the next slice: {lit_at}'


def test_s14_an_autofocus_scan_holds_no_light_across_moves_whatever_the_keep_setting(
    scope, af_run_runner_on, tmp_path
):
    """keep_led_between_steps holds a light for the next capture; a step that captures nothing has none."""
    lit_at = _lit_as_each_autofocus_scan_step_starts(
        scope,
        af_run_runner_on('focus_target'),
        tmp_path,
        [('A1', 'BF', {}), ('A2', 'BF', {})],
        keep_led_between_steps=True,
    )
    assert lit_at[1] == set(), f'lit through the move to the next step: {lit_at}'


# ---------------------------------------------------------------------------
# Lease enforcement (transition 18) -- a live UI write is refused while a run
# owns the lease. Driven at the illumination layer: the lease IS the mechanism,
# and a paused mid-run protocol would add flakiness without testing anything the
# lease object doesn't already gate.
# ---------------------------------------------------------------------------


def test_s8_live_write_refused_while_run_holds_lease(scope):
    """While a 'protocol' lease is held, an out-of-turn live write (no lease)
    is refused (exclusive_activity_running): no driver command, the run's
    channel unchanged. The refused write emits nothing to the listener."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
    assert lease is not None
    ill._led_on_impl(ill.led_address_of(LED1), 250.0, member='led_on', _lease=lease)

    # Out-of-turn live writes (no lease) while the run holds the lease. Both
    # are refused by the LEASE check (_lease_violation) -- the lease is the
    # only thing that can refuse them. The off is NOT a no-op skip: LED 1 is lit,
    # so if the lease did not refuse it LED 1 would go dark and the assertions
    # below would fail -- the refusal is what keeps LED 1 lit.
    with pytest.raises(HardwareCommandRefusedError) as refused_on:
        ill.led_on(channel=LED2, illumination_ma=350.0)
    with pytest.raises(HardwareCommandRefusedError) as refused_off:
        ill.led_off(channel=LED1)
    assert refused_on.value.reason == refused_off.value.reason == 'exclusive_activity_running'

    assert channel_reading(ill, LED1).state is LedState.LIT, (
        'protocol channel was disturbed by a live write'
    )
    assert channel_reading(ill, LED2).state is LedState.DARK, (
        'live write lit a channel despite the lease'
    )
    # Exactly one command reached the driver (the protocol's LED 1 on): the two
    # refused writes emitted nothing -- no LED 2 blink, no LED 1 off.
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.lit_transitions(LED2) == [], sub.render()
    assert sub.lit_transitions(LED1) == [True], sub.render()  # lit, never offed

    lease.release(leave_on=False)


# ---------------------------------------------------------------------------
# Manual-nav preview (transitions 13/14). Driven via the production authority
# call apply_transition(MANUAL_STEP, ctx) -- the exact call
# ui/step_navigation.py makes when settings['protocol_led_on'] is True. The full
# go_to_step UI drive (the settings->preview gate) is UI-thread-bound and stays
# covered by the issue locks; here the LED-substream invariant is what matters.
# ---------------------------------------------------------------------------


@pytest.fixture
def scope_io(scope):
    """The scope; its own io lane runs the LED members end to end."""
    return scope


def test_s9_manual_nav_preview_lights_holds_and_switches(scope_io):
    """Manual-nav preview ON lights the step channel exclusively; re-navigating
    to the SAME color holds it with zero commands (no off->on blink -- the #697
    manual twin); navigating to a DIFFERENT color switches exclusively (never
    double-lit)."""
    ill = scope_io.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    def _preview(color, illumination_ma):
        return ill.apply_transition(
            LedTransition.MANUAL_STEP,
            LedTransitionCtx(
                led_address=ill.led_address_of(color),
                illumination_ma=illumination_ma,
                preview_on=True,
            ),
        )

    # Preview to an LED 1 step.
    _preview(LED1, 250.0)
    assert channel_reading(ill, LED1).state is LedState.LIT
    assert sub.lit_transitions(LED1) == [True], sub.render()

    # Re-navigate to the same color: idempotent hold, no blink.
    _preview(LED1, 250.0)
    assert sub.lit_transitions(LED1) == [True], (
        f'same-color re-nav blinked the channel\n{sub.render()}'
    )

    # Navigate to a different color: exclusive switch.
    _preview(LED2, 350.0)
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.lit_transitions(LED2) == [True], sub.render()
    assert sub.lit_at_most_one(), f'double illumination during preview\n{sub.render()}'
    assert sub.final_lit() == {LED2}, sub.render()


# ---------------------------------------------------------------------------
# Autofocus LED handoff (transitions 4/6/7). Driven on a real
# Lumascope(simulate=True) so illumination events fire, with a real
# AutofocusRunner whose focus loop (_iterate) is stubbed to converge on the
# first pass. The stub isolates the AF *LED lifecycle* (entry illuminate +
# the finally keep/restore) from the focus algorithm, which writes no LED.
# ---------------------------------------------------------------------------


def _af_runner(scope):
    from _lumascope.modules.autofocus_runner import AutofocusRunner

    park_z(scope, 5000.0)
    r = AutofocusRunner(
        scope=scope,
    )
    scope.objective_helper = MagicMock()
    scope.objective_helper.get_objective_info.return_value = objective(
        autofocus_half_range_um=50.0, max_autofocus_step_um=10.0, min_autofocus_step_um=5.0
    )

    def _converge():
        # Signal success on the first pass: the run() loop sees
        # _is_focusing_event cleared and exits with completed_successfully=True,
        # so the real LED finally branch (keep vs restore) runs.
        r._best_focus_position = scope.motion.get_current_position('Z')
        r._is_complete_event.set()
        r._is_focusing_event.clear()

    r._iterate = _converge
    return r


def _drive_af(runner, scope, **overrides):
    kwargs = {
        'objective_id': '4x Oly',
        'center_um': scope.motion.get_current_position('Z'),
        'from_the_floor': False,
        'abort_event': threading.Event(),
    }
    kwargs.update(overrides)
    return runner.run(**kwargs)


def test_s5_protocol_af_same_channel_holds_to_capture(scope):
    """Protocol AF on the capture channel, keep_led_on=True: AF lights the
    channel once and HOLDS it (no off+on between AF end and capture) so the
    capture inherits a single lit segment spanning AF->capture (pins #612)."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
    _drive_af(
        _af_runner(scope),
        scope,
        led_color=LED1,
        led_illumination=250.0,
        keep_led_on=True,
        run_ending=EndingLatch(),
        led_lease=lease,
    )
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True], sub.render()  # lit, never offed
    assert sub.final_lit() == {LED1}, sub.render()
    assert sub.lit_at_most_one(), sub.render()
    _assert_only_lit(sub, LED1)

    lease.release(leave_on=False)


def test_s6_protocol_af_then_different_color_no_stale_channel(scope):
    """Protocol AF on LED 1 (kept for the same-channel capture), then the next
    step switches to LED 2: the AF/capture channel is switched off and LED 2 lit at
    the boundary, no stale AF channel left lit."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
    _drive_af(
        _af_runner(scope),
        scope,
        led_color=LED1,
        led_illumination=250.0,
        keep_led_on=True,
        run_ending=EndingLatch(),
        led_lease=lease,
    )
    # Next-color step light (the protocol's STEP_LIGHT for an LED 2 step): the
    # exclusive-LED 2 diff the run drives on the held lease.
    ill._emit_led_diff(
        frozenset({(ill.led_address_of(LED2), 350.0)}),
        lease=lease,
        block=False,
        member='LedLease.apply',
    )

    assert sub.on_events() == [(LED1, 250.0), (LED2, 350.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.lit_transitions(LED2) == [True], sub.render()
    assert sub.final_lit() == {LED2}, f'stale AF channel left lit\n{sub.render()}'
    assert sub.lit_at_most_one(), f'double illumination at the boundary\n{sub.render()}'

    lease.release(leave_on=False)


def test_s7_interactive_af_restores_prerun_live_channel(scope):
    """Interactive AF (keep_led_on=False) with a pre-AF Live LED on a different
    channel: AF makes its channel exclusive (offing the Live channel), then
    restores the pre-AF Live channel on exit -- no stale AF channel, original
    Live state back (pins #695 restore path)."""
    ill = scope.illumination
    ill.led_on(channel=LED0, illumination_ma=120.0)

    sub = LedSubstream()
    ill.add_led_listener(sub)
    # Interactive AF runs as a one-step run, so it nests under that run's lease.
    _drive_af(
        _af_runner(scope),
        scope,
        led_color=LED1,
        led_illumination=250.0,
        keep_led_on=False,
        run_ending=EndingLatch(),
        led_lease=ill.acquire_led_lease('protocol', claim=held_run_claim()),
    )
    assert sub.on_events() == [(LED1, 250.0), (LED0, 120.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()  # AF exclusive then off
    assert sub.lit_transitions(LED0) == [True], sub.render()  # restored
    assert sub.final_lit() == {LED0}, sub.render()
    # The restore must off LED 1 before re-lighting LED 0 -- never two lit at once.
    assert sub.lit_at_most_one(), f'double illumination during AF restore\n{sub.render()}'


# ---------------------------------------------------------------------------
# Run-start LED-lease arbitration. Contention is decided on the resource by
# holder liveness: a lease stranded by a provably-dead owner is reclaimed with
# the evidence logged and the run proceeds; a LIVE holder refuses the run,
# which must fail itself instead of stealing illumination mid-operation.
# ---------------------------------------------------------------------------


def test_run_recovers_a_stranded_led_lease(scope, runner, tmp_path, caplog):
    """A lease whose owner is provably dead (its claim is no longer held)
    must not lock out the next run: the run's acquire reclaims the stack,
    logging the dead owner and the evidence, and the run completes normally."""
    ill = runner._scope.illumination
    # Simulate a hard-killed prior run: a 'protocol' lease left on the stack
    # whose claim is still held at acquire time...
    holder_claim = held_run_claim()
    stranded = ill.acquire_led_lease('protocol', claim=holder_claim)
    assert stranded is not None
    with pytest.raises(RuntimeError, match='two live activities'):
        ill.acquire_led_lease('other', claim=held_run_claim())  # precondition: live holder
    # ...and then the owning run's claim ends without the lease released.
    holder_claim.release()

    with caplog.at_level(logging.WARNING, logger='LVP.api'):
        completed, result = _run_protocol(runner, _build_protocol([('A1', LED1, {})]), tmp_path)

    assert completed, 'the run must complete after reclaiming the stranded lease'
    assert result.status == 'completed', f'run must complete normally; got {result}'
    assert not stranded.held, 'the stranded lease must be dropped by the reclaim'
    # run_ended comes once the lease is released and the run has left
    # its run phase; the poll confirms it.
    deadline = time.monotonic() + 5.0
    while runner.run_in_progress() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not runner.run_in_progress(), 'the completed run must end its cleanup'
    assert ill.led_lease_purpose is None, 'the completed run must have released its lease'
    reclaims = [
        r.getMessage() for r in caplog.records if 'reclaimed from stranded owner' in r.getMessage()
    ]
    assert reclaims, 'the reclaim must be logged as a warning'
    assert any(
        "'protocol'" in m and 'its activity claim is no longer held' in m for m in reclaims
    ), f'the warning must name the dead owner and the evidence; got {reclaims}'


# ---------------------------------------------------------------------------
# Dark sample on write-path failure. A capture that cannot hand its frame to
# the file writer must never leave the sample lit: the run loop's inter-scan
# epilogue darkens after a mid-scan exception the loop classifies as
# transient, and a wedged file writer aborts the run -- whose cleanup owns
# the darkening. Without those, the channel stays lit on the sample for the
# whole inter-scan period, or indefinitely on an abort.
# ---------------------------------------------------------------------------


def _build_two_scan_protocol(specs):
    """A protocol on the shortest period a protocol runs, one second, so
    multi-scan runs finish in test time instead of waiting the builder's
    default 20-minute period."""
    protocol = _build_protocol(specs)
    protocol.modify_time_params(
        period=datetime.timedelta(seconds=1),
        duration=datetime.timedelta(hours=48.0),
    )
    return protocol


def test_s11_wedged_writer_aborts_run_and_goes_dark(scope, runner, tmp_path, monkeypatch):
    """A wedged file writer mid-run declares a stall: the capture fails, a
    fatal 'File Writer Stalled' notification fires, the run aborts, and the
    abort's cleanup leaves no LED lit on the sample. No capture is ever
    silently dropped -- the frame the wedge refused is counted in the
    run's write batch as abandoned.

    Drives the REAL wedge path: the run's write backlog shrunk to one, the
    file worker parked on a wedge task and the backlog's single place taken
    by a filler write of the run's own, so the capture's paced submit finds
    no room and no write ever lands. Production bounds the backlog at 32;
    one makes the full backlog reachable with one filler instead of 32
    in-flight writes. The stall budget is shrunk so the wedge declares in
    test time."""
    import _lumascope.modules.protocol_image_writer as piw
    from _lumascope.modules.notification_center import Severity, notifications
    from _lumascope.modules.sequential_io_executor import ENQUEUED, IOTask

    monkeypatch.setattr(piw, 'WRITE_STALL_FATAL_S', 0.5)
    monkeypatch.setattr(piw, 'WRITE_BACKLOG_BOUND', 1)

    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    file_io = runner.file_io_executor
    wedge_started = threading.Event()
    wedge_release = threading.Event()
    installed = threading.Event()
    install_results = []

    def _wedge_task():
        wedge_started.set()
        wedge_release.wait(timeout=60)

    real_capture = scope.imaging._capture_still_impl

    def _capture_with_wedge(*args, **kwargs):
        # Runs on the protocol worker right before the grab -- i.e. before
        # this step's write is submitted, and only once the run's write batch
        # exists. First call installs the wedge: the worker parks on
        # _wedge_task and a no-op filler write of the run's takes the
        # backlog's single place, so the write's paced submit can never get
        # room and the stall declares. Event-gated, no sleeps; results are
        # recorded (not asserted) here because a raise on this thread would
        # be classified as a transient scan failure, not a test failure.
        if not installed.is_set():
            install_results.append(file_io.put(IOTask(action=_wedge_task)))
            install_results.append(wedge_started.wait(timeout=10))
            install_results.append(
                runner.write_batch().submit(
                    lambda: None, {}, what='The filler write', pace_until=None
                )
            )
            installed.set()
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(scope.imaging, '_capture_still_impl', _capture_with_wedge)

    fired = []
    # remove_listener unregisters by identity, so the exact same callable
    # object must be handed to both calls.
    listener = fired.append
    notifications.add_listener(listener, min_severity=Severity.CRITICAL)

    try:
        completed, result = _run_protocol(
            runner,
            _build_two_scan_protocol([('A1', LED1, {})]),
            tmp_path,
            max_scans=2,
            timeout=60,
        )
    finally:
        # Unpark the file worker so fixture teardown can drain and shut down.
        wedge_release.set()
        notifications.remove_listener(listener)

    assert completed, f'run_ended never fired after the wedge abort\n{sub.render()}'
    assert result.status == 'failed', (
        f'a wedged writer is a fault the instrument imposed, not a stop the '
        f'user asked for; status={result.status!r}'
    )
    assert result.reason == 'file_writer_stalled', (
        f'the run must name the fault that killed it; got {result!r}'
    )
    assert install_results == [ENQUEUED, True, ENQUEUED], (
        f'wedge install did not follow the expected sequence: {install_results}'
    )
    # The old contract dropped the capture silently; the new one never does:
    # the frame the wedge refused is counted, and the run's files end
    # abandoned once the unparked filler lands.
    batch = runner.write_batch()
    assert batch.wait_complete(10), "the run's write batch never completed"
    assert batch.outcome == 'incomplete', (
        'a frame refused by a wedged writer must be counted not written, never silently dropped'
    )
    stall_notes = [n for n in fired if n.title == 'File Writer Stalled']
    assert len(stall_notes) == 1, f'expected one fatal stall notification, saw {fired}'

    # Scan 1 ON, then the wedge abort's cleanup darkens; scan 2 never starts.
    assert sub.on_events() == [(LED1, 250.0)], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    _assert_only_lit(sub, LED1)
    assert sub.final_lit() == set(), f'wedge abort left the sample lit\n{sub.render()}'


def test_s12_transient_scan_failure_goes_dark_before_retry(scope, runner, tmp_path, monkeypatch):
    """A refusal from the grab mid-scan propagates to the run loop, which
    classifies it transient and retries a full period later; the failed scan
    died between the step's illuminate and its boundary decision, so only the
    SCAN_IDLE epilogue on the transient branch darkens the sample for that
    wait. Assert the channel goes OFF after the raise and BEFORE the retry's
    ON. Fails without the epilogue: the channel then rides the retry wait
    lit, and the retry's idempotent re-light emits nothing."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    real_capture = scope.imaging._capture_still_impl
    raised = threading.Event()

    def _raise_once_then_real(*args, **kwargs):
        if not raised.is_set():
            raised.set()
            # a stand-in by design: a camera not streaming yet, a refusal
            # that leaves the step and that the run loop retries; an
            # exception that is not the API's own ends the run at once as
            # LumaViewPro's defect
            raise HardwareCommandRefusedError('camera_not_streaming', 'capture_still')
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(scope.imaging, '_capture_still_impl', _raise_once_then_real)

    completed, _ = _run_protocol(
        runner,
        _build_two_scan_protocol([('A1', LED1, {})]),
        tmp_path,
        max_scans=2,
        timeout=60,
    )
    assert completed, f'protocol did not complete in time\n{sub.render()}'
    assert raised.is_set(), 'failure injection never fired'

    # Failed attempt ON -> SCAN_IDLE OFF (the transient-branch epilogue) ->
    # retry ON (a real re-light proving the off landed before the retry) ->
    # scan-boundary OFF -> scan 2 ON -> run-end OFF.
    assert sub.on_events() == [(LED1, 250.0)] * 3, sub.render()
    assert sub.lit_transitions(LED1) == [True, False, True, False, True, False], sub.render()
    _assert_only_lit(sub, LED1)
    assert sub.lit_at_most_one(), f'double illumination\n{sub.render()}'
    assert sub.final_lit() == set(), sub.render()


def test_the_scan_idle_darkening_is_waited_for_before_the_run_goes_on():
    """The run waits for the scan-idle darkening, as for every LED transition.

    The LEDs and the stage run on lanes of their own, so no queue orders the
    off before the run's return move between scans: the run's wait does.
    Most scans already end dark (the scan boundary darkens, waited for); a
    scan that skipped its boundary decision is darkened only here, and an
    unwaited off would let the stage start its return with the sample lit.
    """
    from types import SimpleNamespace

    from _lumascope.modules.protocol_step_runner import ProtocolStepRunner

    lane = SequentialIOExecutor(closed_answer=scope_lane_closed, name='TEST_IO')
    lane.start()
    lane.protocol_start()
    applying, release, returned = threading.Event(), threading.Event(), threading.Event()

    class _Lease:
        # a stand-in by design: the subject is the step runner's wait, and
        # the lease is the collaborator it waits on, held until released
        def apply(self, transition, ctx):
            applying.set()
            release.wait(10.0)

    runner = ProtocolStepRunner(SimpleNamespace(_io_executor=lane, _led_lease=_Lease()))

    def go() -> None:
        runner.apply_led_transition(LedTransition.SCAN_IDLE, LedTransitionCtx())
        returned.set()

    going = threading.Thread(target=go)
    going.start()
    try:
        assert applying.wait(10.0), 'the darkening never reached the LED lane'
        # The one witness of a wait is its not having ended: bounded.
        assert not returned.wait(0.3), 'the run went on before the darkening landed'
    finally:
        release.set()
        going.join(10.0)
        lane.shutdown()
    assert returned.is_set()


# --- Multi-channel illumination: SUPPORTED on the API, deliberately not in the GUI ---
#
# The split is intentional. The GUI lights one channel at a time and that is
# correct behaviour for it. The API deliberately permits several at once: an L2
# caller that wants two channels lit may have them. That is not an accident of
# the implementation -- _led_on_impl writes its own entry and never clears a
# peer, and leds_off / a lease release only mean something if plural-lit is
# reachable -- but until these tests nothing pinned it, so a later stage could
# have removed the capability by "simplifying" the diff or by pushing the GUI's
# mutual exclusion down into the API, and the suite would have stayed green.
#
# The mutual-exclusion the scenarios above assert is a property of protocol and
# AF TRANSITIONS, not of the API surface. Do not generalize it.
#
# These two pin _emit_led_diff over a multi-channel lit set, which every
# transition routes through. The diff iterates a SNAPSHOT of the lit channels
# and clears non-target ones as it goes -- so the loop is mutating the same
# state it is walking, and the snapshot is what makes that safe. Nothing else
# in the suite lights more than one channel at a time, so nothing else would
# notice if that snapshot were lost.


def test_multi_channel_lit_diff_clears_only_non_target_channels(scope):
    """Three channels lit, diff to one: the other two go dark exactly once and
    the survivor is neither offed nor re-asserted."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    for color, illumination_ma in ((LED0, 100.0), (LED1, 250.0), (LED2, 350.0)):
        ill.led_on(channel=color, illumination_ma=illumination_ma)
    assert sub.final_lit() == {LED0, LED1, LED2}, (
        'multi-channel illumination is API-legal; if this fails the premise of '
        f'the test is gone, not the diff\n{sub.render()}'
    )

    ill._emit_led_diff(
        frozenset({(ill.led_address_of(LED2), 350.0)}),
        lease=None,
        block=False,
        member='apply_transition',
    )

    assert sub.final_lit() == {LED2}, sub.render()
    # LED 2 was already at its target current, so the diff must emit nothing for
    # it -- an off/on round trip here would be a visible blink.
    assert sub.lit_transitions(LED2) == [True], sub.render()
    assert sub.lit_transitions(LED0) == [True, False], sub.render()
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.on_events() == [(LED0, 100.0), (LED1, 250.0), (LED2, 350.0)], sub.render()


def test_multi_channel_target_lights_several_and_clears_the_rest(scope):
    """A diff whose target names two channels leaves both lit."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    for color, illumination_ma in ((LED0, 100.0), (LED1, 250.0)):
        ill.led_on(channel=color, illumination_ma=illumination_ma)

    ill._emit_led_diff(
        frozenset({(ill.led_address_of(LED1), 250.0), (ill.led_address_of(LED2), 350.0)}),
        lease=None,
        block=False,
        member='apply_transition',
    )

    assert sub.final_lit() == {LED1, LED2}, sub.render()
    assert sub.lit_transitions(LED0) == [True, False], sub.render()
    assert sub.lit_transitions(LED1) == [True], sub.render()
    assert sub.lit_transitions(LED2) == [True], sub.render()
