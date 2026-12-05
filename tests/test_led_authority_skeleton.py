# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Unit tests for the LED State Authority skeleton (target_leds + apply).

These pin the decision function and the diff-and-emit behavior that the LED
authority is built on, in isolation -- before any decider is migrated onto it.
target_leds is a pure function of (transition, ctx), so most cases need no
hardware. apply drives a real Lumascope(simulate=True) and asserts the LED
command substream a driver listener records, exactly as the end-to-end lifecycle
test does (test_led_lifecycle_sequence.py); the difference is that this test
calls the authority methods directly rather than through a protocol run.

The authority's guarantee under test: apply diffs the target against the cached
LED state -- the single source of truth -- and emits only what changed, so
re-applying an already-correct target produces no off-then-on blink and a switch
never leaves two channels lit at once.
"""

from __future__ import annotations

import threading

import pytest

from _lumascope.modules.lumascope_api.illumination import LedState

from _lumascope.modules.exceptions import HardwareCommandRefusedError
from tests.protocol_drives import held_run_claim
from _lumascope.modules.lumascope_api.illumination import (
    LedEndPolicy,
    LedReading,
    LedTransition,
    LedTransitionCtx,
)
from tests.scope_fakes import build_scope, channel_reading
from tests.stock_channels import LED0, LED1, LED2


class LedSubstream:
    """Thread-safe recorder of the LED-only command substream.

    Records (layer name, lit, mA) for every LED reading the listener is told,
    in order; an address the identity names no layer for is recorded as None.
    Mirrors the recorder in test_led_lifecycle_sequence.py.
    """

    def __init__(self) -> None:
        self._events: list[tuple] = []
        self._lock = threading.Lock()

    def __call__(self, reading) -> None:
        with self._lock:
            self._events.append(
                (reading.channel, reading.state is LedState.LIT, reading.illumination_ma)
            )

    @property
    def events(self) -> list[tuple]:
        with self._lock:
            return list(self._events)

    def on_events(self) -> list[tuple]:
        return [(c, m) for c, e, m in self.events if e]

    def transitions(self, color: str) -> list[bool]:
        out: list[bool] = []
        for c, e, _m in self.events:
            if c != color:
                continue
            if not out or out[-1] != e:
                out.append(e)
        return out

    def lit_transitions(self, color: str) -> list[bool]:
        trans = self.transitions(color)
        while trans and trans[0] is False:
            trans.pop(0)
        return trans

    def final_lit(self) -> set:
        lit: set[str] = set()
        for c, e, _m in self.events:
            if e:
                lit.add(c)
            else:
                lit.discard(c)
        return lit

    def lit_at_most_one(self) -> bool:
        """Replay the stream; True iff at most one color is ever lit at any
        intermediate point. final_lit() only checks the end-state and so cannot
        catch a transient double-illumination -- this enforces the
        mutual-exclusion invariant at every step (a switch that lights the new
        channel before extinguishing the old would fail here but pass final_lit).
        """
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
        lines = [f'  {"ON " if e else "OFF"} {c!s:<6} mA={m}' for c, e, m in self.events]
        return '\n'.join(lines) if lines else '  (no LED events)'


@pytest.fixture
def scope():
    s = build_scope(simulate=True)
    s._led_driver.set_timing_mode('fast')
    yield s
    s.disconnect()


def _ch(scope, color: str) -> int:
    return scope.illumination.led_address_of(color)


def _ctx(scope, color: str, illumination_ma: float, **kwargs) -> LedTransitionCtx:
    """Build a ctx for a single primary channel, plus any overrides."""
    return LedTransitionCtx(
        led_address=_ch(scope, color), illumination_ma=illumination_ma, **kwargs
    )


# ---------------------------------------------------------------------------
# target_leds -- the pure decision function. No hardware: a channel int and an
# mA are the only inputs, so these assert the policy directly.
# ---------------------------------------------------------------------------

GREEN_CH, GREEN_MA = 1, 250.0
RED_CH, RED_MA = 0, 350.0
BLUE_CH, BLUE_MA = 2, 120.0

SNAPSHOT = frozenset({(BLUE_CH, BLUE_MA)})


def _td(transition, **ctx_kwargs) -> frozenset:
    """Call the pure decision function (a staticmethod -- no instance needed)."""
    from _lumascope.modules.lumascope_api.illumination import LedLease

    return LedLease.target_leds(transition, LedTransitionCtx(**ctx_kwargs))


def test_target_step_light_is_exclusive_primary():
    assert _td(
        LedTransition.STEP_LIGHT, led_address=GREEN_CH, illumination_ma=GREEN_MA
    ) == frozenset({(GREEN_CH, GREEN_MA)})


def test_target_af_enter_off_when_no_color():
    assert _td(LedTransition.AF_ENTER, led_address=None, illumination_ma=None) == frozenset()
    assert _td(LedTransition.AF_ENTER, led_address=GREEN_CH, illumination_ma=GREEN_MA) == frozenset(
        {(GREEN_CH, GREEN_MA)}
    )


def test_target_af_to_capture_holds_or_restores():
    # keep_led_on: hold the AF channel for the capture.
    assert _td(
        LedTransition.AF_TO_CAPTURE,
        led_address=GREEN_CH,
        illumination_ma=GREEN_MA,
        keep_led_on=True,
    ) == frozenset({(GREEN_CH, GREEN_MA)})
    # interactive AF: restore the pre-AF snapshot instead.
    assert (
        _td(
            LedTransition.AF_TO_CAPTURE,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            keep_led_on=False,
            snapshot_lit=SNAPSHOT,
        )
        == SNAPSHOT
    )


def test_target_step_boundary_zstack_always_holds():
    # Unconditional hold within a z-stack group, regardless of the across-move flag.
    assert _td(
        LedTransition.STEP_BOUNDARY,
        led_address=GREEN_CH,
        illumination_ma=GREEN_MA,
        same_zstack_group=True,
        keep_led_across_moves=False,
    ) == frozenset({(GREEN_CH, GREEN_MA)})


def test_target_step_boundary_across_move_is_opt_in():
    base = {'led_address': GREEN_CH, 'illumination_ma': GREEN_MA, 'same_color': True}
    # Default (opt-in OFF): extinguish on the stage move (photobleaching-safe).
    assert _td(LedTransition.STEP_BOUNDARY, **base, keep_led_across_moves=False) == frozenset()
    # Opt-in ON + same color: hold across the move.
    assert _td(LedTransition.STEP_BOUNDARY, **base, keep_led_across_moves=True) == frozenset(
        {(GREEN_CH, GREEN_MA)}
    )
    # Opt-in ON but a color switch: still extinguish (the hold is same-color only).
    assert (
        _td(
            LedTransition.STEP_BOUNDARY,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            same_color=False,
            keep_led_across_moves=True,
        )
        == frozenset()
    )


def test_target_step_boundary_scan_boundary_forces_off():
    # A scan boundary goes dark even when the hold flags would otherwise hold
    # (z-stack or same-color opt-in): the sample must not stay lit between scans.
    assert (
        _td(
            LedTransition.STEP_BOUNDARY,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            same_zstack_group=True,
            same_color=True,
            keep_led_across_moves=True,
            is_scan_boundary=True,
        )
        == frozenset()
    )


def test_target_step_boundary_run_end_boundary_holds_relit_channel():
    # Final step of the run: hold this channel iff the run-end target re-lights
    # it. The hold derives from the run-end target (end_policy + snapshot_lit),
    # not a separate flag -- so the boundary and the cleanup cannot disagree.
    assert _td(
        LedTransition.STEP_BOUNDARY,
        led_address=GREEN_CH,
        illumination_ma=GREEN_MA,
        is_run_end_boundary=True,
        end_policy=LedEndPolicy.RETURN_TO_ORIGINAL,
        snapshot_lit=frozenset({(GREEN_CH, GREEN_MA)}),
    ) == frozenset({(GREEN_CH, GREEN_MA)})
    # Run-end policy OFF lets the final-step channel go dark.
    assert (
        _td(
            LedTransition.STEP_BOUNDARY,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            is_run_end_boundary=True,
            end_policy=LedEndPolicy.OFF,
        )
        == frozenset()
    )
    # Restore policy whose snapshot does NOT include this channel: go dark
    # (run-end will not re-light it, so there is nothing to hold for).
    assert (
        _td(
            LedTransition.STEP_BOUNDARY,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            is_run_end_boundary=True,
            end_policy=LedEndPolicy.RETURN_TO_ORIGINAL,
            snapshot_lit=frozenset({(RED_CH, RED_MA)}),
        )
        == frozenset()
    )
    # A scan boundary still wins (dark beats hold for safety).
    assert (
        _td(
            LedTransition.STEP_BOUNDARY,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            is_run_end_boundary=True,
            end_policy=LedEndPolicy.RETURN_TO_ORIGINAL,
            snapshot_lit=frozenset({(GREEN_CH, GREEN_MA)}),
            is_scan_boundary=True,
        )
        == frozenset()
    )


def test_target_run_end_policy():
    assert _td(LedTransition.RUN_END, end_policy=LedEndPolicy.OFF) == frozenset()
    assert (
        _td(
            LedTransition.RUN_END,
            end_policy=LedEndPolicy.RETURN_TO_ORIGINAL,
            snapshot_lit=SNAPSHOT,
        )
        == SNAPSHOT
    )


def _lit(address: int, name: str | None, illumination_ma: float) -> LedReading:
    return LedReading(address, name, LedState.LIT, illumination_ma)


def _dark(address: int, name: str | None) -> LedReading:
    return LedReading(address, name, LedState.DARK, None)


UNNAMED_CH = 7


def test_resolve_end_state_shared_builder():
    from _lumascope.modules.lumascope_api.illumination import resolve_end_state

    # OFF policy: no snapshot walk, empty target.
    lit_green = (_lit(GREEN_CH, LED1, GREEN_MA),)
    assert resolve_end_state(LedEndPolicy.OFF, lit_green) == frozenset()
    # Restore policy: every lit address makes the snapshot, named or not; a
    # dark one does not.
    snapshot = resolve_end_state(
        LedEndPolicy.RETURN_TO_ORIGINAL,
        (
            _lit(GREEN_CH, LED1, GREEN_MA),
            _dark(BLUE_CH, LED0),
            _lit(UNNAMED_CH, None, 99.0),
        ),
    )
    assert snapshot == frozenset({(GREEN_CH, GREEN_MA), (UNNAMED_CH, 99.0)})


def test_lit_pairs_shared_helper_snapshot_and_restore_agree():
    # The snapshot (pre-run) and the run-end restore must define "which addresses
    # count as lit" from one place, so a tightened criterion cannot leave the
    # restore re-lighting an address the snapshot treated as dark. Both route
    # through _lit_address_pairs; only the drop-nonpositive filter differs.
    from _lumascope.modules.lumascope_api.illumination import (
        _lit_address_pairs,
        resolve_end_state,
        snapshot_lit_pairs,
    )

    # Representative mix: a lit address, a zero-current lit address, a dark
    # address, and a lit address the identity names no layer for.
    readings = (
        _lit(GREEN_CH, LED1, GREEN_MA),
        _lit(BLUE_CH, LED0, 0.0),
        _dark(RED_CH, LED2),
        _lit(UNNAMED_CH, None, 99.0),
    )

    # drop_nonpositive=True (the snapshot path): the zero-current BLUE_CH address
    # is treated as dark and dropped; a dark address never counts; an unnamed
    # lit address counts by its address.
    snap = snapshot_lit_pairs(readings)
    assert snap == frozenset({(GREEN_CH, GREEN_MA), (UNNAMED_CH, 99.0)})
    assert snap == _lit_address_pairs(readings, drop_nonpositive=True)

    # drop_nonpositive=False (the restore path): every lit address is taken
    # verbatim, so the zero-current BLUE_CH address is restored as-is.
    restore = resolve_end_state(LedEndPolicy.RETURN_TO_ORIGINAL, readings)
    assert restore == frozenset({(GREEN_CH, GREEN_MA), (BLUE_CH, 0.0), (UNNAMED_CH, 99.0)})
    assert restore == _lit_address_pairs(readings, drop_nonpositive=False)

    # When every lit address carries a positive current both sites agree
    # exactly -- the common case where snapshot and restore must not disagree.
    lit_only = (_lit(GREEN_CH, LED1, GREEN_MA), _lit(BLUE_CH, LED0, BLUE_MA))
    both = frozenset({(GREEN_CH, GREEN_MA), (BLUE_CH, BLUE_MA)})
    assert snapshot_lit_pairs(lit_only) == both
    assert resolve_end_state(LedEndPolicy.RETURN_TO_ORIGINAL, lit_only) == both

    # No LED board (None readings) is nothing lit.
    assert snapshot_lit_pairs(None) == frozenset()


def test_target_manual_step_preview_gate():
    assert _td(
        LedTransition.MANUAL_STEP, led_address=GREEN_CH, illumination_ma=GREEN_MA, preview_on=True
    ) == frozenset({(GREEN_CH, GREEN_MA)})
    assert (
        _td(
            LedTransition.MANUAL_STEP,
            led_address=GREEN_CH,
            illumination_ma=GREEN_MA,
            preview_on=False,
        )
        == frozenset()
    )


def test_target_unknown_transition_raises():
    from _lumascope.modules.lumascope_api.illumination import LedLease

    with pytest.raises((ValueError, TypeError)):
        LedLease.target_leds('not-a-transition', LedTransitionCtx())


# ---------------------------------------------------------------------------
# apply -- diff-and-emit against a real driver. The lease owns the LEDs; apply
# drives them through the proven led_on / led_off primitives.
# ---------------------------------------------------------------------------


def test_apply_step_light_lights_exclusively_and_holds_idempotently(scope):
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())

    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    assert channel_reading(ill, LED1).state is LedState.LIT
    assert sub.on_events() == [(LED1, GREEN_MA)], sub.render()

    # Re-apply the identical target: idempotent, no off-then-on blink.
    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    assert sub.lit_transitions(LED1) == [True], sub.render()
    assert sub.on_events() == [(LED1, GREEN_MA)], sub.render()

    # Switch channel: LED1 off, LED2 on, never two lit at once.
    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED2, RED_MA))
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.lit_transitions(LED2) == [True], sub.render()
    assert sub.final_lit() == {LED2}, sub.render()
    assert sub.lit_at_most_one(), f'double illumination during switch\n{sub.render()}'

    lease.release(leave_on=False)


def test_apply_step_boundary_hold_vs_off(scope):
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())

    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    # z-stack boundary: held, zero new commands.
    lease.apply(
        LedTransition.STEP_BOUNDARY,
        _ctx(scope, LED1, GREEN_MA, same_zstack_group=True),
    )
    assert sub.lit_transitions(LED1) == [True], sub.render()
    assert channel_reading(ill, LED1).state is LedState.LIT

    # Plain boundary, opt-in off: extinguish.
    lease.apply(
        LedTransition.STEP_BOUNDARY,
        _ctx(scope, LED1, GREEN_MA, same_color=True, keep_led_across_moves=False),
    )
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert channel_reading(ill, LED1).state is LedState.DARK

    lease.release(leave_on=False)


def test_apply_run_end_off_leaves_all_dark(scope):
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())

    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    lease.apply(LedTransition.RUN_END, LedTransitionCtx(end_policy=LedEndPolicy.OFF))
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.final_lit() == set(), sub.render()

    lease.release(leave_on=False)


def test_apply_run_end_return_to_original_relights_snapshot(scope):
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())

    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    snap = frozenset({(_ch(scope, LED0), BLUE_MA)})
    lease.apply(
        LedTransition.RUN_END,
        LedTransitionCtx(end_policy=LedEndPolicy.RETURN_TO_ORIGINAL, snapshot_lit=snap),
    )
    # The run's LED1 is off before the snapshot's LED0 is restored -- never two lit.
    assert sub.lit_transitions(LED1) == [True, False], sub.render()
    assert sub.lit_transitions(LED0) == [True], sub.render()
    assert sub.final_lit() == {LED0}, sub.render()
    assert sub.lit_at_most_one(), f'double illumination during restore\n{sub.render()}'

    lease.release(leave_on=False)


def test_apply_on_released_lease_is_a_noop(scope):
    """A transition on an already-released lease drives no LED. A queued apply
    can outlive its run; acting then would light or off a channel out of turn
    (worse, a new run may hold a lease of the same purpose)."""
    ill = scope.illumination
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
    lease.release(leave_on=False)

    sub = LedSubstream()
    ill.add_led_listener(sub)
    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED2, RED_MA))
    assert sub.events == [], sub.render()
    assert channel_reading(ill, LED2).state is LedState.DARK


def test_apply_reclaims_top_from_orphaned_child(scope):
    """A held parent's apply reclaims authority from an orphaned child lease.

    Autofocus runs inside a protocol step as a child lease. If an AF run wedges
    and never releases, its child sits atop the lease stack. The protocol's
    RUN_END must still drive the LEDs dark: a held parent is authoritative over
    a child that failed to release in order. Without the reclaim, every RUN_END
    write is checked against the stack top (the orphaned child), silently
    refused, and the LEDs are left lit after the run -- the exact end-of-run
    sample-safety failure cleanup exists to prevent.
    """
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    protocol = ill.acquire_led_lease('protocol', claim=held_run_claim())
    protocol.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))

    # Autofocus takes a child and lights its own channel, then never releases
    # (a wedged AF run) -- the child is left as the active top-of-stack holder.
    child = protocol.acquire_child('autofocus')
    child.apply(LedTransition.AF_ENTER, _ctx(scope, LED2, RED_MA))
    assert ill.led_lease_purpose == 'autofocus'

    # The protocol parent ends the run. It reclaims the top from the orphaned
    # child, so the off-everything diff is permitted and actually lands.
    protocol.apply(LedTransition.RUN_END, LedTransitionCtx(end_policy=LedEndPolicy.OFF))
    assert ill.led_lease_purpose == 'protocol'
    assert sub.final_lit() == set(), sub.render()
    assert channel_reading(ill, LED2).state is LedState.DARK
    assert channel_reading(ill, LED1).state is LedState.DARK

    protocol.release(leave_on=False)


# ---------------------------------------------------------------------------
# apply_transition -- the lease-free entry point for unleased live-UI writers
# (manual-nav preview). Same decision (target_leds) and same diff (_emit_led_diff)
# as the leased path, but no lease is held: live-UI LED control is open season.
# ---------------------------------------------------------------------------


def test_apply_transition_manual_preview_lights_holds_and_switches(scope):
    """Unleased manual-nav preview lights the step channel exclusively, holds a
    same-color re-navigation with zero commands, and switches exclusively."""
    ill = scope.illumination
    sub = LedSubstream()
    ill.add_led_listener(sub)

    ill.apply_transition(LedTransition.MANUAL_STEP, _ctx(scope, LED1, GREEN_MA, preview_on=True))
    assert channel_reading(ill, LED1).state is LedState.LIT
    assert sub.on_events() == [(LED1, GREEN_MA)], sub.render()

    # Re-navigate to the same color: idempotent hold, no off-then-on blink.
    ill.apply_transition(LedTransition.MANUAL_STEP, _ctx(scope, LED1, GREEN_MA, preview_on=True))
    assert sub.lit_transitions(LED1) == [True], sub.render()

    # Switch channel: LED1 off, LED2 on, never two lit at once.
    ill.apply_transition(LedTransition.MANUAL_STEP, _ctx(scope, LED2, RED_MA, preview_on=True))
    assert sub.final_lit() == {LED2}, sub.render()
    assert sub.lit_at_most_one(), f'double illumination during preview switch\n{sub.render()}'


def test_apply_transition_refused_while_leased(scope):
    """A live-UI write must not cut into a run. While a lease is held, the
    unleased apply_transition is refused whole and emits nothing."""
    ill = scope.illumination
    lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
    lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))

    sub = LedSubstream()
    ill.add_led_listener(sub)
    # An unleased manual-nav preview arrives mid-run: refused, no LED touched.
    with pytest.raises(HardwareCommandRefusedError) as refused:
        ill.apply_transition(LedTransition.MANUAL_STEP, _ctx(scope, LED2, RED_MA, preview_on=True))
    assert refused.value.reason == 'exclusive_activity_running'
    assert sub.events == [], sub.render()
    assert channel_reading(ill, LED1).state is LedState.LIT, (
        'run channel disturbed by a refused UI write'
    )
    assert channel_reading(ill, LED2).state is LedState.DARK

    lease.release(leave_on=False)


# ---------------------------------------------------------------------------
# Confirm-on illuminate: the illuminate-before-acquire transitions (STEP_LIGHT
# before a grab, AF_ENTER before a focus scan) must wait for the board to report
# the channel on, or the frame captures dark / the focus metric reads an unlit
# field. The block is a property of the transition, not a flag the caller passes.
# ---------------------------------------------------------------------------


def test_confirm_on_transitions_block_others_do_not(scope):
    """STEP_LIGHT and AF_ENTER confirm their illuminate (block=True reaches the
    driver); the MANUAL_STEP preview does not block (no acquire waits on it)."""
    ill = scope.illumination
    blocks = []
    # Spy on the private body, not the public name: the authority emits its
    # diff straight to _led_on_impl so an internal write never re-enters
    # dispatch. A spy on led_on would see nothing and read as "never lit".
    real_led_on = ill._led_on_impl

    def _spy(*args, **kwargs):
        blocks.append(kwargs.get('block', False))
        return real_led_on(*args, **kwargs)

    ill._led_on_impl = _spy
    try:
        lease = ill.acquire_led_lease('protocol', claim=held_run_claim())
        lease.apply(LedTransition.STEP_LIGHT, _ctx(scope, LED1, GREEN_MA))
        assert blocks == [True], f'STEP_LIGHT must block its on-command: {blocks}'

        blocks.clear()
        lease.apply(LedTransition.AF_ENTER, _ctx(scope, LED2, RED_MA))
        assert blocks == [True], f'AF_ENTER must block its on-command: {blocks}'
        lease.release(leave_on=False)

        blocks.clear()
        ill.apply_transition(LedTransition.MANUAL_STEP, _ctx(scope, LED2, RED_MA, preview_on=True))
        assert blocks == [False], f'MANUAL_STEP preview must not block: {blocks}'
    finally:
        ill.led_on = real_led_on
