# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Liveness arbitration for the LED ownership lease.

A top-level lease is taken under its owner's held activity claim, so "the
holder is stranded" is a provable fact instead of an assumption a contender
has to make. Contention is decided on the resource:

- A holder whose claim is no longer held is reclaimed inside the next
  acquire with the evidence logged.
- A LIVE holder refuses the contender, and the refused operation must refuse
  itself (autofocus aborts its own run) rather than proceed without
  illumination authority.
- The claim is mandatory and must be held at acquire time, so a mis-ordered
  acquire cannot create a window in which a live holder looks dead.
"""

import threading
from unittest.mock import MagicMock

import pytest

from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.run_outcome import EndingLatch

from tests.af_drives import park_z
from tests.protocol_drives import held_run_claim
from tests.scope_fakes import (
    bind_settings_like_a_session,
    build_scope,
    channel_reading,
    home_sim_scope,
)
from tests.objective_records import objective
from tests.stock_channels import LED0, LED1


@pytest.fixture
def scope():
    s = build_scope(simulate=True)
    # Autofocus saves and restores the camera, whose snapshot carries the
    # stored image mode and region: the scope reads a session's settings.
    bind_settings_like_a_session(s)
    s._led_driver.set_timing_mode('fast')
    s._motion_driver.set_timing_mode('fast')
    s._camera_driver.set_timing_mode('fast')
    yield s


def _af_runner(scope):
    """Real AutofocusRunner on the real simulated scope; the focus loop is
    stubbed out because these tests only exercise the lease-refusal path,
    which must abort before any focus iteration runs."""
    from _lumascope.modules.autofocus_runner import AutofocusRunner

    home_sim_scope(scope)
    park_z(scope, 5000.0)
    r = AutofocusRunner(
        scope=scope,
    )
    scope.objective_helper = MagicMock()
    scope.objective_helper.get_objective_info.return_value = objective(
        autofocus_half_range_um=50.0, max_autofocus_step_um=10.0, min_autofocus_step_um=5.0
    )
    return r


# ---------------------------------------------------------------------------
# The contract is unmissable: the claim is required and must be held.
# ---------------------------------------------------------------------------


def test_acquire_without_alive_probe_raises_type_error(scope):
    with pytest.raises(TypeError):
        scope.illumination.acquire_led_lease('x')
    assert scope.illumination.led_lease_purpose is None


def test_acquire_under_a_released_claim_raises_value_error(scope):
    # The claim must still be held at acquire time: a lease taken under a
    # released claim would look stranded (and reclaimable) from the moment
    # it was acquired.
    released = held_run_claim()
    released.release()
    with pytest.raises(ValueError):
        scope.illumination.acquire_led_lease('x', claim=released)
    assert scope.illumination.led_lease_purpose is None


# ---------------------------------------------------------------------------
# Thread identity is NOT liveness evidence: leases are acquired on caller
# threads (UI, scripts) while the work runs on persistent workers, so a dead
# acquiring thread must neither strand a live holder nor be needed to
# reclaim a dead one -- the claim is the sole evidence either way.
# ---------------------------------------------------------------------------


def test_dead_acquiring_thread_does_not_strand_a_live_holder(scope):
    ill = scope.illumination
    holder: dict = {}

    def _acquire_on_worker():
        holder['lease'] = ill.acquire_led_lease('worker', claim=held_run_claim())

    t = threading.Thread(target=_acquire_on_worker)
    t.start()
    t.join()
    lease = holder['lease']
    assert lease is not None and lease.held

    # A holder whose claim is still held is LIVE even though its acquiring
    # thread died -- the contender must not be handed a reclaim.
    with pytest.raises(RuntimeError, match='two live activities'):
        ill.acquire_led_lease('next', claim=held_run_claim())
    assert ill.led_lease_purpose == 'worker'
    assert lease.held
    lease.release(leave_on=False)


# ---------------------------------------------------------------------------
# Refused autofocus refuses itself: no sweep without illumination authority.
# ---------------------------------------------------------------------------


def test_refused_af_acquire_aborts_the_af_run(scope, monkeypatch, centre_posts):
    """Autofocus that cannot take the LED lease from a LIVE holder must abort
    its own run: AutofocusAborted raised, no focus sweep, no Z walk, camera
    state restored, in-progress flags cleared, nothing posted -- and the
    live holder's lease and lit channel are untouched."""
    from _lumascope.modules.exceptions import AutofocusAborted, RefusalCause
    from _lumascope.modules.notification_center import OutcomeKind, outcome_of

    ill = scope.illumination
    # AF is handed the lease of a run that already ended; the live holder
    # took the LEDs after it, so AF's child acquire is refused.
    ended_run = ill.acquire_led_lease('protocol', claim=held_run_claim())
    ended_run.release(leave_on=False)
    holder = ill.acquire_led_lease('protocol', claim=held_run_claim())
    assert holder is not None
    ill._led_on_impl(ill.led_address_of(LED0), 120.0, member='led_on', _lease=holder)

    runner = _af_runner(scope)
    iterations = []
    runner._iterate = lambda: iterations.append(1)

    # Every Z target the board is sent, from any member.
    moves = []
    driver = scope._motion_driver
    real_write = driver.move_abs_pos

    def _recording_write(axis, pos):
        moves.append((axis, pos))
        return real_write(axis, pos)

    monkeypatch.setattr(driver, 'move_abs_pos', _recording_write)

    pre_z = scope.motion.get_current_position('Z')
    pre_gain = scope.camera.read_gain_db()
    pre_exposure = scope.camera.read_exposure_ms()

    with pytest.raises(AutofocusAborted) as aborted:
        runner.run(
            objective_id='objective-under-test',
            center_um=scope.motion.get_current_position('Z'),
            from_the_floor=False,
            abort_event=threading.Event(),
            led_color=LED1,
            led_illumination=250.0,
            run_ending=EndingLatch(),
            led_lease=ended_run,
        )

    # Its run had ended: recorded, never shown.
    outcome = outcome_of(aborted.value)
    assert (outcome.kind, outcome.cause, outcome.reason) == (
        OutcomeKind.QUIET,
        RefusalCause.STATE,
        'sweep_run_ended',
    )
    assert iterations == [], 'no focus iteration may run without the LED lease'
    z_targets = [pos for axis, pos in moves if axis == 'Z']
    assert all(abs(pos - pre_z) < 1e-6 for pos in z_targets), (
        f'the stage must not walk the AF z range on a refused run; Z moves: {z_targets}'
    )
    assert scope.camera.read_gain_db() == pre_gain, 'camera gain must be restored'
    assert scope.camera.read_exposure_ms() == pre_exposure, 'camera exposure must be restored'
    assert scope.imaging.is_focusing is False
    assert not runner.in_progress(), 'the in-progress flag must clear on the refused run'
    # The lease is refused only once the run that handed it over has ended,
    # so this autofocus belongs to no live run: it stops as an abort and
    # tells no one. The run's own end is the report; a post here told a
    # person who had pressed Stop that "another operation" held the LEDs.
    assert [n.title for n in centre_posts if n.category == 'Autofocus'] == [], (
        'an autofocus whose run had ended posted to the user'
    )
    # The live holder is undisturbed: lease held, channel still lit, and the
    # AF channel was never lit.
    assert holder.held
    assert ill.led_lease_purpose == 'protocol'
    assert channel_reading(ill, LED0).state is LedState.LIT, (
        "the holder's lit channel must survive the refused AF"
    )
    assert channel_reading(ill, LED1).state is LedState.DARK, (
        'the refused AF must not light its channel'
    )
    holder.release(leave_on=False)


def test_af_under_a_live_run_whose_leds_another_holds_is_refused_and_says_so(scope, centre_posts):
    """The run is live, but a lease left on top of its own holds the LEDs.

    Not an abort the run's end reports: the run goes on and captures at its
    fallback Z, so the refusal is the only word of it, reported once by the
    autofocus worker under its own title.
    """
    from _lumascope.modules.exceptions import AutofocusAborted, RefusalCause
    from _lumascope.modules.notification_center import OutcomeKind, outcome_of

    ill = scope.illumination
    run = ill.acquire_led_lease('protocol', claim=held_run_claim())
    on_top = run.acquire_child('autofocus')
    assert on_top is not None
    runner = _af_runner(scope)
    iterations = []
    runner._iterate = lambda: iterations.append(1)

    try:
        with pytest.raises(AutofocusAborted) as refused:
            runner.run(
                objective_id='objective-under-test',
                center_um=scope.motion.get_current_position('Z'),
                from_the_floor=False,
                abort_event=threading.Event(),
                led_color=LED1,
                led_illumination=250.0,
                run_ending=EndingLatch(),
                led_lease=run,
            )
    finally:
        run.release(leave_on=False)

    outcome = outcome_of(refused.value)
    assert (outcome.kind, outcome.cause, outcome.reason) == (
        OutcomeKind.REFUSAL,
        RefusalCause.STATE,
        'leds_held',
    )
    assert iterations == [], 'no focus iteration may run without the LED lease'
    assert [n.title for n in centre_posts if n.category == 'Autofocus'] == [outcome.title]
