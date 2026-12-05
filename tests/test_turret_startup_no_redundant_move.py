# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression: homing seeds the turret position cache so a redundant
select-position-1 at startup does not bounce Z.

Bug
---
The firmware homes the turret to position 1 (home() homes Z -> T -> X/Y, and
home(target='T') homes T), but Lumascope.motion never seeded _last_turret_position --
it stayed None. The existing idempotent skip in move_turret() ("if
_last_turret_position == position: return") therefore could not fire, so the
startup select-position-1 ran a full Z-retract -> rotate -> Z-restore even
though the turret was already at 1.

Fix
---
home() (when T is present) and home(target='T') seed _last_turret_position = 1 on
success, so a following move_turret(1) is a no-op.
"""

from tests.scope_fakes import bind_settings_like_a_session, build_scope


def test_home_seeds_turret_position_one():
    scope = build_scope(simulate=True)
    bind_settings_like_a_session(scope)
    assert scope.capabilities.has_turret, 'simulated scope is expected to have a turret'
    scope.motion.home()
    assert scope.motion._last_turret_position == 1


def test_thome_seeds_turret_position_one():
    scope = build_scope(simulate=True)
    bind_settings_like_a_session(scope)
    assert scope.capabilities.has_turret
    # Homed and turned away from slot 1 first: a turret home is refused
    # while any axis is unhomed, and a home leaves the turret at slot 1.
    scope.motion.home()
    scope.motion.move_turret(2)
    scope.motion.home(target='T')
    assert scope.motion._last_turret_position == 1


def test_tmove_to_one_after_home_is_noop():
    """move_turret(1) right after homing must skip the move (and its Z bounce)."""
    scope = build_scope(simulate=True)
    bind_settings_like_a_session(scope)
    assert scope.capabilities.has_turret
    scope.motion.home()
    # Every target the board is sent: the Z park, the turn, the restore.
    moves = []
    driver = scope._motion_driver
    original = driver.move_abs_pos
    driver.move_abs_pos = lambda *a, **k: moves.append((a, k))
    try:
        scope.motion.move_turret(1)
        assert moves == [], f'move_turret(1) after home should be a no-op; issued moves: {moves}'
        scope.motion.move_turret(2)
    finally:
        driver.move_abs_pos = original
    assert moves, 'the spy sees a turret change that does move'
