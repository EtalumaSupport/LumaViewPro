#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Refusals, one of each cause, on the simulator.

Everything the API refuses or fails at is an exception under
``LumascopeError`` carrying a ``reason`` to branch on, and a refusal a
``cause``: whether the same request could succeed later. This provokes one
refusal of each cause -- a move before the scope is homed (the state), a move
past the stage's travel (the request), and a still after the simulator has
pulled the camera's cable (nothing until a restart) -- and prints each.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/refusals_and_faults.py

The same refusals over REST are ``refusals_and_faults.sh``.
"""

from lumascope import LumascopeError, ScopeSession


def refused(attempt):
    """The refusal ``attempt`` raises, printed; it is expected to raise one."""
    try:
        attempt()
    except LumascopeError as refusal:
        print(f'{refusal.reason} ({refusal.cause}): {refusal}')
        return refusal
    raise AssertionError('the attempt was not refused')


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        scope = session.scope

        # The scope's state: until it is homed its position is unknown, so
        # a move is refused rather than driven blind. Retry once it is homed.
        before_home = refused(lambda: scope.motion.move_z(4000.0))
        session.startup_motion()

        # The request: no state of the scope lets this move succeed.
        past_travel = refused(lambda: scope.motion.move_z(1_000_000.0))

        # A fault the simulator injects through the same driver path a real
        # one takes, on every tier: the camera's cable pulled. What needs the
        # camera is refused until the application restarts.
        scope.simulation.remove_camera()
        print(f'Not connected: {[part.value for part in scope.unconnected_parts]}')
        session.show_channel('BF')
        session.light_shown_channel(True)
        no_camera = refused(
            lambda: session.manual_capture.start_save_still(
                bullseye=False, crosshairs=False
            ).result(timeout=30)
        )
        session.light_shown_channel(False)
        return before_home, past_travel, no_camera
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
