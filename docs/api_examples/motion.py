#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Moving the focus, the stage and the turret, on the simulator.

Brings a session up and runs the startup motion, reads Z's travel and
moves Z within it, moves X and Y in stage micrometers and then over a
well on the plate, starts a move and stops it, and, on a scope with a
turret, turns it to slot 2. Prints where each move left the scope.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/motion.py

The same moves over REST are ``motion.sh``.
"""

from lumascope import MoveStoppedError, ScopeSession


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        # The startup motion: every axis homed, then the turret. A move
        # before it is refused, because the position is unknown.
        session.run_startup_motion()
        scope = session.scope
        motion = scope.motion

        # Each axis's travel, in um. A move outside it is refused before
        # anything drives (PositionOutOfRangeError).
        z_travel = motion.axis_limits('Z')
        print(f'Z travels {z_travel.min_um} to {z_travel.max_um} um')
        # A move returns once it has ended; Z approaches its target from
        # below, so the backlash is taken the same way every time.
        motion.move_z(4000.0)
        print(f'Z at {motion.axis_positions["Z"].position_um} um')

        stop_ended = None
        if scope.capabilities.has_xy_stage:
            # X and Y in stage um, as one request; then on the plate, by well.
            motion.move_xy(x_um=60000.0, y_um=40000.0)
            motion.move_to_well('B2')
            print(f'Over B2: {session.plate_position}')
            # A started move returns its Operation at once. Its stop()
            # halts every axis where it is; a move that had already
            # arrived is not moved again.
            moving = motion.start_move_xy(x_um=10000.0, y_um=10000.0)
            moving.stop()
            try:
                moving.result(timeout=30)
                stop_ended = 'arrived'
            except MoveStoppedError as stopped:
                stop_ended = stopped.reason
            print(f'The stopped move ended: {stop_ended}')

        turret = None
        if scope.capabilities.has_turret:
            # The turret moves by slot: Z lowered, the turret turned, Z put back.
            motion.move_turret(2)
            turret = motion.turret_status
            print(f'Turret: {turret}')
        return z_travel, motion.axis_positions, stop_ended, turret
    finally:
        # Finishes what the session is doing, then turns the LEDs off,
        # stops motion and disconnects.
        session.shutdown()


if __name__ == '__main__':
    main()
