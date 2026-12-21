#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A first saved still, on the simulator.

Brings a session up from the user's settings, runs the startup motion,
moves over a well if the scope has an XY stage, lights brightfield, and
saves one still the way LumaViewPro's Capture button does. Prints the file
and what its record says.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/first_still.py

It prints something like this (the file's number and path, and the
brightness, vary):

    Saved .../capture/Manual/live_B2_BF_000001.tiff
      channel BF, well B2
      exposure 2.0 ms, gain 1.0 dB
      lit: True
      brightest pixel 52 of 255

The same still over REST is ``first_still.sh``.
"""

from lumascope import ScopeSession


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        # The startup motion: every axis homed, then the turret. A move
        # before it is refused, because the position is unknown.
        session.startup_motion()
        # A new install has not been told which objective is mounted, and a
        # still is refused until it has: the still records its scale. Answer
        # the objective question with the objective in the light path (on
        # the simulator, the one it proposes).
        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        scope = session.scope
        # A scope with an XY stage moves over a well; one with focus alone
        # (an LS820) takes its still where the sample is.
        if scope.capabilities.has_xy_stage:
            scope.motion.move_to_well('B2')

        # The still is named for the shown channel, and the camera holds
        # that channel's stored gain and exposure for its frame. Lighting it
        # lights it at its stored current: brightfield's 5 mA lights the
        # simulator's specimen without clipping, and it saturates from about
        # 25 mA at the shipped exposure.
        session.show_channel('BF')
        session.light_shown_channel(True)
        saved = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
            timeout=30
        )
        session.light_shown_channel(False)

        still = saved[0]
        full_scale = (1 << still.significant_bits) - 1
        print(f'Saved {still.file}')
        print(f'  channel {still.channel}, well {still.well_label}')
        print(f'  exposure {still.record.exposure_ms} ms, gain {still.record.gain_db} dB')
        print(f'  lit: {still.record.dark is False}')
        print(f'  brightest pixel {still.statistics.maximum} of {full_scale}')
        return still
    finally:
        # Finishes what the session is doing, then turns the LEDs off,
        # stops motion and disconnects.
        session.shutdown()


if __name__ == '__main__':
    main()
