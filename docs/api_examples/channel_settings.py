#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Channels, each with its own current, exposure and gain, on the simulator.

A channel's current, exposure and gain are its settings, written together
by ``set_channel_settings``: they reach the camera when the channel is shown, and a
still of the channel is taken with them. This saves a still of brightfield
and of a fluorescence channel that way, then one still after writing the
camera directly, which the still's record tells apart. Prints what each
record says.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/channel_settings.py

The same stills over REST are ``channel_settings.sh``.
"""

from lumascope import ScopeSession

# Each channel's current (mA), exposure (ms) and gain (dB): each lights the
# simulator's specimen without clipping.
CHANNELS = {
    'BF': (5, 2.0, 1.0),
    'Ex488': (300, 100.0, 10.0),
}

# A raw camera write: the camera runs these until a channel is shown again.
RAW_EXPOSURE_MS = 1.5
RAW_GAIN_DB = 3.0


def report(still):
    record = still.record
    print(f'Saved {still.file.name}')
    print(f'  channel {still.channel}, camera held {record.held_channel}')
    print(f'  {record.exposure_ms} ms, {record.gain_db} dB')
    print(f'  current of each LED lit, by address: {dict(record.illumination_by_address_ma)} mA')
    print(f'  brightest pixel {still.statistics.maximum}')


def main():
    # No settings_file is passed, so these writes are not saved to the
    # user's configuration.
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        session.startup_motion()
        # A new install has not been told which objective is mounted, and a
        # saved still and a run are refused until it has. Answer with the
        # objective in the light path (on the simulator, the one it proposes).
        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        scope = session.scope
        scope.motion.move_to_well('B2')

        stored = {}
        for channel, (current_ma, exposure_ms, gain_db) in CHANNELS.items():
            # One write, judged whole: a value the setting cannot hold is
            # refused, and then none of the three is stored. A value past this
            # scope's camera or LED is stored at the limit and told
            # ('value_clamped').
            session.set_channel_settings(
                channel, illumination_ma=current_ma, exposure_ms=exposure_ms, gain_db=gain_db
            )

            # Showing the channel puts its stored exposure and gain on the
            # camera; lighting it lights it at its stored current.
            session.show_channel(channel)
            session.light_shown_channel(True)
            saving = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
            stored[channel] = saving.result(timeout=30)[0]
            session.light_shown_channel(False)
            report(stored[channel])

        # A still is of the shown channel, lit by its own LED alone. With
        # brightfield shown and lit, a raw write stands for the next still,
        # whose record says the camera held no channel's settings.
        session.show_channel('BF')
        session.light_shown_channel(True)
        scope.camera.set_exposure_ms(RAW_EXPOSURE_MS)
        scope.camera.set_gain_db(RAW_GAIN_DB)
        raw = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
            timeout=30
        )[0]
        session.light_shown_channel(False)
        report(raw)
        return stored, raw
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
