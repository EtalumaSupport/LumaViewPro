#!/usr/bin/env python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A still as a NumPy array, saved nowhere, on the simulator.

Brings a session up, shows and lights brightfield, and takes one still as
an image in memory: its pixels, the depth they reach, and the record of
what the instrument was when the frame was taken. Prints them.

Run it in a LumaViewPro source folder (how, step by step: README.md here):

    venv/bin/python docs/api_examples/still_as_array.py

The same still over REST is ``still_as_array.sh``.
"""

from lumascope import ScopeSession


def main():
    session = ScopeSession.create(
        ScopeSession.load_user_settings('.'), installation_path='.', simulate=True
    )
    try:
        session.run_startup_motion()
        # A still is the shown channel's, the camera holding that channel's
        # stored gain and exposure for its frame; lighting the shown channel
        # lights it at its stored current. A still saved nowhere is not
        # refused before the objective is confirmed: it states no scale.
        session.show_channel('BF')
        session.light_shown_channel(True)
        still = session.capture_still('BF', measure_saturation=True)
        session.light_shown_channel(False)

        image = still.image  # read-only, at the camera's own depth
        full_scale = (1 << still.significant_bits) - 1
        record = still.record
        print(f'{image.shape[0]} x {image.shape[1]} pixels, {image.dtype}')
        print(f'{still.significant_bits} significant bits: 0 to {full_scale}')
        print(f'mean {image.mean():.1f}, brightest {image.max()}')
        print(f'channel {record.held_channel}, exposure {record.exposure_ms} ms')
        print(f'lit: {record.dark is False}, saturated {record.saturated_fraction:.1%}')
        return still
    finally:
        session.shutdown()


if __name__ == '__main__':
    main()
