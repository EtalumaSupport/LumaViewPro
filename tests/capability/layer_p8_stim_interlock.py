"""P8: the stim/acquire interlock -- can a headless caller store a channel that
both acquires and stimulates?

The Session makes the pair unrepresentable in both orders: setting a channel
to acquire stops it stimulating, and turning its stimulation on stops it
acquiring, each in the same write. Measured through the API, as a script
writes.

One void stays: nothing below ui/ executes stimulation at all. Stimulation is
not available in the GUI either until the new firmware ships (Eric,
2026-09-21), so it is expected to stay open until then.
"""

import sys
import traceback
import harness
from tests.stock_channels import LED0

s, live = harness.make_session('p8', home=True)
try:
    lay = LED0
    s.set_setting('stimulation_enabled', True)

    s.set_channel_settings(lay, acquire='image')
    s.set_channel_stimulation(lay, stim_enabled=True)
    snap = s.settings_snapshot[lay]
    print(
        f'1: acquire, then stimulate -> acquire={snap["acquire"]!r} stim_enabled={snap["stim_enabled"]!r}'
    )
    harness.check(
        'turning stimulation on stops the channel acquiring',
        (snap['acquire'], snap['stim_enabled']) == (None, True),
    )

    s.set_channel_settings(lay, acquire='image')
    snap = s.settings_snapshot[lay]
    print(
        f'2: stimulate, then acquire -> acquire={snap["acquire"]!r} stim_enabled={snap["stim_enabled"]!r}'
    )
    harness.check(
        'setting the channel to acquire stops it stimulating',
        (snap['acquire'], snap['stim_enabled']) == ('image', False),
    )

    executors = [
        m for m in ('fire_stim', 'run_stim', 'stimulate') if hasattr(s.scope.illumination, m)
    ]
    print('3: any stim EXECUTOR below ui/?', executors or 'NONE')
    harness.void(
        'a stimulation executor exists below ui/',
        bool(executors),
        'none until the new firmware ships; the GUI has no stimulation either',
    )
    harness.assert_no_ui()
except Exception:
    traceback.print_exc()
    harness.check('probe completed without an unexpected raise', False)
finally:
    s.shutdown()
sys.exit(harness.report())
