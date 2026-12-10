"""P4: manual single-frame capture -- can a script get ONE frame onto disk?

Stage A: the API delivers a frame.
Stage B: session.manual_capture, the one path the GUI's Capture button also
         takes, writes it to the live folder's Manual directory.
"""

import sys
import traceback
import harness
from tests.stock_channels import LED0

s, live = harness.make_session('p4')
scope = s.scope
try:
    scope.imaging.enable_streaming()

    # --- Stage A: the API delivers a frame ---
    arr = scope.imaging.capture_still(force_to_8bit=False, timeout_s=5.0).image
    print('A: capture_still ->', type(arr).__name__, getattr(arr, 'shape', None))
    harness.check('a script can get one frame from the API', arr is not None)

    # --- Stage B: the Session member captures and saves one still ---
    scope.illumination.led_on(LED0, 100.0)
    s.show_channel(LED0)
    paths = [
        still.file
        for still in s.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
            timeout=30
        )
    ]
    print('B: session.manual_capture.start_save_still ->', paths)
    written = len(paths) == 1 and paths[0].is_file() and paths[0].parent == live / 'Manual'
    print('B: file exists:', written, 'bytes:', paths[0].stat().st_size if written else None)
    harness.check('session.manual_capture writes one frame to live/Manual', written)
    scope.illumination.leds_off()
    harness.assert_no_ui()
except Exception:
    traceback.print_exc()
    harness.check('probe completed without an unexpected raise', False)
finally:
    s.shutdown()
sys.exit(harness.report())
