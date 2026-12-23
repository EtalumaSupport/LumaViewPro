"""Camera P30: what the Classic driver's three copies of a frame cost on this host.

A Lumascope Classic's frame is copied three times between USB and the
display: each ISO packet out of the USB library's buffer
(`usb1.libusb1.buffer_at`, what python-libusb1's `iterISO` calls), each
packet into the frame being assembled (`_ByteStream.packet`), and the
window out of the assembled frame (the copy in `FX2Camera._grab_loop`).
The cost is this host's, so the question, whether the copies matter, is
answered on a slow Windows PC and never on a development Mac.

No scope is needed and none is touched: the packets are a simulated
Classic's at the full window, as the wire carries them, and they go
through the driver's own parser. The packets are read from one buffer the
size of a transfer, as the USB library's are. What is not timed is libusb
itself and the USB driver under it.

    python tests/capability/camera_p30_what_the_classics_copies_cost.py

Each figure is per frame, in ms, over FRAMES frames; the last two set the
whole against the frame's own period at the full window and the exposure
the driver brings the camera up at. The checks are that
the parser found every frame whole and that the window copied out is the
size asked for.
"""

import ctypes
import os
import platform
import sys
import time
import traceback

import numpy as np
import usb1

from harness import check, figure, report
from _lumascope.drivers.camera import ImageHandlerBase
from _lumascope.drivers.fx2driver import (
    IMG_HEIGHT,
    IMG_WIDTH,
    FX2Camera,
    ISO_NUM_PACKETS,
    _ByteStream,
    frame_layout,
)
from _lumascope.drivers.simulated_fx2 import SimulatedFX2

FRAMES = 200
WARM_UP = 10


def _ms(seconds):
    ms = sorted(s * 1e3 for s in seconds)
    return {
        'median': round(ms[len(ms) // 2], 3),
        'p95': round(ms[int(len(ms) * 0.95)], 3),
        'max': round(ms[-1], 3),
    }


def _transfers(packets):
    """The packets laid out in transfer buffers: (buffer, [(address, length)])."""
    out = []
    for i in range(0, len(packets), ISO_NUM_PACKETS):
        batch = packets[i : i + ISO_NUM_PACKETS]
        buffer = ctypes.create_string_buffer(b''.join(batch))
        address = ctypes.addressof(buffer)
        spans = []
        for packet in batch:
            spans.append((address, len(packet)))
            address += len(packet)
        out.append((buffer, spans))
    return out


def _window(frame_data, layout, w, h):
    """The window copied out of an assembled frame, as `_grab_loop` copies it."""
    remaining = np.frombuffer(frame_data, dtype=np.uint8)[layout.skip :]
    rows = np.lib.stride_tricks.as_strided(
        remaining, shape=(h, layout.stride), strides=(layout.stride, 1)
    )
    return rows[:, layout.column : layout.column + w].copy()


def _measure():
    figure('host', f'{platform.system()} {platform.release()} {platform.machine()}')
    figure('host_cpu', f'{platform.processor() or "unknown"}, {os.cpu_count()} logical cores')

    # The driver's own bring-up sets the sensor's window; the camera is then
    # let go, so nothing else runs while the copies are timed.
    simulated = SimulatedFX2()
    FX2Camera(connection=simulated.connect()).disconnect()
    device = simulated.device
    w, h = device.sensor.window()
    layout = frame_layout(w, h)
    check('the simulated window is the full one', (w, h) == (IMG_WIDTH, IMG_HEIGHT), f'{w}x{h}')
    packets = device.packets()
    transfers = _transfers(packets)
    figure('frame', f'{w} x {h}, {layout.frame_bytes} bytes, {len(packets)} packets')

    stream = _ByteStream()
    stream.restart(ImageHandlerBase().hand_over)
    out_of_usb, into_frame, window, whole = [], [], [], []
    lengths_right = True
    shapes_right = True
    for n in range(FRAMES + WARM_UP):
        t0 = time.perf_counter()
        held = [
            usb1.libusb1.buffer_at(address, length)
            for _buffer, spans in transfers
            for address, length in spans
        ]
        t1 = time.perf_counter()
        for packet in held:
            stream.packet(packet)
        t2 = time.perf_counter()
        frames = stream.take_frames()
        lengths_right = lengths_right and (
            len(frames) == 1 and not frames[0][1] and len(frames[0][0]) == layout.frame_bytes
        )
        if not lengths_right:
            break
        t3 = time.perf_counter()
        image = _window(frames[0][0], layout, w, h)
        t4 = time.perf_counter()
        shapes_right = shapes_right and image.shape == (h, w)
        if n >= WARM_UP:
            out_of_usb.append(t1 - t0)
            into_frame.append(t2 - t1)
            window.append(t4 - t3)
            whole.append((t2 - t0) + (t4 - t3))

    if not check('the parser found every frame whole', lengths_right):
        return
    check('every window copied out is the size asked for', shapes_right)
    figure('packets out of the USB buffer, ms', _ms(out_of_usb))
    figure('packets into the frame, ms', _ms(into_frame))
    figure('window out of the frame, ms', _ms(window))
    figure('all three, ms', _ms(whole))
    period_ms = device.sensor.frame_period_s() * 1e3
    figure("the frame's own period, ms", round(period_ms, 1))
    median_ms = _ms(whole)['median']
    figure('share of one core, %', round(100 * median_ms / period_ms, 2))


if __name__ == '__main__':
    try:
        _measure()
    except Exception:
        traceback.print_exc()
        check('probe completed without an unexpected raise', False)
    sys.exit(report())
