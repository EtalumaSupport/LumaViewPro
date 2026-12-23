# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated Lumascope Classic FX2: the device behind the real FX2 drivers.

A simulated LS620, LS560, LS460 or LS720 runs the production ``FX2Camera`` and
``FX2LEDController`` over this device, so what an integrator sees is the
FX2's: the MT9P031's window, exposure and gain as its registers hold them,
LED commands as the peripheral receives them, frames at the sensor's period
arriving a transfer at a time as the wire delivers them, and a black field
unless the peripheral holds a channel lit.

The device answers only what the driver sends on the wire: the firmware
upload on the bootloader, then ``VR_I2C_WRITE`` to the sensor or the LED
peripheral and the stream's start and stop on the running firmware. Any
other request, an I2C address it does not model, or an LED write of more
than the one byte the driver sends, raises, so a new driver request cannot
pass unmodeled. A fault of the device's own (off the bus, a
stalled pipe) raises ``OSError``, as the USB libraries do; a request the
driver should not have sent raises as the driver's own defect.

It imports no USB library: the transport below stands where the platform
transports stand, behind the same connection.
"""

from __future__ import annotations

import errno
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from _lumascope.lib.log_helpers import logger
from _lumascope.drivers.exceptions import CameraStreamStopFailedError
from _lumascope.drivers.fx2driver import (
    COLUMN_SIZE_OVER_WIDTH,
    FRAME_DELIM,
    I2C_LED,
    I2C_SENSOR,
    ISO_NUM_PACKETS,
    ISO_TRANSACTION_SIZE,
    MIRROR_COLUMN,
    MIRROR_ROW,
    PID_APP,
    PID_BOOT,
    PID_LUMAVIEW,
    REG_COL_SIZE,
    REG_EXPOSURE,
    REG_GLOBAL_GAIN,
    REG_READ_MODE2,
    REG_RESET,
    REG_ROW_SIZE,
    VR_ANCHOR_DLD,
    VR_I2C_WRITE,
    VR_START_STREAMING,
    VR_STOP_STREAMING,
    _CH_TO_I2C,
    _ByteStream,
    _FX2Connection,
    FX2LEDController,
    _register_to_gain_db,
    exposure_s,
    frame_layout,
    frame_time_s,
    parse_intel_hex,
)
from _lumascope.drivers.simulated_specimen import (
    DRIFT_STEPS,
    ImageSlide,
    Lit,
    RonchiRuling,
    Slide,
    light_by_form,
    the_slide,
)
from _lumascope.drivers.usb_driver_binding import (
    FX2_BOOTLOADER,
    FX2_FIRMWARE,
    FX2_LUMAVIEW,
    DeviceBinding,
)

TIMINGS = ('instant', 'realistic')

# The product ID each of a Classic's USB identities answers under.
_PID_OF = {FX2_BOOTLOADER: PID_BOOT, FX2_FIRMWARE: PID_APP, FX2_LUMAVIEW: PID_LUMAVIEW}

# Upload to re-enumeration on the bench: 6.5 s on three launches (an LS620
# twice, an LS720), macOS, 2026-09-30.
REENUMERATE_S = 6.5

# libusb's LIBUSB_TRANSFER_NO_DEVICE: what a transfer in flight reports
# when the device leaves the bus.
_LIBUSB_TRANSFER_NO_DEVICE = 5

# The exposure at which the specimen field renders at its own grey levels
# with unity gain: the driver's default, so a simulated FX2 at its defaults
# shows the field as the other simulated camera does. A model choice, not a
# measurement.
_REFERENCE_EXPOSURE_S = 0.050

# The FX2 firmware's I2C handler writes at most this many bytes of a request.
_I2C_MAX_BYTES = 3

# An ISO transfer completes every 256 microframes of 125 us, carrying the
# bytes that arrived in that time: the unit the driver's reader appends. A
# whole frame delivered at once is not what the wire does, and it leaves the
# grab loop re-reading a frame's worth of bytes with no delimiter after it
# until the next burst; a transfer always full stretches its gap instead,
# and a small window's frames arrive seconds apart in bunches.
TRANSFER_S = ISO_NUM_PACKETS * 125e-6

_LED_PREAMBLE = 0xFF
_LED_CHANNELS = (ord('A'), ord('B'), ord('C'), ord('D'))
# The LED address each peripheral channel lights, and the current a
# brightness byte drives: the peripheral's full scale over 255 steps.
_I2C_TO_ADDRESS = {i2c: address for address, i2c in _CH_TO_I2C.items()}
_MA_PER_STEP = FX2LEDController._MAX_MA / 255.0


def bytes_per_transfer(w: int, h: int, frame_period_s: float) -> float:
    """The bytes one transfer carries, frames back to back.

    The stream is continuous: one frame's bytes fill one frame period, and
    the next frame's delimiter follows its last row.
    """
    frame_bytes = len(FRAME_DELIM) + frame_layout(w, h).frame_bytes
    return frame_bytes / frame_period_s * TRANSFER_S


# Power-on values of the registers the model reads.
_POWER_ON = {
    REG_ROW_SIZE: 0x0797,
    REG_COL_SIZE: 0x0A1F,
    REG_EXPOSURE: 0x0797,
    REG_GLOBAL_GAIN: 0x0008,
    REG_READ_MODE2: 0x0040,
}


class _Mt9p031:
    """The sensor's registers, as the driver writes them."""

    def __init__(self):
        self.registers = dict(_POWER_ON)
        # The shutter width the next frame is exposed under, latched as the
        # frame before it starts; None before a stream's first frame.
        self._next_shutter_width: int | None = None

    def write(self, data: bytes) -> None:
        if len(data) != 3:
            raise ValueError(
                f'MT9P031 write of {len(data)} bytes; the driver sends [reg, high, low]'
            )
        reg, high, low = data
        self.registers[reg] = (high << 8) | low
        if reg == REG_RESET and self.registers[reg] & 1:
            # A soft reset (DS p21) returns the registers to their power-on
            # values; none the model reads is among those it keeps.
            self.registers.update(_POWER_ON)

    def window(self) -> tuple[int, int]:
        """The window the frames carry: the width the driver's Column_Size is for, H less two.

        DS Table 8: H = Row_Size + 1, of which ``frame_layout`` stores all but two.
        """
        output_h = self.registers[REG_ROW_SIZE] + 1
        return self.registers[REG_COL_SIZE] - COLUMN_SIZE_OVER_WIDTH, output_h - 2

    def start_stream(self) -> None:
        """The next frame is a stream's first, exposed under what the register holds."""
        self._next_shutter_width = None

    def start_frame(self) -> int:
        """Start reading a frame out; return the shutter width it was exposed under.

        A shutter width written while a frame is read out takes effect two
        frames after it (DS_F p29): the frame between is already set to be
        exposed under the old one.
        """
        written = self.registers[REG_EXPOSURE]
        exposed_under = self._next_shutter_width
        self._next_shutter_width = written
        return written if exposed_under is None else exposed_under

    def exposure_s(self, shutter_width: int | None = None) -> float:
        """The integration a shutter width gives at the window's row time; None: the register's."""
        if shutter_width is None:
            shutter_width = self.registers[REG_EXPOSURE]
        return exposure_s(shutter_width, self.registers[REG_COL_SIZE])

    def frame_period_s(self, shutter_width: int | None = None) -> float:
        """The frame time for the window held and a shutter width; None: the register's."""
        if shutter_width is None:
            shutter_width = self.registers[REG_EXPOSURE]
        return frame_time_s(
            self.registers[REG_COL_SIZE], self.registers[REG_ROW_SIZE], shutter_width
        )

    def gain(self) -> float:
        """The linear gain the register encodes."""
        return _register_to_gain_db(self.registers[REG_GLOBAL_GAIN])[0]

    def read_out(self, pixels: np.ndarray) -> np.ndarray:
        """``pixels``, held in numerical row and column order, in the order the sensor reads them out.

        Mirror_Row and Mirror_Column (RR R0x020) each reverse their axis.
        """
        mode = self.registers[REG_READ_MODE2]
        if mode & MIRROR_ROW:
            pixels = pixels[::-1]
        if mode & MIRROR_COLUMN:
            pixels = pixels[:, ::-1]
        return pixels


class _LedPeripheral:
    """The Classic LED peripheral: one command is ``[0xFF, channel, brightness]``.

    A brightness byte of 0xFF is a new preamble, so the command it ends is
    lost and the channel keeps what it held.
    """

    def __init__(self):
        self.brightness = dict.fromkeys(_LED_CHANNELS, 0)
        self.commands: list[tuple[str, int]] = []
        self.lost_commands = 0
        self._expecting = 'preamble'
        self._channel: int | None = None
        # What was lit from when, oldest first. A command appends; only the
        # stream's thread takes from the front, in ``brightness_at``.
        self._lit_from: deque[tuple[float, dict[int, int]]] = deque(
            [(float('-inf'), dict(self.brightness))]
        )

    def receive(self, byte: int) -> None:
        if byte == _LED_PREAMBLE:
            if self._expecting == 'brightness':
                self.lost_commands += 1
            self._expecting = 'channel'
            return
        if self._expecting == 'channel':
            if byte not in self.brightness:
                raise ValueError(f'LED peripheral has no channel 0x{byte:02X}')
            self._channel = byte
            self._expecting = 'brightness'
            return
        if self._expecting == 'brightness':
            self.brightness[self._channel] = byte
            self._lit_from.append((time.monotonic(), dict(self.brightness)))
            self.commands.append((chr(self._channel), byte))
            self._expecting = 'preamble'
            return
        raise ValueError(f'LED peripheral got 0x{byte:02X} outside a command')

    def brightness_at(self, when: float) -> dict[int, int]:
        """Each channel's brightness at ``when`` (``time.monotonic``).

        ``when`` never goes back from one call to the next, so what was lit
        before it is dropped.
        """
        while len(self._lit_from) > 1 and self._lit_from[1][0] <= when:
            self._lit_from.popleft()
        return self._lit_from[0][1]


def _lit_ma(brightness: dict[int, int]) -> dict[int, float]:
    """The current each lit LED address drives, in mA."""
    return {
        _I2C_TO_ADDRESS[channel]: byte * _MA_PER_STEP
        for channel, byte in brightness.items()
        if byte
    }


@dataclass(frozen=True)
class _Exposure:
    """What one frame was exposed under."""

    shutter_width: int
    brightness: dict[int, int]


class SimulatedFX2Device:
    """One simulated FX2, from its bootloader to its stream.

    Args:
        timing: ``'instant'`` re-enumerates as soon as the upload ends;
            ``'realistic'`` waits the bench's ``REENUMERATE_S``.
    """

    def __init__(
        self,
        *,
        timing: str = 'instant',
        light_of: Callable[[int], tuple[Lit, float]] | None = None,
        stage_xy: Callable[[], tuple[float | None, float | None]] | None = None,
        pixel_size: Callable[[], float | None] | None = None,
        slide: Slide | RonchiRuling | ImageSlide = Slide.CELLS,
        drift: bool = False,
    ):
        if timing not in TIMINGS:
            raise ValueError(f'timing mode {timing!r} is not one of {TIMINGS}')
        self._timing = timing
        self._lock = threading.Lock()
        self.pid: int | None = PID_BOOT
        self.uploads = 0
        self._in_reset = False
        self._image = bytearray()
        self.sensor = _Mt9p031()
        self.leds = _LedPeripheral()
        # The channel an LED address lights, by its name (None for an address
        # no channel names) and whether its field is bright, and the light
        # per mA-second at unity gain it renders; unwired, any lit LED shows
        # the field at the reference exposure's grey levels, whatever its
        # current, under the light no channel names.
        self._light_of = light_of
        # Where the stage stands, and the objective's image scale (um of
        # stage per pixel), asked as each frame starts, so the sensor sees
        # the sample the stand-in camera sees there. Unwired, or answering
        # None, the frame is drawn at 0 and at the scene's nominal scale.
        self._stage_xy = stage_xy
        self._pixel_size = pixel_size
        self._sink: Callable[[bytes], None] | None = None
        self._streaming = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # The slide on the stage, imaged for the device's life, and the
        # steps it is cut at, a frame each: the drift's circle, or the centre
        # alone for a still slide.
        self._specimen = the_slide(slide)
        self._drift_steps = DRIFT_STEPS if drift else ((0, 0),)
        self._frame_index = 0
        self._pending: deque[bytes] = deque()
        # What the frame being read out was exposed under, and when it
        # started. None outside a stream: a frame asked for then is drawn
        # under what the sensor and the LEDs hold.
        self._exposure: _Exposure | None = None
        self._frame_started = float('-inf')
        self.extra_rows = 0
        # Every Nth frame's delimiter lost, or written as other bytes: the
        # two ways the shipped firmware fails it at some windows. 0 is never.
        self.lost_delimiter_every = 0
        self.wrong_delimiter_every = 0
        self._frames_sent = 0
        # How many STARTs from now the firmware refuses, as the Windows
        # bench's device refused the control transfer.
        self.refused_starts = 0
        # How many STOPs from now the firmware refuses, and whether the
        # device leaves the bus at the refused STOP ('removed') or stays
        # on it ('failed').
        self.refused_stops = 0
        self.refused_stop_answer = 'failed'
        # How many LED bytes from now the firmware refuses, the device
        # staying on the bus.
        self.refused_led_writes = 0

    # -- the wire ------------------------------------------------------------

    def vendor_out(self, request: int, value: int, index: int, data: bytes) -> int:
        """A vendor OUT request; returns the bytes written."""
        if self.pid == PID_BOOT:
            if request != VR_ANCHOR_DLD:
                raise ValueError(f'the FX2 bootloader has no request 0x{request:02X}')
            self._load(value, bytes(data))
            return len(data)
        if self.pid != PID_APP:
            raise OSError('the simulated FX2 is not on the bus')
        if request == VR_I2C_WRITE:
            if index == I2C_LED and len(data) != 1:
                raise ValueError(
                    f'LED write of {len(data)} bytes; the driver sends one at a time, and there '
                    f'is no record of what the LED controller makes of more'
                )
            written = bytes(data[:_I2C_MAX_BYTES])
            if index == I2C_SENSOR:
                self.sensor.write(written)
            elif index == I2C_LED:
                if self.refused_led_writes:
                    self.refused_led_writes -= 1
                    raise OSError('VR_I2C_WRITE refused: the control pipe stalled')
                self.leds.receive(written[0])
            else:
                raise ValueError(f'the simulated FX2 models no I2C device at 0x{index:02X}')
            return len(written)
        if request == VR_START_STREAMING:
            if self.refused_starts:
                self.refused_starts -= 1
                raise OSError('VR_START_STREAMING refused: the control pipe stalled')
            self._start()
            return 0
        if request == VR_STOP_STREAMING:
            if self.refused_stops:
                self.refused_stops -= 1
                if self.refused_stop_answer == 'removed':
                    self.leave_bus()
                    raise OSError('the simulated FX2 is not on the bus')
                raise OSError('VR_STOP_STREAMING refused: the control pipe stalled')
            self.stop()
            return 0
        raise ValueError(f'the simulated FX2 firmware has no request 0x{request:02X}')

    def _load(self, address: int, data: bytes) -> None:
        """The bootloader's 0xA0: hold or release the 8051, or write its RAM."""
        if address == 0xE600:
            if data == b'\x01':
                self._in_reset = True
                self._image = bytearray()
            elif data == b'\x00':
                self._release()
            else:
                raise ValueError(f'CPUCS write {data!r}')
            return
        if not self._in_reset:
            raise RuntimeError('firmware written to the FX2 while its 8051 runs')
        if address != len(self._image):
            raise ValueError(
                f'firmware chunk at 0x{address:04X}, expected 0x{len(self._image):04X}'
            )
        self._image.extend(data)

    def _release(self) -> None:
        """Run the uploaded image, which must be the shipped firmware, whole."""
        shipped, end = parse_intel_hex(_FX2Connection.find_firmware_path())
        if bytes(self._image) != shipped[:end]:
            raise RuntimeError(
                f'the simulated FX2 received {len(self._image)} bytes that are not '
                f'the shipped firmware ({end} bytes)'
            )
        self._in_reset = False
        self.uploads += 1
        self.pid = None  # off the bus while it re-enumerates
        if self._timing == 'instant':
            self.pid = PID_APP
        else:
            timer = threading.Timer(REENUMERATE_S, self._enumerate)
            timer.daemon = True
            timer.start()

    def _enumerate(self) -> None:
        self.pid = PID_APP

    # -- the stream ----------------------------------------------------------

    def attach(self, sink: Callable[[bytes], None]) -> None:
        """Where the ISO pipe delivers, one packet a call: the transport opens it before START."""
        self._sink = sink

    def detach(self) -> None:
        self._sink = None

    def _start(self) -> None:
        if self._sink is None:
            raise RuntimeError('VR_START_STREAMING with no ISO pipe open')
        with self._lock:
            if self._streaming.is_set():
                return
            self._streaming.set()
            self._stop.clear()
            self._thread = threading.Thread(target=self._stream_loop, daemon=True)
            self._thread.start()

    def halt(self) -> None:
        """The stream stops delivering, with no word to the host: no STOP, no error.

        What the bench saw at an unplug. The frame thread ends on its own; the
        sink stays attached, as the host's pipe does.
        """
        self._streaming.clear()
        self._stop.set()

    def leave_bus(self) -> None:
        """The cable is pulled: the stream stops with no word, and the device is gone."""
        self.halt()
        self.pid = None

    def stop(self) -> None:
        """Stop the frame clock; the device stays on the bus."""
        with self._lock:
            self._streaming.clear()
            self._stop.set()
            thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)

    def frame(self) -> bytes:
        """The next frame's bytes as the wire carries them, without the delimiter.

        The window and gain are read here, at the frame's start, so a change
        takes effect on the next frame. The exposure and the light are those
        the frame was exposed under, set before it started (``_start_frame``).
        The first and last output rows are sensor rows the parser does not
        store, as on the wire.
        ``extra_rows`` rows of zeros after the frame make it the wrong
        length for its window, the shape the parser counts as shifted. The
        columns a row carries beyond the window trail it, as on the wire; the
        simulator renders the specimen only in the window and leaves them 0.

        The FX2 scopes' optics put the specimen on the sensor with its rows,
        in numerical order, running from the top of the picture, and the rows
        and columns are read out as Read Mode 2 orders them: with Mirror_Row
        clear, as the driver leaves it, the frame carries the specimen as
        every simulated camera delivers it, row 0 at the top, and the extra
        columns trail the window unless Mirror_Column moves them ahead of it.
        """
        w, h = self.sensor.window()
        layout = frame_layout(w, h)
        on_sensor = np.zeros((h + 2, layout.stride - 1), dtype=np.uint8)
        on_sensor[:, :w] = self._pixels(w, h + 2)[::-1]
        rows = np.zeros((h + 2, layout.stride), dtype=np.uint8)
        rows[:, : layout.stride - 1] = self.sensor.read_out(on_sensor)
        # The skip is one byte longer than a row. What that byte carries is
        # unmeasured; the parser never reads it.
        first = rows[0].tobytes() + bytes(layout.skip - layout.stride)
        extra = bytes(layout.stride * self.extra_rows)
        return b''.join((first, rows[1:].tobytes(), extra))

    def packets(self) -> list[bytes]:
        """The next frame as ISO packets: the delimiter, then the frame.

        The frame goes in packets of two transactions, the size the bench
        saw most, and its last bytes, fewer than that and not a whole
        transaction, go as the short packet the firmware commits at a
        frame's end. The delimiter comes alone, as on the wire; the faults
        drop it or write other bytes in its place.
        """
        self._frames_sent += 1
        n = self._frames_sent
        out = []
        if self.lost_delimiter_every and n % self.lost_delimiter_every == 0:
            pass
        elif self.wrong_delimiter_every and n % self.wrong_delimiter_every == 0:
            # A pixel byte where the delimiter's first byte belongs, as the
            # bench captured it.
            out.append(b'\x29' + FRAME_DELIM[1:])
        else:
            out.append(FRAME_DELIM)
        body = self.frame()
        step = 2 * ISO_TRANSACTION_SIZE
        out.extend(body[i : i + step] for i in range(0, len(body), step))
        return out

    def _pixels(self, w: int, h: int) -> np.ndarray:
        """The specimen as this sensor sees it where the stage stands: black unless an LED is lit."""
        exposure = self._exposure or _Exposure(
            self.sensor.registers[REG_EXPOSURE], self.leds.brightness
        )
        if not any(exposure.brightness.values()):
            return np.zeros((h, w), dtype=np.uint8)
        x, y = (None, None) if self._stage_xy is None else self._stage_xy()
        um_per_px = None if self._pixel_size is None else self._pixel_size()
        drift = self._drift_steps[self._frame_index % len(self._drift_steps)]
        self._frame_index += 1
        integration_s = self.sensor.exposure_s(exposure.shutter_width)
        if self._light_of is None:
            # Unwired, no LED names a channel: the slide shows what it shows
            # under the light no channel names.
            scale = integration_s / _REFERENCE_EXPOSURE_S * self.sensor.gain()
            field = self._specimen.view(x, y, h, w, um_per_px, shift=drift)
            return np.clip(field.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        light_by_channel: dict[Lit, float] = {}
        for address, ma in _lit_ma(exposure.brightness).items():
            channel, light = self._light_of(address)
            light_by_channel[channel] = light_by_channel.get(channel, 0.0) + ma * light
        settings = integration_s * self.sensor.gain()
        # Each picture the slide shows under the lit channels, with its light
        # and what it is drawn for.
        if self._specimen.per_channel:
            pictures = [
                (light, {'channel': lit.channel}) for lit, light in light_by_channel.items()
            ]
        elif self._specimen.per_field:
            pictures = [
                (light, {'form': form}) for form, light in light_by_form(light_by_channel).items()
            ]
        else:
            pictures = [(sum(light_by_channel.values()), {})]
        if len(pictures) == 1:
            ((light, drawn_for),) = pictures
            field = self._specimen.view(x, y, h, w, um_per_px, shift=drift, **drawn_for)
            return np.clip(field.astype(np.float32) * (settings * light), 0, 255).astype(np.uint8)
        # Each picture by its own light, the sum saturated once.
        total = np.zeros((h, w), dtype=np.float32)
        for light, drawn_for in pictures:
            if light <= 0.0:
                continue
            field = self._specimen.view(x, y, h, w, um_per_px, shift=drift, **drawn_for)
            total += field.astype(np.float32) * (settings * light)
        return np.clip(total, 0, 255).astype(np.uint8)

    def _stream_loop(self) -> None:
        """Deliver the frames' packets back to back, a transfer every ``TRANSFER_S``.

        Each transfer carries the packets whose bytes have come due by then;
        a packet not yet due waits for the next. Each wait runs to a deadline
        kept from the stream's start, so the time spent building a frame is
        inside its period, not added to it.

        A frame's bytes come at the rate of the window and shutter it was
        started with: the sensor finishes the frame it is reading in that
        frame's period, and a change takes effect on a later one.
        """
        self._pending = deque()
        self.sensor.start_stream()
        try:
            self._deliver()
        finally:
            self._exposure = None

    def _deliver(self) -> None:
        """The stream's frames, until it stops or its sink goes (``_stream_loop``)."""
        owed = 0.0
        rate = 0.0
        deadline = time.monotonic()
        while self._streaming.is_set():
            sink = self._sink
            if sink is None:
                return
            if not self._pending:
                rate = self._start_frame()
            owed += rate
            while True:
                if not self._pending:
                    rate = self._start_frame()
                if len(self._pending[0]) > owed:
                    break
                packet = self._pending.popleft()
                owed -= len(packet)
                sink(packet)
            deadline += TRANSFER_S
            if self._stop.wait(max(0.0, deadline - time.monotonic())):
                return

    def _start_frame(self) -> float:
        """Queue the next frame's packets; return the bytes a transfer carries of it.

        A row collects light before it is read out, so the frame shows what
        was lit when its exposure began: its start less its exposure, which
        falls within the frame before it. The start is read from the clock,
        and frames started late on a busy host come closer together than
        their period; the frame before still bounds it. Rows exposed on both
        sides of an LED change are not drawn: the frame is stale either way.
        """
        started = time.monotonic()
        shutter_width = self.sensor.start_frame()
        began = max(self._frame_started, started - self.sensor.exposure_s(shutter_width))
        self._frame_started = started
        self._exposure = _Exposure(shutter_width, self.leds.brightness_at(began))
        w, h = self.sensor.window()
        rate = bytes_per_transfer(w, h, self.sensor.frame_period_s(shutter_width))
        self._pending.extend(self.packets())
        return rate


class SimulatedFX2Transport:
    """The transport the connection talks to in place of a USB library."""

    def __init__(self, device: SimulatedFX2Device):
        self.device = device
        self._stream: _ByteStream | None = None
        self._on_gone: Callable[[], None] | None = None
        self.held_by_another_program = False
        # The driver each identity is bound to, as Windows would bind it
        # with LumaViewPro's package installed. WinUSB here is our package;
        # any other driver is another package's. LumaView's firmware is on
        # LumaView's libusbK, as the 2026-11-30 bench census recorded.
        self.services = {
            FX2_BOOTLOADER: 'WinUSB',
            FX2_FIRMWARE: 'WinUSB',
            FX2_LUMAVIEW: 'libusbK',
        }
        # Windows' problem code on each identity's device; None for none.
        self.problem_codes: dict[str, int | None] = dict.fromkeys(self.services)

    def bindings(self, identity: str) -> list[DeviceBinding]:
        """The device on the bus, when it is of ``identity``, and its driver, as Windows reports it."""
        if self.device.pid != _PID_OF[identity]:
            return []
        service = self.services[identity]
        binding = DeviceBinding(
            instance_id=f'{identity}\\SIMULATED',
            present=True,
            service=service,
            provider=None if service is None else 'simulated',
            inf=None,
            version=None,
            date=None,
            problem_code=self.problem_codes[identity],
            problem_status=None,
            location='Port_#0001.Hub_#0001',
            parent='USB\\ROOT_HUB30\\SIMULATED',
            interface_guids=None if service is None else ('{SIMULATED}',),
            ours=service == 'WinUSB',
            unreadable=(),
        )
        return [binding]

    def find(self, pid: int) -> SimulatedFX2Device | None:
        return self.device if self.device.pid == pid else None

    def describe(self, dev: SimulatedFX2Device) -> str:
        return f'simulated FX2 idProduct=0x{dev.pid:04X}'

    def vendor_devices(self) -> str:
        """The Cypress devices on the simulated bus, as the USB library would see them."""
        # A device off the bus has no PID.
        held = 'none' if self.device.pid is None else self.describe(self.device)
        return f'the Cypress devices the simulated bus holds: {held}'

    def write_to(
        self, dev: SimulatedFX2Device, request: int, value: int, index: int, data: bytes
    ) -> None:
        dev.vendor_out(request, value, index, data)

    def open(self, dev: SimulatedFX2Device) -> None:
        if self.held_by_another_program:
            # What macOS answers for a device another program has claimed (an
            # LS620, 2026-12-20). What Windows answers is unread.
            raise OSError(errno.EACCES, 'Access denied (insufficient permissions)')

    def control_out(self, request: int, value: int, index: int, data: bytes, timeout: int) -> int:
        return self.device.vendor_out(request, value, index, data)

    def start_stream(self, stream: _ByteStream, on_gone: Callable[[], None]) -> None:
        # A transfer fails here only through the faults below.
        self._stream = stream
        self._on_gone = on_gone
        self.device.attach(stream.packet)
        self.device.vendor_out(VR_START_STREAMING, 0, 0, b'')

    def stop_stream(self) -> None:
        # As the real transport's: a STOP the device does not take raises
        # once the host's side is released, and a device that has gone
        # cannot take it.
        refused = None
        try:
            self.device.vendor_out(VR_STOP_STREAMING, 0, 0, b'')
        except OSError as e:
            refused = e
            self.device.stop()
        self.device.detach()
        self._stream = None
        self._on_gone = None
        if refused is not None:
            raise CameraStreamStopFailedError(
                f'The camera stream did not stop: VR_STOP_STREAMING: {refused}'
            ) from refused

    # -- faults --------------------------------------------------------------

    def unplug(self, *, resubmit_failures: int = 0) -> None:
        """The cable is pulled while the device streams.

        The bytes stop with no error and the device leaves the bus, as the
        bench's unplugs did. ``resubmit_failures`` transfers first fail and
        cannot be resubmitted because the device is gone -- the four the B8
        bench unplug logged; the earlier Stage 0 unplug logged none.
        """
        self.device.leave_bus()
        for _ in range(resubmit_failures):
            if self._stream is not None:
                self._stream.fail(
                    f'ISO transfer failed, libusb status {_LIBUSB_TRANSFER_NO_DEVICE}'
                )
            if self._on_gone is not None:
                self._on_gone()

    def go_silent(self) -> None:
        """The stream stops while the device stays on the bus."""
        self.device.halt()

    def bind(self, identity: str, service: str | None, problem_code: int | None) -> None:
        """Bind ``identity`` to the driver ``service`` (None: no driver), with
        Windows' ``problem_code`` on its device (None: none)."""
        self.services[identity] = service
        self.problem_codes[identity] = problem_code

    def refuse_start(self, count: int) -> None:
        """The next ``count`` STARTs are refused; the device stays on the bus."""
        self.device.refused_starts = count

    def allow_start(self) -> None:
        self.device.refused_starts = 0

    def refuse_stop(self, count: int, answer: str) -> None:
        """The next ``count`` STOPs are refused: ``'failed'``, the device
        staying on the bus; ``'removed'``, the device leaving it at the STOP."""
        self.device.refused_stops = count
        self.device.refused_stop_answer = answer

    def allow_stop(self) -> None:
        self.device.refused_stops = 0

    def refuse_led_write(self, count: int) -> None:
        """The next ``count`` LED writes are refused; the device stays on the bus."""
        self.device.refused_led_writes = count

    def allow_led_write(self) -> None:
        self.device.refused_led_writes = 0

    def misalign(self, rows: int = 1) -> None:
        """Every frame from the next one carries ``rows`` rows too many; 0 realigns.

        The device keeps streaming at its rate but the parser can frame
        nothing it sends: the shape of a stream that has lost its alignment
        to the window.
        """
        self.device.extra_rows = rows

    def lose_delimiters(self, every: int) -> None:
        """Every ``every``-th frame from now goes with no delimiter after the one before; 0 stops."""
        self.device.lost_delimiter_every = every

    def garble_delimiters(self, every: int) -> None:
        """Every ``every``-th frame from now has 4 other bytes in its delimiter's place; 0 stops."""
        self.device.wrong_delimiter_every = every

    def link_speed_mbps(self) -> float:
        # The FX2 enumerates as a high-speed device.
        return 480.0

    def close(self) -> None:
        self.device.stop()
        self.device.detach()


class SimulatedFX2:
    """A simulated FX2 and the connection its two drivers share.

    Building it puts the device on the bus (at its bootloader, still running
    LumaView's firmware, or running ours and held by another program) or
    leaves it off, as an FX2 unplugged before the scope came up; ``connect``
    runs the driver's own bring-up against it.
    """

    def __init__(
        self,
        *,
        timing: str = 'instant',
        light_of: Callable[[int], tuple[Lit, float]] | None = None,
        stage_xy: Callable[[], tuple[float | None, float | None]] | None = None,
        pixel_size: Callable[[], float | None] | None = None,
        on_bus: bool = True,
        running_lumaview_firmware: bool = False,
        held_by_another_program: bool = False,
        slide: Slide | RonchiRuling | ImageSlide = Slide.CELLS,
        drift: bool = False,
    ):
        self.device = SimulatedFX2Device(
            timing=timing,
            light_of=light_of,
            stage_xy=stage_xy,
            pixel_size=pixel_size,
            slide=slide,
            drift=drift,
        )
        if not on_bus:
            # No PID answers, as after the transport's unplug.
            self.device.pid = None
        elif running_lumaview_firmware:
            # LumaView ran it last and it kept power: it answers under
            # LumaView's firmware, as the 2026-11-30 bench found it.
            self.device.pid = PID_LUMAVIEW
        elif held_by_another_program:
            # The program holding it uploaded the firmware it runs.
            self.device.pid = PID_APP
        # Kept for its faults: the transport is where the cable is pulled.
        self.transport = SimulatedFX2Transport(self.device)
        self.transport.held_by_another_program = held_by_another_program
        self._timing = timing
        # The open connection, once ``connect`` has opened it.
        self.connection: _FX2Connection | None = None

    def connect(self) -> _FX2Connection:
        """Open the connection both drivers share, through the driver's own
        bring-up: the upload into the bootloader, the wait for
        re-enumeration, the open.

        Returns:
            The open connection, also kept as ``connection``.

        Raises:
            _FX2AbsentError: the device is off the bus; the driver has
                torn down what it opened.
        """
        self.connection = _FX2Connection(self.transport)
        logger.info(f'[SimFX2    ] simulated FX2 up (timing={self._timing})')
        return self.connection
