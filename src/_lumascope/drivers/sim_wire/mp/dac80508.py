# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The DAC80508MC of the EL-0940's LED board (U23), as the LED firmware sees
# it over SPI. Runs INSIDE the MicroPython child behind the `machine.SPI`
# stub, and imports under CPython too, so it is unit-tested in the suite.
# Pure Python: no dataclasses, no typing imports, nothing host-only.
#
# A transfer is one 24-bit frame, [address, MSB, LSB], written with chip
# select held low; the address byte's top bit set would make it a read. What
# is modelled is the register file the firmware writes: CONFIG's per-channel
# power-down bits, GAIN's per-channel buffer gain, TRIGGER's soft reset, and
# the eight channel codes. The MC part has CLR on pin 15 where other parts
# have SDO, so nothing can be read from it: a read frame is refused and MISO
# answers zeros. The firmware detects no DAC fault either, so the model has
# none to inject.
#
# The M part resets to midscale and gain 2 (datasheet SLASEL1D, Table 13),
# and a soft reset starts a power-on reset during which the part takes no
# frame (8.3.3.1, 8.3.3.2; Table 7's tRSTDLYPOR, 250 us at most). Whether a
# frame lands inside that delay is judged on the bus's clock (`bus_us`): the
# firmware's sleeps and the wire time of every frame, never the host's time,
# so a boot that sends its setup too soon after the reset is caught the same
# on every host. Ignoring the interpreter's own time between frames makes the
# model stricter than a board, never looser.
#
# What each channel is driving is the model's state: whether its enable
# switch is closed (the board's enable pin for that channel, high), whether
# the channel is powered, its code and its buffer's gain. The enable pins are
# GPIOs, not SPI, so the model is told which pins they are and reads them
# when asked. The board it sits on, beside its ADC, is `led_board`.

try:
    from collections.abc import Callable
except ImportError:
    # MicroPython has no collections.abc and never evaluates annotations, so
    # the name only has to exist for the annotations to parse.
    Callable = None

FRAME_BYTES = 3
READ = 0x80

CONFIG = 0x03
GAIN = 0x04
TRIGGER = 0x05
DAC0 = 0x08

CHANNELS = 8

# TRIGGER's SOFT-RESET field: this value in its low four bits resets the
# device.
SOFT_RESET = 0b1010

# After a soft reset, how long the part takes no frame: tRSTDLYPOR at its
# most. It counts from the reset frame's select rising.
RESET_DELAY_US = 250

# The M part's registers after a reset: every channel powered, every buffer
# at gain 2 (GAIN's low eight bits, one a channel), every code at midscale.
GAIN_2_ALL = 0x00FF
MIDSCALE = 0x8000


def _reset() -> dict:
    regs = {CONFIG: 0, GAIN: GAIN_2_ALL}
    for ch in range(CHANNELS):
        regs[DAC0 + ch] = MIDSCALE
    return regs


class Dac:
    """The DAC, and the enable pin in front of each of its channels.

    Built at the board's power-on, whose reset delay is long over by the time
    any firmware runs, so the first frame is taken.
    """

    def __init__(self, enable_pins: tuple, bus_us: 'Callable[[], float]') -> None:
        self.state_pins = tuple(enable_pins)
        self.bus_us = bus_us
        self.regs = _reset()
        # The bus's time when the last soft reset's select rose; None when
        # no reset delay can be running.
        self.reset_at = None

    def datagram(self, chip_name: str, buf: bytes) -> bytes:
        """Take one frame, ending at the bus's time now; a frame that ends
        inside a reset's delay is lost, as the part loses it."""
        if len(buf) != FRAME_BYTES:
            raise ValueError(
                f'{chip_name}: a {len(buf)}-byte transfer; the DAC80508 takes 3-byte frames'
            )
        if buf[0] & READ:
            raise ValueError(f'{chip_name}: a read frame; the DAC80508MC has no SDO to answer it')
        now = self.bus_us()
        if self.reset_at is not None and now - self.reset_at < RESET_DELAY_US:
            return bytes(FRAME_BYTES)
        addr, value = buf[0], (buf[1] << 8) | buf[2]
        if addr == TRIGGER and value & 0xF == SOFT_RESET:
            self.regs = _reset()
            self.reset_at = now
        else:
            self.regs[addr] = value
        return bytes(FRAME_BYTES)

    def written(self, chip_name: str, buf: bytes) -> tuple:
        """(None, register, value) of the write a frame states: the DAC has
        no axis. It is the frame sent, taken or lost; what the part holds is
        `state`."""
        return None, buf[0], (buf[1] << 8) | buf[2]

    def state(self, pin_value: 'Callable[[int], int]') -> dict:
        """{chip: [enabled, powered, code, gain] per channel}."""
        config = self.regs[CONFIG]
        gain = self.regs[GAIN]
        return {
            'DAC': [
                [
                    bool(pin_value(pin)),
                    not config >> ch & 1,
                    self.regs[DAC0 + ch],
                    2 if gain >> ch & 1 else 1,
                ]
                for ch, pin in enumerate(self.state_pins)
            ]
        }
