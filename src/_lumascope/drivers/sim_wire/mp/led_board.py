# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The EL-0940's LED board (U50) as its firmware sees it: the DAC80508 that
# sets each channel's current, the enable pin in front of each channel, and
# the AD7173-8 that reads each channel's sense amplifier and cathode; and
# the I2C bus on its J30 connector, empty unless the settings place a device
# there. Runs INSIDE the MicroPython child behind the `machine` stub, and
# imports under CPython too, so it is unit-tested in the suite.
#
# What the ADC reads is what channel 0 of one good board read on the bench,
# from dark to 750 mA, with an ammeter in series: means of its readings at
# each current asked for, and a straight line between two of them. Every
# channel reads as that one did; a reading's scatter, 0.3 mA either side, is
# not modeled.

try:
    from collections.abc import Callable
except ImportError:
    # MicroPython has no collections.abc and never evaluates annotations, so
    # the name only has to exist for the annotations to parse.
    Callable = None

import ad7173
import dac80508

# The chip on each select pin, as the board's settings name them.
DAC = 'DAC'
ADC = 'ADC'

# Each LED channel's sense input and cathode input, channel 0 first: the
# board wires them in reverse (3.0.7's ADC_MAP_I_SENS and ADC_MAP_LED_K).
SENSE_INPUTS = (14, 12, 10, 8, 6, 4, 2, 0)
CATHODE_INPUTS = (15, 13, 11, 9, 7, 5, 3, 1)

# AVDD1, the LDO's 5 V, and AIN16, the divider from it (1.4k over 1k) every
# single-ended reading is taken against.
AVDD1_V = 5.0
AIN16 = 16
AIN16_V = AVDD1_V * 1000 / (1400 + 1000)

# The drive's nominal: code = ratio * mA + offset.
NOMINAL_OFFSET = 890
NOMINAL_RATIO = 60.936

# The sense input's voltage to ground, V = mA * slope + baseline: the line the
# bench's readings were stated in milliamps by.
SENSE_SLOPE_V = 0.00684
SENSE_BASELINE_V = -0.085

# The current asked for and the sense input's reading, both in mA. The last
# is the amplifier's rail, which no larger current moves: read with 750 mA
# asked for, and put where the line from 500 mA meets it, the readings
# between the two being unmeasured.
SENSE_READS_MA = (
    (0, 0.47),
    (1, 0.90),
    (5, 4.97),
    (10, 10.0),
    (50, 49.8),
    (100, 99.8),
    (250, 249.55),
    (500, 499.35),
    (632.25, 631.6),
)

# The current asked for, in mA, and the cathode's volts to ground.
CATHODE_READS_V = (
    (0, 1.22),
    (1, 1.08),
    (5, 1.02),
    (10, 0.96),
    (50, 0.82),
    (100, 0.67),
    (250, 0.63),
    (500, 0.40),
    (750, 0.25),
)

# A channel with no LED fitted: its cathode, and its sense input the dark
# reading, whatever is asked of it.
EMPTY_CATHODE_V = -0.086


def _between(reads: tuple, asked_ma: float) -> float:
    """A reading at a current, on the line between the two measured beside
    it; past the last, the last."""
    low_ma, low = reads[0]
    for high_ma, high in reads[1:]:
        if asked_ma < high_ma:
            return low + (high - low) * (asked_ma - low_ma) / (high_ma - low_ma)
        low_ma, low = high_ma, high
    return low


# What the rp2 port raises for a byte no device acknowledged.
EIO = 5


class I2cBus:
    """The J30 connector's bus: devices of 256 one-byte registers, each
    exchange moving on from the register it names and past 255 to 0.

    Args:
        devices: {address: its registers' first bytes, the rest 0}, the
            address as text where the settings are JSON.
    """

    def __init__(self, devices: dict) -> None:
        self._devices = {
            int(address): bytearray(first) + bytearray(256 - len(first))
            for address, first in devices.items()
        }

    def _registers(self, address: int) -> bytearray:
        if address not in self._devices:
            raise OSError(EIO)
        return self._devices[address]

    def scan(self) -> list:
        """The addresses that answer, from 8 to 119: the rp2 port's scan
        asks none of the reserved ones at either end."""
        return [address for address in sorted(self._devices) if 8 <= address <= 119]

    def read(self, address: int, register: int, count: int) -> bytes:
        registers = self._registers(address)
        return bytes(registers[(register + i) % 256] for i in range(count))

    def write(self, address: int, register: int, data: bytes) -> None:
        registers = self._registers(address)
        for i, value in enumerate(data):
            registers[(register + i) % 256] = value


class Board:
    """The DAC, the enable pins, the ADC and the I2C bus of one LED board.

    Args:
        sim: The board's settings. `empty_channels` are the channels with no
            LED fitted, none by default. `sense_offsets_ma` is {channel: mA
            its sense input reads over the light's}, the channel as text
            where the settings are JSON: an old mainboard drives its LEDs as
            a good one does and reads 187 to 453 mA with nothing lit.
            `drive_gains` is {channel: the current its drive gives for each
            milliamp the nominal does}, 1 by default, the channel as text
            the same way.
    """

    def __init__(
        self,
        sim: dict,
        ticks_us: 'Callable[[], int]',
        ticks_diff: 'Callable[[int, int], int]',
        pin_value: 'Callable[[int], int]',
        bus_us: 'Callable[[], float]',
    ) -> None:
        self.dac = dac80508.Dac(tuple(sim['enable_pins']), bus_us)
        self.state_pins = self.dac.state_pins
        self.pin_value = pin_value
        self.empty_channels = tuple(sim.get('empty_channels', ()))
        self.sense_offsets_ma = {
            int(channel): ma for channel, ma in sim.get('sense_offsets_ma', {}).items()
        }
        self.drive_gains = {
            int(channel): gain for channel, gain in sim.get('drive_gains', {}).items()
        }
        self.i2c = I2cBus(sim.get('i2c_devices', {}))
        self.adc = ad7173.Chip(
            sim.get('adc_id', ad7173.DEVICE_ID),
            self.input_volts,
            AVDD1_V,
            sim.get('timing', 'instant') == 'instant',
            ticks_us,
            ticks_diff,
        )

    def asked_ma(self, channel: int) -> float:
        """The current a channel is asked for: none with its enable pin low, the channel
        powered down or its code 0; else its code by the nominal. The nominal
        is the drive at gain 1; gain 2 doubles the DAC's output, so the
        channel is asked for the current of a code twice its own."""
        enabled, powered, code, gain = self.dac.state(self.pin_value)['DAC'][channel]
        if not (enabled and powered and code):
            return 0.0
        return max(0.0, (code * gain - NOMINAL_OFFSET) / NOMINAL_RATIO)

    def input_volts(self, ain: int) -> float:
        if ain == AIN16:
            return AIN16_V
        if ain in SENSE_INPUTS:
            channel = SENSE_INPUTS.index(ain)
            read_ma = _between(SENSE_READS_MA, self._lit_ma(channel))
            read_ma = min(read_ma + self.sense_offsets_ma.get(channel, 0), SENSE_READS_MA[-1][1])
            return read_ma * SENSE_SLOPE_V + SENSE_BASELINE_V
        channel = CATHODE_INPUTS.index(ain)
        if channel in self.empty_channels:
            return EMPTY_CATHODE_V
        return _between(CATHODE_READS_V, self._lit_ma(channel))

    def _lit_ma(self, channel: int) -> float:
        """The current an LED there carries, stated as the nominal drive's
        current asked for: what its own drive gives of what it is asked."""
        if channel in self.empty_channels:
            return 0.0
        return self.asked_ma(channel) * self.drive_gains.get(channel, 1)

    def set_fault(self, target: str, name: str, on: bool) -> None:
        if target != ADC:
            raise ValueError(f"unknown fault target {repr(target)}; the LED board's is {ADC}")
        self.adc.set_fault(name, on)

    def datagram(self, chip_name: str, buf: bytes) -> bytes:
        if chip_name == ADC:
            return self.adc.datagram(buf)
        return self.dac.datagram(chip_name, buf)

    def written(self, chip_name: str, buf: bytes) -> tuple | None:
        if chip_name == ADC:
            return self.adc.written(buf)
        return self.dac.written(chip_name, buf)

    def state(self, pin_value: 'Callable[[int], int]') -> dict:
        """{chip: state}: what the DAC drives. The ADC drives nothing."""
        return self.dac.state(pin_value)


def build(
    sim: dict,
    ticks_us: 'Callable[[], int]',
    ticks_diff: 'Callable[[int, int], int]',
    pin_value: 'Callable[[int], int]',
    bus_us: 'Callable[[], float]',
) -> Board:
    """The board's chips, as `machine` builds them at the first transfer;
    the DAC times its reset delay on `bus_us`, the bus's clock."""
    return Board(sim, ticks_us, ticks_diff, pin_value, bus_us)
