# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The EL-0940's LED board (U50) as its firmware sees it: the DAC80508 that
# sets each channel's current, the enable pin in front of each channel, and
# the AD7173-8 that reads each channel's sense amplifier and cathode. Runs
# INSIDE the MicroPython child behind the `machine.SPI` stub, and imports
# under CPython too, so it is unit-tested in the suite.
#
# What the ADC reads is the conversions LED Controller 3.0.7 states, turned
# round: a channel's current from its DAC code by the drive's nominal, and
# the sense input's voltage from that current by the sense's conversion.
# Neither has been measured below 50 mA or past the amplifier's rail, so the
# readings show that a firmware's code paths run, never what a board reads;
# the bench's record replaces them. Every cathode reads AIN16's voltage, the
# figure 3.0.7 states for an LED that is off, for the same reason.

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

# The sense input's voltage to ground: V = mA * slope + baseline.
SENSE_SLOPE_V = 0.00684
SENSE_BASELINE_V = -0.085


class Board:
    """The DAC, the enable pins and the ADC of one LED board."""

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
        self.adc = ad7173.Chip(
            sim.get('adc_id', ad7173.DEVICE_ID),
            self.input_volts,
            AVDD1_V,
            sim.get('timing', 'instant') == 'instant',
            ticks_us,
            ticks_diff,
        )

    def current_ma(self, channel: int) -> float:
        """What a channel drives: none with its enable pin low, the channel
        powered down or its code 0; else its code by the nominal. The nominal
        is the drive at gain 1; gain 2 doubles the DAC's output, so the
        channel drives as a code twice its own."""
        enabled, powered, code, gain = self.dac.state(self.pin_value)['DAC'][channel]
        if not (enabled and powered and code):
            return 0.0
        return max(0.0, (code * gain - NOMINAL_OFFSET) / NOMINAL_RATIO)

    def input_volts(self, ain: int) -> float:
        if ain == AIN16:
            return AIN16_V
        if ain in SENSE_INPUTS:
            return self.current_ma(SENSE_INPUTS.index(ain)) * SENSE_SLOPE_V + SENSE_BASELINE_V
        return AIN16_V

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
