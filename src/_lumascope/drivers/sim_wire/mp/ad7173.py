# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The AD7173-8 of the EL-0940's LED board, as its firmware sees it over SPI.
# Runs INSIDE the MicroPython child behind the `machine.SPI` stub, and
# imports under CPython too, so it is unit-tested in the suite. Pure Python:
# no dataclasses, no typing imports, nothing host-only.
#
# The register map, the communications byte, the ID and the reset are Analog
# Devices' own drivers' (no-OS `ad717x.h` and `ad7173_8_regs.h`, Linux
# `drivers/iio/adc/ad7173.c`); the datasheet itself was not reachable when
# this was written, so what only it states is marked below as not read.
#
# A transfer is one register access, the communications byte then the
# register's bytes, most significant first, or a reset: at least 64 ones. A
# transfer of any other shape is refused, as a frame the firmware should not
# send: the model does not guess what the chip would make of it.
#
# A conversion is the single conversion mode alone, of the one enabled
# channel, through its setup's reference and coding. The offset and gain
# registers are held and never applied: no firmware writes them. What each
# analog input reads is the board's, handed in as a routine.

try:
    from collections.abc import Callable
except ImportError:
    # MicroPython has no collections.abc and never evaluates annotations, so
    # the name only has to exist for the annotations to parse.
    Callable = None

# The communications byte: bit 7 low enables the access, bit 6 reads, the
# low six bits are the register.
WEN = 0x80
READ = 0x40
ADDRESS = 0x3F

STATUS = 0x00
ADCMODE = 0x01
IFMODE = 0x02
REGCHECK = 0x03
DATA = 0x04
GPIOCON = 0x06
ID = 0x07
CH0 = 0x10
SETUPCON0 = 0x20
FILTCON0 = 0x28
OFFSET0 = 0x30
GAIN0 = 0x38

# Each register's size in bytes.
SIZES = {STATUS: 1, ADCMODE: 2, IFMODE: 2, REGCHECK: 3, DATA: 3, GPIOCON: 2, ID: 2}
for _n in range(16):
    SIZES[CH0 + _n] = 2
for _n in range(8):
    SIZES[SETUPCON0 + _n] = 2
    SIZES[FILTCON0 + _n] = 2
    SIZES[OFFSET0 + _n] = 3
    SIZES[GAIN0 + _n] = 3

READ_ONLY = (STATUS, REGCHECK, DATA, ID)

# STATUS: RDY high while no conversion waits to be read.
RDY = 0x80
ADC_ERROR = 0x40

# IFMODE: DATA_STAT appends STATUS to every read of DATA.
DATA_STAT = 0x40

# ADCMODE's MODE field, bits 6 to 4.
MODE_CONTINUOUS = 0
MODE_SINGLE = 1
MODE_STANDBY = 2
MODE_POWER_DOWN = 3

# A channel register: enable, setup, positive and negative input.
CH_EN = 0x8000

# A setup register: bipolar coding and the reference.
BIPOLAR = 0x1000
REF_INTERNAL = 0b10
REF_AVDD1 = 0b11
INTERNAL_REF_V = 2.5

# The AD7173-8's ID, the low four bits its silicon's own. A board's chip
# states the four; this is the value with none, until a bench read records
# one.
DEVICE_ID = 0x30D0

# 64 ones on DIN reset the chip.
RESET_BYTES = 8

CODE_MAX = 0xFFFFFF

# How long a single conversion takes before RDY falls, in the realistic
# timing: derived from the bench's 5.2 ms a reading, which counts the
# firmware's two 100 us waits too, never measured alone.
CONVERSION_US = 5000

# Hardware faults a test can switch on: no conversion ever completes, or
# every conversion completes with its error flag set.
NEVER_READY = 'never_ready'
ERROR_FLAG = 'error_flag'
FAULTS = (NEVER_READY, ERROR_FLAG)


def _reset_registers() -> dict:
    """The registers after a reset, as far as the model needs them: STATUS
    with no conversion waiting and channel 0 enabled (Linux's driver: "All
    channels are enabled by default after a reset", and disables them).
    The other reset values are the datasheet's, not read: every register a
    firmware converts through it writes first."""
    regs = dict.fromkeys(SIZES, 0)
    regs[STATUS] = RDY
    regs[CH0] = CH_EN
    return regs


class Chip:
    """The ADC, its registers and the single conversion in flight."""

    def __init__(
        self,
        device_id: int,
        input_volts: 'Callable[[int], float]',
        avdd1_v: float,
        instant: bool,
        ticks_us: 'Callable[[], int]',
        ticks_diff: 'Callable[[int, int], int]',
    ) -> None:
        """
        Args:
            device_id: What the ID register reads.
            input_volts: An analog input's voltage to ground, AIN0 to AIN16.
            avdd1_v: AVDD1, the reference a setup can select.
            instant: Whether a conversion is ready at once, else after
                CONVERSION_US.
        """
        self.device_id = device_id
        self.input_volts = input_volts
        self.avdd1_v = avdd1_v
        self.instant = instant
        self.ticks_us = ticks_us
        self.ticks_diff = ticks_diff
        self.faults = set()
        self.regs = _reset_registers()
        # (channel register index, started at) of the conversion in flight.
        self.converting = None

    def set_fault(self, name: str, on: bool) -> None:
        if name not in FAULTS:
            raise ValueError(f'unknown fault {repr(name)}; faults are {FAULTS}')
        if on:
            self.faults.add(name)
        else:
            self.faults.discard(name)

    def _is_reset(self, buf: bytes) -> bool:
        return len(buf) >= RESET_BYTES and all(byte == 0xFF for byte in buf)

    def _size(self, address: int) -> int:
        size = SIZES.get(address)
        if size is None:
            raise ValueError(f'ADC: register 0x{address:02x} is not one of the chip registers')
        if address == DATA and self.regs[IFMODE] & DATA_STAT:
            return size + 1
        return size

    def _access(self, buf: bytes) -> tuple:
        """(address, read, size) of a transfer's access, refused if it is not
        one whole access."""
        comms = buf[0]
        if comms & WEN:
            raise ValueError(f'ADC: communications byte 0x{comms:02x} with WEN high')
        address = comms & ADDRESS
        size = self._size(address)
        if len(buf) != 1 + size:
            # One f-string: MicroPython 1.19 cannot join two.
            raise ValueError(
                f'ADC: a {len(buf)}-byte transfer to register 0x{address:02x}, which takes the communications byte and {size}'
            )
        return address, bool(comms & READ), size

    def datagram(self, buf: bytes) -> bytes:
        self._settle()
        if self._is_reset(buf):
            self.regs = _reset_registers()
            self.converting = None
            return bytes(len(buf))
        address, read, size = self._access(buf)
        if read:
            value = self.regs[address]
            if address == ID:
                value = self.device_id
            if address == DATA:
                if size == 4:
                    value = value << 8 | self.regs[STATUS]
                self.regs[STATUS] |= RDY
            return bytes(1) + value.to_bytes(size, 'big')
        if address in READ_ONLY:
            raise ValueError(f'ADC: a write to read-only register 0x{address:02x}')
        value = int.from_bytes(buf[1:], 'big')
        self.regs[address] = value
        if address == ADCMODE:
            self._start(value >> 4 & 0x7)
        return bytes(len(buf))

    def written(self, buf: bytes) -> tuple | None:
        """(None, register, value) of the write a transfer makes, or None for
        a read or a reset."""
        if self._is_reset(buf) or buf[0] & READ:
            return None
        return None, buf[0] & ADDRESS, int.from_bytes(buf[1:], 'big')

    def _start(self, mode: int) -> None:
        if mode in (MODE_STANDBY, MODE_POWER_DOWN):
            self.converting = None
            return
        if mode != MODE_SINGLE:
            raise ValueError(f'ADC: mode {mode} is not modelled; the single conversion is')
        enabled = [n for n in range(16) if self.regs[CH0 + n] & CH_EN]
        if len(enabled) != 1:
            raise ValueError(
                f'ADC: a single conversion with channels {enabled} enabled; one is modelled'
            )
        self.regs[STATUS] |= RDY
        self.converting = (enabled[0], self.ticks_us())

    def _settle(self) -> None:
        """Complete the conversion in flight if its time has come."""
        if self.converting is None or NEVER_READY in self.faults:
            return
        channel, started = self.converting
        if not self.instant and self.ticks_diff(self.ticks_us(), started) < CONVERSION_US:
            return
        self.converting = None
        code, clamped = self._convert(self.regs[CH0 + channel])
        self.regs[DATA] = code
        # The flag at a clamped code is the family's convention, not read in
        # this chip's datasheet: the bench's status bytes decide it.
        error = ADC_ERROR if clamped or ERROR_FLAG in self.faults else 0
        self.regs[STATUS] = error | channel

    def _convert(self, channel_reg: int) -> tuple:
        """(code, whether it was clamped to the code range) of a conversion
        of one channel register."""
        setup = self.regs[SETUPCON0 + (channel_reg >> 12 & 0x7)]
        reference = setup >> 4 & 0x3
        if reference == REF_AVDD1:
            vref = self.avdd1_v
        elif reference == REF_INTERNAL:
            vref = INTERNAL_REF_V
        else:
            raise ValueError('ADC: an external reference is not modelled; the board has none')
        positive, negative = channel_reg >> 5 & 0x1F, channel_reg & 0x1F
        for ain in (positive, negative):
            if ain > 16:
                raise ValueError(f'ADC: input {ain} is not modelled; AIN0 to AIN16 are')
        vin = self.input_volts(positive) - self.input_volts(negative)
        if setup & BIPOLAR:
            code = round((vin / vref + 1) * (1 << 23))
        else:
            code = round(vin / vref * (1 << 24))
        clamped = max(0, min(CODE_MAX, code))
        return clamped, clamped != code
