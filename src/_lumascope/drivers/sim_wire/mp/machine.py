# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The RP2040 `machine` module as the EL-0940 boards' firmware sees it, for
# the firmware running inside MicroPython on the host. This file runs INSIDE
# the MicroPython child process, not in LumaViewPro's interpreter: it
# shadows the runtime's built-in `machine` because it is first on
# MICROPYPATH.
#
# Pure MicroPython, nothing host-only, so the same file can be carried onto a
# physical RP2350 later.
#
# SPI is the board's chips: the model module and the chip-select wiring the
# board's settings (`sim_board.json`, in the working directory the port
# gives the child) name. The model is built on the first transfer, handed
# the clock and a reader of the pins (an LED channel's current depends on
# its enable pin), and each
# transfer goes, as sent, to the chip whose select pin the firmware holds
# low; the chip frames it. So one stub serves every board: GP1 is the XY
# TMC5072 on the motor board and the DAC on the LED board.
#
# The bus's clock (`_bus_us`) is the firmware's sleeps (the `time` stub's
# `slept_us`) and every transfer's wire time at the baudrate its bus was
# built with, never the host's time: a chip that times its own delays (the
# DAC's reset) reads the same on every host. A transfer's wire time is
# counted before the chip takes it, so the chip reads the time its select
# rose.
#
# The control channel. The firmware blocks in stdin's readline() while idle,
# so this code runs only inside the firmware's own SPI transfers:
# - Faults come in on a pipe the port writes, one line per change, at the
#   fd `channel.FAULTS_FD_ENV` names.
#   It is read at every transfer: a pipe write the port has finished is
#   readable at once, so a fault written before a command is in effect from
#   its first transfer.
# - With the oracle on, every register write the model names goes out on
#   stdout as a frame, in order with the firmware's own output, and so does
#   the model's state after every transfer and every change on a pin the
#   state reads; the port takes the frames out before the driver reads.
# The messages themselves are `channel.py`'s.
#
# Interrupts. Nothing here can interrupt the firmware, so what would have
# happened since is caught up (`_catch_up`) when the firmware next reads or
# changes a pin a fan is driven by: each periodic timer that came due gets its
# period's pulses on the counted pins, then its callback. Only a firmware that
# counts a pin's pulses has any: the other firmwares' timers, which nothing
# simulated shows, never fire.

import json
import os
import select
import sys
import time

import channel

_PINS = {}
# The PWM on each pin that has one.
_PWMS = {}
# The handler counting each pin's pulses, and the timers running.
_counted = {}
_timers = []


class Pin:
    IN = 0
    OUT = 1
    OPEN_DRAIN = 2
    PULL_UP = 1
    PULL_DOWN = 2
    IRQ_RISING = 8
    IRQ_FALLING = 4

    def __init__(
        self, id: int, mode: int | None = None, pull: int | None = None, value: int | None = None
    ) -> None:
        self.id = id
        self._v = 1 if pull == Pin.PULL_UP else 0
        if value is not None:
            self._v = 1 if value else 0
        _PINS[id] = self

    def init(self, *a: object, **k: object) -> None:
        pass

    def _set(self, v: int) -> None:
        _catch_up(self.id)
        self._v = v
        _pin_changed(self.id)

    def value(self, v: int | None = None) -> int | None:
        if v is None:
            _catch_up(self.id)
            return self._v
        self._set(1 if v else 0)

    def on(self) -> None:
        self._set(1)

    def off(self) -> None:
        self._set(0)

    high = on
    low = off

    def toggle(self) -> None:
        self._set(self._v ^ 1)

    def irq(self, handler: object = None, *a: object, **k: object) -> None:
        if handler is not None:
            _counted[self.id] = handler


class PWM:
    def __init__(self, pin: 'Pin', **k: object) -> None:
        self._f = 0
        self._d = 0
        self._pin_id = pin.id
        _PWMS[pin.id] = self

    def freq(self, f: int | None = None) -> int | None:
        if f is None:
            return self._f
        self._f = f

    def duty_u16(self, d: int | None = None) -> int | None:
        _catch_up(self._pin_id)
        if d is None:
            return self._d
        self._d = d

    def deinit(self) -> None:
        pass


class Timer:
    PERIODIC = 1
    ONE_SHOT = 0

    def __init__(
        self, id: int = -1, mode: int = PERIODIC, period: int = 0, callback: object = None
    ) -> None:
        if mode == Timer.PERIODIC and period and callback is not None:
            self._period_ms = period
            self._callback = callback
            self._since_ms = time.ticks_ms()
            _timers.append(self)

    def _catch_up(self) -> None:
        # Periods missed are run as one, at the speed now: what a count of
        # the last period reads is the same.
        periods = time.ticks_diff(time.ticks_ms(), self._since_ms) // self._period_ms
        if periods < 1:
            return
        self._since_ms = time.ticks_add(self._since_ms, periods * self._period_ms)
        for pin_id, handler in _counted.items():
            for _ in range(
                _board.fan_circuits.pulses(pin_id, self._period_ms, _pin_level, _pwm_duty)
            ):
                handler(_PINS[pin_id])
        self._callback(self)

    def init(self, *a: object, **k: object) -> None:
        pass

    def deinit(self) -> None:
        pass


_board = None
_oracle = False
# (pin, chip name) for each chip on the board, from its settings; a chip's
# select pin is low while a transfer to it is in flight.
_chip_select = ()

# Open for the life of the process: the port holds the other end.
_faults_in = open('/dev/fd/' + os.getenv(channel.FAULTS_FD_ENV), 'rb')  # noqa: SIM115
_faults_poll = select.poll()
_faults_poll.register(_faults_in, select.POLLIN)


def _read_faults(board) -> None:
    while _faults_poll.poll(0):
        line = _faults_in.readline()
        if not line:
            # The port closed its end; no fault can change any more.
            _faults_poll.unregister(_faults_in)
            return
        on, axis, name = channel.parse_fault_line(line)
        board.set_fault(axis, name, on)


def _catch_up(pin_id: int) -> None:
    # Before the first transfer there is no model, and no fan has turned.
    if _board is None or not _counted or pin_id not in _board.fan_circuits.pins:
        return
    _read_faults(_board)
    for timer in _timers:
        timer._catch_up()


def _pin_level(pin_id: int) -> int | None:
    pin = _PINS.get(pin_id)
    return None if pin is None else pin._v


def _pwm_duty(pin_id: int) -> int | None:
    pwm = _PWMS.get(pin_id)
    return None if pwm is None else pwm._d


def _pin_value(pin_id: int) -> int:
    pin = _PINS.get(pin_id)
    return 0 if pin is None else pin._v


def _report_state() -> None:
    for chip, state in _board.state(_pin_value).items():
        sys.stdout.write(channel.state_frame(chip, state))


def _pin_changed(pin_id: int) -> None:
    # Before the first transfer there is no model; a pin set then is read
    # by the first report after it.
    if _board is not None and _oracle and pin_id in _board.state_pins:
        _report_state()


def _selected_chip():
    for pin_id, name in _chip_select:
        pin = _PINS.get(pin_id)
        if pin is not None and pin._v == 0:
            return name
    return None


def _the_board():
    global _board, _oracle, _chip_select
    if _board is None:
        with open('sim_board.json', encoding='utf-8') as f:
            sim = json.load(f)
        model = __import__(sim['model'])
        _board = model.build(sim, time.ticks_us, time.ticks_diff, _pin_value, _bus_us)
        _oracle = bool(sim['oracle'])
        _chip_select = tuple((pin, name) for pin, name in sim['chip_select'])
    return _board


# The rp2 port's SPI baudrate when none is given.
_DEFAULT_BAUDRATE = 1_000_000

# The wire time of every transfer so far, in microseconds.
_wire_us = 0.0


def _bus_us() -> float:
    return time.slept_us() + _wire_us


class SPI:
    MSB = 0
    LSB = 1

    def __init__(self, id: int, baudrate: int = _DEFAULT_BAUDRATE, *a: object, **k: object) -> None:
        self._baudrate = baudrate

    def _datagram(self, buf: bytes) -> bytes:
        board = _the_board()
        chip = _selected_chip()
        if chip is None:
            # The firmware selects a chip around every transfer it makes, so
            # a transfer with none selected is this board's wiring naming the
            # wrong pin; answered, it would pass as a chip that took it.
            raise ValueError(
                f'an SPI transfer with no chip selected; the board wires {_chip_select}'
            )
        _read_faults(board)
        global _wire_us
        _wire_us += len(buf) * 8 * 1_000_000 / self._baudrate
        out = board.datagram(chip, bytes(buf))
        if _oracle:
            written = board.written(chip, bytes(buf))
            if written is not None:
                sys.stdout.write(channel.write_frame(chip, *written))
            _report_state()
        return out

    def write(self, buf: bytes) -> None:
        self._datagram(buf)

    def read(self, n: int, write: int = 0) -> bytes:
        return self._datagram(bytes((write,) * n))

    def readinto(self, buf: bytearray, write: int = 0) -> None:
        out = self._datagram(bytes((write,) * len(buf)))
        for i in range(len(buf)):
            buf[i] = out[i]

    def write_readinto(self, wb: bytes, rb: bytearray) -> None:
        out = self._datagram(wb)
        for i in range(len(rb)):
            rb[i] = out[i] if i < len(out) else 0


class I2C:
    # The board's I2C bus: whatever devices its model holds. An exchange with
    # an address nothing answers at raises OSError(EIO), as the rp2 port does
    # for a byte no device acknowledged.
    def __init__(self, id: int, *a: object, **k: object) -> None:
        pass

    def scan(self) -> list:
        return _the_board().i2c.scan()

    def readfrom_mem(self, addr: int, memaddr: int, nbytes: int) -> bytes:
        return _the_board().i2c.read(addr, memaddr, nbytes)

    def writeto_mem(self, addr: int, memaddr: int, buf: bytes) -> None:
        _the_board().i2c.write(addr, memaddr, bytes(buf))


class _Mem:
    def __init__(self) -> None:
        self._d = {}

    def __getitem__(self, a: int) -> int:
        return self._d.get(a, 0)

    def __setitem__(self, a: int, v: int) -> None:
        self._d[a] = v


mem32 = _Mem()


def bootloader() -> None:
    raise SystemExit('bootloader')


def reset() -> None:
    raise SystemExit('reset')


def freq(f: int | None = None) -> int:
    return 125_000_000


def unique_id() -> bytes:
    # Eight bytes, as the flash chip's id is on the board, and not all zeros:
    # a board that answers zeros has no id to report.
    return b'\xe6\x61\x41\x03SIM\x01'


# The reset causes as the rp2 port numbers them.
PWRON_RESET = 1
WDT_RESET = 3


def reset_cause() -> int:
    # Every start the simulator makes is a power-on, or a soft reset after
    # one, which leaves the cause as it was. A watchdog reset is not modelled:
    # `reset()` ends the process.
    return PWRON_RESET
