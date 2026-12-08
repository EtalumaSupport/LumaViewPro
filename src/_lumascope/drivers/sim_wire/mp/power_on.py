# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
# The board's power-on boot, which the firmware's first command read ends.
# Runs INSIDE the MicroPython child, imported by the launch after the console
# and before the firmware.
#
# A board is powered with its scope, so its power-on boot is over before a
# host opens its port. A process the port starts as that power-on
# (channel.POWER_ON_ENV set) is booting until the firmware first waits for
# input: the realistic clock (`realistic/time.py`) runs the boot's sleeps on
# a virtual clock, and the port holds a host's open until a BOOTED frame on
# stdout says the boot is over. A soft reset or a reboot starts a process with
# no power-on: it boots on the real clock while a host waits, as a board does.
#
# The first wait is the firmware's first look at its input, however it looks:
# a read of sys.stdin or of sys.stdin.buffer (a line, a count of bytes, into
# a buffer), or a poll of either. The field and 3.0 firmwares block in
# sys.stdin.readline(); a firmware whose loop polls and takes a byte at a
# time never calls it. sys.stdin cannot be reassigned on any runtime, so
# `sys` itself is replaced in sys.modules before the firmware imports it, by a
# stand-in whose stdin wraps the real one. The wrapper is an io.IOBase with
# ioctl: a firmware registers stdin with select.poll, and poll refuses a
# plain object. A poll never asks the wrapper anything the wrapper can count
# as a wait (it takes the file descriptor at the register, on every runtime),
# so `select` is replaced the same way, by a stand-in whose poll objects know
# when they watch stdin.

import io
import os
import select
import sys

import utime

import channel

booting = os.getenv(channel.POWER_ON_ENV) == '1'
# The runtime's ticks_us when the power-on boot ended; for a process with no
# power-on boot, when it started.
ended_us = None if booting else utime.ticks_us()

# MicroPython's stream ioctl request for a poll.
_MP_STREAM_POLL = 3


def _boot_over() -> None:
    global booting, ended_us
    ended_us = utime.ticks_us()
    booting = False
    sys.stdout.write(channel.booted_frame())


def _input_awaited() -> None:
    if booting:
        _boot_over()


class _Stdin(io.IOBase):
    """The firmware's stdin, or its byte stream: every way of waiting on it
    ends the power-on boot, then does what the real one does."""

    def __init__(self, real: object) -> None:
        self._real = real
        self._poll = select.poll()
        self._poll.register(real, select.POLLIN)
        if hasattr(real, 'buffer'):
            self.buffer = _Stdin(real.buffer)

    def readline(self, *a: int) -> str | bytes:
        _input_awaited()
        return self._real.readline(*a)

    def read(self, *a: int) -> str | bytes:
        _input_awaited()
        return self._real.read(*a)

    def readinto(self, *a: object) -> int:
        _input_awaited()
        return self._real.readinto(*a)

    def ioctl(self, request: int, arg: int) -> int:
        if request == _MP_STREAM_POLL:
            return select.POLLIN if self._poll.poll(0) else 0
        return 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


class _Poll:
    """A poll object the firmware made: a poll that watches its stdin is a wait
    for input."""

    def __init__(self, real: object) -> None:
        self._real = real
        self._watches_stdin = False

    def register(self, obj: object, *a: int) -> None:
        if isinstance(obj, _Stdin):
            self._watches_stdin = True
        self._real.register(obj, *a)

    def poll(self, *a: int) -> list:
        if self._watches_stdin:
            _input_awaited()
        return self._real.poll(*a)

    def ipoll(self, *a: int) -> object:
        if self._watches_stdin:
            _input_awaited()
        return self._real.ipoll(*a)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


class _Select:
    def __init__(self, real: object) -> None:
        self._real = real

    def poll(self) -> _Poll:
        return _Poll(self._real.poll())

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


class _Sys:
    def __init__(self, real: object) -> None:
        self._real = real
        self.stdin = _Stdin(real.stdin)

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


if booting:
    sys.modules['sys'] = _Sys(sys)
    sys.modules['select'] = _Select(select)
