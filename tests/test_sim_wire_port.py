# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The emulated port: the real motor firmware in MicroPython, at the wire.

What is pinned here is what makes the port a serial link to a board rather
than a pipe to a process: the production driver connects through it with no
change, Ctrl-C and Ctrl-D do what they do on the board, and the process can
neither outlive its port nor fail quietly; and a board is powered with its
scope, booted before a host opens it, as a bench scope switched on earlier is.
"""

import gc
import os
import pathlib
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest
import serial

from _lumascope.drivers import firmware_packages
from _lumascope.drivers.exceptions import HardwareError
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.sim_wire import backend as sim_backend
from _lumascope.drivers.sim_wire import port as sim_port
from _lumascope.drivers.sim_wire.backend import LedBoardSpec, MotorBoardSpec, SimWireBackend
from _lumascope.drivers.sim_wire.mp import channel, tmc5072
from tests.ast_seams import REPO_ROOT, tracked_files
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS

pytestmark = pytest.mark.firmware_tier

ALL_AXES = frozenset('XYZT')
MANIFEST = (sim_backend._PACKAGE / 'firmware' / 'MANIFEST').read_text()


def _open(dialect='3.0', timeout=0.5):
    backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES, dialect=dialect))
    port = backend.open(
        port=backend.comports()[0].device, baudrate=115200, timeout=timeout, write_timeout=1
    )
    _wait_for(lambda: b'Firmware:' in _exchange(port, b'INFO'), what='the board to answer INFO')
    _drain(port)
    return port


def _drain(port):
    # A reply's later lines can trail its first; a test starts on a quiet line.
    saved, port.timeout = port.timeout, 0.1
    while port.read(4096):
        pass
    port.timeout = saved


def _wait_for(predicate, what, limit=5.0):
    deadline = time.monotonic() + limit
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f'timed out waiting for {what}')
        time.sleep(0.01)


def _exchange(port, command: bytes) -> bytes:
    port.reset_input_buffer()
    port.write(command + b'\n')
    return port.readline()


def _at_repl(port) -> bool:
    return port._board._tail == sim_port.REPL_PROMPT


def _firmware_pid(port) -> int:
    return port._board._life.process.proc.pid


# parametrize-justified: each dialect boots its own firmware emulator
@pytest.mark.slow
@pytest.mark.parametrize('dialect', sim_backend.DIALECTS)
def test_the_production_driver_connects_through_the_emulator(dialect):
    spec = MotorBoardSpec('LS850T', ALL_AXES, dialect=dialect)
    board = MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=SimWireBackend(spec))
    try:
        assert board.is_connected() and board.is_responsive()
        date = MANIFEST.split(f'motor-{dialect}.mpy')[1].split('FirmwareDate ')[1].split()[0]
        assert board.firmware_date == date
        assert sorted(board.detect_present_axes()) == sorted(ALL_AXES)
        assert board.get_microscope_model() == 'LS850T'
        # The unit config main ships; its Z agrees with LumaViewPro's defaults.
        assert board.motorconfig.usteps_per_mm('Z') == 170666
    finally:
        board.disconnect()


@pytest.mark.slow
def test_a_board_whose_firmware_is_not_named_runs_the_firmware_that_ships():
    # Every shipped motor board runs the 2024-09-10 field build; a simulated
    # scope that ran anything else would hide what the field firmware does.
    board = MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES)),
    )
    try:
        assert board.firmware_date == '2024-09-10'
    finally:
        board.disconnect()


@pytest.mark.slow
def test_the_axes_the_board_reports_are_the_axes_it_was_given():
    board = MotorBoard(
        motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS,
        backend=SimWireBackend(MotorBoardSpec('LS820', frozenset('Z'))),
    )
    try:
        assert board.detect_present_axes() == ['Z']
    finally:
        board.disconnect()


# The runtime, not the firmware: prints, runs a long loop in C (where the VM
# never checks for an interrupt), then waits for input with nothing between.
_PENDING_CTRL_C = "import sys\nprint('ready')\nx = sum(range(20000000))\nsys.stdin.readline()\n"


# parametrize-justified: each pinned runtime is its own binary and its own process
@pytest.mark.parametrize('dialect', sim_backend.RUNTIME_TAGS)
def test_a_ctrl_c_that_lands_before_the_read_fires_when_the_read_begins(dialect):
    # After each reply the firmware collects garbage and then blocks reading
    # the next command. A Ctrl-C landing in that gap is only scheduled, and
    # the runtime used to sit in the read with it pending until the next input
    # byte; on the board it fires at once. The loop in C makes the gap wide
    # enough that the signal always lands in it.
    proc = subprocess.Popen(
        [str(sim_backend.runtime_path(dialect)), '-c', _PENDING_CTRL_C],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert proc.stdout.readline() == b'ready\n'
        proc.send_signal(signal.SIGINT)
        # stdin stays open: the interrupt must fire with no input arriving.
        proc.wait(timeout=5)
        assert b'KeyboardInterrupt' in proc.stdout.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


# A firmware that turns Ctrl-C off for a span it must finish, then on again;
# it waits for a line in each state, so the test decides when each ends.
_CTRL_C_OFF_THEN_ON = textwrap.dedent(
    """
    import micropython, sys
    micropython.kbd_intr(-1)
    print('off')
    sys.stdin.readline()
    print('still running')
    micropython.kbd_intr(3)
    print('on')
    try:
        sys.stdin.readline()
    except KeyboardInterrupt:
        print('interrupted')
    """
)


def test_an_interrupt_sent_while_the_firmware_has_ctrl_c_off_does_not_end_the_board():
    # On a board, Ctrl-C turned off makes 0x03 an ordinary byte. The port
    # delivers every 0x03 as SIGINT, and the unix runtime answered "off" by
    # restoring the signal's default, so the interrupt ended the process: a
    # simulated board that vanished where a real one carries on. The new
    # firmware turns Ctrl-C off across the clean-up that ends a home.
    proc = subprocess.Popen(
        [str(sim_backend.runtime_path('5.0')), '-c', _CTRL_C_OFF_THEN_ON],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert proc.stdout.readline() == b'off\n'
        proc.send_signal(signal.SIGINT)
        proc.stdin.write(b'\n')
        proc.stdin.flush()
        assert proc.stdout.readline() == b'still running\n'
        # Turned back on, it interrupts the firmware as it did before.
        assert proc.stdout.readline() == b'on\n'
        proc.send_signal(signal.SIGINT)
        assert proc.stdout.readline() == b'interrupted\n'
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()


# Each way a firmware can wait on its input, as it would write it.
_INPUT_WAITS = {
    'a line read': 'sys.stdin.readline()',
    'a read of one character': 'sys.stdin.read(1)',
    'a read of one byte': 'sys.stdin.buffer.read(1)',
    'a read into a buffer': 'sys.stdin.buffer.readinto(bytearray(1))',
    'a poll of stdin': 'p = select.poll(); p.register(sys.stdin, select.POLLIN); p.poll(0)',
    'a poll of its byte stream': (
        'p = select.poll(); p.register(sys.stdin.buffer, select.POLLIN); p.poll(0)'
    ),
}


def test_the_power_on_boot_ends_at_the_firmwares_first_wait_for_input_however_it_waits():
    # The port holds a host's open until the board says its power-on boot is
    # over. A firmware whose loop polls and takes a byte at a time never calls
    # readline, so a boot that only a readline ended would never end for it.
    booted = channel.booted_frame().encode()
    env = dict(
        os.environ,
        MICROPYPATH=':'.join((*sim_backend.module_path('instant'), '.frozen')),
        **{channel.POWER_ON_ENV: '1'},
    )
    not_ended = []
    for dialect in sim_backend.RUNTIME_TAGS:
        for name, wait in _INPUT_WAITS.items():
            script = (
                'import power_on\nimport select\nimport sys\n'
                f"sys.stdout.write('before ')\n{wait}\nsys.stdout.write('after')\n"
            )
            out = subprocess.run(
                [str(sim_backend.runtime_path(dialect)), '-c', script],
                input=b'x\n',
                capture_output=True,
                env=env,
                check=True,
            ).stdout
            if out != b'before ' + booted + b'after':
                not_ended.append((sim_backend.RUNTIME_TAGS[dialect], name, out))
    assert not not_ended


def test_a_simulated_board_answers_its_reset_cause_and_an_id_that_is_not_zeros():
    # A firmware reports both at its start; a board has an eight-byte id and,
    # started by its power, the power-on cause.
    port = _open()
    try:
        port.write(b'\x03')
        _wait_for(lambda: _at_repl(port), what='the REPL after Ctrl-C', limit=2.0)
        _drain(port)
        port.write(
            b'import machine; print(len(machine.unique_id()), any(machine.unique_id()), '
            b'machine.reset_cause() == machine.PWRON_RESET)\n'
        )
        got = bytearray()
        _wait_for(
            lambda: got.extend(port.read(4096)) or b'8 True True' in got,
            what='the id and the cause',
        )
    finally:
        port.close()


# parametrize-justified: each dialect boots its own firmware emulator
@pytest.mark.parametrize('dialect', sim_backend.DIALECTS)
def test_ctrl_c_interrupts_the_running_firmware_into_the_repl(dialect):
    port = _open(dialect)
    try:
        _exchange(port, b'BOGUS')
        port.write(b'\x03')
        _wait_for(lambda: _at_repl(port), what='the REPL after Ctrl-C', limit=2.0)
        assert b'KeyboardInterrupt' in bytes(port._rx)
    finally:
        port.close()


# parametrize-justified: each dialect boots its own firmware emulator
@pytest.mark.parametrize('dialect', sim_backend.DIALECTS)
def test_ctrl_c_and_ctrl_b_at_the_repl_are_the_repls_and_ctrl_d_still_resets(dialect):
    # A driver's recovery sends Ctrl-C twice, then Ctrl-B, then Ctrl-D. On the
    # board only the first Ctrl-C interrupts: the rest meet the REPL, which
    # answers the second Ctrl-C and the Ctrl-B with a fresh prompt, and the
    # Ctrl-D soft-resets it.
    port = _open(dialect)
    try:
        first = _firmware_pid(port)
        port.write(b'\x03')
        _wait_for(lambda: _at_repl(port), what='the REPL after Ctrl-C', limit=2.0)
        _drain(port)
        port.write(b'\x03\x02')
        _wait_for(lambda: _at_repl(port), what='the REPL after Ctrl-C, Ctrl-B', limit=2.0)
        assert _firmware_pid(port) == first
        _drain(port)
        port.write(b'\x04')
        assert _firmware_pid(port) != first
        _wait_for(
            lambda: b'Firmware:' in _exchange(port, b'INFO'), what='the firmware to boot again'
        )
    finally:
        port.close()


def test_ctrl_d_is_a_soft_reset_at_the_repl_and_data_while_running():
    port = _open()
    try:
        port.write(b'\x04')
        assert b'not found' in _exchange(port, b'BOGUS')
        first = _firmware_pid(port)

        port.write(b'\x03')
        _wait_for(lambda: _at_repl(port), what='the REPL after Ctrl-C')
        # A driver reads the prompt before it sends Ctrl-D; the REPL is still
        # where the board is.
        _drain(port)
        port.write(b'\x04')
        assert _firmware_pid(port) != first
        _wait_for(
            lambda: b'Firmware:' in _exchange(port, b'INFO'), what='the firmware to boot again'
        )
    finally:
        port.close()


def test_ctrl_c_then_ctrl_d_in_one_write_is_a_soft_reset():
    # On the board the interrupt lands before the Ctrl-D does, so the Ctrl-D
    # meets the REPL; over a pipe a Ctrl-D ahead of the prompt would be end of
    # input and end the process.
    port = _open()
    try:
        first = _firmware_pid(port)
        port.write(b'\x03\x04')
        assert _firmware_pid(port) != first
        _wait_for(
            lambda: b'Firmware:' in _exchange(port, b'INFO'), what='the firmware to boot again'
        )
    finally:
        port.close()


def test_a_reopened_port_meets_the_same_running_homed_firmware():
    # The motor controller is powered by the board, not by the host cable: a
    # driver that closes its port and opens it again finds the firmware it
    # left, homing included.
    port = _open()
    board = port._board
    pid = _firmware_pid(port)
    assert _exchange(port, b'ZHOME').strip() == b'Z home successful'
    port.close()
    port = sim_port.EmulatedPort(board, port=sim_backend.MOTOR_DEVICE, timeout=0.5)
    try:
        assert _firmware_pid(port) == pid
        assert b'Z homed: True' in _exchange(port, b'FULLINFO')
    finally:
        port.close()


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists('/bin/dash'), reason='needs /bin/dash')
def test_the_board_boots_and_takes_faults_under_dash_with_a_high_fault_fd(monkeypatch):
    # Linux's sh is dash, which refuses a redirection naming an fd above 9;
    # under pytest the fault pipe is well past 9. macOS's sh is bash, which
    # takes any fd, so this runs the launch under dash to see what Linux sees.
    real_popen = subprocess.Popen

    def popen_under_dash(args, **kwargs):
        if args[0] == 'sh':
            args = ['/bin/dash', *args[1:]]
        return real_popen(args, **kwargs)

    monkeypatch.setattr(sim_port.subprocess, 'Popen', popen_under_dash)
    padding = [os.open(os.devnull, os.O_RDONLY) for _ in range(12)]
    try:
        backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES))
        board = MotorBoard(motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, backend=backend)
    finally:
        for fd in padding:
            os.close(fd)
    try:
        backend.motor_board.inject('Z', tmc5072.SWITCH_NEVER_TRIPS)
        # Through the driver's own home call and its deadline: the faulted
        # home runs the firmware's whole timeout as real work in instant
        # time, which a bare exchange's default deadline loses under load.
        with pytest.raises(HardwareError, match='firmware error: ERROR: Z home timeout'):
            board.zhome()
    finally:
        board.disconnect()


def test_the_board_process_ends_when_its_backend_is_released():
    backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES))
    port = backend.open(port=backend.comports()[0].device, baudrate=115200, timeout=0.5)
    pid = _firmware_pid(port)
    port.close()
    # Nothing holds the board now: not the port, not the backend.
    del port, backend
    gc.collect()
    _wait_for(lambda: not _alive(pid), what='the released board to end', limit=5.0)


def test_a_dropped_boards_reader_takes_nothing_from_the_board_built_after_it(monkeypatch):
    """A board's output is read by its own reader alone. A pipe closed while
    its reader was still to read gave its number to the next board's pipe,
    and the late reader took that board's word that it had booted: its open
    then failed after the whole power-on wait."""
    # How long a reader is held for its turn. The collection below comes between
    # the two boards and walks the worker's whole heap: 12.5 s on GitHub's runner.
    turn_s = 60
    real_read = os.read
    readers = []
    second_built, late_read_done = threading.Event(), threading.Event()

    def read(fd, count):
        reader = threading.current_thread()
        if not reader.name.startswith('EmulatedBoard.reader') or reader in readers:
            return real_read(fd, count)
        readers.append(reader)
        if len(readers) > 1:
            # The second board's reader reads after the first one's.
            assert late_read_done.wait(turn_s)
            return real_read(fd, count)
        assert second_built.wait(turn_s)
        try:
            return real_read(fd, count)
        finally:
            late_read_done.set()

    monkeypatch.setattr(sim_port.os, 'read', read)
    spec = MotorBoardSpec('LS850T', ALL_AXES)
    first = SimWireBackend(spec)
    _wait_for(lambda: readers, what="the first board's reader to come to its read")
    del first
    gc.collect()
    second = SimWireBackend(spec)
    second_built.set()
    port = second.open(
        port=second.comports()[0].device, baudrate=115200, timeout=5, write_timeout=1
    )
    try:
        assert b'Firmware:' in _exchange(port, b'INFO')
    finally:
        port.close()


def test_the_board_process_dies_with_the_interpreter_that_opened_it():
    # At stdin EOF the firmware's idle loop spins a whole core forever; a
    # host that dies without closing the port must not leave that behind.
    script = textwrap.dedent(
        """
        import sys, time
        from _lumascope.drivers.sim_wire.backend import MotorBoardSpec, SimWireBackend
        b = SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT')))
        p = b.open(port=b.comports()[0].device, baudrate=115200, timeout=0.5)
        while True:  # the firmware is running, not still starting
            p.write(b'INFO\\n')
            if b'Firmware:' in p.readline():
                break
        print(b.motor_board._life.process.proc.pid, flush=True)
        time.sleep(60)
        """
    )
    host = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=REPO_ROOT,
        env=dict(os.environ, PYTHONPATH=str(REPO_ROOT / 'src')),
        stdout=subprocess.PIPE,
        text=True,
    )
    board_pid = int(host.stdout.readline())
    os.kill(host.pid, signal.SIGKILL)
    host.wait()
    _wait_for(lambda: not _alive(board_pid), what='the orphaned board to die', limit=5.0)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_board_that_goes_away_raises_as_a_pulled_cable_does():
    port = _open()
    try:
        port._board._life.process.proc.kill()
        _wait_for(lambda: port._failure is not None, what='the reader to see the exit')
        port.reset_input_buffer()
        with pytest.raises(serial.SerialException, match='board process exited'):
            port.read(1)
        with pytest.raises(serial.SerialException, match='board process exited'):
            port.write(b'INFO\n')
    finally:
        port.close()


@pytest.mark.slow
def test_a_counted_drop_takes_that_many_replies_and_the_next_comes():
    port = _open()
    try:
        port._board.drop_next_reply(2)
        assert _exchange(port, b'INFO') == b''
        assert _exchange(port, b'INFO') == b''
        assert b'Firmware:' in _exchange(port, b'INFO')
    finally:
        port.close()


def test_a_disarmed_drop_takes_no_reply():
    port = _open()
    try:
        port._board.drop_next_reply(3)
        port._board.disarm_reply()
        assert b'Firmware:' in _exchange(port, b'INFO')
    finally:
        port.close()


def test_a_rebooting_board_is_found_again_only_when_its_boot_is_over():
    backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES))
    device = backend.comports()[0].device
    port = backend.open(port=device, baudrate=115200, timeout=0.5, write_timeout=1)
    try:
        backend.motor_board.reboot(booting_for_s=0.5)
        with pytest.raises(serial.SerialException, match='rebooted'):
            port.write(b'INFO\n')
        assert backend.comports() == []
        with pytest.raises(serial.SerialException, match='unplugged'):
            backend.open(port=device, baudrate=115200, timeout=0.5, write_timeout=1)
        _wait_for(lambda: backend.comports(), what='the board to be found after its boot')
    finally:
        port.close()


def _first_port(backend, timeout=0.5):
    return backend.open(
        port=backend.comports()[0].device, baudrate=115200, timeout=timeout, write_timeout=1
    )


# parametrize-justified: each board's firmware prints its own boot output
@pytest.mark.parametrize(
    ('backend', 'command', 'reply'),
    [
        (lambda: SimWireBackend(None, LedBoardSpec('LS850')), b'INFO', b'RE: INFO'),
        (
            lambda: SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES, dialect='3.0')),
            b'ZHOME',
            b'Z home successful',
        ),
    ],
    ids=['led', 'motor-3.0'],
)
def test_a_boards_power_on_output_never_reaches_the_first_port(backend, command, reply):
    # The board booted when the scope was switched on, with no host to hear
    # it, so the first line after the first open answers the first command.
    port = _first_port(backend())
    try:
        port.write(command + b'\n')
        assert port.readline().strip() == reply
    finally:
        port.close()


# parametrize-justified: each board's firmware sleeps through its own boot
@pytest.mark.parametrize(
    ('backend', 'answer'),
    [
        (
            lambda: SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES, timing='realistic')),
            b'Mainboard Firmware:',
        ),
        (lambda: SimWireBackend(None, LedBoardSpec('LS850', timing='realistic')), b'RE: INFO'),
    ],
    ids=['motor', 'led'],
)
def test_a_realistic_board_has_booted_before_its_first_open(backend, answer):
    # The firmware sleeps 3 s (motor) and 2 s (LED) at power-on, on the
    # bench before LumaViewPro starts; the first command is answered at once.
    backend = backend()
    started = time.monotonic()
    port = _first_port(backend, timeout=5)
    try:
        port.write(b'INFO\n')
        assert answer in port.read_until(answer)
        assert time.monotonic() - started < 1.0
    finally:
        port.close()


def test_two_opens_during_the_power_on_boot_connect_one_port():
    # An open waits out the boot with the board's lock let go; the second
    # open is still refused, as on a port already open elsewhere.
    backend = SimWireBackend(None, LedBoardSpec('LS850', timing='realistic'))
    outcomes = []

    def _open_one():
        try:
            outcomes.append(_first_port(backend))
        except serial.SerialException as refused:
            outcomes.append(refused)

    openers = [threading.Thread(target=_open_one) for _ in range(2)]
    for opener in openers:
        opener.start()
    for opener in openers:
        opener.join()
    ports = [o for o in outcomes if isinstance(o, sim_port.EmulatedPort)]
    refusals = [str(o) for o in outcomes if isinstance(o, serial.SerialException)]
    try:
        assert len(ports) == 1
        assert refusals == [f'{backend.led_board.label}: the port is already open elsewhere']
    finally:
        for port in ports:
            port.close()


@pytest.mark.slow
def test_a_realistic_reboot_boots_on_the_real_clock():
    # Only the power-on is in the past; a reboot happens while the host waits.
    backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES, timing='realistic'))
    backend.motor_board.reboot()
    started = time.monotonic()
    port = _first_port(backend, timeout=8)
    try:
        port.write(b'INFO\n')
        assert b'Firmware:' in port.readline()
        assert time.monotonic() - started > 1.0
    finally:
        port.close()


# One realistic 3.0 home, about 5 s. The field firmware's realistic home is
# pinned through the API (tests/test_simulator_tier.py).
@pytest.mark.slow
def test_a_realistic_3_0_board_homes_on_the_real_clock_after_its_power_on():
    backend = SimWireBackend(MotorBoardSpec('LS850T', ALL_AXES, dialect='3.0', timing='realistic'))
    port = _first_port(backend, timeout=30)
    try:
        started = time.monotonic()
        port.write(b'HOME\n')
        assert b'complete' in port.read_until(b'complete')
        assert time.monotonic() - started > 2.0
    finally:
        port.close()


def test_output_nobody_reads_overflows_loudly(monkeypatch):
    monkeypatch.setattr(sim_port, 'RX_LIMIT_BYTES', 2048)
    port = _open()
    try:
        for _ in range(60):
            try:
                port.write(b'FULLINFO\n')
            except serial.SerialException:
                break
            time.sleep(0.005)
        _wait_for(lambda: port._failure is not None, what='the overflow')
        assert 'nothing is reading it' in port._failure
    finally:
        port.close()


def test_the_motor_firmwares_are_the_motor_images_the_manifest_lists():
    # A pinned runtime with no motor image is not a motor firmware, and an
    # image the manifest lists that went missing must not drop out unnoticed.
    listed = {
        line.split()[0][len('motor-') : -len('.mpy')]
        for line in MANIFEST.splitlines()
        if line.startswith('motor-')
    }
    assert set(sim_backend.DIALECTS) == listed


def test_a_missing_runtime_is_refused_by_name(monkeypatch, tmp_path):
    monkeypatch.setattr(sim_backend, '_PACKAGE', tmp_path)
    with pytest.raises(serial.SerialException, match=r'build_sim_runtime\.sh'):
        sim_backend.runtime_path('3.0')


def test_the_repo_carries_compiled_firmware_and_no_source_but_a_builds_entry_file():
    # A board runs main.py by that name and as source only, so each build of
    # the 5.0 tree carries one: the two statements that start the loop. Any
    # other source, or anything more in that file, is firmware in this repo.
    # The simulator's field and 3.0 images, and the 5.0 tree's builds.
    folders = tuple(
        folder.relative_to(REPO_ROOT).as_posix()
        for folder in (sim_backend._PACKAGE / 'firmware', firmware_packages.BUILDS)
    )
    source = {rel: (REPO_ROOT / rel).read_text().split() for rel in tracked_files(folders)}
    builds = tracked_files((folders[1],), '*/MANIFEST.json')
    assert builds
    assert source == {
        f'{pathlib.PurePosixPath(rel).parent}/main.py': ['import', 'commands', 'commands.run()']
        for rel in builds
    }
    mpys = tracked_files(folders, '**/*.mpy')
    for mpy in [REPO_ROOT / rel for rel in mpys]:
        data = mpy.read_bytes()
        assert data[:1] == b'M', f'{mpy.name} is not MicroPython bytecode'
        assert b'/Users/' not in data and b'/home/' not in data, f'{mpy.name} embeds a local path'
