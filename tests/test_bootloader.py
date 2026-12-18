# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board reaches its bootloader by the route its state allows, and a
``.uf2`` copied to it is judged by what comes back; each board's port is
found by its own USB identity (`bootloader`).

The simulator has no bootloader drive, so a drive here is a folder of the
test's, listed as a mount: a stand-in by design until the bench record says
what a real board's drive does. The board's files are a real MicroPython's
(``mpy://``), whose ``machine.bootloader()`` leaves the mark the drive's
listing reads; a port that fails at its open is scripted (``scripted://``).
"""

import json
from collections import namedtuple

import pytest
import serial
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import bootloader
from _lumascope.drivers.exceptions import BoardBootloaderError
from _lumascope.drivers.serial_backend import EL0940_LED_USB_ID, EL0940_MOTOR_USB_ID, PYSERIAL
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.protocol_scripted import ScriptedBoard

_Partition = namedtuple('_Partition', 'device mountpoint fstype opts')

INFO_RP2040 = 'UF2 Bootloader v3.0\nModel: Raspberry Pi RP2\nBoard-ID: RPI-RP2\n'
INFO_RP2350 = 'UF2 Bootloader v1.0\nModel: Raspberry Pi RP2350\nBoard-ID: RP2350\n'

# A firmware no session enters: it catches the Ctrl-C the entry sends, as
# the 5.0 builds before the Ctrl-C build did.
CATCHES_CTRL_C = b"""import time
while True:
    try:
        time.sleep(1)
    except KeyboardInterrupt:
        pass
"""


class _Listed:
    """pyserial's backend, its listing the test's ports under the motor
    board's USB identity: a stand-in by design, the listing being the one
    part of a real port a test port has none of."""

    def __init__(self, *ports):
        self.ports = list(ports)

    def comports(self):
        listed = []
        for port in self.ports:
            info = ListPortInfo(port, skip_link_detection=True)
            info.vid, info.pid = EL0940_MOTOR_USB_ID
            listed.append(info)
        return listed

    def open(self, **kwargs):
        return PYSERIAL.open(**kwargs)

    def open_file_transport(self, port):
        return PYSERIAL.open_file_transport(port)


@pytest.fixture
def mounts(monkeypatch, tmp_path):
    """The mounted volumes, as the list of folders this returns; each call
    to the listing reads it then, so a test changes it as a board would."""
    listed: list = []

    def disk_partitions(all=False):
        return [
            _Partition('disk', str(folder), 'msdos', '')
            for folder in (f() if callable(f) else f for f in listed)
            if folder is not None
        ]

    monkeypatch.setattr(bootloader.psutil, 'disk_partitions', disk_partitions)
    # Each bound a test waits out to its failure is shortened; BOOTLOADER_S
    # keeps its own, since every test that reaches it ends with the drive
    # the board's MicroPython leaves, a process the bound would race.
    for bound in ('BY_HAND_S', 'LEAVE_S', 'RETURN_S'):
        monkeypatch.setattr(bootloader, bound, 1.0)
    monkeypatch.setattr(bootloader, '_POLL_S', 0.01)
    return listed


def _drive(folder, info=INFO_RP2040):
    folder.mkdir()
    if info is not None:
        (folder / 'INFO_UF2.TXT').write_text(info)
    return folder


@pytest.fixture
def motor_board(file_ports, monkeypatch, tmp_path):
    """A real MicroPython as the motor board, its files in ``board``; its
    bootloader leaves ``bootloader`` beside them."""
    folder = tmp_path / 'board'
    folder.mkdir()
    file_ports['motor'] = RuntimeBoard(folder)
    return folder


# ---------------------------------------------------------------------------
# The drive
# ---------------------------------------------------------------------------


def test_a_drive_is_an_rp2040s_bootloader_by_its_board_id_alone(mounts, tmp_path):
    """Neither the label nor another board's bootloader makes a drive the
    RP2040's: only the Board-ID its INFO_UF2.TXT states."""
    rp2040 = _drive(tmp_path / 'A')
    mounts += [
        rp2040,
        _drive(tmp_path / 'RPI-RP2', info=None),
        _drive(tmp_path / 'RP2350', info=INFO_RP2350),
        _drive(tmp_path / 'Data', info='a text file of no bootloader\n'),
    ]

    assert bootloader.bootloader_drives() == [rp2040]


def test_two_bootloader_drives_are_refused_before_anything_is_opened(mounts, file_ports, tmp_path):
    mounts += [_drive(tmp_path / 'A'), _drive(tmp_path / 'B')]
    file_ports['held'] = ScriptedBoard()

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed('scripted://held'), tmp_path / 'b', print)

    assert told.value.reason == 'two_bootloader_drives'
    assert file_ports['held'].written == []


# ---------------------------------------------------------------------------
# The route to the bootloader
# ---------------------------------------------------------------------------


def test_a_board_in_its_bootloader_already_is_taken_with_nothing_opened(
    mounts, file_ports, tmp_path
):
    drive = _drive(tmp_path / 'A')
    mounts.append(drive)
    file_ports['held'] = ScriptedBoard(open_fault=serial.SerialException('would be opened'))

    taken = bootloader.to_the_bootloader(_Listed('scripted://held'), tmp_path / 'b', print)

    assert taken == (drive, None)
    assert not (tmp_path / 'b').exists()


@pytest.mark.firmware_tier
def test_a_board_a_session_enters_is_backed_up_and_then_sent_to_its_bootloader(
    mounts, motor_board, tmp_path
):
    (motor_board / 'main.py').write_bytes(b'pass\n')
    (motor_board / 'motorconfig.json').write_text(json.dumps({'Axis Present': 'Z'}))
    drive = _drive(tmp_path / 'A')
    mounts.append(lambda: drive if (tmp_path / 'bootloader').exists() else None)

    taken = bootloader.to_the_bootloader(_Listed('mpy://motor'), tmp_path / 'b', print)

    assert taken[0] == drive
    assert sorted(taken[1]) == ['main.py', 'motorconfig.json']
    backed_up = tmp_path / 'b' / 'files'
    assert {p.name: p.read_bytes() for p in backed_up.iterdir()} == {
        p.name: p.read_bytes() for p in motor_board.iterdir()
    }


class _ListedAs:
    """A listing of ports, each under the USB identity given: a stand-in by
    design, the listing being what the lookup reads and the simulator's bus
    listing one board of each kind."""

    def __init__(self, *ports):
        self.ports = ports

    def comports(self):
        listed = []
        for port, (vid, pid) in self.ports:
            info = ListPortInfo(port, skip_link_detection=True)
            info.vid, info.pid = vid, pid
            listed.append(info)
        return listed


def test_each_board_is_found_by_its_own_usb_identity():
    listed = _ListedAs(('COM3', EL0940_MOTOR_USB_ID), ('COM4', EL0940_LED_USB_ID))

    assert bootloader.board_port(listed, 'motor') == 'COM3'
    assert bootloader.board_port(listed, 'led') == 'COM4'
    assert bootloader.board_port(_ListedAs(('COM3', EL0940_MOTOR_USB_ID)), 'led') is None


def test_two_boards_of_one_kind_are_refused_naming_the_kind():
    listed = _ListedAs(
        ('COM3', EL0940_MOTOR_USB_ID), ('COM4', EL0940_LED_USB_ID), ('COM5', EL0940_LED_USB_ID)
    )

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.board_port(listed, 'led')

    assert told.value.reason == 'two_boards'
    assert 'led boards on COM4, COM5' in str(told.value)


def test_two_motor_boards_are_refused(mounts, file_ports, tmp_path):
    file_ports['one'] = ScriptedBoard()
    file_ports['two'] = ScriptedBoard()

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(
            _Listed('scripted://one', 'scripted://two'), tmp_path / 'b', print
        )

    assert told.value.reason == 'two_boards'
    assert file_ports['one'].written == file_ports['two'].written == []


def test_a_held_port_is_refused_and_never_sent_to_the_hand_route(mounts, file_ports, tmp_path):
    """A port another program holds is no board in need of TP_BOOT: an erase
    by hand would take its files with no backup."""
    file_ports['held'] = ScriptedBoard(open_fault=serial.SerialException('port busy'))
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed('scripted://held'), tmp_path / 'b', said.append)

    assert told.value.reason == 'port_held'
    assert not any('TP_BOOT' in line for line in said)


@pytest.mark.slow
@pytest.mark.firmware_tier
def test_a_board_no_session_enters_is_put_there_by_hand_with_no_backup(
    mounts, motor_board, tmp_path
):
    (motor_board / 'main.py').write_bytes(CATCHES_CTRL_C)
    drive = _drive(tmp_path / 'A')
    said = []
    mounts.append(lambda: drive if any('TP_BOOT' in line for line in said) else None)

    taken = bootloader.to_the_bootloader(_Listed('mpy://motor'), tmp_path / 'b', said.append)

    assert taken == (drive, None)
    assert 'No backup of its files was taken' in said[-1]
    assert not (tmp_path / 'b').exists()


def test_with_no_board_listed_the_hand_route_waits_and_then_fails(mounts, tmp_path):
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed(), tmp_path / 'b', said.append)

    assert told.value.reason == 'no_bootloader_drive'
    assert any('TP_BOOT' in line for line in said)


# ---------------------------------------------------------------------------
# The copy
# ---------------------------------------------------------------------------


def _image(tmp_path):
    uf2 = tmp_path / 'image.uf2'
    uf2.write_bytes(b'UF2\n' * 64)
    return uf2


def test_a_runtime_copied_ends_with_the_boards_port(mounts, file_ports, tmp_path):
    """The bootrom leaves as it takes the image, and the board lists its
    port once MicroPython runs."""
    drive = _drive(tmp_path / 'A')
    uf2 = _image(tmp_path)
    taken = drive / uf2.name
    mounts.append(lambda: None if taken.exists() else drive)
    backend = _Listed()
    real_comports = backend.comports
    backend.comports = lambda: real_comports() if taken.exists() else []
    backend.ports = ['scripted://motor']

    assert bootloader.copy_runtime(uf2, drive, backend) == 'scripted://motor'


def test_a_drive_leaving_is_its_mount_leaving_with_no_file_on_it_read(mounts, tmp_path):
    """The bootrom leaves as it takes the image, and a drive on its way out
    can still be listed while its files fail to read: the wait for it to
    leave watches the mount alone. The info file here refuses every read."""
    drive = _drive(tmp_path / 'A')
    uf2 = _image(tmp_path)
    polls = []

    def listed_for_one_more_poll():
        polls.append(None)
        if not (drive / uf2.name).exists():
            return drive
        return drive if len(polls) <= 2 else None

    mounts.append(listed_for_one_more_poll)
    backend = _Listed('scripted://motor')
    (drive / 'INFO_UF2.TXT').chmod(0)
    try:
        assert bootloader.copy_runtime(uf2, drive, backend) == 'scripted://motor'
    finally:
        (drive / 'INFO_UF2.TXT').chmod(0o644)

    assert len(polls) >= 2, 'the wait never saw the drive listed after the copy'


def test_an_image_the_drive_stays_after_is_not_taken(mounts, tmp_path):
    drive = _drive(tmp_path / 'A')
    mounts.append(drive)

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.copy_erase_image(_image(tmp_path), drive)

    assert told.value.reason == 'uf2_not_taken'


def test_an_erase_image_whose_drive_never_returns_fails_as_such(mounts, tmp_path):
    drive = _drive(tmp_path / 'A')
    uf2 = _image(tmp_path)
    mounts.append(lambda: None if (drive / uf2.name).exists() else drive)

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.copy_erase_image(uf2, drive)

    assert told.value.reason == 'drive_did_not_return'
