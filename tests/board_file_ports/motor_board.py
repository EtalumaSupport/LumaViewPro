# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board on USB as an update of one meets it: its port, its files,
and the drive it is while it waits in its bootloader."""

import json

import serial
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID, PyserialBackend
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.stub_builds import STUB_UID
from tests.uf2_images import bootloader_drive

# A field unit's own file: enough of one to make the 5.0 unit's file from.
FIELD_UNIT = {
    'Serial Number': 'SN12074',
    'Axis Present': {'X': 0, 'Y': 0, 'Z': 1, 'T': 0},
    'Axis Microsteps per mm / Objective': {'Z': 80630},
}

# A board that is not the one the port's MicroPython states it is.
OTHER_UID = 'df66141727295628'


class MotorBoardOnUsb(PyserialBackend):
    """One motor board on USB and the backend its port is on: a real
    MicroPython, its port listed under its chip id while the board runs and
    gone while it waits in its bootloader, as the drive ``mounts`` lists.

    A stand-in by design: no simulator has a bootloader, and the runtime
    under the port is 1.29.0 throughout, so a board on 1.19.1 is one whose
    stated version is changed on its way to the host until an image lands.

    Attributes:
        lists: The chip id it lists; ``comes_back_as``, the one it lists
            once an image was copied.
        others: Any other motor boards listed, each a port and its chip id.
        answers_the_call: Whether it comes up in its bootloader when sent.
    """

    def __init__(self, file_ports, mounts, tmp_path):
        self.folder = tmp_path / 'board'
        self.folder.mkdir()
        self.drive = bootloader_drive(tmp_path / 'RPI-RP2')
        self._sent = tmp_path / 'bootloader'
        self._runtime = file_ports['motor'] = RuntimeBoard(self.folder)
        self.lists = self.comes_back_as = STUB_UID
        self.others = []
        self.answers_the_call = True
        mounts.append(lambda: self.drive if self.waiting and self.answers_the_call else None)

    @property
    def sent_to_its_bootloader(self) -> bool:
        return self._sent.exists()

    @property
    def copied_to(self) -> bool:
        return any(self.drive.glob('*.uf2'))

    @property
    def waiting(self) -> bool:
        return self.sent_to_its_bootloader and not self.copied_to

    def on_1_19_1(self) -> None:
        self._runtime.to_host = (b"'1.29.0'", b"'1.19.1'")

    def put_in_its_bootloader(self) -> None:
        self._sent.touch()

    def holds(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in self.folder.iterdir()}

    def comports(self):
        ports = list(self.others)
        if self.copied_to:
            self._runtime.to_host = None
            ports.append(('mpy://motor', self.comes_back_as))
        elif not self.waiting:
            ports.append(('mpy://motor', self.lists))
        listed = []
        for port, uid in ports:
            info = ListPortInfo(port, skip_link_detection=True)
            info.vid, info.pid = EL0940_MOTOR_USB_ID
            info.serial_number = uid
            listed.append(info)
        return listed

    def open(self, **kwargs):
        # serial.Serial opens a device's name alone, and this port is a URL.
        return serial.serial_for_url(kwargs.pop('port'), **kwargs)


def field_motor_board(file_ports, mounts, tmp_path) -> MotorBoardOnUsb:
    """A field motor board on 1.19.1, holding its firmware, a source module
    of it and its unit's file."""
    board = MotorBoardOnUsb(file_ports, mounts, tmp_path)
    board.on_1_19_1()
    (board.folder / 'main.py').write_bytes(b'pass\n')
    (board.folder / 'field.py').write_bytes(b'# the field firmware\n')
    (board.folder / 'motorconfig.json').write_text(json.dumps(FIELD_UNIT))
    return board
