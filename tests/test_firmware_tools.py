# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The firmware tool's bring-up refuses what it cannot finish before it
touches a board (`tools.firmware_tools.bring_up`), and its INI push keeps a
backup of what it overwrites (`tools.firmware_tools.cmd_push_ini`)."""

import argparse

import pytest
import serial.tools.list_ports as list_ports
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers.exceptions import FirmwareUpdateFailedError
from _lumascope.drivers.serial_backend import EL0940_MOTOR_USB_ID
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tools import firmware_tools

# A motor firmware enough for a file session's ends: it answers INFO.
ANSWERS_INFO = b"""import sys
while True:
    if sys.stdin.readline().strip() == 'INFO':
        print('Etaluma Motor Controller')
        print('Firmware: 2024-02-01')
"""


class _Untouched:
    """A backend that fails the test on any listing or open: a stand-in by
    design, the claim being that nothing reaches a port."""

    def comports(self):
        raise AssertionError('a port was listed')

    def open(self, **kwargs):
        raise AssertionError('a port was opened')

    def open_file_transport(self, port):
        raise AssertionError('a port was opened')


def test_a_unit_folder_without_its_unit_file_is_refused_before_any_board_is_touched(tmp_path):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig.json').write_text('{}')
    said = []

    with pytest.raises(FirmwareUpdateFailedError) as told:
        firmware_tools.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            tmp_path / 'erase.uf2',
            tmp_path / 'runtime.uf2',
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'no_unit_file'
    assert said == []
    assert not (tmp_path / 'b').exists()


@pytest.fixture
def listed_motor_board(file_ports, monkeypatch, tmp_path):
    """A real MicroPython listed under the motor board's USB identity: the
    listing a stand-in by design, a test port having none."""
    folder = tmp_path / 'board'
    folder.mkdir()
    (folder / 'main.py').write_bytes(ANSWERS_INFO)
    file_ports['motor'] = RuntimeBoard(folder)

    def comports(*args, **kwargs):
        info = ListPortInfo('mpy://motor', skip_link_detection=True)
        info.vid, info.pid = EL0940_MOTOR_USB_ID
        return [info]

    monkeypatch.setattr(list_ports, 'comports', comports)
    return folder


def _push_ini(tmp_path, *, dry_run=False):
    firmware_tools.cmd_push_ini(
        argparse.Namespace(files=['xymotorconfig.ini'], output=str(tmp_path / 'b'), dry_run=dry_run)
    )


@pytest.mark.firmware_tier
def test_an_ini_push_backs_up_the_file_it_replaces(listed_motor_board, tmp_path):
    (listed_motor_board / 'xymotorconfig.ini').write_bytes(b"the unit's own settings")

    _push_ini(tmp_path)

    assert (tmp_path / 'b' / 'files' / 'xymotorconfig.ini').read_bytes() == (
        b"the unit's own settings"
    )
    assert (listed_motor_board / 'xymotorconfig.ini').read_bytes() == (
        firmware_tools._LVP_ROOT / 'data' / 'firmware' / 'xymotorconfig.ini'
    ).read_bytes()


def test_an_ini_push_dry_run_says_what_it_would_write_and_lists_no_port(
    monkeypatch, tmp_path, capsys
):
    def comports(*args, **kwargs):
        raise AssertionError('a port was listed')

    monkeypatch.setattr(list_ports, 'comports', comports)

    _push_ini(tmp_path, dry_run=True)

    assert 'Would write xymotorconfig.ini' in capsys.readouterr().out
    assert not (tmp_path / 'b').exists()
