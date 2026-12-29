# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A motor board reaches its bootloader by the route its state allows, and a
``.uf2`` copied to it is judged by what comes back; each board's port is
found by its own USB identity (`bootloader`). A motor board's bring-up
(`bootloader.bring_up`) refuses what it cannot finish before it touches the
board. Its update (`bootloader.update_motor_board`) ends with the build
running and the unit's file on the board from every state it can be found
in, or says what the board was left as.

The simulator has no bootloader drive, so a drive here is a folder of the
test's, listed as a mount: a stand-in by design until the bench record says
what a real board's drive does. The board's files are a real MicroPython's
(``mpy://``), whose ``machine.bootloader()`` leaves the mark the drive's
listing reads; a port that fails at its open is scripted (``scripted://``).
"""

import json
import os

import pytest
import serial
from serial.tools.list_ports_common import ListPortInfo

from _lumascope.drivers import bootloader
from _lumascope.drivers.board_files import BoardFiles
from _lumascope.drivers.exceptions import (
    BoardBootloaderError,
    BoardNoReplyError,
    FirmwareUpdateFailedError,
)
from _lumascope.drivers.firmware_packages import MOTOR_BUILD, read_package
from _lumascope.drivers.serial_backend import (
    EL0940_LED_USB_ID,
    EL0940_MOTOR_USB_ID,
    PYSERIAL,
    PyserialBackend,
)
from _lumascope.drivers.unit_file import migrated, unit_file_bytes
from tests.board_file_ports.protocol_mpy import RuntimeBoard
from tests.board_file_ports.protocol_scripted import ScriptedBoard
from tests.board_file_ports.stub_builds import STUB_UID, stub_package
from tests.uf2_images import (
    RP2350,
    bootloader_drive,
    erase_image,
    runtime_banner,
    runtime_image,
    uf2,
)

INFO_RP2350 = 'UF2 Bootloader v1.0\nModel: Raspberry Pi RP2350\nBoard-ID: RP2350\n'

# A unit's file the board would take.
_UNIT_FILE = b"""{
    "Axis Present": {"X": 0, "Y": 0, "Z": 1, "T": 0},
    "Z Module": "EL-1210",
    "Fan": {"HiLo": "fitted", "PWM": "none"}
}"""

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


class _Untouched:
    """A backend that fails the test on any listing or open: a stand-in by
    design, the claim being that nothing reaches a port."""

    def comports(self):
        raise AssertionError('a port was listed')

    def open(self, **kwargs):
        raise AssertionError('a port was opened')

    def open_file_transport(self, port):
        raise AssertionError('a port was opened')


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
    rp2040 = bootloader_drive(tmp_path / 'A')
    mounts += [
        rp2040,
        bootloader_drive(tmp_path / 'RPI-RP2', info=None),
        bootloader_drive(tmp_path / 'RP2350', info=INFO_RP2350),
        bootloader_drive(tmp_path / 'Data', info='a text file of no bootloader\n'),
    ]

    assert bootloader.bootloader_drives() == [rp2040]


def test_two_bootloader_drives_are_refused_before_anything_is_opened(mounts, file_ports, tmp_path):
    mounts += [bootloader_drive(tmp_path / 'A'), bootloader_drive(tmp_path / 'B')]
    file_ports['held'] = ScriptedBoard()

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed('scripted://held'), tmp_path / 'b', print)

    assert told.value.reason == 'two_bootloader_drives'
    assert file_ports['held'].written == []


# ---------------------------------------------------------------------------
# The route to the bootloader
# ---------------------------------------------------------------------------


def test_a_board_in_its_bootloader_already_is_taken_with_no_backup(mounts, tmp_path):
    """A board in its bootloader lists no port, so the drive is its own."""
    drive = bootloader_drive(tmp_path / 'A')
    mounts.append(drive)

    taken = bootloader.to_the_bootloader(_Listed(), tmp_path / 'b', print)

    assert taken == (drive, None)
    assert not (tmp_path / 'b').exists()


def test_a_drive_beside_a_listed_motor_board_is_another_boards_and_is_refused(
    mounts, file_ports, tmp_path
):
    """The motor board lists its port, so the drive is some other RP2040's,
    and an image copied to it would go on that one."""
    drive = bootloader_drive(tmp_path / 'A')
    mounts.append(drive)
    file_ports['motor'] = ScriptedBoard()

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed('scripted://motor'), tmp_path / 'b', print)

    assert told.value.reason == 'another_board_in_its_bootloader'
    assert file_ports['motor'].written == []
    assert [path.name for path in drive.iterdir()] == ['INFO_UF2.TXT']


def test_a_drive_whose_files_cannot_be_read_is_told_by_its_reason(mounts, tmp_path):
    drive = bootloader_drive(tmp_path / 'A')
    mounts.append(drive)
    (drive / 'INFO_UF2.TXT').chmod(0)
    try:
        with pytest.raises(BoardBootloaderError) as told:
            bootloader.bootloader_drives()
    finally:
        (drive / 'INFO_UF2.TXT').chmod(0o644)

    assert told.value.reason == 'drive_not_read'
    assert str(drive) in str(told.value)


@pytest.mark.firmware_tier
def test_a_board_a_session_enters_is_backed_up_and_then_sent_to_its_bootloader(
    mounts, motor_board, tmp_path
):
    (motor_board / 'main.py').write_bytes(b'pass\n')
    (motor_board / 'motorconfig.json').write_text(json.dumps({'Axis Present': 'Z'}))
    drive = bootloader_drive(tmp_path / 'A')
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
    drive = bootloader_drive(tmp_path / 'A')
    said = []
    mounts.append(lambda: drive if any('TP_BOOT' in line for line in said) else None)

    taken = bootloader.to_the_bootloader(_Listed('mpy://motor'), tmp_path / 'b', said.append)

    assert taken == (drive, None)
    assert 'No backup of its files was taken' in said[-1]
    assert not (tmp_path / 'b').exists()


@pytest.mark.slow
def test_with_no_board_listed_the_hand_route_waits_and_then_fails(mounts, tmp_path):
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.to_the_bootloader(_Listed(), tmp_path / 'b', said.append)

    assert told.value.reason == 'no_bootloader_drive'
    assert any('TP_BOOT' in line for line in said)


# ---------------------------------------------------------------------------
# The copy
# ---------------------------------------------------------------------------


def _image(tmp_path, runtime=None):
    """A judged image: a runtime stating ``runtime``, else an erase image."""
    if runtime is None:
        return bootloader.judge_image(erase_image(tmp_path / 'image.uf2'))
    return bootloader.judge_image(runtime_image(tmp_path / 'image.uf2', runtime), runtime=runtime)


def test_an_image_is_judged_from_the_file_alone(tmp_path):
    """A UF2's blocks, its chip and the MicroPython it states are read from
    the file, each case answered by its reason or the tag it states."""
    field = 'v1.19.1-628-gecd4d5439-dirty'
    whole = uf2(tmp_path / 'whole.uf2', text=runtime_banner('v1.29.0'))
    cut = tmp_path / 'cut.uf2'
    cut.write_bytes(whole.read_bytes()[:-100])
    unmarked = tmp_path / 'unmarked.uf2'
    unmarked.write_bytes(b'\0' * 512)
    cases = {
        # A banner split across two blocks reads whole.
        'runtime': (whole, 'v1.29.0', 'v1.29.0'),
        'the field runtime': (
            runtime_image(tmp_path / 'f.uf2', field),
            'v1.29.0',
            'runtime_not_the_builds',
        ),
        'the erase image': (erase_image(tmp_path / 'e.uf2'), None, None),
        'the erase image as a runtime': (
            erase_image(tmp_path / 'e2.uf2'),
            'v1.29.0',
            'runtime_not_the_builds',
        ),
        'a runtime as the erase image': (
            runtime_image(tmp_path / 'r.uf2', 'v1.29.0'),
            None,
            'not_an_erase_image',
        ),
        'a Pico 2 runtime': (
            uf2(tmp_path / 'p2.uf2', (RP2350,), runtime_banner('v1.29.0')),
            'v1.29.0',
            'image_for_another_chip',
        ),
        'a cut file': (cut, 'v1.29.0', 'not_a_uf2'),
        'a block with no magic': (unmarked, 'v1.29.0', 'not_a_uf2'),
    }
    answered = {}
    for case, (path, runtime, _) in cases.items():
        try:
            answered[case] = bootloader.judge_image(path, runtime=runtime).micropython
        except BoardBootloaderError as e:
            answered[case] = e.reason
    assert answered == {case: expected for case, (_, _, expected) in cases.items()}


def test_a_runtime_copied_ends_with_the_boards_port(mounts, file_ports, tmp_path):
    """The bootrom leaves as it takes the image, and the board lists its
    port once MicroPython runs."""
    drive = bootloader_drive(tmp_path / 'A')
    uf2 = _image(tmp_path, 'v1.29.0')
    taken = drive / uf2.path.name
    mounts.append(lambda: None if taken.exists() else drive)
    backend = _Listed()
    real_comports = backend.comports
    backend.comports = lambda: real_comports() if taken.exists() else []
    backend.ports = ['scripted://motor']

    assert bootloader.copy_runtime(uf2, drive, backend) == 'scripted://motor'


def test_two_boards_listed_after_the_copy_never_say_nothing_was_changed(
    mounts, file_ports, tmp_path
):
    drive = bootloader_drive(tmp_path / 'A')
    image = _image(tmp_path, 'v1.29.0')
    mounts.append(lambda: None if (drive / image.path.name).exists() else drive)

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.copy_runtime(image, drive, _Listed('scripted://one', 'scripted://two'))

    assert told.value.reason == 'two_boards_after_the_copy'
    assert 'was changed' not in str(told.value)


def test_a_drive_leaving_is_its_mount_leaving_with_no_file_on_it_read(mounts, tmp_path):
    """The bootrom leaves as it takes the image, and a drive on its way out
    can still be listed while its files fail to read: the wait for it to
    leave watches the mount alone. The info file here refuses every read."""
    drive = bootloader_drive(tmp_path / 'A')
    uf2 = _image(tmp_path, 'v1.29.0')
    polls = []

    def listed_for_one_more_poll():
        polls.append(None)
        if not (drive / uf2.path.name).exists():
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


@pytest.mark.slow
def test_an_image_the_drive_stays_after_is_not_taken(mounts, tmp_path):
    drive = bootloader_drive(tmp_path / 'A')
    mounts.append(drive)

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.copy_erase_image(_image(tmp_path), drive)

    assert told.value.reason == 'uf2_not_taken'


@pytest.mark.slow
def test_an_erase_image_whose_drive_never_returns_fails_as_such(mounts, tmp_path):
    drive = bootloader_drive(tmp_path / 'A')
    uf2 = _image(tmp_path)
    mounts.append(lambda: None if (drive / uf2.path.name).exists() else drive)

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.copy_erase_image(uf2, drive)

    assert told.value.reason == 'drive_did_not_return'


# ---------------------------------------------------------------------------
# The bring-up
# ---------------------------------------------------------------------------


def test_a_unit_folder_without_its_unit_file_is_refused_before_any_board_is_touched(tmp_path):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig.json').write_text('{}')
    said = []

    with pytest.raises(FirmwareUpdateFailedError) as told:
        bootloader.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            tmp_path / 'runtime.uf2',
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'no_unit_file'
    assert said == []
    assert not (tmp_path / 'b').exists()


def test_bring_up_given_the_erase_image_as_its_runtime_is_refused_before_any_board_is_touched(
    tmp_path,
):
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig2.json').write_bytes(_UNIT_FILE)
    said = []

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.bring_up(
            _Untouched(),
            tmp_path / 'unit',
            erase_image(tmp_path / 'flash_nuke.uf2'),
            tmp_path / 'b',
            said.append,
        )

    assert told.value.reason == 'runtime_not_the_builds'
    assert said == []
    assert not (tmp_path / 'b').exists()


@pytest.mark.firmware_tier
def test_a_board_holding_a_folder_is_refused_before_it_is_sent_to_its_bootloader(
    mounts, motor_board, tmp_path
):
    (motor_board / 'main.py').write_bytes(b'pass\n')
    (motor_board / 'lib').mkdir()
    (tmp_path / 'unit').mkdir()
    (tmp_path / 'unit' / 'motorconfig2.json').write_bytes(_UNIT_FILE)

    with pytest.raises(FirmwareUpdateFailedError) as told:
        bootloader.bring_up(
            _Listed('mpy://motor'),
            tmp_path / 'unit',
            runtime_image(tmp_path / 'runtime.uf2', read_package(MOTOR_BUILD).micropython),
            tmp_path / 'b',
            print,
        )

    assert told.value.reason == 'board_holds_a_folder'
    assert not (tmp_path / 'bootloader').exists()
    assert not (tmp_path / 'b').exists()


def test_a_drive_beside_the_board_is_refused_before_its_unit_file_is_read(
    mounts, file_ports, tmp_path
):
    mounts.append(bootloader_drive(tmp_path / 'A'))
    file_ports['motor'] = ScriptedBoard()

    with pytest.raises(BoardBootloaderError) as told:
        bootloader.bring_up(
            _Listed('scripted://motor'),
            None,
            runtime_image(tmp_path / 'runtime.uf2', read_package(MOTOR_BUILD).micropython),
            tmp_path / 'b',
            print,
        )

    assert told.value.reason == 'another_board_in_its_bootloader'
    assert file_ports['motor'].written == []


# ---------------------------------------------------------------------------
# The whole update of a motor board
# ---------------------------------------------------------------------------

# A field unit's own file: enough of one to make the 5.0 unit's file from.
FIELD_UNIT = {
    'Serial Number': 'SN12074',
    'Axis Present': {'X': 0, 'Y': 0, 'Z': 1, 'T': 0},
    'Axis Microsteps per mm / Objective': {'Z': 80630},
}

# A board that is not the one the port's MicroPython states it is.
OTHER_UID = 'df66141727295628'


class _MotorBoard(PyserialBackend):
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


@pytest.fixture
def unit(file_ports, mounts, tmp_path):
    """A field motor board on 1.19.1, holding its firmware, a source module
    of it and its unit's file."""
    board = _MotorBoard(file_ports, mounts, tmp_path)
    board.on_1_19_1()
    (board.folder / 'main.py').write_bytes(b'pass\n')
    (board.folder / 'field.py').write_bytes(b'# the field firmware\n')
    (board.folder / 'motorconfig.json').write_text(json.dumps(FIELD_UNIT))
    return board


def _update(board, tmp_path, *, backup='b', told=lambda line: None, **given):
    """The stub motor build put on ``board`` as LumaViewPro would, nobody
    there to short TP_BOOT; ``given`` over that."""
    package = stub_package('motor')
    image = tmp_path / 'runtime.uf2'
    if not image.exists():
        runtime_image(image, package.micropython)
    bootloader.update_motor_board(
        board,
        package,
        bootloader.judge_image(image, runtime=package.micropython),
        tmp_path / backup,
        told,
        **{
            'uid': None,
            'prepared': None,
            'kept': None,
            'by_hand': None,
            'changing': lambda uid, backup: None,
            **given,
        },
    )


def _refused(board, tmp_path, **given):
    """The reason an update ends with, and its whole failure."""
    with pytest.raises((BoardBootloaderError, FirmwareUpdateFailedError)) as told:
        _update(board, tmp_path, **given)
    return told.value


def _made_from_the_field_file() -> bytes:
    return unit_file_bytes(migrated(FIELD_UNIT).unit)


@pytest.mark.firmware_tier
def test_a_field_motor_board_ends_on_the_build_with_its_unit_file_and_its_own_files(unit, tmp_path):
    """The caller is told the board's chip id and where its files are before
    anything on the board changes; what is kept there is the board as it was
    and, beside it, the unit's file it is given."""
    before = unit.holds()
    changing = []

    def record(uid, backup):
        changing.append((uid, backup, unit.sent_to_its_bootloader, unit.holds()))

    unit.lists = STUB_UID.upper()
    _update(unit, tmp_path, changing=record)

    backup = tmp_path / 'b'
    assert changing == [(STUB_UID, backup, False, before)]
    assert unit.copied_to
    assert unit.holds() == {
        **stub_package('motor').files,
        'motorconfig.json': before['motorconfig.json'],
        'motorconfig2.json': _made_from_the_field_file(),
    }
    assert {p.name: p.read_bytes() for p in (backup / 'files').iterdir()} == before
    assert (backup / 'motorconfig2.json').read_bytes() == _made_from_the_field_file()


@pytest.mark.firmware_tier
def test_a_board_on_the_builds_micropython_is_installed_on_with_no_bootloader(unit, tmp_path):
    """Its old firmware here answers nothing, so an update that had to end
    one session and open another would fail on the silence."""
    unit._runtime.to_host = None
    (unit.folder / 'main.py').write_bytes(b'import time\nwhile True:\n    time.sleep(1)\n')

    _update(unit, tmp_path)

    assert not unit.sent_to_its_bootloader
    assert unit.holds()['main.py'] == stub_package('motor').files['main.py']
    assert unit.holds()['motorconfig2.json'] == _made_from_the_field_file()


@pytest.mark.firmware_tier
def test_an_oems_lock_refuses_what_it_names_and_leaves_the_board_as_it_was(unit, tmp_path):
    """``Main`` locks the firmware, ``uf2`` the MicroPython: a board that
    needs no other MicroPython is updated past a ``uf2`` of 0. A file
    prepared for the unit is Etaluma's own, and is not asked."""

    def locked(**flags):
        stated = json.dumps({**FIELD_UNIT, 'Overwritable': flags})
        (unit.folder / 'motorconfig.json').write_text(stated)
        return unit.holds()

    for flag in ('Main', 'uf2'):
        held = locked(**{flag: 0})
        refused = _refused(unit, tmp_path)
        assert refused.reason == 'locked'
        assert f'Overwritable {flag} 0' in str(refused)
        assert unit.holds() == held
        assert not unit.sent_to_its_bootloader
        assert not (tmp_path / 'b').exists()

    unit._runtime.to_host = None
    _update(unit, tmp_path)
    assert unit.holds()['motorconfig2.json'] != _UNIT_FILE

    locked(Main=0)
    (unit.folder / 'motorconfig2.json').unlink()
    _update(unit, tmp_path, backup='second', prepared=_UNIT_FILE)
    assert unit.holds()['motorconfig2.json'] == _UNIT_FILE


@pytest.mark.firmware_tier
def test_the_boards_own_unit_file_is_the_one_it_holds_else_made_from_its_field_one(unit, tmp_path):
    """A board with neither, or with none a unit can be read from, is
    refused as it was. One whose 5.0 file is damaged gets it made again, and
    the person is told."""
    unit._runtime.to_host = None
    refused = {}
    for name, field in {'neither': None, 'unusable': b'{'}.items():
        (unit.folder / 'motorconfig.json').unlink(missing_ok=True)
        if field is not None:
            (unit.folder / 'motorconfig.json').write_bytes(field)
        held = unit.holds()
        refused[name] = _refused(unit, tmp_path).reason
        assert unit.holds() == held
    assert refused == {'neither': 'no_unit_file', 'unusable': 'unit_file_not_made'}

    (unit.folder / 'motorconfig.json').write_text(json.dumps(FIELD_UNIT))
    (unit.folder / 'motorconfig2.json').write_bytes(b'{ damaged')
    said = []
    _update(unit, tmp_path, told=said.append)
    assert unit.holds()['motorconfig2.json'] == _made_from_the_field_file()
    assert any('motorconfig2.json cannot be read' in line for line in said)

    (unit.folder / 'motorconfig2.json').write_bytes(_UNIT_FILE)
    _update(unit, tmp_path, backup='second')
    assert unit.holds()['motorconfig2.json'] == _UNIT_FILE


@pytest.mark.firmware_tier
def test_a_board_found_in_its_bootloader_has_its_files_kept_once_it_can_be_read(unit, tmp_path):
    """Its drive states neither its chip id nor its files, so the caller is
    told of the change before the copy with neither, and again with both
    before the install."""
    before = unit.holds()
    unit.put_in_its_bootloader()
    changing = []
    said = []

    _update(
        unit,
        tmp_path,
        told=said.append,
        changing=lambda uid, backup: changing.append((uid, backup, unit.copied_to)),
    )

    assert changing == [(None, None, False), (STUB_UID, tmp_path / 'b', True)]
    assert any(str(tmp_path / 'b') in line for line in said)
    kept = tmp_path / 'b' / 'files'
    assert {p.name: p.read_bytes() for p in kept.iterdir()} == before
    assert unit.holds()['motorconfig2.json'] == _made_from_the_field_file()


@pytest.mark.firmware_tier
def test_a_cut_update_is_finished_with_what_it_kept_wherever_the_cut_left_the_board(unit, tmp_path):
    """The cut left the board's own files gone, so only the kept unit file
    can bring the unit back: from its bootloader, and from its prompt. The
    first backup stays as it was and no other is made."""
    kept = tmp_path / 'first'
    kept.mkdir()
    (kept / 'motorconfig2.json').write_bytes(_UNIT_FILE)
    for path in unit.folder.iterdir():
        path.unlink()
    unit.put_in_its_bootloader()

    _update(unit, tmp_path, uid=STUB_UID, kept=kept)
    from_its_bootloader = unit.holds()
    for path in unit.folder.iterdir():
        path.unlink()
    _update(unit, tmp_path, uid=STUB_UID, kept=kept)

    whole = {**stub_package('motor').files, 'motorconfig2.json': _UNIT_FILE}
    assert from_its_bootloader == unit.holds() == whole
    assert [path.name for path in kept.iterdir()] == ['motorconfig2.json']
    assert not (tmp_path / 'b').exists()


def test_a_finish_whose_kept_unit_file_is_gone_is_refused_before_any_board_is_touched(tmp_path):
    refused = _refused(_Untouched(), tmp_path, kept=tmp_path / 'gone')

    assert refused.reason == 'no_unit_file'


@pytest.mark.firmware_tier
def test_a_finish_that_cannot_go_on_never_says_the_board_is_as_it_was(unit, tmp_path):
    kept = tmp_path / 'first'
    kept.mkdir()
    (kept / 'motorconfig2.json').write_bytes(_UNIT_FILE)
    (unit.folder / 'lib').mkdir()

    refused = _refused(unit, tmp_path, uid=STUB_UID, kept=kept)

    assert refused.reason == 'install_not_begun'
    assert 'Nothing on the board was changed' not in str(refused)
    assert str(kept) in str(refused)


def test_a_finish_that_cannot_reach_its_board_says_where_the_first_try_kept_its_files(
    mounts, file_ports, tmp_path
):
    """Its port held, another board in its place, and another board's drive
    beside it."""
    kept = tmp_path / 'first'
    kept.mkdir()
    (kept / 'motorconfig2.json').write_bytes(_UNIT_FILE)
    file_ports['motor'] = ScriptedBoard(open_fault=serial.SerialException('port busy'))
    board = _Listed('scripted://motor')

    refused = [
        _refused(board, tmp_path, kept=kept),
        _refused(board, tmp_path, kept=kept, uid=STUB_UID),
    ]
    mounts.append(bootloader_drive(tmp_path / 'A'))
    refused.append(_refused(board, tmp_path, kept=kept))

    assert [(failure.reason, failure.backup) for failure in refused] == [
        ('port_held', kept),
        ('not_the_board_asked', kept),
        ('another_board_in_its_bootloader', kept),
    ]


@pytest.mark.firmware_tier
def test_what_is_kept_is_on_this_computers_drive_before_the_board_changes(
    unit, monkeypatch, tmp_path
):
    """One power cut can take this computer and the board together, and the
    finish installs the kept unit's file as it finds it."""
    before = unit.holds()
    flushed = set()
    fsync = os.fsync

    def flush(descriptor):
        # A stand-in by design, passing the call on: no test cuts the power.
        flushed.add(os.fstat(descriptor).st_ino)
        fsync(descriptor)

    monkeypatch.setattr(os, 'fsync', flush)
    kept = {}

    def changing(uid, backup):
        for path in backup.rglob('*'):
            if path.is_file():
                kept[path.name] = path.stat().st_ino in flushed

    _update(unit, tmp_path, changing=changing)

    assert kept == dict.fromkeys([*before, 'MANIFEST.json', 'motorconfig2.json'], True)


@pytest.mark.firmware_tier
def test_another_board_after_the_copy_gets_no_file(unit, tmp_path):
    """A drive states no chip id, so the image may have gone to another
    board than the one sent to its bootloader."""
    before = unit.holds()
    unit.comes_back_as = OTHER_UID

    refused = _refused(unit, tmp_path)

    assert refused.reason == 'another_board_after_the_copy'
    assert OTHER_UID in str(refused) and STUB_UID in str(refused)
    assert refused.backup == tmp_path / 'b'
    assert unit.holds() == before


@pytest.mark.firmware_tier
def test_a_board_named_by_its_chip_id_is_updated_beside_another(unit, file_ports, tmp_path):
    file_ports['other'] = ScriptedBoard()
    unit.others = [('scripted://other', OTHER_UID)]

    _update(unit, tmp_path, uid=STUB_UID.upper())

    assert unit.holds()['motorconfig2.json'] == _made_from_the_field_file()
    assert file_ports['other'].written == []


def test_another_board_than_the_one_named_is_refused_unopened(mounts, file_ports, tmp_path):
    board = _MotorBoard(file_ports, mounts, tmp_path)
    file_ports['motor'] = ScriptedBoard()
    board.lists = OTHER_UID

    refused = _refused(board, tmp_path, uid=STUB_UID)

    assert refused.reason == 'not_the_board_asked'
    assert OTHER_UID in str(refused)


def test_with_nobody_there_a_board_that_cannot_be_reached_fails_at_once(
    mounts, file_ports, monkeypatch, tmp_path
):
    """No board is waited for that only a person could put in its
    bootloader: one that is not there, and one that lets no session in."""
    monkeypatch.setattr(bootloader, 'BY_HAND_S', 600.0)
    monkeypatch.setattr(bootloader, 'BOOTLOADER_S', 600.0)
    said = []
    absent = _refused(_Listed(), tmp_path, told=said.append)

    def lets_no_session_in(*args):
        # A stand-in by design: a board that does this takes mpremote ten
        # seconds to give up on.
        raise BoardNoReplyError('could not enter raw repl')

    monkeypatch.setattr(bootloader, 'BoardFiles', lets_no_session_in)
    silent = _refused(_Listed('scripted://motor'), tmp_path, told=said.append)

    assert (absent.reason, silent.reason) == ('no_bootloader_drive', 'backup_failed')
    assert 'could not enter raw repl' in str(silent)
    assert not any('TP_BOOT' in line for line in said)


@pytest.mark.firmware_tier
def test_a_board_that_never_reaches_its_bootloader_says_how_it_returns_and_where_its_files_are(
    unit, monkeypatch, tmp_path
):
    monkeypatch.setattr(bootloader, 'BOOTLOADER_S', 0.5)
    unit.answers_the_call = False

    refused = _refused(unit, tmp_path)

    assert refused.reason == 'no_bootloader_drive'
    assert 'switch the microscope off and unplug its USB cable' in str(refused)
    assert refused.backup == tmp_path / 'b'


@pytest.mark.firmware_tier
def test_a_board_that_does_not_take_its_sending_is_told_by_its_reason(unit, monkeypatch, tmp_path):
    def not_taken(self, code):
        # A stand-in by design: the runtime under the port takes any code.
        raise BoardNoReplyError('could not exec command')

    monkeypatch.setattr(BoardFiles, 'leave_running', not_taken)

    refused = _refused(unit, tmp_path)

    assert refused.reason == 'no_bootloader_drive'
    assert 'could not exec command' in str(refused)
    assert refused.backup == tmp_path / 'b'


@pytest.mark.firmware_tier
def test_files_that_cannot_be_kept_after_the_copy_leave_the_update_unfinished(unit, tmp_path):
    """The MicroPython is on by then, so the board is not as it was."""
    unit.put_in_its_bootloader()
    (unit.folder / 'motorconfig.json').unlink()

    refused = _refused(unit, tmp_path)

    assert refused.reason == 'install_not_begun'
    assert 'holds no motorconfig2.json' in str(refused)
    assert 'Nothing on the board was changed' not in str(refused)


@pytest.mark.firmware_tier
def test_a_caller_that_cannot_record_the_change_stops_it(unit, tmp_path):
    before = unit.holds()

    def cannot(uid, backup):
        raise OSError('the disk is full')

    with pytest.raises(OSError, match='the disk is full'):
        _update(unit, tmp_path, changing=cannot)

    assert not unit.sent_to_its_bootloader
    assert unit.holds() == before
