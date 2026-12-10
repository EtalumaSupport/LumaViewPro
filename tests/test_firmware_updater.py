# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""
Tests for src/_lumascope/drivers/firmware_updater.py.

Uses mock serial ports and mock filesystem -- no hardware needed.
Covers version parsing, board configs, BOOTSEL detection, serial port
lookup, FWUPDATE command, config backup/restore, UpdateResult, and
the top-level update_firmware orchestrator.
"""

import json
import time
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from _lumascope.drivers.firmware_updater import (
    _parse_uf2_version,
    _detect_bootsel_drive,
    _detect_bootsel_macos,
    _find_serial_port,
    _send_fwupdate_command,
    _backup_configs,
    _restore_configs,
    _report_progress,
    update_firmware,
    deploy_firmware_file,
    BoardType,
    BOARD_CONFIGS,
    _UpdateError,
    UpdateResult,
    UpdateStage,
)
from _lumascope.drivers import firmware_updater
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    BoardReplyUnreadableError,
    BoardReportedError,
)
from _lumascope.drivers.serialboard import SerialBoard
from _lumascope.drivers.sim_wire.backend import MOTOR_DEVICE, MotorBoardSpec, SimWireBackend


def _motor_bus(dialect='field'):
    """A bus with one simulated motor board on *dialect*'s firmware, which the
    updater's SerialBoard finds by the motor board's VID and PID."""
    return SimWireBackend(MotorBoardSpec('LS850T', frozenset('XYZT'), dialect=dialect))


# The updater's own name for time, with sleeps that return at once. Patching
# time.sleep through it would replace the time module's sleep for every
# thread in the process.
_NO_WAIT_TIME = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None)


class BoardFilesStandIn:
    """A board's file session, for the updater's own steps round it.

    # a stand-in by design: the simulator gap, a board's files. The simulated
    # backend refuses a file session, and the updater is the subject here;
    # the session itself is pinned on a real MicroPython in
    # tests/test_board_files.py.

    Installed as ``firmware_updater.BoardFiles``: calling it is opening a
    session. ``held`` is the board's files by name. Each fault, when set,
    is raised by its step. ``answered`` is what the restarted firmware
    answers INFO with at the close.
    """

    def __init__(
        self,
        held=None,
        *,
        open_fault=None,
        names_fault=None,
        write_fault=None,
        close_fault=None,
        answered=('EL-0940 Motor Controller Firmware: 2025-07-22 v2.0.0',),
    ):
        self.held = dict(held or {})
        self.open_fault = open_fault
        self.names_fault = names_fault
        self.write_fault = write_fault
        self.close_fault = close_fault
        self._answer = tuple(answered)
        self.answered = ()
        self.opened_on = []
        self.read_names = []
        self.written = {}
        self.closes = 0
        self.left_running = []

    def install(self, monkeypatch):
        monkeypatch.setattr(firmware_updater, 'BoardFiles', self)
        return self

    def __call__(self, backend, port, label):
        if self.open_fault is not None:
            raise self.open_fault
        self.opened_on.append((backend, port))
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.closes += 1
        if exc is None:
            if self.close_fault is not None:
                raise self.close_fault
            self.answered = self._answer
        return False

    def names(self):
        if self.names_fault is not None:
            raise self.names_fault
        return list(self.held)

    def read(self, name):
        self.read_names.append(name)
        if name not in self.held:
            raise BoardReportedError(f'reading {name}: the board raised: [Errno 2] {name}')
        return self.held[name]

    def write(self, name, data):
        if self.write_fault is not None:
            raise self.write_fault
        self.held[name] = self.written[name] = data

    def leave_running(self, code):
        self.left_running.append(code)


# ---------------------------------------------------------------------------
# 1. _parse_uf2_version
# ---------------------------------------------------------------------------


class TestParseUf2Version:
    def test_semantic_version(self):
        assert _parse_uf2_version(Path('led_firmware_v2.1.0.uf2')) == '2.1.0'

    def test_semantic_version_no_v(self):
        assert _parse_uf2_version(Path('motor_firmware_1.0.3.uf2')) == '1.0.3'

    def test_date_version(self):
        assert _parse_uf2_version(Path('motor_firmware_2026-03-09.uf2')) == '2026-03-09'

    def test_no_version_returns_stem(self):
        assert _parse_uf2_version(Path('custom_build.uf2')) == 'custom_build'

    def test_semantic_takes_precedence_over_date(self):
        # If both patterns appear, semantic (matched first) wins
        assert _parse_uf2_version(Path('fw_v1.2.3_2026-01-01.uf2')) == '1.2.3'

    def test_path_with_directory(self):
        p = Path('/some/dir/led_firmware_v3.0.0.uf2')
        assert _parse_uf2_version(p) == '3.0.0'


# ---------------------------------------------------------------------------
# 2. BoardConfig -- LED and MOTOR configs
# ---------------------------------------------------------------------------


class TestBoardConfig:
    def test_led_config_exists(self):
        cfg = BOARD_CONFIGS[BoardType.LED]
        assert cfg.board_type == BoardType.LED
        assert cfg.vid == 0x0424
        assert cfg.pid == 0x704C
        assert cfg.line_ending == b'\r\n'
        assert 'cal.json' in cfg.config_files
        assert cfg.uf2_prefix == 'led_firmware'

    def test_motor_config_exists(self):
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        assert cfg.board_type == BoardType.MOTOR
        assert cfg.vid == 0x2E8A
        assert cfg.pid == 0x0005
        assert cfg.line_ending == b'\n'
        assert 'motorconfig.json' in cfg.config_files
        assert 'xymotorconfig.ini' in cfg.config_files
        assert cfg.uf2_prefix == 'motor_firmware'

    def test_led_has_longer_timeouts(self):
        led = BOARD_CONFIGS[BoardType.LED]
        motor = BOARD_CONFIGS[BoardType.MOTOR]
        assert led.bootsel_timeout >= motor.bootsel_timeout
        assert led.serial_reappear_timeout >= motor.serial_reappear_timeout


# ---------------------------------------------------------------------------
# 3. _detect_bootsel_drive -- mock filesystem, macOS path
# ---------------------------------------------------------------------------


class TestDetectBootselDrive:
    @patch('_lumascope.drivers.firmware_updater.platform.system', return_value='Darwin')
    @patch('_lumascope.drivers.firmware_updater._detect_bootsel_macos')
    def test_macos_delegates(self, mock_macos, mock_sys):
        mock_macos.return_value = Path('/Volumes/RPI-RP2')
        result = _detect_bootsel_drive()
        assert result == Path('/Volumes/RPI-RP2')
        mock_macos.assert_called_once()

    @patch('_lumascope.drivers.firmware_updater.platform.system', return_value='Darwin')
    @patch('_lumascope.drivers.firmware_updater._detect_bootsel_macos', return_value=None)
    def test_macos_not_found(self, mock_macos, mock_sys):
        assert _detect_bootsel_drive() is None

    @patch('_lumascope.drivers.firmware_updater.platform.system', return_value='FreeBSD')
    def test_unsupported_platform(self, mock_sys):
        assert _detect_bootsel_drive() is None

    @patch('pathlib.Path.exists', return_value=True)
    @patch('pathlib.Path.is_dir', return_value=True)
    def test_macos_found(self, mock_is_dir, mock_exists):
        result = _detect_bootsel_macos()
        assert result == Path('/Volumes/RPI-RP2')

    @patch('pathlib.Path.is_dir', return_value=False)
    def test_macos_no_dir(self, mock_is_dir):
        result = _detect_bootsel_macos()
        assert result is None


# ---------------------------------------------------------------------------
# 4. _find_serial_port -- mock list_ports.comports()
# ---------------------------------------------------------------------------


class TestFindSerialPort:
    @patch('_lumascope.drivers.firmware_updater.list_ports.comports')
    def test_found(self, mock_comports):
        port = MagicMock()
        port.vid = 0x2E8A
        port.pid = 0x0005
        port.device = '/dev/ttyACM0'
        mock_comports.return_value = [port]
        assert _find_serial_port(0x2E8A, 0x0005) == '/dev/ttyACM0'

    @patch('_lumascope.drivers.firmware_updater.list_ports.comports')
    def test_not_found(self, mock_comports):
        port = MagicMock()
        port.vid = 0x1234
        port.pid = 0x5678
        mock_comports.return_value = [port]
        assert _find_serial_port(0x2E8A, 0x0005) is None

    @patch('_lumascope.drivers.firmware_updater.list_ports.comports')
    def test_empty_list(self, mock_comports):
        mock_comports.return_value = []
        assert _find_serial_port(0x2E8A, 0x0005) is None

    @patch('_lumascope.drivers.firmware_updater.list_ports.comports')
    def test_multiple_ports_returns_first_match(self, mock_comports):
        p1 = MagicMock(vid=0x1111, pid=0x2222, device='/dev/ttyACM0')
        p2 = MagicMock(vid=0x2E8A, pid=0x0005, device='/dev/ttyACM1')
        p3 = MagicMock(vid=0x2E8A, pid=0x0005, device='/dev/ttyACM2')
        mock_comports.return_value = [p1, p2, p3]
        assert _find_serial_port(0x2E8A, 0x0005) == '/dev/ttyACM1'


# ---------------------------------------------------------------------------
# 5-6. _send_fwupdate_command -- mock serial, verify bytes + error
# ---------------------------------------------------------------------------


class TestSendFwupdateCommand:
    def _make_motor_config(self):
        return BOARD_CONFIGS[BoardType.MOTOR]

    def _make_led_config(self):
        return BOARD_CONFIGS[BoardType.LED]

    @pytest.mark.firmware_tier
    def test_motor_sends_fwupdate(self):
        """Motor board on firmware with FWUPDATE (the 3.0 firmware, which
        answers 'Entering bootloader mode...'): the board leaves for its
        bootloader and the updater lets go of its port."""
        cfg = self._make_motor_config()
        backend = _motor_bus(dialect='3.0')
        board = SerialBoard(vid=cfg.vid, pid=cfg.pid, label='[FW-Motor]', backend=backend)
        board.connect()
        assert board.is_connected()

        _send_fwupdate_command(board, cfg, backend)

        assert not board.is_connected()
        # The board's firmware has stopped: its port answers a command as
        # MicroPython's prompt does, which is where the simulator leaves a
        # board that has gone to its bootloader. Read on the port itself: a
        # driver's connect resets a board at its prompt.
        port = backend.open(port=MOTOR_DEVICE, timeout=0.1)
        try:
            port.write(b'INFO\n')
            answered = bytearray()
            ends = time.monotonic() + 10.0
            while b'NameError' not in answered:
                assert time.monotonic() < ends, f'the board answered {bytes(answered)!r}'
                answered.extend(port.read(4096))
        finally:
            port.close()

    def test_led_sends_fwupdate(self):
        """LED board: exchange_command('FWUPDATE') is called."""
        cfg = self._make_led_config()
        board = MagicMock()
        board.exchange_command.return_value = None
        _send_fwupdate_command(board, cfg, 'a backend')

        board.exchange_command.assert_called_once_with('FWUPDATE', timeout=3.0)
        board.disconnect.assert_called()

    def test_a_defect_in_the_exchange_leaves_as_itself(self):
        """Only the board's failures become _UpdateError; our own leaves as
        itself, and the board's port is closed on the way out."""
        cfg = self._make_motor_config()
        board = MagicMock()
        board.exchange_command.side_effect = TypeError('a defect')
        with pytest.raises(TypeError, match='a defect'):
            _send_fwupdate_command(board, cfg, 'a backend')
        board.disconnect.assert_called_once_with()

    @pytest.mark.firmware_tier
    def test_a_firmware_without_fwupdate_is_sent_to_its_bootloader_by_a_file_session(
        self, monkeypatch
    ):
        """The field firmware's own not-found answer to FWUPDATE: the driver
        lets the port go, and a file session on that port runs
        machine.bootloader() and reads no reply."""
        cfg = self._make_motor_config()
        backend = _motor_bus()
        files = BoardFilesStandIn().install(monkeypatch)
        board = SerialBoard(vid=cfg.vid, pid=cfg.pid, label='[FW-Motor]', backend=backend)
        board.connect()
        try:
            _send_fwupdate_command(board, cfg, backend)

            assert not board.is_connected()
            assert files.opened_on == [(backend, MOTOR_DEVICE)]
            assert files.left_running == ['import machine\nmachine.bootloader()']
        finally:
            board.disconnect()


# ---------------------------------------------------------------------------
# 7-9. _backup_configs
# ---------------------------------------------------------------------------


class TestBackupConfigs:
    def test_all_files_backed_up(self, tmp_path, monkeypatch):
        """All config files are read and saved to disk."""
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        files = BoardFilesStandIn(
            {
                'motorconfig.json': b'{"motor": 1}',
                'xymotorconfig.ini': b'[xy]\nsteps=100',
                'ztmotorconfig.ini': b'[zt]\nsteps=200',
                'ztmotorconfig2.ini': b'[zt2]\nsteps=300',
            }
        ).install(monkeypatch)

        result = _backup_configs('a backend', 'a port', cfg, tmp_path)

        assert files.opened_on == [('a backend', 'a port')]
        assert files.closes == 1
        assert len(result) == 4
        assert result['motorconfig.json'] == b'{"motor": 1}'
        board_dir = tmp_path / 'motor'
        assert (board_dir / 'motorconfig.json').read_bytes() == b'{"motor": 1}'
        assert (board_dir / 'backup_manifest.json').exists()

        manifest = json.loads((board_dir / 'backup_manifest.json').read_text())
        assert 'motorconfig.json' in manifest
        assert manifest['motorconfig.json']['size'] == len(b'{"motor": 1}')

    def test_missing_file_skipped(self, tmp_path, monkeypatch):
        """File not present on board is skipped (not an error)."""
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        files = BoardFilesStandIn({'motorconfig.json': b'{"motor": 1}'}).install(monkeypatch)

        result = _backup_configs('a backend', 'a port', cfg, tmp_path)

        assert result == {'motorconfig.json': b'{"motor": 1}'}
        assert files.read_names == ['motorconfig.json']

    def test_read_failure_raises(self, tmp_path, monkeypatch):
        """A config file the board lists and cannot give back whole refuses
        the backup, and the session is still closed."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        files = BoardFilesStandIn({'cal.json': b'{}'}).install(monkeypatch)
        files.read = Mock(side_effect=BoardReplyUnreadableError('reading cal.json: not the file'))

        with pytest.raises(_UpdateError, match='could not be backed up') as exc_info:
            _backup_configs('a backend', 'a port', cfg, tmp_path)
        assert exc_info.value.stage == UpdateStage.BACKING_UP_CONFIG
        assert files.closes == 1

    def test_a_session_that_cannot_be_opened_raises(self, tmp_path, monkeypatch):
        """A file session that does not open refuses the backup."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        BoardFilesStandIn(open_fault=BoardNoReplyError('entering the raw REPL')).install(
            monkeypatch
        )

        with pytest.raises(_UpdateError, match='entering the raw REPL') as exc_info:
            _backup_configs('a backend', 'a port', cfg, tmp_path)
        assert exc_info.value.stage == UpdateStage.BACKING_UP_CONFIG

    def test_a_firmware_that_does_not_answer_after_the_backup_raises(self, tmp_path, monkeypatch):
        """The session's close waits for the firmware's answer; a board that
        does not come back refuses the update before anything is flashed."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        BoardFilesStandIn(
            {'cal.json': b'{}'}, close_fault=BoardNoReplyError('no firmware answered INFO')
        ).install(monkeypatch)

        with pytest.raises(_UpdateError, match='no firmware answered INFO') as exc_info:
            _backup_configs('a backend', 'a port', cfg, tmp_path)
        assert exc_info.value.stage == UpdateStage.BACKING_UP_CONFIG


# ---------------------------------------------------------------------------
# 10-11. _restore_configs
# ---------------------------------------------------------------------------


class TestRestoreConfigs:
    def test_surviving_file_skipped(self, tmp_path, monkeypatch):
        """File that survived the update (matches backup) is not rewritten."""
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        data = b'{"motor": 1}'
        files = BoardFilesStandIn({'motorconfig.json': data}).install(monkeypatch)

        result = _restore_configs('a backend', 'a port', cfg, {'motorconfig.json': data}, tmp_path)

        assert result is True
        assert files.written == {}
        assert files.closes == 1

    def test_missing_file_written(self, tmp_path, monkeypatch):
        """File missing from board after update is restored."""
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        data = b'{"motor": 1}'
        files = BoardFilesStandIn().install(monkeypatch)

        result = _restore_configs('a backend', 'a port', cfg, {'motorconfig.json': data}, tmp_path)

        assert result is True
        assert files.written == {'motorconfig.json': data}

    def test_changed_file_restored(self, tmp_path, monkeypatch):
        """File that exists but differs from backup is overwritten."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        backup_data = b'{"cal": "good"}'
        files = BoardFilesStandIn({'cal.json': b'{"cal": "corrupted"}'}).install(monkeypatch)

        result = _restore_configs('a backend', 'a port', cfg, {'cal.json': backup_data}, tmp_path)

        assert result is True
        assert files.written == {'cal.json': backup_data}

    def test_write_failure_raises_naming_the_backup_folder(self, tmp_path, monkeypatch):
        """A write that fails raises _UpdateError, naming the file and the
        folder the backup is in, so the user can find the copy to restore."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        BoardFilesStandIn(
            write_fault=BoardReplyUnreadableError('writing cal.json: cal.json is unchanged')
        ).install(monkeypatch)

        with pytest.raises(_UpdateError, match=r'Failed to restore config: cal\.json') as exc_info:
            _restore_configs('a backend', 'a port', cfg, {'cal.json': b'data'}, tmp_path)
        assert exc_info.value.stage == UpdateStage.RESTORING_CONFIG
        assert str(tmp_path / 'led') in str(exc_info.value)

    def test_a_board_that_cannot_list_its_files_still_gets_every_backup(
        self, tmp_path, monkeypatch
    ):
        """The restore reads each backed-up file to decide, never the listing:
        a flashed board whose listing fails, and which cannot give a file
        back, still gets that file from the backup, since refusing the
        restore would leave it with no configuration at all."""
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        files = BoardFilesStandIn(
            names_fault=BoardReportedError('listing the files: the board raised: EIO')
        ).install(monkeypatch)

        result = _restore_configs(
            'a backend', 'a port', cfg, {'motorconfig.json': b'{"motor": 1}'}, tmp_path
        )

        assert result is True
        assert files.written == {'motorconfig.json': b'{"motor": 1}'}

    def test_a_firmware_that_does_not_answer_after_the_restore_raises_naming_the_backup(
        self, tmp_path, monkeypatch
    ):
        cfg = BOARD_CONFIGS[BoardType.LED]
        BoardFilesStandIn(close_fault=BoardNoReplyError('no firmware answered INFO')).install(
            monkeypatch
        )

        with pytest.raises(_UpdateError, match='could not be restored') as exc_info:
            _restore_configs('a backend', 'a port', cfg, {'cal.json': b'data'}, tmp_path)
        assert exc_info.value.stage == UpdateStage.RESTORING_CONFIG
        assert str(tmp_path / 'led') in str(exc_info.value)

    def test_a_restore_that_wrote_nothing_to_a_board_with_no_firmware_raises_naming_the_backup(
        self, tmp_path, monkeypatch
    ):
        """Every file survived the flash, so the restore only read, and the
        board came back at its prompt as the session found it, which the
        session does not count a failure. The update owes a running
        firmware: the restore raises, naming where the backup is."""
        cfg = BOARD_CONFIGS[BoardType.LED]
        BoardFilesStandIn({'cal.json': b'data'}, answered=()).install(monkeypatch)

        with pytest.raises(_UpdateError, match='no firmware answers') as exc_info:
            _restore_configs('a backend', 'a port', cfg, {'cal.json': b'data'}, tmp_path)
        assert exc_info.value.stage == UpdateStage.RESTORING_CONFIG
        assert str(tmp_path / 'led') in str(exc_info.value)


# ---------------------------------------------------------------------------
# 12. UpdateResult dataclass
# ---------------------------------------------------------------------------


class TestUpdateResult:
    def test_default_fields(self):
        r = UpdateResult(success=True, board_type=BoardType.LED)
        assert r.success is True
        assert r.board_type == BoardType.LED
        assert r.old_version is None
        assert r.new_version is None
        assert r.config_backup_path is None
        assert r.error_message is None
        assert r.error_stage is None
        assert r.warnings == []

    def test_all_fields(self):
        r = UpdateResult(
            success=False,
            board_type=BoardType.MOTOR,
            old_version='1.0.0',
            new_version='2.0.0',
            config_backup_path=Path('/tmp/backup'),
            error_message='something broke',
            error_stage=UpdateStage.COPYING_UF2,
            warnings=['warn1'],
        )
        assert r.success is False
        assert r.old_version == '1.0.0'
        assert r.new_version == '2.0.0'
        assert r.error_message == 'something broke'
        assert r.error_stage == UpdateStage.COPYING_UF2
        assert r.warnings == ['warn1']


# ---------------------------------------------------------------------------
# 13. update_firmware -- same version skips update
# ---------------------------------------------------------------------------


class TestUpdateFirmwareSameVersion:
    @pytest.mark.firmware_tier
    @patch('_lumascope.drivers.firmware_updater._detect_bootsel_drive', return_value=None)
    @patch('_lumascope.drivers.firmware_updater._parse_uf2_version', return_value='3.0.9')
    def test_same_version_returns_success(self, mock_parse, mock_bootsel, tmp_path, monkeypatch):
        """If board already has the target version, skip update: the
        updater's own board finds the 3.0 firmware (3.0.9) on the bus, and
        the firmware is left running."""
        backend = _motor_bus(dialect='3.0')
        uf2 = tmp_path / 'motor_firmware_v3.0.9.uf2'
        uf2.write_bytes(b'\x00' * 1024)

        result = update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=uf2,
            backup_dir=tmp_path / 'backup',
            backend=backend,
        )
        assert result.success is True
        assert result.old_version == '3.0.9'
        assert result.new_version == '3.0.9'
        cfg = BOARD_CONFIGS[BoardType.MOTOR]
        after = SerialBoard(vid=cfg.vid, pid=cfg.pid, label='[FW-Motor]', backend=backend)
        after.connect()
        try:
            assert after.firmware_version == '3.0.9', 'the update was not skipped'
        finally:
            after.disconnect()


# ---------------------------------------------------------------------------
# 14. update_firmware -- pre-existing BOOTSEL drive causes abort
# ---------------------------------------------------------------------------


class TestUpdateFirmwareBootselAbort:
    @patch('_lumascope.drivers.firmware_updater.time', _NO_WAIT_TIME)
    @patch(
        '_lumascope.drivers.firmware_updater._detect_bootsel_drive',
        return_value=Path('/Volumes/RPI-RP2'),
    )
    def test_existing_bootsel_aborts(self, mock_bootsel, tmp_path):
        """Pre-existing BOOTSEL drive causes immediate abort."""
        uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
        uf2.write_bytes(b'\x00' * 1024)

        result = update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=uf2,
            backup_dir=tmp_path / 'backup',
        )
        assert result.success is False
        assert result.error_stage == UpdateStage.PREFLIGHT
        assert 'already mounted' in result.error_message


# ---------------------------------------------------------------------------
# 15. Progress callback -- called at each stage, exception-safe
# ---------------------------------------------------------------------------


class TestProgressCallback:
    def test_report_progress_calls_callback(self):
        cb = Mock()
        _report_progress(cb, UpdateStage.PREFLIGHT, 'hello', 0.5)
        cb.assert_called_once_with(UpdateStage.PREFLIGHT, 'hello', 0.5)

    def test_report_progress_none_callback(self):
        """None callback does not raise."""
        _report_progress(None, UpdateStage.PREFLIGHT, 'hello', 0.5)

    def test_report_progress_exception_safe(self):
        """Callback raising exception does not propagate."""
        cb = Mock(side_effect=RuntimeError('boom'))
        # Should not raise
        _report_progress(cb, UpdateStage.PREFLIGHT, 'hello', 0.5)

    @patch('_lumascope.drivers.firmware_updater.time', _NO_WAIT_TIME)
    @patch(
        '_lumascope.drivers.firmware_updater._detect_bootsel_drive',
        return_value=Path('/Volumes/RPI-RP2'),
    )
    def test_callback_called_on_error(self, mock_bootsel, tmp_path):
        """Progress callback receives FAILED stage on error."""
        cb = Mock()
        uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
        uf2.write_bytes(b'\x00' * 1024)

        update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=uf2,
            progress_callback=cb,
            backup_dir=tmp_path / 'backup',
        )
        # Last call should be FAILED
        stages = [c.args[0] for c in cb.call_args_list]
        assert UpdateStage.PREFLIGHT in stages
        assert UpdateStage.FAILED in stages

    @patch('_lumascope.drivers.firmware_updater.time', _NO_WAIT_TIME)
    @patch(
        '_lumascope.drivers.firmware_updater._detect_bootsel_drive',
        return_value=Path('/Volumes/RPI-RP2'),
    )
    def test_exception_in_callback_does_not_break_update(self, mock_bootsel, tmp_path):
        """Even if progress callback raises, update_firmware still returns result."""
        cb = Mock(side_effect=RuntimeError('callback broke'))
        uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
        uf2.write_bytes(b'\x00' * 1024)

        result = update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=uf2,
            progress_callback=cb,
            backup_dir=tmp_path / 'backup',
        )
        # Should still get a result (the error from BOOTSEL pre-check)
        assert isinstance(result, UpdateResult)


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------


class TestUpdateErrorDataclass:
    def test_fields(self):
        e = _UpdateError('msg', UpdateStage.COPYING_UF2, recoverable=False)
        assert str(e) == 'msg'
        assert e.stage == UpdateStage.COPYING_UF2
        assert e.recoverable is False

    def test_default_recoverable(self):
        e = _UpdateError('msg', UpdateStage.PREFLIGHT)
        assert e.recoverable is True


class TestUpdateFirmwareMissingUf2:
    @patch('_lumascope.drivers.firmware_updater.time', _NO_WAIT_TIME)
    @patch('_lumascope.drivers.firmware_updater._detect_bootsel_drive', return_value=None)
    def test_missing_uf2_file(self, mock_bootsel, tmp_path):
        """Non-existent UF2 file returns error result."""
        result = update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=tmp_path / 'nonexistent.uf2',
            backup_dir=tmp_path / 'backup',
        )
        assert result.success is False
        assert result.error_stage == UpdateStage.PREFLIGHT


class TestUpdateFirmwareTooSmallUf2:
    @patch('_lumascope.drivers.firmware_updater.time', _NO_WAIT_TIME)
    @patch('_lumascope.drivers.firmware_updater._detect_bootsel_drive', return_value=None)
    def test_tiny_uf2(self, mock_bootsel, tmp_path):
        """UF2 file under 512 bytes is rejected."""
        uf2 = tmp_path / 'motor_firmware_v1.0.0.uf2'
        uf2.write_bytes(b'\x00' * 100)

        result = update_firmware(
            board_type=BoardType.MOTOR,
            uf2_path=uf2,
            backup_dir=tmp_path / 'backup',
        )
        assert result.success is False
        assert 'too small' in result.error_message


# ---------------------------------------------------------------------------
# The backup folder is the caller's: update_firmware and deploy_firmware_file
# ---------------------------------------------------------------------------


def _a_connected_board():
    """A connected board on firmware 1.0.0, as the updater's SerialBoard."""
    # The board's files are a stand-in here (BoardFilesStandIn, the
    # simulator gap), and a simulated board beside it would be a second
    # board the files do not belong to.
    # a stand-in by design: its files are BoardFilesStandIn's
    board = MagicMock()
    board.found = True
    board.firmware_version = '1.0.0'
    return board


def _run_each_update(tmp_path, monkeypatch, board, backup_dir):
    """Run update_firmware and deploy_firmware_file on *board*, each with
    *backup_dir*, and return their results by name. The update stops at
    WAITING_BOOTSEL: a stand-in by design for the host's BOOTSEL drive and
    picotool, which the test host does not have."""
    monkeypatch.setattr(firmware_updater, 'SerialBoard', lambda **_kw: board)
    monkeypatch.setattr(firmware_updater, 'time', _NO_WAIT_TIME)
    monkeypatch.setattr(firmware_updater, '_detect_bootsel_drive', lambda: None)
    monkeypatch.setattr(firmware_updater, '_wait_for_bootsel_drive', lambda timeout: None)
    monkeypatch.setattr(firmware_updater, '_find_picotool', lambda: None)
    uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
    uf2.write_bytes(b'\x00' * 1024)
    main_py = tmp_path / 'main.py'
    main_py.write_bytes(b'# firmware\n' * 20)

    def folder(name):
        return None if backup_dir is None else backup_dir / name

    return {
        'update_firmware': update_firmware(
            BoardType.MOTOR, uf2, backup_dir=folder('update_firmware')
        ),
        'deploy_firmware_file': deploy_firmware_file(
            BoardType.MOTOR,
            main_py,
            backup_dir=folder('deploy_firmware_file'),
            skip_post_test=True,
        ),
    }


def test_a_board_that_cannot_list_its_files_is_not_flashed(tmp_path, monkeypatch):
    """A listing that failed is no backup: each update stops before anything
    is written to the board, at the backup, saying the configuration could
    not be backed up -- never read as a board with no files and flashed."""
    files = BoardFilesStandIn(
        {'motorconfig.json': b'{"motor": 1}'},
        names_fault=BoardReportedError('listing the files: the board raised: EIO'),
    ).install(monkeypatch)

    results = _run_each_update(tmp_path, monkeypatch, _a_connected_board(), tmp_path / 'backups')

    for name, result in results.items():
        assert result.success is False, name
        assert result.error_stage == UpdateStage.BACKING_UP_CONFIG, name
        assert 'could not be backed up' in result.error_message, name
        assert 'listing the files' in result.error_message, name
    assert files.written == {}
    assert files.read_names == []


class TestTheBackupFolderIsTheCallers:
    def test_an_update_backs_up_into_the_folder_its_caller_names(self, tmp_path, monkeypatch):
        """Each update writes the board's config files and their manifest
        under the folder its caller named, and reports that folder."""
        config = b'{"motor": 1}'
        backups = tmp_path / 'backups'
        BoardFilesStandIn({'motorconfig.json': config}).install(monkeypatch)
        results = _run_each_update(tmp_path, monkeypatch, _a_connected_board(), backups)

        for name, result in results.items():
            board_dir = backups / name / 'motor'
            assert result.config_backup_path == backups / name, name
            assert (board_dir / 'motorconfig.json').read_bytes() == config, name
            manifest = json.loads((board_dir / 'backup_manifest.json').read_text())
            assert manifest['motorconfig.json']['size'] == len(config), name
        assert results['deploy_firmware_file'].success is True
        assert results['update_firmware'].error_stage == UpdateStage.WAITING_BOOTSEL

    def test_an_update_given_no_folder_takes_no_backup(self, tmp_path, monkeypatch):
        """None takes no backup: no folder is reported and no file is
        written anywhere the test can see."""
        BoardFilesStandIn({'motorconfig.json': b'{"motor": 1}'}).install(monkeypatch)
        results = _run_each_update(tmp_path, monkeypatch, _a_connected_board(), None)

        for name, result in results.items():
            assert result.config_backup_path is None, name
        assert results['deploy_firmware_file'].success is True
        assert results['update_firmware'].error_stage == UpdateStage.WAITING_BOOTSEL
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            'main.py',
            'motor_firmware_v2.0.0.uf2',
        ]

    @pytest.mark.firmware_tier
    def test_an_unmakeable_folder_fails_preflight_before_the_board_is_touched(
        self, tmp_path, monkeypatch
    ):
        """A folder that cannot be made fails each update at PREFLIGHT,
        naming the folder, before the simulated board is connected: no
        version was read from it."""
        backend = _motor_bus()
        monkeypatch.setattr(firmware_updater, '_detect_bootsel_drive', lambda: None)
        a_file = tmp_path / 'a_file'
        a_file.write_bytes(b'')
        unmakeable = a_file / 'backups'
        uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
        uf2.write_bytes(b'\x00' * 1024)
        main_py = tmp_path / 'main.py'
        main_py.write_bytes(b'# firmware\n' * 20)

        for result in (
            update_firmware(BoardType.MOTOR, uf2, backup_dir=unmakeable, backend=backend),
            deploy_firmware_file(BoardType.MOTOR, main_py, backup_dir=unmakeable, backend=backend),
        ):
            assert result.success is False
            assert result.error_stage == UpdateStage.PREFLIGHT
            assert str(unmakeable) in result.error_message
            assert result.old_version is None, 'the board was connected'


# ---------------------------------------------------------------------------
# Every update exit closes the board's port
# ---------------------------------------------------------------------------


class TestEveryUpdateExitClosesThePort:
    @pytest.mark.slow
    @pytest.mark.firmware_tier
    def test_a_failed_update_leaves_the_port_free(self, tmp_path, monkeypatch):
        """Each update that fails after connecting -- here at its file
        session, which a simulated board's backend refuses -- leaves the
        port free, so the next connection to the board opens it."""
        monkeypatch.setattr(firmware_updater, 'time', _NO_WAIT_TIME)
        monkeypatch.setattr(firmware_updater, '_detect_bootsel_drive', lambda: None)
        uf2 = tmp_path / 'motor_firmware_v2.0.0.uf2'
        uf2.write_bytes(b'\x00' * 1024)
        main_py = tmp_path / 'main.py'
        main_py.write_bytes(b'# firmware\n' * 20)
        cfg = BOARD_CONFIGS[BoardType.MOTOR]

        for name, update, stage in (
            (
                'update_firmware',
                lambda backend: update_firmware(
                    BoardType.MOTOR, uf2, backup_dir=tmp_path / 'backup', backend=backend
                ),
                UpdateStage.BACKING_UP_CONFIG,
            ),
            (
                'deploy_firmware_file',
                lambda backend: deploy_firmware_file(
                    BoardType.MOTOR, main_py, backup_dir=None, backend=backend
                ),
                UpdateStage.RESTORING_CONFIG,
            ),
        ):
            backend = _motor_bus()
            result = update(backend)
            assert result.error_stage == stage, name
            assert 'a simulated board has no files' in result.error_message, name
            assert result.old_version is not None, f'{name} failed before connecting'

            after = SerialBoard(vid=cfg.vid, pid=cfg.pid, label='[after]', backend=backend)
            after.connect()
            try:
                assert after.driver is not None, f'{name} left the port open'
            finally:
                after.disconnect()

    def test_a_failed_firmware_write_ends_the_session_and_fails_the_deploy(
        self, tmp_path, monkeypatch
    ):
        """A deploy whose main.py write fails closes its file session, which
        restarts the board on its old main.py, and says which file failed."""
        files = BoardFilesStandIn(
            write_fault=BoardReplyUnreadableError('writing main.py: main.py is unchanged')
        ).install(monkeypatch)
        board = _a_connected_board()
        monkeypatch.setattr(firmware_updater, 'SerialBoard', lambda **_kw: board)
        monkeypatch.setattr(firmware_updater, 'time', _NO_WAIT_TIME)
        main_py = tmp_path / 'main.py'
        main_py.write_bytes(b'# firmware\n' * 20)

        result = deploy_firmware_file(BoardType.MOTOR, main_py, backup_dir=None)

        assert result.success is False
        assert result.error_stage == UpdateStage.RESTORING_CONFIG
        assert 'main.py is unchanged' in result.error_message
        assert files.closes == 1
        board.disconnect.assert_called()

    def test_a_new_main_py_that_does_not_start_fails_the_deploy(self, tmp_path, monkeypatch):
        """The session's close has the restarted firmware's answer or raises:
        a main.py that never answers INFO is a failed deploy carrying what
        the board said, never a success with a warning."""
        BoardFilesStandIn(
            close_fault=BoardReportedError('the MicroPython prompt answered INFO: SyntaxError')
        ).install(monkeypatch)
        board = _a_connected_board()
        monkeypatch.setattr(firmware_updater, 'SerialBoard', lambda **_kw: board)
        main_py = tmp_path / 'main.py'
        main_py.write_bytes(b'# firmware\n' * 20)

        result = deploy_firmware_file(BoardType.MOTOR, main_py, backup_dir=None)

        assert result.success is False
        assert result.error_stage == UpdateStage.VERIFYING_VERSION
        assert 'SyntaxError' in result.error_message

    def test_a_deploy_states_the_version_the_restarted_firmware_answered(
        self, tmp_path, monkeypatch
    ):
        """The new version is what the session's close heard from the board,
        not a detection on a port the session had held."""
        files = BoardFilesStandIn(
            answered=('EL-0940 Motor Controller Firmware: 2026-01-05 v3.1.4',)
        ).install(monkeypatch)
        board = _a_connected_board()
        monkeypatch.setattr(firmware_updater, 'SerialBoard', lambda **_kw: board)
        main_py = tmp_path / 'main.py'
        main_py.write_bytes(b'# firmware\n' * 20)

        result = deploy_firmware_file(
            BoardType.MOTOR, main_py, backup_dir=None, skip_post_test=True
        )

        assert result.success is True
        assert (result.old_version, result.new_version) == ('1.0.0', '3.1.4')
        assert files.written == {'main.py': main_py.read_bytes()}
        board.disconnect.assert_called()
