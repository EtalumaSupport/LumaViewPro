# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Bring-up is a record the session holds, and what it reports comes from that record.

A client that subscribed at creation hears each bring-up outcome once,
typed; a client that connects later reads the same facts from
``ScopeSession.bring_up_record``: which parts came up, the cause for each
that did not, what bring-up substituted for a saved setting the camera
could not take, and the settings file set aside. Nothing came up is one
notice. A camera's heading is its own, not doubled with its category.

Real-mode scopes, with the registries answering for the hardware this
machine does not have.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import _lumascope.modules.lumascope_api._lumascope as lumascope_module
import _lumascope.modules.settings_init as settings_init
from _lumascope.drivers import fx2driver
from _lumascope.drivers.exceptions import (
    BoardNoReplyError,
    CameraRunningLumaViewFirmwareError,
    CameraUsbDriverUnusableError,
)
from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.registry import DeclinedDriver, DriverFallback, _NoLiveDriverError
from _lumascope.drivers.simulated_camera import SimulatedCamera
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.drivers.usb_driver_binding import FX2_FIRMWARE
from _lumascope.modules.channel_record import entry_axes, load_scope_models
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    BinningSubstitutedNotice,
    CameraNotAvailableError,
    ConfigurationDefectError,
    FrameRefittedNotice,
    LedBoardUnavailableError,
    LedSafetyOffNotTakenError,
    MotorBoardUnavailableError,
)
from _lumascope.modules.lumascope_api.bring_up import (
    REASON_PHRASES,
    PartStatus,
    SettingsSetAside,
)
from _lumascope.modules.lumascope_api.simulation import SimulatedScope, SimulatedUsbBinding
from _lumascope.modules.scope_parts import Board
from _lumascope.modules.notification_center import OutcomeKind
from _lumascope.modules.scope_session import ScopeSession
from tests.ast_seams import find_def
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS
from tests.settings_fixtures import complete_settings, installation_of_its_own


class _FirstAllOffUnanswered(SimulatedLEDBoard):
    """A simulated LED board that does not answer its first all-off, and answers every command after."""

    # a stand-in by design: a fault the simulator cannot yet produce;
    # ``fail_on`` leaves every LEDS_OFF unanswered, the shutdown's own included
    def __init__(self):
        super().__init__(timing='instant')
        self._first_off_missed = False

    def leds_off(self) -> None:
        if self._first_off_missed:
            return super().leds_off()
        self._first_off_missed = True
        raise BoardNoReplyError('LEDS_OFF: no reply from the board')


def _bring_up(monkeypatch, tmp_path, *, motor=None, led=None, camera=None, **settings):
    """A real-mode session whose boards and camera are what the test says.

    ``motor`` / ``led``: a ``DriverFallback`` (the part is absent for that
    cause), a board instance (present), or None (present, a null stand-in
    that the registry reports as real). ``camera``: an exception to raise
    while connecting, or None for the simulated camera standing in for a
    real one.
    """

    def _board(part, null_cls):
        if isinstance(part, DriverFallback):
            return null_cls(), part
        return (null_cls() if part is None else part), None

    monkeypatch.setattr(
        lumascope_module.motor_registry,
        'create_with_fallback',
        lambda name='auto', **kw: _board(motor, NullMotionBoard),
    )
    monkeypatch.setattr(
        lumascope_module.led_registry,
        'create_with_fallback',
        lambda name='auto', **kw: _board(led, NullLEDBoard),
    )
    real_camera_create = lumascope_module.camera_registry.create

    def _camera(name='auto', **kw):
        if camera is not None:
            raise camera
        return real_camera_create('sim', **kw)

    monkeypatch.setattr(lumascope_module.camera_registry, 'create', _camera)
    # On an installation of its own: a real scope takes its lock.
    return ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), **settings),
        installation_path=str(installation_of_its_own()),
    )


def _status(record, part):
    """``part``'s status, read from the record's ``parts``."""
    (status,) = [status for status in record.parts if status.board == part]
    return status


def _substitution(record, setting):
    """What bring-up used for ``setting`` instead of the saved value, or None."""
    return next((sub for sub in record.substitutions if sub.setting == setting), None)


def _outcomes(posts, kind):
    return [n for n in posts if n.kind == kind]


class TestEachPartNamesItsCause:
    def test_every_camera_cause_has_its_words_in_a_list_of_parts(self):
        # A part's label reads its cause's phrase; a camera reason without
        # one would raise where bring-up reports the camera that failed.
        missing = sorted(set(CameraNotAvailableError._WORDS) - set(REASON_PHRASES))
        assert missing == []
        assert PartStatus(Board.CAMERA, up=False, reason='camera_firmware_missing').describe() == (
            'Camera (firmware file missing)'
        )

    def test_a_cause_is_a_member_of_the_published_set_and_any_other_word_is_refused(self):
        # A client branches on a part's cause, so it is one closed set the
        # reference lists, judged as the record is built.
        status = PartStatus(Board.CAMERA, up=False, reason='camera_firmware_missing')
        with pytest.raises(ArgumentRefusedError) as refused:
            PartStatus(Board.CAMERA, up=False, reason='camera_usb_driver_unusable')
        assert refused.value.reason == 'not_offered'
        from lumascope import PartReason

        assert status.reason is PartReason.CAMERA_FIRMWARE_MISSING

    def test_a_part_that_is_not_up_is_refused_without_its_cause(self):
        # The notice a missing board raises is worded by its cause, so a
        # record that names none is refused where it is built.
        with pytest.raises(TypeError, match='Motor Controller is not up and names no reason'):
            PartStatus(Board.MOTOR, up=False)
        assert PartStatus(Board.MOTOR, up=True).reason is None

    def test_a_motor_board_whose_port_is_held_is_on_the_record_and_told_once_with_its_remedy(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            motor=DriverFallback('port_in_use', ('MotorBoard',)),
            microscope='LS850T',
        )
        try:
            motor = _status(s.bring_up_record, Board.MOTOR)
            assert (motor.up, motor.expected, motor.reason) == (False, True, 'port_in_use')
            assert motor.missing
            faults = _outcomes(center_posts, OutcomeKind.FAULT)
            assert [(n.title, n.reason, n.category) for n in faults] == [
                (MotorBoardUnavailableError.titles['port_in_use'], 'port_in_use', 'Motion')
            ]
            assert 'Please close other programs holding the port' in faults[0].detail
            assert faults[0].shown
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_each_board_is_told_once_for_every_cause_with_that_cause_s_advice(
        self, monkeypatch, tmp_path, center_posts
    ):
        # One walk over the registry's seven causes, the motor's table naming
        # exactly those, for both boards: an offender is a board and cause
        # told other than once, by its own type, in its own words. A board no
        # firmware runs on is reported with its port, as the registry does.
        boards = (
            ('led', LedBoardUnavailableError, 'LEDBoard'),
            ('motor', MotorBoardUnavailableError, 'MotorBoard'),
        )
        offenders = []
        for part, notice, driver in boards:
            for cause in sorted(MotorBoardUnavailableError.causes):
                center_posts.clear()
                s = _bring_up(
                    monkeypatch,
                    tmp_path,
                    microscope='LS850T',
                    **{
                        part: DriverFallback(
                            cause,
                            (driver,),
                            port='/dev/cu.scripted' if cause == 'no_firmware' else None,
                        )
                    },
                )
                try:
                    told = [
                        (n.title, n.reason, n.detail)
                        for n in _outcomes(center_posts, OutcomeKind.FAULT)
                    ]
                finally:
                    s.shutdown()
                    s.scope.disconnect()
                if told != [(notice.titles[cause], cause, str(notice(cause)))]:
                    offenders.append((part, cause, told))
        assert offenders == []

    def test_two_boards_missing_are_two_notices_one_each(self, monkeypatch, tmp_path, center_posts):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('port_in_use', ('LEDBoard',)),
            motor=DriverFallback('port_in_use', ('MotorBoard',)),
            microscope='LS850T',
        )
        try:
            faults = _outcomes(center_posts, OutcomeKind.FAULT)
            assert sorted((n.title, n.category) for n in faults) == sorted(
                [
                    (LedBoardUnavailableError.titles['port_in_use'], 'Illumination'),
                    (MotorBoardUnavailableError.titles['port_in_use'], 'Motion'),
                ]
            )
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_manual_scope_is_not_missing_the_motor_board_it_never_had(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            motor=DriverFallback('not_detected', ('MotorBoard',)),
            microscope='LS620',
        )
        try:
            motor = _status(s.bring_up_record, Board.MOTOR)
            assert (motor.up, motor.expected, motor.reason) == (False, False, 'not_detected')
            assert not motor.missing
            assert s.bring_up_record.missing == ()
            assert _outcomes(center_posts, OutcomeKind.FAULT) == []
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_scope_whose_model_the_catalogue_lacks_is_missing_its_led_board(
        self, monkeypatch, tmp_path, center_posts
    ):
        # A board reporting a model this release does not list is an OEM
        # unit's: its layers are the stock optics module's, which drive
        # LEDs, so its held LED board is missing, not unexpected.
        # A stand-in by design: no simulated board reports an unlisted model.
        monkeypatch.setattr(NullMotionBoard, 'get_microscope_model', lambda self: 'LS999X')
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('port_in_use', ('LEDBoard',)),
            microscope='LS850T',
        )
        try:
            assert s.scope.channel_identity.source == 'stock'
            led = _status(s.bring_up_record, Board.LED)
            assert (led.up, led.expected, led.reason) == (False, True, 'port_in_use')
            assert led in s.bring_up_record.missing
            faults = _outcomes(center_posts, OutcomeKind.FAULT)
            assert [(n.title, n.reason) for n in faults] == [
                (LedBoardUnavailableError.titles['port_in_use'], 'port_in_use')
            ]
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_an_absent_led_board_is_said_once_with_the_advice_its_cause_needs(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('not_responding', ('LEDBoard',)),
            microscope='LS850T',
        )
        try:
            led = _status(s.bring_up_record, Board.LED)
            assert (led.up, led.reason) == (False, 'not_responding')
            faults = _outcomes(center_posts, OutcomeKind.FAULT)
            assert [(n.title, n.reason) for n in faults] == [
                (LedBoardUnavailableError.titles['not_responding'], 'not_responding')
            ]
            assert 'Please power-cycle' in faults[0].detail
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_camera_that_raised_is_told_once_under_its_own_heading_and_its_cause(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            camera=PermissionError('COM7 access denied'),
            microscope='LS850T',
        )
        try:
            camera = _status(s.bring_up_record, Board.CAMERA)
            assert (camera.up, camera.reason) == (False, 'port_in_use')
            assert 'PermissionError' in camera.detail
            faults = _outcomes(center_posts, OutcomeKind.FAULT)
            assert [(n.title, n.reason, n.category) for n in faults] == [
                ('Port in Use', 'port_in_use', 'Camera')
            ]
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_the_camera_report_carries_the_backend_s_own_error(self, monkeypatch, tmp_path):
        reported = []
        monkeypatch.setattr(
            lumascope_module.notifications,
            'report_outcome',
            lambda exc, **kw: reported.append(exc),
        )
        backend_error = _NoLiveDriverError(
            'camera', DriverFallback('not_detected', ('PylonCamera', 'IDSCamera'))
        )
        s = _bring_up(monkeypatch, tmp_path, camera=backend_error, microscope='LS850T')
        try:
            failed = [e for e in reported if isinstance(e, CameraNotAvailableError)]
            assert len(failed) == 1
            assert failed[0].reason == 'not_detected'
            assert failed[0].__cause__ is backend_error
        finally:
            s.shutdown()
            s.scope.disconnect()


class TestASimulatedScopeReportsNothing:
    def test_a_simulated_scope_s_parts_are_all_up_and_nothing_is_reported(
        self, tmp_path, center_posts
    ):
        s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        try:
            record = s.bring_up_record
            assert [p.up for p in record.parts] == [True, True, True]
            assert record.missing == ()
            assert center_posts == []
        finally:
            s.shutdown()


class TestASimulatedManualScope:
    @pytest.mark.slow
    def test_its_motor_board_is_not_detected_and_not_missing(self, tmp_path, center_posts):
        # As on the bench (``test_a_manual_scope_is_not_missing_the_motor_board_it_never_had``).
        s = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path), microscope='LS620'),
            simulate=True,
        )
        try:
            motor = _status(s.bring_up_record, Board.MOTOR)
            assert (motor.up, motor.expected, motor.reason) == (False, False, 'not_detected')
            assert s.bring_up_record.missing == ()
            assert center_posts == []
        finally:
            s.shutdown()

    @pytest.mark.slow
    def test_under_a_motorised_model_s_settings_it_runs_as_that_model_told_its_motor_missing(
        self, tmp_path, center_posts
    ):
        # A manual model names no model of its own, so it comes up as a real
        # one plugged in under these settings does: as the settings' model,
        # its motor controller told not found, once. One walk over every
        # model the catalogue gives no axes; an offender is a model that
        # came up otherwise.
        models = load_scope_models()
        manual = sorted(model for model in models if not entry_axes(models[model]))
        settings = complete_settings(live_folder=str(tmp_path))
        assert entry_axes(models[settings['microscope']])
        offenders = []
        for model in manual:
            center_posts.clear()
            s = ScopeSession.create(
                settings,
                simulate=True,
                simulated_scope=SimulatedScope(model=model),
            )
            try:
                motor = _status(s.bring_up_record, Board.MOTOR)
                came_up = (
                    s.scope.channel_identity.model,
                    (motor.up, motor.expected, motor.reason),
                    [(n.title, n.reason) for n in _outcomes(center_posts, OutcomeKind.FAULT)],
                )
            finally:
                s.shutdown()
            if came_up != (
                settings['microscope'],
                (False, True, 'not_detected'),
                [(MotorBoardUnavailableError.titles['not_detected'], 'not_detected')],
            ):
                offenders.append((model, came_up))
        assert manual
        assert offenders == []


class TestAClassicRefusedItsDriver:
    """A Classic's FX2 is the camera and the LED board: one failure, one
    notice, the camera's with Repair's cause, never "No Microscope Connected"."""

    def test_the_simulated_classic_is_told_by_the_camera_alone(self, tmp_path, center_posts):
        s = ScopeSession.create(
            complete_settings(live_folder=str(tmp_path), microscope='LS620'),
            simulate=True,
            simulated_scope=SimulatedScope(
                camera_usb_bindings=(SimulatedUsbBinding(FX2_FIRMWARE, 'WinUSB', 31),)
            ),
        )
        try:
            record = s.bring_up_record
            assert s.scope.no_hardware
            assert _status(record, Board.CAMERA).reason == 'camera_driver_unusable'
            assert _status(record, Board.LED).reason == 'fx2_failed'
            assert [n.reason for n in center_posts] == ['camera_driver_unusable']
            # Which driver, and Windows' own sentence for its code, never the log.
            said = center_posts[0].detail
            assert (
                "Windows has the Lumascope Classic on LumaViewPro's driver, which Windows did "
                'not start (This device is not working properly because Windows cannot load'
            ) in said, said
            assert 'log' not in said, said
        finally:
            s.shutdown()

    @pytest.mark.slow
    def test_the_record_keeps_the_repair_its_notice_offered(
        self, monkeypatch, tmp_path, center_posts
    ):
        """A client that reads bring-up late reads the remedy from the
        camera's part: the Repair the notice offered where this installation
        can run it, and none where it cannot."""
        offered = {}
        for installed_windows in (False, True):
            if installed_windows:
                # a stand-in by design: this host is a Mac running from
                # source; Repair needs Windows and an installed build.
                monkeypatch.setattr(lumascope_module, 'repair_refusal', lambda: None)
            center_posts.clear()
            s = ScopeSession.create(
                complete_settings(live_folder=str(tmp_path), microscope='LS620'),
                simulate=True,
                simulated_scope=SimulatedScope(
                    camera_usb_bindings=(SimulatedUsbBinding(FX2_FIRMWARE, 'WinUSB', 31),)
                ),
            )
            try:
                kept = _status(s.bring_up_record, Board.CAMERA).remedy
                (told,) = center_posts
                offered[installed_windows] = (kept, told.remedy)
            finally:
                s.shutdown()

        assert offered[False] == (None, None)
        assert offered[True] == (CameraNotAvailableError.repair(),) * 2

    def test_a_real_classic_is_told_by_the_camera_alone(self, monkeypatch, tmp_path, center_posts):
        refused = CameraUsbDriverUnusableError(
            "Lumascope Classic USB\\VID_04B4&PID_EA17\\1 (present): libusbK, not LumaViewPro's",
            refused_words="Windows has the Lumascope Classic on a driver from libusbK, not LumaViewPro's",
        )
        # a stand-in by design: the FX2's one attempt on a real scope, which
        # this host has not; the LED registry and the camera met it.
        monkeypatch.setattr(fx2driver._FX2Connection, '_failure', refused)
        s = _bring_up(
            monkeypatch,
            tmp_path,
            # An LS620's motor board is none: nothing came up.
            motor=DriverFallback('not_detected', ('MotorBoard',)),
            led=DriverFallback(
                'connect_failed', ('FX2LEDController',), f'CameraUsbDriverUnusableError: {refused}'
            ),
            camera=refused,
            microscope='LS620',
        )
        try:
            assert _status(s.bring_up_record, Board.LED).reason == 'fx2_failed'
            assert [n.reason for n in center_posts] == ['camera_driver_unusable']
        finally:
            s.shutdown()
            s.scope.disconnect()


def test_a_classic_still_running_lumaview_firmware_is_told_so_by_the_camera_alone(
    tmp_path, center_posts
):
    """A Classic LumaView ran last answers under LumaView's firmware until it
    is power-cycled: one notice says so and how to free it, never "Camera
    not found" beside the LED board's cable-and-24V notice."""
    s = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), microscope='LS620'),
        simulate=True,
        simulated_scope=SimulatedScope(classic_running_lumaview_firmware=True),
    )
    try:
        record = s.bring_up_record
        assert _status(record, Board.CAMERA).reason == 'camera_running_lumaview_firmware'
        assert _status(record, Board.LED).reason == 'fx2_failed'
        (told,) = center_posts
        assert told.reason == 'camera_running_lumaview_firmware'
        assert told.detail == CameraRunningLumaViewFirmwareError.person_words
        assert 'Please close LumaView' in told.detail and 'power' in told.detail
    finally:
        s.shutdown()


class TestNothingCameUp:
    def test_one_notice_and_no_fault(self, monkeypatch, tmp_path, center_posts):
        s = _bring_up(
            monkeypatch,
            tmp_path,
            motor=DriverFallback('not_detected', ('MotorBoard',)),
            led=DriverFallback('not_detected', ('LEDBoard',)),
            camera=_NoLiveDriverError('camera', DriverFallback('not_detected', ('PylonCamera',))),
            microscope='LS850T',
        )
        try:
            assert s.scope.no_hardware
            record = s.bring_up_record
            assert [p.up for p in record.parts] == [False, False, False]
            assert [n.reason for n in center_posts] == ['no_hardware']
            assert center_posts[0].kind == OutcomeKind.NOTICE
            assert center_posts[0].shown
        finally:
            s.shutdown()
            s.scope.disconnect()


# The FX2 driver this installation did not load, as both registries carry it.
_FX2_DECLINED = (
    DeclinedDriver(
        'fx2',
        'bundled libusb not in use: libusb-package is not installed',
        fx2driver._LIBRARY_NOT_LOADED,
    ),
)


def _no_camera_with_the_fx2_declined():
    return _NoLiveDriverError(
        'camera', DriverFallback('not_detected', ('PylonCamera',), declined=_FX2_DECLINED)
    )


def _told(posts):
    """Each fault told, as (category, reason)."""
    return sorted((n.category, n.reason) for n in _outcomes(posts, OutcomeKind.FAULT))


class TestADeclinedFx2IsToldOnlyWhereItCouldBeTheBoard:
    """A declined FX2 driver is told where the scope may be an FX2 scope (LS560,
    LS620, LS720), and never where the hardware has shown it is not: an
    EL-0940 LED board found on USB, or a camera that came up."""

    def test_an_el0940_with_its_led_board_up_is_told_its_camera_is_not_found(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(
            monkeypatch, tmp_path, camera=_no_camera_with_the_fx2_declined(), microscope='LS850T'
        )
        try:
            camera = _status(s.bring_up_record, Board.CAMERA)
            assert camera.reason == 'not_detected'
            # The record still names the driver that did not load.
            assert (
                'fx2: bundled libusb not in use: libusb-package is not installed' in camera.detail
            )
            assert _told(center_posts) == [('Camera', 'not_detected')]
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_scope_where_nothing_came_up_is_told_once_that_a_driver_did_not_load(
        self, monkeypatch, tmp_path, center_posts
    ):
        # An LS620 or LS560: every part is on the FX2.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            motor=DriverFallback('not_detected', ('MotorBoard',)),
            led=DriverFallback('not_detected', ('LEDBoard',), declined=_FX2_DECLINED),
            camera=_no_camera_with_the_fx2_declined(),
            microscope='LS620',
        )
        try:
            assert [n.reason for n in center_posts] == ['no_hardware_driver_unavailable']
            # Why the driver did not load, in the person's words; nothing left to the log.
            said = center_posts[0].detail
            assert fx2driver._LIBRARY_NOT_LOADED in said and 'log' not in said, said
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_scope_whose_motor_came_up_is_told_a_driver_did_not_load_for_camera_and_leds(
        self, monkeypatch, tmp_path, center_posts
    ):
        # An LS720: its motor controller is its own board, its LEDs and camera the FX2.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('not_detected', ('LEDBoard',), declined=_FX2_DECLINED),
            camera=_no_camera_with_the_fx2_declined(),
            microscope='LS720',
        )
        try:
            record = s.bring_up_record
            assert _status(record, Board.CAMERA).reason == 'camera_driver_unavailable'
            assert _status(record, Board.LED).reason == 'led_driver_unavailable'
            assert _told(center_posts) == [
                ('Camera', 'camera_driver_unavailable'),
                ('Illumination', 'led_driver_unavailable'),
            ]
            for told in _outcomes(center_posts, OutcomeKind.FAULT):
                said = told.detail
                assert fx2driver._LIBRARY_NOT_LOADED in said and 'log' not in said, said
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_camera_that_came_up_rules_the_fx2_out_for_a_missing_led_board(
        self, monkeypatch, tmp_path, center_posts
    ):
        # No FX2 scope has a camera that can come up with the FX2 declined.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('not_detected', ('LEDBoard',), declined=_FX2_DECLINED),
            microscope='LS850T',
        )
        try:
            assert _status(s.bring_up_record, Board.LED).reason == 'not_detected'
            assert _told(center_posts) == [('Illumination', 'not_detected')]
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_an_led_board_found_on_usb_rules_the_fx2_out_for_a_missing_camera(
        self, monkeypatch, tmp_path, center_posts
    ):
        # A board the port search did not find is sent nothing, so one whose
        # port is held was found: the EL-0940's.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            led=DriverFallback('port_in_use', ('LEDBoard',), declined=_FX2_DECLINED),
            camera=_no_camera_with_the_fx2_declined(),
            microscope='LS850T',
        )
        try:
            record = s.bring_up_record
            assert _status(record, Board.LED).reason == 'port_in_use'
            assert _status(record, Board.CAMERA).reason == 'not_detected'
            assert _told(center_posts) == [
                ('Camera', 'not_detected'),
                ('Illumination', 'port_in_use'),
            ]
        finally:
            s.shutdown()
            s.scope.disconnect()


class TestAProblemOnAPartThatCameUp:
    def test_a_refused_led_safety_off_is_recorded_and_reported_once(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(monkeypatch, tmp_path, led=_FirstAllOffUnanswered(), microscope='LS850T')
        try:
            led = _status(s.bring_up_record, Board.LED)
            assert (led.up, led.reason) == (True, 'safety_off_failed')
            assert led.detail == 'BoardNoReplyError: LEDS_OFF: no reply from the board'
            assert not led.missing
            safety = [n for n in center_posts if n.reason == 'safety_off_failed']
            assert len(safety) == 1
            assert safety[0].title == LedSafetyOffNotTakenError.title
            assert 'LEDS_OFF: no reply from the board' in safety[0].detail
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_motor_board_that_does_not_take_the_acceleration_limit_is_up_and_says_so(
        self, monkeypatch, tmp_path, center_posts
    ):
        board = SimulatedMotorBoard(
            motorconfig_defaults=SHIPPED_MOTOR_DEFAULTS, timing='instant', fail_on={'AMAXX'}
        )
        s = _bring_up(monkeypatch, tmp_path, motor=board, microscope='LS850T')
        try:
            motor = _status(s.bring_up_record, Board.MOTOR)
            assert (motor.up, motor.reason) == (True, 'acceleration_not_set')
            assert motor.detail == 'BoardNoReplyError: AMAXX: no reply from the board'
            assert not motor.missing
            told = [n for n in center_posts if n.reason == BoardNoReplyError.reason]
            assert len(told) == 1, 'told once'
            assert (told[0].title, told[0].category) == (BoardNoReplyError.title, 'Motion')
            assert s.scope.motor_connected, 'the scope came up with its motor board'
        finally:
            s.shutdown()
            s.scope.disconnect()


class TestSubstitutions:
    def test_a_saved_binning_the_camera_lacks_is_recorded_and_reported_once(
        self, monkeypatch, tmp_path, center_posts
    ):
        s = _bring_up(monkeypatch, tmp_path, microscope='LS850T', binning={'size': '8x8'})
        try:
            sub = _substitution(s.bring_up_record, 'binning')
            assert (sub.saved, sub.used) == (8, 1)
            notices = [n for n in center_posts if n.reason == BinningSubstitutedNotice.reason]
            assert len(notices) == 1
            assert notices[0].kind == OutcomeKind.NOTICE
            assert '8x8' in notices[0].detail and '1x1' in notices[0].detail
            # The notice tells the person what became of the saved value,
            # and what it says is what the store did.
            assert 'now the saved binning' in notices[0].detail
            assert s.settings['binning']['size'] == '1x1', 'the delivered binning is stored'
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_saved_full_depth_mode_on_an_8_bit_camera_runs_as_saved(
        self, monkeypatch, tmp_path, center_posts
    ):
        # Every mode is a save policy every camera honours: an 8-bit camera
        # keeps the depth it delivers, so nothing is substituted or reported.
        monkeypatch.setattr(SimulatedCamera, 'get_supported_pixel_formats', lambda self: ('Mono8',))
        s = _bring_up(monkeypatch, tmp_path, microscope='LS850T', image_mode='12bit_scientific')
        try:
            assert _substitution(s.bring_up_record, 'image_mode') is None
            assert _outcomes(center_posts, OutcomeKind.NOTICE) == []
            assert s.settings['image_mode'] == '12bit_scientific'
        finally:
            s.shutdown()
            s.scope.disconnect()

    def test_a_camera_that_takes_the_saved_values_substitutes_nothing(
        self, monkeypatch, tmp_path, center_posts
    ):
        # A frame the simulated 1920 x 1200 sensor delivers at 2x2.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            microscope='LS850T',
            binning={'size': '2x2'},
            frame={'width': 900, 'height': 600},
        )
        try:
            assert s.bring_up_record.substitutions == ()
            assert _outcomes(center_posts, OutcomeKind.NOTICE) == []
        finally:
            s.shutdown()
            s.scope.disconnect()

    # parametrize-justified: each row is a different rule of the fit, each on a
    # session of its own, and every row is asked again at a second bring-up.
    @pytest.mark.parametrize(
        ('microscope', 'saved', 'ran'),
        [
            # The LS560's lens images 1700 of the sensor (data/scopes.json
            # MaxFrame); the simulated sensor is 3840 x 2160.
            ('LS560', (1900, 1100), (1700, 1100)),
            # The smallest frame delivered is 2 x 2 and the sides even.
            ('LS850', (0, 0), (2, 2)),
            ('LS850', (1, 1), (2, 2)),
            ('LS850', (101, 101), (100, 100)),
        ],
        ids=['above the maximum', 'zero', 'below the minimum', 'odd sides'],
    )
    def test_a_saved_frame_the_camera_cannot_run_runs_as_the_api_fits_it_told_once(
        self, monkeypatch, tmp_path, center_posts, microscope, saved, ran
    ):
        frame = {'width': saved[0], 'height': saved[1]}
        first = _bring_up(
            monkeypatch, tmp_path, microscope=microscope, binning={'size': '1x1'}, frame=frame
        )
        try:
            sub = _substitution(first.bring_up_record, 'frame')
            assert (sub.saved, sub.used) == (saved, ran)
            assert first.scope.camera.frame_size.to_dict() == {'width': ran[0], 'height': ran[1]}
            stored = {k: dict(first.settings[k]) for k in ('binning', 'frame')}
            assert (stored['frame']['width'], stored['frame']['height']) == ran, (
                'the frame that ran is stored'
            )
            notices = [n for n in center_posts if n.reason == 'frame_refitted']
            assert len(notices) == 1
            assert notices[0].kind == OutcomeKind.NOTICE
            assert notices[0].title == FrameRefittedNotice.title
            assert f'{saved[0]}x{saved[1]} frame' in notices[0].detail
            assert f'runs at {ran[0]}x{ran[1]}' in notices[0].detail
            # What the notice says became of the saved frame is what the
            # store did.
            assert 'now the saved frame' in notices[0].detail
        finally:
            first.shutdown()
            first.scope.disconnect()
        center_posts.clear()
        again = _bring_up(monkeypatch, tmp_path, microscope=microscope, **stored)
        try:
            assert again.bring_up_record.substitutions == ()
            assert [n for n in center_posts if n.reason == 'frame_refitted'] == []
        finally:
            again.shutdown()
            again.scope.disconnect()

    def test_a_saved_binning_the_camera_lacks_rescales_the_frame_told_once(
        self, monkeypatch, tmp_path, center_posts
    ):
        # The simulated camera offers 1, 2 and 4: a 0 x 0 frame saved at 3x3
        # rescales to the 2 x 2 the alignment floors to at 1x1, the smallest
        # frame the camera delivers, so it runs as rescaled. The binning's
        # notice tells the change of scale, and no frame refit is told: the
        # rescale and the fit are the one arithmetic.
        s = _bring_up(
            monkeypatch,
            tmp_path,
            microscope='LS850',
            binning={'size': '3x3'},
            frame={'width': 0, 'height': 0},
        )
        try:
            record = s.bring_up_record
            binned = _substitution(record, 'binning')
            assert (binned.saved, binned.used) == (3, 1)
            assert _substitution(record, 'frame') is None
            assert s.scope.camera.frame_size.to_dict() == {'width': 2, 'height': 2}
            notices = _outcomes(center_posts, OutcomeKind.NOTICE)
            assert [n.reason for n in notices].count(BinningSubstitutedNotice.reason) == 1
            assert [n for n in notices if n.reason == 'frame_refitted'] == []
        finally:
            s.shutdown()
            s.scope.disconnect()


class TestTheSettingsFileSetAside:
    def test_the_record_carries_the_rejected_file_and_its_reason(self, tmp_path):
        settings = complete_settings(live_folder=str(tmp_path))
        settings[settings_init.SET_ASIDE] = ('/x/data/current.json', 'not valid JSON')
        session = ScopeSession.create(settings, simulate=True)
        try:
            set_aside = session.bring_up_record.settings_set_aside
        finally:
            session.shutdown()

        assert set_aside == SettingsSetAside(pathlib.Path('/x/data/current.json'), 'not valid JSON')

    def test_a_session_whose_load_set_nothing_aside_records_none(self, tmp_path):
        session = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
        try:
            assert session.bring_up_record.settings_set_aside is None
        finally:
            session.shutdown()

    def test_the_scope_s_record_is_the_session_s_through_a_start_over(self, tmp_path):
        """The scope's own record names the file set aside, and stops naming it once retired.

        One holder for the fact: the scope reads it from its session when
        asked, so the person's choice to start over clears it
        on both records at once, with nothing handed over to fall behind.
        """
        current = tmp_path / 'current.json'
        current.write_text('{not json')
        settings = complete_settings(live_folder=str(tmp_path))
        settings[settings_init.SET_ASIDE] = (str(current), 'not valid JSON')
        session = ScopeSession.create(settings, simulate=True)
        try:
            set_aside = SettingsSetAside(current, 'not valid JSON')
            assert session.scope.bring_up_record.settings_set_aside == set_aside
            assert session.scope.bring_up_record == session.bring_up_record

            session.retire_set_aside_settings()

            assert session.scope.bring_up_record.settings_set_aside is None
            assert session.bring_up_record.settings_set_aside is None
        finally:
            session.shutdown()

    def test_a_scope_no_session_composed_refuses_its_record(self, no_hardware_scope):
        """Unbound, whether a settings file was set aside is unknown, so no record is answered."""
        with pytest.raises(ConfigurationDefectError) as refused:
            _ = no_hardware_scope.bring_up_record

        assert refused.value.reason == 'scope_not_composed'

    def test_the_host_s_question_reads_the_reason_from_the_record(self):
        fn = find_def('lumaviewpro.py', '_ask_about_rejected_settings', class_name='LumaViewProApp')
        source = ast.unparse(fn)
        assert 'set_aside = ctx.session.bring_up_record.settings_set_aside' in source
        assert 'reason = set_aside.message' in source

        fn = find_def('qt/host.py', '_ask_about_rejected_settings', class_name='QtHost')
        source = ast.unparse(fn)
        assert 'set_aside = session.bring_up_record.settings_set_aside' in source
        assert '{set_aside.message}' in source


class TestAFailedStartIsRecordedOnce:
    def test_the_host_does_not_log_a_composition_failure_the_crash_hook_records(self):
        # The start form's handlers (the door's refusal, the bring-up thread's
        # settle, the template fallback) and the window's hand-over: what
        # bring-up raised settles the operation, and the hand-over raises it
        # again on the UI thread.
        bring_up_defs = [
            find_def(
                'src/_lumascope/modules/scope_session.py', 'start_window_bring_up', 'ScopeSession'
            ),
            find_def('lumaviewpro.py', '_start_bring_up', class_name='LumaViewProApp'),
            find_def('lumaviewpro.py', '_hand_over', class_name='LumaViewProApp'),
            find_def('qt/host.py', '_start_bring_up', class_name='QtHost'),
            find_def('qt/host.py', '_hand_over', class_name='QtHost'),
        ]
        assert all(bring_up_defs), 'a bring-up method is gone'
        handlers = [
            node
            for fn in bring_up_defs
            for node in ast.walk(fn)
            if isinstance(node, ast.ExceptHandler)
        ]
        assert handlers, 'the bring-up has no handler left to read'
        logging_handlers = [
            h
            for h in handlers
            if any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in ('exception', 'error', 'critical')
                for n in ast.walk(h)
            )
        ]
        assert logging_handlers == [], (
            'a handler in the bring-up that logs and re-raises writes a second record of a '
            'failure the crash hook already records; the late settings rejection is '
            'logged once, by the fallback, with its cause'
        )

    def test_no_hardware_is_the_api_s_notice_not_a_popup_the_host_opens(self):
        for path, class_name, name in (
            ('lumaviewpro.py', 'LumaViewProApp', '_fit'),
            ('qt/host.py', 'QtHost', '_fit'),
            ('qt/host.py', 'QtHost', '_window_built'),
            ('qt/host.py', 'QtHost', '_startup_motion_settled'),
        ):
            source = ast.unparse(find_def(path, name, class_name=class_name))
            assert 'no_hardware' not in source, (path, name)
            assert 'No Microscope Connected' not in source, (path, name)
