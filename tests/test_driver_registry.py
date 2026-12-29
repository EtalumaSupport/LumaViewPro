# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Tests for `src/_lumascope/drivers/registry.py` (audit B2).

The registry replaces the hardcoded if/elif driver selection chains in
Lumascope.__init__. These tests cover:
  1. Unit tests on a fresh DriverRegistry -- name/priority/auto/simulate
  2. End-to-end: Lumascope(simulate=True) produces sim drivers via the
     registry without any direct class references in the constructor
  3. Composite-hardware test double -- proves the registry can hold the
     FX2 pattern (camera + LED sharing a singleton USB connection)
     before the real FX2 driver lands in Stage 3.
"""

import logging
import sys
import threading


import pytest

from _lumascope.drivers.registry import (
    DeclinedDriver,
    DriverDeclinedError,
    DriverFallback,
    DriverNotLiveError,
    DriverRegistry,
    _NoLiveDriverError,
    motor_registry,
    led_registry,
    camera_registry,
)
from _lumascope.drivers.exceptions import (
    BoardPortFailedError,
    CameraFirmwareMissingError,
    CameraUsbNotFoundError,
)
from _lumascope.drivers.protocols import MotorBoardProtocol, LEDBoardProtocol
from tests.scope_fakes import build_scope


class TestDriverRegistryUnit:
    """Unit tests on a fresh DriverRegistry -- no real drivers involved."""

    def test_register_and_create_by_name(self):
        reg = DriverRegistry('fake')

        @reg.register('alpha', priority=50)
        class Alpha:
            def __init__(self, **kw):
                self.kw = kw

        instance = reg.create('alpha', foo=1)
        assert isinstance(instance, Alpha)
        assert instance.kw == {'foo': 1}

    def test_unknown_name_raises_with_available_list(self):
        reg = DriverRegistry('fake')

        @reg.register('alpha', priority=50)
        class Alpha:
            pass

        with pytest.raises(ValueError, match=r"Available: \['alpha'\]"):
            reg.create('nonexistent')

    def test_duplicate_name_raises(self):
        reg = DriverRegistry('fake')

        @reg.register('alpha', priority=50)
        class Alpha:
            pass

        with pytest.raises(ValueError, match='already registered'):

            @reg.register('alpha', priority=60)
            class Alpha2:
                pass

    def test_auto_picks_highest_priority(self):
        reg = DriverRegistry('fake')
        order = []

        @reg.register('low', priority=10)
        class Low:
            def __init__(self, **kw):
                order.append('low')

        @reg.register('high', priority=100)
        class High:
            def __init__(self, **kw):
                order.append('high')

        @reg.register('mid', priority=50)
        class Mid:
            def __init__(self, **kw):
                order.append('mid')

        instance = reg.create('auto')
        assert isinstance(instance, High)
        assert order == ['high']  # Only the highest was tried

    def test_auto_falls_back_to_next_priority_on_exception(self):
        reg = DriverRegistry('fake')

        @reg.register('broken', priority=100)
        class Broken:
            def __init__(self, **kw):
                raise BoardPortFailedError('no hardware')

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                pass

        instance = reg.create('auto')
        assert isinstance(instance, Works)

    def test_auto_falls_back_to_null_when_all_real_fail(self):
        reg = DriverRegistry('fake')

        @reg.register('broken', priority=100)
        class Broken:
            def __init__(self, **kw):
                raise BoardPortFailedError('no hardware')

        @reg.register('null', priority=0)
        class Null:
            def __init__(self):
                pass

        instance = reg.create('auto')
        assert isinstance(instance, Null)

    def test_the_fallback_names_its_cause_beside_the_null_driver(self):
        """A null driver says only that nothing is connected; the verdict
        beside it says why, so a record of the bring-up can carry it."""
        from _lumascope.drivers.registry import DriverFallback

        reg = DriverRegistry('fake')

        @reg.register('unfound', priority=100)
        class Unfound:
            def __init__(self, **kw):
                self.found = False

        @reg.register('held', priority=50)
        class Held:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self):
                return False

        @reg.register('null', priority=0)
        class Null:
            pass

        instance, fallback = reg.create_with_fallback('auto')
        assert isinstance(instance, Null)
        assert fallback == DriverFallback('port_in_use', ('Unfound', 'Held'))

    def test_auto_among_names_tries_only_those_drivers_in_priority_order(self):
        """``among`` narrows the try to the drivers it names, in the
        registry's order, and keeps the null fallback: a driver it leaves
        out is never constructed, so it can neither raise into the
        fallback's detail nor read a bus the caller did not hand it."""
        reg = DriverRegistry('fake')
        tried = []

        @reg.register('first', priority=90)
        class First:
            def __init__(self, **kw):
                tried.append('first')
                self.found = False

        @reg.register('left_out', priority=80)
        class LeftOut:
            def __init__(self, **kw):
                tried.append('left_out')
                raise TypeError('not a driver for this port')

        @reg.register('second', priority=70)
        class Second:
            def __init__(self, **kw):
                tried.append('second')
                self.found = False

        @reg.register('null', priority=0)
        class Null:
            pass

        instance, fallback = reg.create_with_fallback('auto', among=('second', 'first'))
        assert isinstance(instance, Null)
        assert tried == ['first', 'second']
        assert fallback == DriverFallback('not_detected', ('First', 'Second'))

    def test_a_driver_that_raised_is_the_fallback_s_detail(self):
        from _lumascope.drivers.registry import DriverFallback

        reg = DriverRegistry('fake')

        @reg.register('broken', priority=100)
        class Broken:
            def __init__(self, **kw):
                raise BoardPortFailedError('no hardware')

        @reg.register('null', priority=0)
        class Null:
            pass

        _instance, fallback = reg.create_with_fallback('auto')
        assert fallback == DriverFallback(
            'connect_failed', ('Broken',), 'BoardPortFailedError: no hardware'
        )

    def test_a_board_that_was_found_outranks_a_driver_that_raised(self):
        """The LED registry holds the FX2 driver wherever pyusb is installed, and
        it raises when no FX2 is attached; that raise must not hide what the
        EL-0940 board said about itself (its port held by another program)."""
        from _lumascope.drivers.registry import DriverFallback

        reg = DriverRegistry('fake')

        @reg.register('fx2like', priority=100)
        class Fx2Like:
            def __init__(self, **kw):
                raise CameraUsbNotFoundError('No Lumascope FX2 device was found')

        @reg.register('held', priority=50)
        class Held:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self):
                return False

        @reg.register('null', priority=0)
        class Null:
            pass

        _instance, fallback = reg.create_with_fallback('auto')
        assert fallback == DriverFallback(
            'port_in_use',
            ('Fx2Like', 'Held'),
            'CameraUsbNotFoundError: No Lumascope FX2 device was found',
        )

    def test_a_real_driver_comes_with_no_fallback(self):
        reg = DriverRegistry('fake')

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                pass

        instance, fallback = reg.create_with_fallback('auto')
        assert isinstance(instance, Works)
        assert fallback is None

    def test_auto_skips_found_false_drivers(self):
        """Drivers that signal failure via .found=False (SerialBoard
        pattern) are skipped in auto mode, same as if they raised."""
        reg = DriverRegistry('fake')

        @reg.register('unfound', priority=100)
        class Unfound:
            def __init__(self, **kw):
                self.found = False

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                self.found = True

        instance = reg.create('auto')
        assert isinstance(instance, Works)

    def test_auto_skips_constructed_but_not_connected_drivers(self):
        """Drivers whose __init__ succeeds but is_connected()=False are
        skipped in auto mode and the registry falls through to the next
        candidate (issue #632/#634 cluster: MotorBoard.connect() swallows
        PermissionError and leaves self.driver=None; without this gate
        the half-broken instance leaks to the API and crashes later).
        """
        reg = DriverRegistry('fake')

        disconnect_called = []

        @reg.register('disconnected', priority=100)
        class Disconnected:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return False

            def disconnect(self):
                disconnect_called.append(True)

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return True

        instance = reg.create('auto')
        assert isinstance(instance, Works)
        # Best-effort cleanup must run on the rejected candidate.
        assert disconnect_called == [True]

    def test_auto_skips_connected_but_unresponsive_drivers(self):
        """A board whose port opened but which answers nothing must not be
        selected. is_connected() stays True for a board that returned zero
        bytes to the whole connect-time reset, so without a responsiveness
        gate the registry hands back a driver that rejects every command
        until a hardware power cycle -- one user-visible failure per command
        for the rest of the session.
        """
        reg = DriverRegistry('fake')

        disconnect_called = []

        @reg.register('mute', priority=100)
        class Mute:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return True

            def is_responsive(self) -> bool:
                return False

            def disconnect(self):
                disconnect_called.append(True)

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return True

            def is_responsive(self) -> bool:
                return True

        instance = reg.create('auto')
        assert isinstance(instance, Works)
        assert disconnect_called == [True]

    def test_auto_falls_back_to_null_when_all_real_unresponsive(self):
        """Every real driver connected-but-mute must reach the null
        fallback, so the subsystem reports as absent rather than as a board
        that fails every command it is given.
        """
        reg = DriverRegistry('fake')

        @reg.register('mute', priority=100)
        class Mute:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return True

            def is_responsive(self) -> bool:
                return False

            def disconnect(self):
                pass

        @reg.register('null', priority=0)
        class Null:
            def __init__(self, **kw):
                pass

            def is_connected(self) -> bool:
                return False

        instance = reg.create('auto')
        assert isinstance(instance, Null)

    def test_driver_without_is_responsive_is_still_selected(self):
        """The hook is optional: a driver that does not implement it (every
        camera driver today) must not be rejected for its absence.
        """
        reg = DriverRegistry('fake')

        @reg.register('legacy', priority=100)
        class Legacy:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return True

        assert isinstance(reg.create('auto'), Legacy)

    def test_auto_falls_back_to_null_when_all_real_disconnected(self):
        """When every real driver is found-but-not-connected (e.g. all
        ports held by Thonny) the registry must reach the null fallback,
        not return a half-broken real driver.
        """
        reg = DriverRegistry('fake')

        @reg.register('disconnected', priority=100)
        class Disconnected:
            def __init__(self, **kw):
                self.found = True

            def is_connected(self) -> bool:
                return False

            def disconnect(self):
                pass

        @reg.register('null', priority=0)
        class Null:
            def __init__(self, **kw):
                pass

            def is_connected(self) -> bool:
                return False

        instance = reg.create('auto')
        assert isinstance(instance, Null)

    def test_selected_driver_is_named_at_info(self, caplog):
        """A driver that WINS says so at INFO.

        Only the failure branches used to log, so the winner could be
        identified only by the absence of a fallback warning -- and the
        Null* drivers announce themselves at debug, so on a
        default-level field log the selected driver was underivable.
        """
        reg = DriverRegistry('fake')

        @reg.register('winner', priority=100)
        class Winner:
            def __init__(self, **kw):
                pass

        with caplog.at_level(logging.INFO):
            reg.create('auto')

        rendered = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
        assert any('fake' in m and 'Winner' in m for m in rendered), (
            f'selected driver not named at INFO; got: {rendered}'
        )

    def test_simulate_mode_only_considers_simulators(self):
        reg = DriverRegistry('fake')

        @reg.register('real', priority=100)
        class Real:
            def __init__(self, **kw):
                pass

        @reg.register('sim', priority=100, is_simulator=True)
        class Sim:
            def __init__(self, **kw):
                pass

        assert isinstance(reg.create('auto', simulate=True), Sim)
        assert isinstance(reg.create('auto', simulate=False), Real)

    def test_null_not_picked_as_primary_in_auto(self):
        """Null drivers (priority=0) are the fallback, not a candidate
        in the normal priority search."""
        reg = DriverRegistry('fake')

        @reg.register('null', priority=0)
        class Null:
            def __init__(self):
                pass

        @reg.register('real', priority=100)
        class Real:
            def __init__(self, **kw):
                pass

        instance = reg.create('auto')
        assert isinstance(instance, Real)

    def test_explicit_name_bypasses_auto_logic(self):
        """`create('name', ...)` with an explicit name goes straight to
        that class even if its priority would have put it last."""
        reg = DriverRegistry('fake')

        @reg.register('high', priority=100)
        class High:
            def __init__(self, **kw):
                pass

        @reg.register('low', priority=10)
        class Low:
            def __init__(self, **kw):
                pass

        assert isinstance(reg.create('low'), Low)


class TestLumascopeUsesRegistry:
    """End-to-end: Lumascope(simulate=True) produces sim drivers and
    Lumascope() with no real hardware produces Null drivers -- entirely
    via the registry, not via hardcoded class references."""

    def test_simulate_true_yields_simulated_drivers(self):
        from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
        from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
        from _lumascope.drivers.simulated_camera import SimulatedCamera

        scope = build_scope(simulate=True)
        assert isinstance(scope._motion_driver, SimulatedMotorBoard)
        assert isinstance(scope._led_driver, SimulatedLEDBoard)
        assert isinstance(scope._camera_driver, SimulatedCamera)

    def test_simulated_scope_satisfies_protocols(self):
        """Cross-check with B1: whatever the registry returns in
        simulate mode must still satisfy the driver protocols."""

        scope = build_scope(simulate=True)
        assert isinstance(scope._motion_driver, MotorBoardProtocol)
        assert isinstance(scope._led_driver, LEDBoardProtocol)

    def test_registries_know_about_current_drivers(self):
        """Sanity: the three global registries have all the expected
        entries after importing the driver modules.

        Motor and LED have full coverage (rp2040 / sim / null) on any
        platform. Camera 'ids' is optional -- it only registers if the
        `ids_peak` SDK is installed (Windows/Linux with IDS drivers).
        On macOS the scope never imports `_lumascope.drivers.idscamera` (IDS peak
        has no macOS build; `_register_ids_camera` in `_lumascope.py`),
        and elsewhere a failed import skips it, so the decorator never
        runs and 'ids' is absent from the registry. That's correct
        graceful-degradation behavior.

        The test suite stubs `ids_peak`, so whether the SDK imports says
        nothing here; 'ids' is registered exactly when the driver module
        was imported, by the scope or by an earlier test."""
        assert 'rp2040' in motor_registry.registered_names()
        assert 'sim' in motor_registry.registered_names()
        assert 'null' in motor_registry.registered_names()

        assert 'rp2040' in led_registry.registered_names()
        assert 'sim' in led_registry.registered_names()
        assert 'null' in led_registry.registered_names()

        assert 'pylon' in camera_registry.registered_names()
        assert 'sim' in camera_registry.registered_names()
        ids_loaded = '_lumascope.drivers.idscamera' in sys.modules
        assert ('ids' in camera_registry.registered_names()) == ids_loaded


class TestRegistryAccommodatesCompositeHardware:
    """Proves B2's registry design can hold a multi-device driver that
    shares a singleton USB connection across camera and LED -- the exact
    FX2 / Lumaview Classic pattern that Stage 3 will implement.

    This test uses a fake `_FakeLVCConnection` singleton and registers
    two test-only drivers (`FakeLVCCamera`, `FakeLVCLed`) that grab the
    singleton on construction. No production dead code -- just a proof
    that the architecture supports the pattern before the real FX2
    driver lands.

    Note: this test covers camera + LED only, not motion. LS720 uses a
    standalone USB-to-serial motor controller that is NOT shared with
    the FX2; it will register as its own independent motor driver and
    doesn't need any special pattern.
    """

    def _make_fake_lvc_connection(self):
        class _FakeLVCConnection:
            _instance = None

            def __init__(self):
                self.commands_sent: list[tuple] = []
                self.lock = threading.Lock()

            @classmethod
            def get(cls):
                if cls._instance is None:
                    cls._instance = cls()
                return cls._instance

            @classmethod
            def reset(cls):
                cls._instance = None

        return _FakeLVCConnection

    def test_camera_and_led_can_share_a_singleton_connection(self):
        FakeConn = self._make_fake_lvc_connection()
        FakeConn.reset()

        local_led_reg = DriverRegistry('led')
        local_cam_reg = DriverRegistry('camera')

        @local_led_reg.register('fake_lvc', priority=50)
        class FakeLVCLed:
            def __init__(self, **kw):
                self._conn = FakeConn.get()
                self.found = True

            def led_on(self, channel, illumination_ma, **kw):
                with self._conn.lock:
                    self._conn.commands_sent.append(('led', channel, illumination_ma))

        @local_cam_reg.register('fake_lvc', priority=50)
        class FakeLVCCamera:
            def __init__(self, **kw):
                self._conn = FakeConn.get()
                self.found = True

            def grab(self):
                with self._conn.lock:
                    self._conn.commands_sent.append(('cam', 'grab'))
                return True

        led = local_led_reg.create('fake_lvc')
        cam = local_cam_reg.create('fake_lvc')

        led.led_on(0, 100)
        cam.grab()

        conn = FakeConn.get()
        assert ('led', 0, 100) in conn.commands_sent
        assert ('cam', 'grab') in conn.commands_sent

        # The key invariant -- both drivers point at the *same* connection
        # object. This is what makes FX2's shared-USB pattern possible
        # without any special casing in Lumascope or the registry.
        assert led._conn is cam._conn

    def test_connection_initialized_lazily_on_first_driver_use(self):
        """The singleton is created when the first driver grabs it, not
        at import time. A scope that never constructs an FX2 driver
        never touches the FX2 USB connection."""
        FakeConn = self._make_fake_lvc_connection()
        FakeConn.reset()
        assert FakeConn._instance is None

        local_reg = DriverRegistry('thing')

        @local_reg.register('lazy', priority=50)
        class Lazy:
            def __init__(self, **kw):
                self._conn = FakeConn.get()

        _ = local_reg.create('lazy')
        assert FakeConn._instance is not None


class TestTheRegistryNamePath:
    def test_a_named_driver_that_is_not_live_raises(self):
        reg = DriverRegistry('fake')

        @reg.register('dead', priority=50)
        class Dead:
            def __init__(self, **kw):
                self.disconnected = False

            def is_connected(self):
                return False

            def disconnect(self):
                self.disconnected = True

        with pytest.raises(DriverNotLiveError, match=r"fake driver Dead \('dead'\)"):
            reg.create('dead')

    def test_a_named_driver_that_is_not_live_is_disconnected_before_the_refusal(self):
        reg = DriverRegistry('fake')
        built = []

        @reg.register('dead', priority=50)
        class Dead:
            def __init__(self, **kw):
                self.disconnected = False
                built.append(self)

            def is_connected(self):
                return False

            def disconnect(self):
                self.disconnected = True

        with pytest.raises(DriverNotLiveError):
            reg.create('dead')
        assert [driver.disconnected for driver in built] == [True]

    def test_a_named_driver_that_is_mute_raises(self):
        reg = DriverRegistry('fake')

        @reg.register('mute', priority=50)
        class Mute:
            def is_connected(self):
                return True

            def is_responsive(self):
                return False

        with pytest.raises(DriverNotLiveError, match='not responding'):
            reg.create('mute')

    def test_a_named_driver_that_reports_found_false_raises(self):
        reg = DriverRegistry('fake')

        @reg.register('absent', priority=50)
        class Absent:
            found = False

        with pytest.raises(DriverNotLiveError, match='found=False'):
            reg.create('absent')


class TestAKindWithNoNullDriverThatFindsNothing:
    """With no null driver to hand back (the camera), 'auto' raises the same
    cause the null path records, typed, instead of a ValueError saying no
    driver is registered."""

    def test_every_driver_finding_nothing_is_raised_as_not_detected(self):
        reg = DriverRegistry('fake')

        @reg.register('alpha', priority=100)
        class Alpha:
            found = False

        @reg.register('beta', priority=80)
        class Beta:
            found = False

        with pytest.raises(_NoLiveDriverError) as caught:
            reg.create('auto')

        assert caught.value.fallback == DriverFallback('not_detected', ('Alpha', 'Beta'))

    def test_a_driver_that_could_not_load_is_carried_with_its_reason(self):
        reg = DriverRegistry('fake')

        @reg.register('alpha', priority=100)
        class Alpha:
            found = False

        gamma = DeclinedDriver('gamma', 'pyusb is not installed', 'Reinstall LumaViewPro.')

        @reg.register('gamma', priority=80)
        class Gamma:
            def __init__(self):
                raise DriverDeclinedError(gamma)

        with pytest.raises(_NoLiveDriverError) as caught:
            reg.create('auto')

        assert caught.value.fallback.cause == 'not_detected'
        assert caught.value.fallback.tried == ('Alpha',)
        assert caught.value.fallback.declined == (gamma,)
        assert reg.availability_line().endswith('declined gamma: pyusb is not installed')


def _a_driver_whose_check_raises(check: str, released: list[str]) -> type:
    """A constructed driver whose ``check`` raises, recording its releases.

    A stand-in by design: every shipped driver's checks read its own flags
    and cannot raise, so only a driver defect reaches this path.
    """

    class Flaky:
        def __init__(self, **kw):
            self.found = True

        def disconnect(self):
            released.append('Flaky')

    def raises(self):
        raise RuntimeError('driver state corrupted')

    setattr(Flaky, check, raises)
    return Flaky


# parametrize-justified: is_connected and is_responsive are two reads, each
# with its own release before the raise; a raise from either must go up as itself.
@pytest.mark.parametrize('check', ['is_connected', 'is_responsive'])
class TestALivenessCheckThatRaises:
    """A liveness check reads the driver's own flags, so one that raises is a
    driver defect: it goes up as itself, never filed as a hardware verdict or
    hidden behind the next driver or the null one, and the board the
    candidate opened is released first."""

    def test_on_auto_the_raise_goes_up_after_the_release_and_no_other_driver_is_used(self, check):
        reg = DriverRegistry('fake')
        released: list[str] = []
        constructed: list[str] = []
        reg.register('flaky', priority=100)(_a_driver_whose_check_raises(check, released))

        @reg.register('works', priority=50)
        class Works:
            def __init__(self, **kw):
                constructed.append('Works')

        @reg.register('null', priority=0)
        class Null:
            def __init__(self, **kw):
                constructed.append('Null')

        with pytest.raises(RuntimeError, match='driver state corrupted'):
            reg.create_with_fallback('auto')

        assert released == ['Flaky']
        assert constructed == []

    def test_by_name_the_raise_goes_up_after_the_release(self, check):
        reg = DriverRegistry('fake')
        released: list[str] = []
        reg.register('flaky', priority=100)(_a_driver_whose_check_raises(check, released))

        with pytest.raises(RuntimeError, match='driver state corrupted'):
            reg.create('flaky')

        assert released == ['Flaky']


class TestAConstructorThatRaises:
    """The fallback takes the hardware's failure and the installation's missing
    firmware file; a defect of ours in a driver's connect goes up as itself,
    never read as hardware that failed to connect."""

    def test_a_missing_firmware_file_is_the_fallback_s_detail(self):
        reg = DriverRegistry('fake')

        @reg.register('classic', priority=100)
        class Classic:
            def __init__(self, **kw):
                raise CameraFirmwareMissingError(['/opt/lvp/firmware/LumascopeClassic.hex'])

        @reg.register('null', priority=0)
        class Null:
            pass

        instance, fallback = reg.create_with_fallback('auto')

        assert isinstance(instance, Null)
        assert fallback == DriverFallback(
            'connect_failed',
            ('Classic',),
            'CameraFirmwareMissingError: camera firmware file not found; '
            'searched: /opt/lvp/firmware/LumascopeClassic.hex',
        )

    def test_a_defect_in_a_connect_goes_up_as_itself(self):
        reg = DriverRegistry('fake')
        constructed: list[str] = []

        @reg.register('defective', priority=100)
        class Defective:
            def __init__(self, **kw):
                raise TypeError("connect() got an unexpected keyword argument 'port'")

        @reg.register('null', priority=0)
        class Null:
            def __init__(self, **kw):
                constructed.append('Null')

        with pytest.raises(TypeError, match='unexpected keyword'):
            reg.create_with_fallback('auto')

        assert constructed == []


def _a_registry_rejecting_then_raising(first: str, released: list[str]) -> DriverRegistry:
    """Two rejected candidates in the order ``first`` names, then one whose
    constructor raises, with a null to fall back to."""
    reg = DriverRegistry('fake')

    class Held:
        def __init__(self, **kw):
            self.found = True

        def is_connected(self):
            return False

        def disconnect(self):
            released.append('Held')

    class Unfound:
        def __init__(self, **kw):
            self.found = False

        def disconnect(self):
            released.append('Unfound')

    rejected = {'Held': Held, 'Unfound': Unfound}
    second = 'Unfound' if first == 'Held' else 'Held'
    reg.register(first.lower(), priority=100)(rejected[first])
    reg.register(second.lower(), priority=90)(rejected[second])

    @reg.register('broken', priority=80)
    class Broken:
        def __init__(self, **kw):
            raise BoardPortFailedError('no hardware')

    @reg.register('null', priority=0)
    class Null:
        pass

    return reg


def _a_registry_whose_rejected_candidate_release_raises(refused: Exception) -> DriverRegistry:
    """A found candidate the registry rejects, whose release raises ``refused``,
    with a null to fall back to."""
    reg = DriverRegistry('fake')

    @reg.register('held', priority=100)
    class Held:
        def __init__(self, **kw):
            self.found = True

        def is_connected(self):
            return False

        def disconnect(self):
            raise refused

    @reg.register('null', priority=0)
    class Null:
        pass

    return reg


def test_a_rejected_candidates_release_the_hardware_refuses_falls_back():
    """The release of a candidate the registry rejected is secondary to the
    rejection: the hardware refusing it is logged, and the fallback goes on."""
    reg = _a_registry_whose_rejected_candidate_release_raises(BoardPortFailedError('port gone'))

    assert type(reg.create('auto')).__name__ == 'Null'


def test_a_defect_in_a_rejected_candidates_release_leaves_as_itself():
    reg = _a_registry_whose_rejected_candidate_release_raises(TypeError('a defect in the release'))

    with pytest.raises(TypeError, match='a defect in the release'):
        reg.create('auto')


def test_a_rejected_candidate_is_released_once_and_an_unfound_one_never():
    """The release of a candidate that raised is that candidate's alone: a
    held board rejected just before it is not released again, and a
    found=False one, which the loop deliberately leaves alone, is not
    released at all, whichever of the two came last."""
    for first in ('Unfound', 'Held'):
        released: list[str] = []
        _a_registry_rejecting_then_raising(first, released).create('auto')
        assert released == ['Held'], first
