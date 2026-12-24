# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A simulated scope's boards come in three tiers, and the settings pick.

What is pinned here: the firmware tier builds the production driver against
the real firmware and reports the catalogue's axes for every model; a model
with no axes has no motor board; an emulator that does not come up raises
instead of becoming a manual scope; the setting is refused when it names no
tier and resolves to the fast tier only where no runtime is built. The
realistic tier is the firmware tier with the motors moving at the bench-fitted
ramp, so a home takes long enough to press Home again during it; the shipped
template runs it, and the firmware tier the tests run stays instant.
"""

import pathlib
import sys
import time

import pytest
import serial

from _lumascope.drivers.fx2driver import FX2LEDController
from _lumascope.drivers.ledboard import LEDBoard
from _lumascope.drivers.motorboard import MotorBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.drivers.registry import DriverNotLiveError
from _lumascope.drivers.sim_wire.backend import LED_DEVICE, SimWireBackend
from _lumascope.drivers.tmcm6110 import Tmcm6110Board
from _lumascope.drivers.simulated_ledboard import SimulatedLEDBoard
from _lumascope.drivers.simulated_motorboard import SimulatedMotorBoard
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CatalogNameRefusedError,
    SettingRefusedError,
    SimulatorTierFallbackNotice,
)
from _lumascope.modules.channel_record import load_scope_models, model_axes
from _lumascope.modules.lumascope_api import Lumascope
from _lumascope.modules.lumascope_api._constants import SimulatorTier
from _lumascope.modules.lumascope_api.illumination import LedState
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings
from tests.scope_fakes import build_scope, led_reading

pytestmark = pytest.mark.firmware_tier

MODELS = load_scope_models()
_AXES_OF = {'has_focus': 'Z', 'has_xy_stage': 'XY', 'has_turret': 'T'}


def _catalogue_axes(model: str) -> set[str]:
    return {
        axis for flag, axes in _AXES_OF.items() if getattr(MODELS[model], flag) for axis in axes
    }


def _scope(**kwargs) -> Lumascope:
    return build_scope(
        simulate=True,
        register_atexit=False,
        **kwargs,
    )


# parametrize-justified: each model brings up its own firmware-tier scope
@pytest.mark.parametrize('model', sorted(MODELS))
def test_the_firmware_tier_reports_every_catalogue_models_axes(model):
    scope = _scope(sim_tier='firmware', sim_model=model)
    try:
        assert set(scope.capabilities.axes) == _catalogue_axes(model)
        motor_board = MODELS[model].motor_board
        if motor_board == 'TMCM-6110':
            assert isinstance(scope._motion_driver, Tmcm6110Board)
        elif motor_board == 'EL-0940':
            assert isinstance(scope._motion_driver, MotorBoard)
        else:
            assert isinstance(scope._motion_driver, NullMotionBoard)
    finally:
        scope.disconnect()


def test_the_fast_tier_is_the_default_and_the_python_stand_in():
    scope = _scope(sim_model='LS850T')
    try:
        assert isinstance(scope._motion_driver, SimulatedMotorBoard)
    finally:
        scope.disconnect()


def test_a_tier_or_firmware_the_simulator_lacks_is_refused_naming_its_argument():
    refused = {}
    for argument, value in (
        ('sim_tier', 'fastest'),
        ('sim_firmware', '9.9'),
        ('sim_led_firmware', '9.9'),
    ):
        with pytest.raises(ArgumentRefusedError) as raised:
            _scope(sim_model='LS850T', **{argument: value})
        refused[argument] = (raised.value.reason, raised.value.argument, raised.value.value)
    assert refused == {
        'sim_tier': ('not_offered', 'sim_tier', 'fastest'),
        'sim_firmware': ('not_offered', 'sim_firmware', '9.9'),
        'sim_led_firmware': ('not_offered', 'sim_led_firmware', '9.9'),
    }


def test_a_model_the_catalogue_lacks_is_refused_not_answered_axis_less():
    with pytest.raises(CatalogNameRefusedError) as refused:
        model_axes(MODELS, 'LS999', argument='microscope')
    assert refused.value.reason == 'model_unknown'
    assert refused.value.argument == 'microscope'
    assert refused.value.offered == tuple(MODELS)


def test_an_emulator_that_does_not_come_up_raises_naming_the_driver(monkeypatch):
    # The driver swallows a failed open and reports itself not connected,
    # which the registry's auto path would answer with the null driver.
    def refused_open(self, **kwargs):
        raise serial.SerialException('the emulator did not start')

    monkeypatch.setattr(SimWireBackend, 'open', refused_open)
    with pytest.raises(DriverNotLiveError, match=r"MotorBoard \('rp2040'\)"):
        _scope(sim_tier='firmware', sim_model='LS850T')


# The LED board follows the same tier. A model whose row names an EL-0940 LED
# board has its LEDs on that board; one naming an FX2 has its LEDs driven by
# the production FX2 driver on a simulated FX2.


# parametrize-justified: each model brings up its own firmware-tier scope
@pytest.mark.parametrize('model', sorted(MODELS))
def test_the_firmware_tier_runs_the_led_firmware_on_every_el0940_model(model):
    scope = _scope(sim_tier='firmware', sim_model=model)
    try:
        if MODELS[model].led_board == 'EL-0940':
            assert isinstance(scope._led_driver, LEDBoard)
            assert scope._led_driver.firmware_date == '2024-06-05'
        else:
            assert isinstance(scope._led_driver, FX2LEDController)
    finally:
        scope.disconnect()


def test_the_fast_tier_keeps_the_python_led_stand_in():
    scope = _scope(sim_model='LS850T')
    try:
        assert isinstance(scope._led_driver, SimulatedLEDBoard)
    finally:
        scope.disconnect()


@pytest.mark.slow
def test_an_led_emulator_that_does_not_come_up_raises_naming_the_driver(monkeypatch):
    open_board = SimWireBackend.open

    def refused_led_open(self, **kwargs):
        if kwargs.get('port') == LED_DEVICE:
            raise serial.SerialException('the emulator did not start')
        return open_board(self, **kwargs)

    monkeypatch.setattr(SimWireBackend, 'open', refused_led_open)
    with pytest.raises(DriverNotLiveError, match=r"LEDBoard \('rp2040'\)"):
        _scope(sim_tier='firmware', sim_model='LS850T')


class TestTheSessionReadsTheTier:
    def test_the_template_ships_the_realistic_tier(self):
        import json

        template = json.loads(pathlib.Path('data/settings.json').read_text(encoding='utf-8'))
        assert template['simulator_tier'] == 'realistic'

    def test_a_setting_that_names_no_tier_is_refused(self):
        # By the writer's rule, at the session's door, before a scope is built.
        with pytest.raises(SettingRefusedError) as refused:
            ScopeSession.create(complete_settings(simulator_tier='turbo'), simulate=True)
        assert (refused.value.reason, refused.value.path) == ('not_offered', 'simulator_tier')
        assert "one of fast, firmware, realistic, not 'turbo'" in str(refused.value)

    @pytest.mark.slow
    def test_the_firmware_tier_builds_the_production_driver(self):
        session = ScopeSession.create(
            complete_settings(simulator_tier='firmware', microscope='LS850T'), simulate=True
        )
        try:
            assert isinstance(session.scope._motion_driver, MotorBoard)
            assert set(session.scope.capabilities.axes) == {'X', 'Y', 'Z', 'T'}
            assert session.status.simulator_tier == SimulatorTier.FIRMWARE
        finally:
            session.shutdown()

    def test_a_computer_with_no_runtime_runs_the_fast_tier_and_tells_it_once(self, monkeypatch):
        import _lumascope.drivers.sim_wire.backend as backend

        # a stand-in by design: the runtime's absence is the fact under test,
        # and the computer running the suite has one.
        monkeypatch.setattr(backend, 'runtime_missing', lambda dialect: 'none built here')
        heard = []
        session = ScopeSession.create(
            complete_settings(simulator_tier='realistic'),
            simulate=True,
            outcome_listener=heard.append,
        )
        try:
            assert session.status.simulator_tier == SimulatorTier.FAST
            # The choice stands: the fallback is this computer's, not the setting's.
            assert session.setting('simulator_tier') == 'realistic'
        finally:
            session.shutdown()
        (told,) = [n for n in heard if n.reason == 'simulator_tier_fallback']
        assert told.title == SimulatorTierFallbackNotice.title
        assert 'runs the fast tier, not realistic' in told.detail
        assert '(none built here)' in told.detail

    @pytest.mark.parametrize('asked', ['firmware', 'realistic'])
    def test_a_platform_with_no_runtime_runs_the_fast_tier(self, monkeypatch, asked):
        monkeypatch.setattr(sys, 'platform', 'win32')
        tier = ScopeSession._simulator_tier(complete_settings(simulator_tier=asked))
        assert tier == 'fast'

    def test_a_linux_machine_that_has_not_built_the_runtime_runs_the_fast_tier(self, monkeypatch):
        # The Linux runtime is built where it runs, not committed: a Linux
        # developer who never ran the build script must still get a scope.
        import platform

        import _lumascope.drivers.sim_wire.backend as backend

        monkeypatch.setattr(sys, 'platform', 'linux')
        monkeypatch.setattr(platform, 'machine', lambda: 'x86_64')
        monkeypatch.setattr(backend, '_PACKAGE', pathlib.Path('/nonexistent'))
        tier = ScopeSession._simulator_tier(complete_settings(simulator_tier='firmware'))
        assert tier == 'fast'

    def test_a_platform_with_a_runtime_keeps_the_firmware_tier(self):
        assert (
            ScopeSession._simulator_tier(complete_settings(simulator_tier='firmware')) == 'firmware'
        )

    @pytest.mark.slow
    def test_the_firmware_tier_lights_an_led_through_the_api(self):
        session = ScopeSession.create(
            complete_settings(simulator_tier='firmware', microscope='LS850T'), simulate=True
        )
        try:
            led = session.scope._led_driver
            assert isinstance(led, LEDBoard)
            session.scope.illumination.led_on_by_address(3, 100)
            # The firmware answered the write, or it would have raised, and
            # the API's store reads the address lit at 100 mA.
            reading = led_reading(session.scope, 3)
            assert (reading.state, reading.illumination_ma) == (LedState.LIT, 100)
        finally:
            session.shutdown()


class TestTheRealisticTierTakesTheStagesTime:
    """A home on the firmware tier is over before a person can press again;
    on the realistic tier it takes seconds, as on the stage."""

    def _home_s(self, tier: str) -> float:
        session = ScopeSession.create(
            complete_settings(simulator_tier=tier, microscope='LS850'), simulate=True
        )
        try:
            started = time.monotonic()
            session.scope.motion.home()
            return time.monotonic() - started
        finally:
            session.shutdown()

    @pytest.mark.slow
    def test_the_firmware_tier_homes_at_once(self):
        assert self._home_s('firmware') < 1.0

    # One realistic home of an LS850, about 5 s.
    @pytest.mark.slow
    def test_the_realistic_tier_homes_for_longer_than_the_home_buttons_debounce(self):
        assert self._home_s('realistic') > 2.0
