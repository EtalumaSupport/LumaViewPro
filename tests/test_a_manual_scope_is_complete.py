# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A scope whose model has no motor board is complete without one.

An LS620 or LS560 has no focus drive, stage or turret, so no motor board:
the catalogue says so, and the scope gets the null motor driver. That is
not a board that is missing. Such a scope starts without a home and
without a "Motor Not Connected" popup, and a run's connection check does
not refuse it. A scope whose model has motors and whose board is missing
is still refused, as before.

Both simulator tiers build a model's axes from the one catalogue answer,
so the fast tier cannot give a manual scope a Z axis that hides all this.
"""

import pytest

import _lumascope.modules.lumascope_api._lumascope as lumascope_module

from _lumascope.drivers.null_ledboard import NullLEDBoard
from _lumascope.drivers.null_motorboard import NullMotionBoard
from _lumascope.modules.channel_record import entry_axes, load_scope_models
from _lumascope.modules.notification_center import Severity
from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings
from tests.scope_fakes import (
    build_scope,
    simulated_camera_on_a_real_scope,
    stand_in_startup_motion,
)
from tests.motorconfig_fixtures import SHIPPED_MOTOR_DEFAULTS

MODELS = load_scope_models()
MANUAL = sorted(model for model in MODELS if not entry_axes(MODELS[model]))

TIERS = [
    'fast',
    pytest.param(
        'firmware',
        marks=pytest.mark.firmware_tier,
    ),
]


def test_the_catalogue_has_manual_scopes():
    # Without one the tests below would pass on an empty parametrization.
    assert {'LS620', 'LS560'} <= set(MANUAL)


# parametrize-justified: each model brings up its own scope
@pytest.mark.parametrize('model', sorted(MODELS))
def test_the_fast_tier_reports_every_catalogue_models_axes(model):
    scope = build_scope(
        simulate=True,
        sim_model=model,
        sim_tier='fast',
        warn_pre_release=False,
        register_atexit=False,
    )
    try:
        assert set(scope.capabilities.axes) == entry_axes(MODELS[model])
        if not entry_axes(MODELS[model]):
            assert isinstance(scope._motion_driver, NullMotionBoard)
    finally:
        scope.disconnect()


def _session(model: str, tier: str) -> ScopeSession:
    return ScopeSession.create(
        complete_settings(simulator_tier=tier, microscope=model),
        simulate=True,
        warn_pre_release=False,
    )


@pytest.mark.parametrize('tier', TIERS)
# parametrize-justified: each model and tier brings up its own session
@pytest.mark.parametrize('model', MANUAL)
def test_a_manual_scope_starts_without_a_home_and_is_admitted(
    model, tier, centre_posts, monkeypatch
):
    session = _session(model, tier)
    try:
        scope = session.scope
        assert scope.has_motor_board is False
        assert not scope.motor_connected
        assert scope.are_all_connected()

        homes = []
        stand_in_startup_motion(
            monkeypatch,
            session,
            home=homes.append,
            turret=lambda slot: homes.append(('T', slot)),
        )
        session.run_application_session()
        assert homes == []
        assert [n.title for n in centre_posts if n.severity == Severity.ERROR] == []
    finally:
        session.shutdown()


@pytest.mark.parametrize('tier', TIERS)
def test_a_motorized_scope_without_its_board_is_still_disconnected(tier):
    # A board that did not come up at boot: the registry answers the null
    # driver, as it does for a manual scope, and only the model tells them apart.
    session = _session('LS850T', tier)
    try:
        scope = session.scope
        assert scope.has_motor_board is True
        scope._motion_driver = NullMotionBoard()
        assert not scope.are_all_connected()
    finally:
        session.shutdown()


def test_a_real_scope_asks_the_registry_for_real_motor_drivers_only(monkeypatch):
    asked = []

    def create(name='auto', **kwargs):
        asked.append((name, kwargs))
        return NullMotionBoard(), None

    monkeypatch.setattr(lumascope_module.motor_registry, 'create_with_fallback', create)
    # No real port is opened in the suite: the LED board is answered null.
    monkeypatch.setattr(
        lumascope_module.led_registry,
        'create_with_fallback',
        lambda name='auto', **kwargs: (NullLEDBoard(), None),
    )
    simulated_camera_on_a_real_scope(monkeypatch)
    scope = build_scope(
        simulate=False,
        warn_pre_release=False,
        register_atexit=False,
    )
    try:
        assert asked == [
            ('auto', {'motorconfig_defaults': SHIPPED_MOTOR_DEFAULTS, 'absence_expected': False})
        ]
    finally:
        scope.disconnect()


def test_a_real_scope_asks_the_registry_for_real_led_drivers_only(monkeypatch):
    asked = []

    def create(name='auto', **kwargs):
        asked.append((name, kwargs))
        return NullLEDBoard(), None

    monkeypatch.setattr(lumascope_module.led_registry, 'create_with_fallback', create)
    # No real port is opened in the suite: the motor board is answered null.
    monkeypatch.setattr(
        lumascope_module.motor_registry,
        'create_with_fallback',
        lambda name='auto', **kwargs: (NullMotionBoard(), None),
    )
    simulated_camera_on_a_real_scope(monkeypatch)
    scope = build_scope(
        simulate=False,
        warn_pre_release=False,
        register_atexit=False,
    )
    try:
        assert asked == [('auto', {})]
    finally:
        scope.disconnect()
