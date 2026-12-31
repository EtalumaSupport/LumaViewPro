"""A stored gain/exposure the attached camera cannot reach is kept, not shrunk.

A per-channel gain or exposure in the settings store is the user's committed
intent and outlives whichever camera is attached. Connecting a smaller body
used to rewrite the store down to that body's cap, and the periodic
current.json flush persisted the loss with no record of the original -- so a
user who moved a scope between cameras silently lost what they had set.

The cap now applies to the value written to HARDWARE, decided in one place at
the API. The channel still runs at the most the body can do (the blackout that
motivated the original clamp is prevented on the apply, where it belongs), and
putting a capable camera back applies the stored intent again.

Driven against a real SimulatedCamera rather than a stub, so the assertions
are about what actually reaches a driver.
"""

import ast
import pathlib

import pytest

from _lumascope.modules.lumascope_api.camera import AppliedGain
from tests.scope_fakes import set_camera_limits
from tests.stock_channels import LED0

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCOPE_SESSION_PATH = REPO_ROOT / 'src/_lumascope/modules' / 'scope_session.py'


def _func(path: pathlib.Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f'{name} not found in {path}')


@pytest.fixture
def camera(sim_scope, monkeypatch):
    """The simulated scope's camera API, its camera declaring smaller caps."""
    set_camera_limits(monkeypatch, sim_scope, max_gain_db=20.0, max_exposure_ms=200.0)
    return sim_scope.camera


class TestTheApiDecidesWhatAStoredValueApplies:
    def test_a_value_over_the_cap_applies_as_the_cap_and_keeps_the_intent(self, camera):
        gain = camera.applied_gain_db_for(48.0)
        assert (gain.stored_db, gain.applied_db, gain.clamped) == (48.0, 20.0, True)

    def test_a_value_under_the_cap_is_untouched(self, camera):
        gain = camera.applied_gain_db_for(10.0)
        assert (gain.stored_db, gain.applied_db, gain.clamped) == (10.0, 10.0, False)

    def test_exposure_carries_the_same_contract(self, camera):
        exposure = camera.applied_exposure_ms_for(500.0)
        assert (exposure.stored_ms, exposure.applied_ms, exposure.clamped) == (500.0, 200.0, True)

    def test_a_value_under_the_floor_applies_as_the_floor_and_keeps_the_intent(
        self, sim_scope, monkeypatch
    ):
        # The simulated camera declares the dart's 14 us floor; a gain floor
        # above 0 dB is stated, as a body with one would report it.
        set_camera_limits(monkeypatch, sim_scope, min_gain_db=2.0)
        camera = sim_scope.camera
        floor_ms = sim_scope.camera.setting_limits.min_exposure_ms
        assert floor_ms is not None and floor_ms > 0.005, 'the test needs a camera with a floor'
        exposure = camera.applied_exposure_ms_for(0.005)
        assert (exposure.stored_ms, exposure.applied_ms, exposure.clamped) == (
            0.005,
            floor_ms,
            True,
        )
        gain = camera.applied_gain_db_for(0.5)
        assert (gain.stored_db, gain.applied_db, gain.clamped) == (0.5, 2.0, True)

    def test_a_triple_that_contradicts_itself_cannot_be_built(self):
        # clamped is whether the write differs from the intent, not a caller's
        # opinion: a consumer rendering one while testing the other would
        # report a limit that is not being applied.
        with pytest.raises(ValueError):
            AppliedGain(stored_db=48.0, applied_db=48.0, clamped=True)
        with pytest.raises(ValueError):
            AppliedGain(stored_db=48.0, applied_db=20.0, clamped=False)


class TestTheClampedValueIsWhatReachesTheDriver:
    def test_the_layer_apply_sends_the_cap_not_the_stored_value(self, camera):
        # Driven against the real driver: a stub obeying the contract would
        # pass while the production path sent 48 dB and the camera refused
        # (pylon) or silently self-clamped while reporting success (IDS, FX2).
        seen = []
        original_gain, original_exposure = camera._driver.gain, camera._driver.exposure_t
        camera._driver.gain = lambda v: (seen.append(('gain', v)), original_gain(v))[1]
        camera._driver.exposure_t = lambda v: (seen.append(('exp', v)), original_exposure(v))[1]

        camera._apply_settings_impl(48.0, 500.0, channel=LED0)

        assert seen == [('gain', 20.0), ('exp', 200.0)]


class TestTheGuiNeverNarrowsTheStore:
    def test_the_auto_gain_write_back_stores_the_apis_own_answer(self):
        # stored_exposure_after_lock (src/_lumascope/modules/lumascope_api/camera.py) decides this value so that a
        # GUI and a REST caller store the same thing; narrowing it again to a
        # slider's range makes the widget a second answerer over the API.
        # The write-back is what the one channel write stores of the lock's values.
        fn = _func(SCOPE_SESSION_PATH, '_channel_writing')
        clips = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == 'clip'
        ]
        assert not clips, 'the auto-gain write-back must not re-clip the API-decided value'
        assert any(
            isinstance(n, ast.Attribute) and n.attr == 'stored_exposure_ms' for n in ast.walk(fn)
        ), 'the auto-gain write-back must store the API-decided stored_exposure_ms'
