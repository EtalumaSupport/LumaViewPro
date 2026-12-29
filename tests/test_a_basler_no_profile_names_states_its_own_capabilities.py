# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Basler no profile names publishes the auto modes and binning its nodes offer.

``ScopeCapabilities`` said such a camera had neither auto gain, auto exposure
nor binning, from the fallback profile, whatever the camera had. Auto gain is
offered only where every node an arm writes is there: a camera with
``GainAuto`` and no target or limits cannot be armed. A camera a profile
names keeps the profile's bench-verified answer.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
from pypylon import genicam

from _lumascope.drivers.camera_profiles import lookup_profile
from tests.camera_fakes import init_configurable_pylon_camera
from tests.pypylon_stub import NodeMap
from tests.scope_fakes import capabilities_of


def _node(**attributes):
    # a stand-in by design: the simulated camera does not run pyloncamera.py,
    # whose reading of the SDK's nodes is the subject.
    return MagicMock(**attributes)


def _binning_axis(ceiling):
    node = _node()
    node.GetMin.return_value = 1
    node.GetMax.return_value = ceiling
    node.GetInc.return_value = 1
    return node


def _nodes(binning_ceiling=4):
    mode = _node()
    mode.GetSymbolics.return_value = ('Sum', 'Average')
    return {
        'GainAuto': _node(),
        'ExposureAuto': _node(),
        'AutoFunctionProfile': _node(),
        'AutoTargetBrightness': _node(),
        'AutoGainLowerLimit': _node(),
        'AutoGainUpperLimit': _node(),
        'BinningVertical': _binning_axis(binning_ceiling),
        'BinningHorizontal': _binning_axis(binning_ceiling),
        'BinningVerticalMode': mode,
        'BinningHorizontalMode': mode,
    }


def _configured(nodes, model='a2A9999-1umPRO'):
    """The driver after its connect-time configuration of a camera with ``nodes``."""
    cam = init_configurable_pylon_camera()
    cam.profile = lookup_profile(model)
    cam.active.GetNodeMap.side_effect = lambda: NodeMap({**cam.reverse_nodes, **nodes})
    cam.init_camera_config()
    return cam


def _published(cam):
    """``(auto gain, auto exposure, binning sizes)`` as the capabilities state them."""
    published = capabilities_of(cam)
    return (
        published.camera_supports_auto_gain,
        published.camera_supports_auto_exposure,
        published.camera_binning_sizes,
    )


def test_an_unprofiled_basler_publishes_what_its_nodes_offer():
    assert _published(_configured(_nodes())) == (True, True, (1, 2, 4))
    assert _published(_configured(_nodes(binning_ceiling=2))) == (True, True, (1, 2))


def test_auto_gain_is_offered_only_with_every_node_an_arm_writes():
    offenders = []
    for name in (
        'GainAuto',
        'AutoFunctionProfile',
        'AutoTargetBrightness',
        'AutoGainLowerLimit',
        'AutoGainUpperLimit',
    ):
        absent = _nodes()
        del absent[name]
        unimplemented = {**_nodes(), name: _node(implemented=False)}
        for how, nodes in (('absent', absent), ('not implemented', unimplemented)):
            published = _published(_configured(nodes))
            if published != (False, True, (1, 2, 4)):
                offenders.append(f'{name} {how}: {published}')
    assert not offenders, '\n'.join(offenders)


def test_a_failed_read_of_what_it_offers_is_named_and_nothing_is_offered():
    nodes = _nodes()
    nodes['BinningVertical'].GetMax.side_effect = genicam.RuntimeException('usb gone')
    cam = _configured(nodes)
    assert 'the auto modes and binning it offers' in cam.config_not_applied
    assert _published(cam) == (False, False, (1,))


def test_a_basler_a_profile_names_keeps_the_profiles_answer():
    nodes = {name: node for name, node in _nodes().items() if 'Auto' not in name}
    assert _published(_configured(nodes, model='daA3840-45um')) == (True, True, (1, 2, 4))


_EMULATOR = """
import json, sys
sys.path.insert(0, 'src')
try:
    import pypylon  # noqa: F401
except ImportError:
    print(json.dumps(None)); sys.exit(0)
from _lumascope.drivers.pyloncamera import PylonCamera
cam = PylonCamera()
if not cam.connect():
    print(json.dumps(None)); sys.exit(0)
try:
    profile = cam.profile
    cam.set_binning_size(2)
    answer = [profile.has_auto_gain, profile.has_auto_exposure, profile.binning_sizes,
              cam.get_binning_size(), list(cam.config_not_applied)]
finally:
    cam.disconnect()
print(json.dumps(answer))
"""


def test_baslers_emulator_offers_its_binning_and_no_auto_gain():
    """The production driver on Basler's emulator (``PYLON_CAMEMU``), a camera
    no profile names: it has ``GainAuto`` without a target or limits."""
    done = subprocess.run(
        [sys.executable, '-I', '-c', _EMULATOR],
        cwd=str(pathlib.Path(__file__).resolve().parents[1]),
        env={**os.environ, 'PYLON_CAMEMU': '1'},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    answer = json.loads(done.stdout.strip().splitlines()[-1])
    if answer is None:
        pytest.skip("pypylon's camera emulator did not open on this host")
    assert answer == [False, True, [1, 2, 4], 2, []]
