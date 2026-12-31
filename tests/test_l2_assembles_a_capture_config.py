# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An L2 caller assembles a sequenced capture config with no GUI.

Assembling this config used to be reachable only two ways, and neither
was open to a caller outside the app: through config_ui_getters, which
reads the running Kivy widget tree, or by importing config_helpers
directly -- reaching past the session layer into a module, which the
layer architecture does not allow.

The session now answers for it, alongside the layer, stim and auto-gain
config wrappers it already carried.
"""

import pytest

from _lumascope.modules.scope_session import ScopeSession
from tests.settings_fixtures import complete_settings


@pytest.fixture
def session(tmp_path):
    s = ScopeSession.create(complete_settings(live_folder=str(tmp_path)), simulate=True)
    try:
        yield s
    finally:
        s.shutdown()
        s.scope.disconnect()


def test_the_session_assembles_the_config(session):
    config = session.get_sequenced_capture_config()

    assert config['labware_id']
    assert config['objective_id']
    assert config['frame_dimensions']['width'] > 0
    assert config['binning'] >= 1


def test_the_caller_states_tiling_and_zstacking(session):
    """Neither has a settings home -- they do not survive a restart -- so a
    caller with no widgets says what it wants and is believed."""
    config = session.get_sequenced_capture_config(tiling='2x2', use_zstacking=True)

    assert config['tiling'] == '2x2'
    assert config['use_zstacking'] is True
