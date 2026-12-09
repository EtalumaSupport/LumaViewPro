# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A channel offers only the controls its template block carries: no False Color on transmitted light.

The API offered False Color on every channel and the GUI hid it on
transmitted light, so a REST client could store it on BF and save tinted
captures where no GUI shows the control. The template's channel blocks are
the one statement of what a channel offers: a write of a control its
channel does not carry is refused ``not_offered``, the read gives None, the
load holds a stored block to the template's, and a protocol that turned one
on loads with it off and told.
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil

import pytest

import _lumascope.modules.config_helpers as config_helpers
from _lumascope.modules import common_utils, settings_init
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.exceptions import ProtocolControlsNotOfferedNotice, SettingRefusedError
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.protocol import ChannelSettings
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings

REPO = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = REPO / 'data' / 'settings.json'


@pytest.fixture
def lumi_session():
    """A homed session on the simulated Lumi model, which has BF and Lumi."""
    session = ScopeSession.create(complete_settings(microscope='Lumi'), simulate=True)
    home_sim_scope(session.scope)
    yield session
    session.shutdown()


@pytest.fixture
def reported(monkeypatch):
    reports = []
    real = notifications.report_outcome

    def spy(exc, **kw):
        reports.append((exc, kw['solicited']))
        return real(exc, **kw)

    monkeypatch.setattr(notifications, 'report_outcome', spy)
    return reports


def _uncarried(settings: dict, template: dict) -> list[str]:
    """Each channel field a stored block carries that its template block lacks."""
    fields = set(ChannelSettings.__dataclass_fields__)
    return [
        f'{channel}.{field}'
        for channel in common_utils.get_channels()
        for field in (settings[channel].keys() & fields) - template[channel].keys()
    ]


def test_a_write_of_a_control_the_channel_does_not_offer_is_refused_and_reads_none(lumi_session):
    before = lumi_session.settings_snapshot

    with pytest.raises(SettingRefusedError) as refused:
        lumi_session.set_channel_settings('BF', false_color=True)

    assert (refused.value.reason, refused.value.path) == ('not_offered', 'BF.false_color')
    assert lumi_session.channel_settings('BF').false_color is None
    assert lumi_session.settings_snapshot == before
    # A channel that offers it still takes it.
    lumi_session.set_channel_settings('Lumi', false_color=True)
    assert lumi_session.channel_settings('Lumi').false_color is True


def test_a_protocols_layer_settings_leave_out_a_control_the_channel_does_not_offer(lumi_session):
    protocol = lumi_session.create_empty_protocol()
    # Behind the writers: rows as a file's Layer Settings block holds them.
    protocol._config['channel_settings'] = {
        'BF': ChannelSettings(acquire=AcquireMode.IMAGE, auto_gain=False, false_color=False),
        'Lumi': ChannelSettings(acquire=AcquireMode.IMAGE, auto_gain=False, false_color=True),
    }

    lumi_session.apply_channel_settings(protocol)

    assert lumi_session.channel_settings('Lumi').false_color is True
    assert lumi_session.channel_settings('BF').false_color is None


def test_a_stored_control_the_channel_does_not_offer_is_removed_at_load_and_told_when_on(tmp_path):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    shutil.copy(TEMPLATE, data_dir / 'settings.json')
    current = json.loads(TEMPLATE.read_text())
    # As an earlier release stored False Color on every channel.
    current['BF']['false_color'] = True
    for channel in ('PC', 'DF'):
        current[channel]['false_color'] = False
    (data_dir / 'current.json').write_text(json.dumps(current))

    settings, _rejected = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )
    told = settings_init.take_stored_replacements()

    template = settings_init.load_template(logging.getLogger(__name__), str(TEMPLATE))
    assert _uncarried(settings, template) == []
    (notice,) = told
    assert notice.replacements == [('BF.false_color', True, None)]


def test_a_handed_dict_carrying_a_control_not_offered_is_refused_at_create():
    settings = complete_settings(microscope='Lumi')
    settings['BF']['false_color'] = False

    with pytest.raises(SettingRefusedError) as refused:
        ScopeSession.create(settings, simulate=True)

    assert (refused.value.reason, refused.value.path) == ('not_offered', 'BF.false_color')


def test_a_protocol_that_turned_on_a_control_not_offered_loads_with_it_off_and_told(
    lumi_session, reported, tmp_path
):
    for layer in config_helpers.get_channel_configs(lumi_session.settings):
        lumi_session.set_channel_settings(layer, acquire=None)
    lumi_session.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
    lumi_session.set_channel_settings('Lumi', acquire=AcquireMode.IMAGE)
    protocol = lumi_session.new_protocol()
    steps = protocol._config['steps']
    # As a file an earlier release wrote carries them.
    bf = steps.index[steps['channel'] == 'BF'][0]
    lumi = steps.index[steps['channel'] == 'Lumi'][0]
    steps.at[bf, 'False_Color'] = True
    # A channel that offers it keeps it.
    steps.at[lumi, 'False_Color'] = True
    path = tmp_path / 'old.tsv'
    protocol.to_file(path)
    reported.clear()

    loaded = lumi_session.load_protocol(path)

    loaded_steps = loaded.steps()
    assert not loaded_steps.at[bf, 'False_Color']
    assert loaded_steps.at[lumi, 'False_Color']
    assert loaded.has_unsaved_changes
    notices = [
        (exc, solicited)
        for exc, solicited in reported
        if isinstance(exc, ProtocolControlsNotOfferedNotice)
    ]
    assert [(exc.dropped, solicited) for exc, solicited in notices] == [
        ([(loaded_steps.at[bf, 'Name'], 'BF', 'False_Color')], False)
    ]
