# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A channel offers only the controls its template block carries.

Transmitted light offers no False Color and no Sum; luminescence offers no
Auto Gain. The API offered each on every channel and the GUIs hid them by a
modality rule of their own, so a REST client could store a Sum on BF or
Auto Gain on Lumi where no GUI shows the control, and a person on a
fluorescence channel could not sum. The template's channel blocks are the
one statement of what a channel offers: a write of a control its channel
does not carry is refused ``not_offered``, the read gives None, the load
holds a stored block to the template's, a protocol that turned one on loads
with it off and told, a run below the Session that turns one on is refused,
and a still sums only under a channel that sums.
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
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ProtocolControlsNotOfferedNotice,
    ProtocolRunRefusedError,
    SettingRefusedError,
)
from _lumascope.modules.lumascope_api.camera import AutoGainSettings, CameraAutoMode
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.protocol import ChannelSettings
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.stock_channels import LED0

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
def stage_session():
    """A homed session on the simulated LS850, which has transmitted and fluorescence channels."""
    session = ScopeSession.create(complete_settings(), simulate=True)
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
    refusals = {}
    for channel, field, value in (
        ('BF', 'false_color', True),
        ('BF', 'frames_summed', 4),
        ('Lumi', 'auto_gain', True),
    ):
        with pytest.raises(SettingRefusedError) as refused:
            lumi_session.set_channel_settings(channel, **{field: value})
        refusals[f'{channel}.{field}'] = (
            refused.value.reason,
            refused.value.path,
            getattr(lumi_session.channel_settings(channel), field),
        )

    assert refusals == {
        'BF.false_color': ('not_offered', 'BF.false_color', None),
        'BF.frames_summed': ('not_offered', 'BF.frames_summed', None),
        'Lumi.auto_gain': ('not_offered', 'Lumi.auto_gain', None),
    }
    assert lumi_session.settings_snapshot == before
    # A channel that offers each still takes it.
    lumi_session.set_channel_settings('Lumi', false_color=True, frames_summed=4)
    lumi_session.set_channel_settings('BF', auto_gain=True)
    assert lumi_session.channel_settings('Lumi').false_color is True
    assert lumi_session.channel_settings('Lumi').frames_summed == 4
    assert lumi_session.channel_settings('BF').auto_gain is True


def test_every_transmitted_channel_refuses_a_sum_and_a_fluorescence_channel_takes_one(
    stage_session,
):
    refused = {}
    for channel in ('PC', 'DF'):
        with pytest.raises(SettingRefusedError) as refusal:
            stage_session.set_channel_settings(channel, frames_summed=2)
        refused[channel] = refusal.value.reason

    stage_session.set_channel_settings(LED0, frames_summed=2)

    assert refused == {'PC': 'not_offered', 'DF': 'not_offered'}
    assert stage_session.channel_settings(LED0).frames_summed == 2


def test_a_still_sums_only_under_a_channel_that_sums(stage_session):
    stage_session.show_channel('BF')
    refused = []
    for named in ('BF', None):
        with pytest.raises(ArgumentRefusedError) as refusal:
            stage_session.capture_still(named, frames_summed=4)
        refused.append((refusal.value.reason, refusal.value.argument, refusal.value.offered))
    # One frame under transmitted light is no sum, and is taken.
    single = stage_session.capture_still('BF')

    stage_session.show_channel(LED0)
    summed = stage_session.capture_still(frames_summed=2)

    assert refused == [('not_offered', 'frames_summed', (1,))] * 2
    assert single.record.frames_summed == 1
    assert (summed.record.held_channel, summed.record.frames_summed) == (LED0, 2)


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
    current['BF']['frames_summed'] = 4
    current['Lumi']['auto_gain'] = True
    # Off values go silently.
    for channel in ('PC', 'DF'):
        current[channel]['false_color'] = False
        current[channel]['frames_summed'] = 1
    (data_dir / 'current.json').write_text(json.dumps(current))

    settings = settings_init.prepare_settings(
        logging.getLogger(__name__), str(tmp_path), fall_back_to_template=False
    )
    told = settings_init.take_stored_replacements(settings)

    template = settings_init.load_template(logging.getLogger(__name__), str(TEMPLATE))
    assert _uncarried(settings, template) == []
    assert sorted(told) == [
        ('BF.false_color', True, None),
        ('BF.frames_summed', 4, None),
        ('Lumi.auto_gain', True, None),
    ]


def test_a_handed_dict_carrying_a_control_not_offered_is_refused_at_create():
    # Whatever its value: a handed dict is a write of every key it carries.
    refused = {}
    for channel, field, off in (
        ('BF', 'false_color', False),
        ('BF', 'frames_summed', 1),
        ('Lumi', 'auto_gain', False),
    ):
        settings = complete_settings(microscope='Lumi')
        settings[channel][field] = off
        with pytest.raises(SettingRefusedError) as refusal:
            ScopeSession.create(settings, simulate=True)
        refused[f'{channel}.{field}'] = (refusal.value.reason, refusal.value.path)

    assert refused == {
        path: ('not_offered', path)
        for path in ('BF.false_color', 'BF.frames_summed', 'Lumi.auto_gain')
    }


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
    steps.at[bf, 'Sum'] = 4
    steps.at[lumi, 'Auto_Gain'] = True
    # A channel that offers each keeps it.
    steps.at[lumi, 'False_Color'] = True
    steps.at[lumi, 'Sum'] = 4
    steps.at[bf, 'Auto_Gain'] = True
    path = tmp_path / 'old.tsv'
    protocol.to_file(path)
    reported.clear()

    loaded = lumi_session.load_protocol(path)

    loaded_steps = loaded.steps()
    assert not loaded_steps.at[bf, 'False_Color']
    assert loaded_steps.at[bf, 'Sum'] == 1
    assert not loaded_steps.at[lumi, 'Auto_Gain']
    assert loaded_steps.at[lumi, 'False_Color']
    assert loaded_steps.at[lumi, 'Sum'] == 4
    assert loaded_steps.at[bf, 'Auto_Gain']
    assert loaded.has_unsaved_changes
    notices = [
        (exc, solicited)
        for exc, solicited in reported
        if isinstance(exc, ProtocolControlsNotOfferedNotice)
    ]
    assert [(sorted(exc.dropped), solicited) for exc, solicited in notices] == [
        (
            sorted(
                [
                    (loaded_steps.at[bf, 'Name'], 'BF', 'False_Color'),
                    (loaded_steps.at[bf, 'Name'], 'BF', 'Sum'),
                    (loaded_steps.at[lumi, 'Name'], 'Lumi', 'Auto_Gain'),
                ]
            ),
            False,
        )
    ]


def _a_bf_and_lumi_protocol(session):
    for layer in config_helpers.get_channel_configs(session.settings):
        session.set_channel_settings(layer, acquire=None)
    session.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
    session.set_channel_settings('Lumi', acquire=AcquireMode.IMAGE)
    protocol = session.new_protocol()
    steps = protocol._config['steps']
    return (
        protocol,
        steps.index[steps['channel'] == 'BF'][0],
        steps.index[steps['channel'] == 'Lumi'][0],
    )


def test_a_run_below_the_session_that_turns_on_a_control_not_offered_is_refused(
    lumi_session, tmp_path
):
    # Read below the Session, the load's drop never ran: the run's door
    # refuses it, where a Lumi arm would otherwise be composed for the step.
    protocol, bf, lumi = _a_bf_and_lumi_protocol(lumi_session)
    steps = protocol._config['steps']
    steps.at[bf, 'Sum'] = 4
    steps.at[lumi, 'Auto_Gain'] = True
    path = tmp_path / 'old.tsv'
    protocol.to_file(path)
    read = lumi_session.scope.protocols.load_protocol(path)

    with pytest.raises(ProtocolRunRefusedError) as refused:
        lumi_session.protocol_runner.start_single_scan(read, parent_dir=str(tmp_path / 'runs'))

    assert refused.value.reason == 'controls_not_offered'
    message = str(refused.value)
    assert '(BF Sum)' in message and '(Lumi Auto Gain)' in message, message


def test_luminescence_composes_no_auto_gain_arm(lumi_session, tmp_path):
    lumi_session.show_channel('Lumi')
    assert lumi_session.scope.camera.auto_gain is CameraAutoMode.OFF

    with pytest.raises(ArgumentRefusedError) as refused:
        AutoGainSettings.for_channel('Lumi', lumi_session.setting('auto_gain'))
    assert (refused.value.reason, refused.value.argument, refused.value.value) == (
        'not_offered',
        'channel',
        'Lumi',
    )
    assert 'Lumi' not in refused.value.offered and 'BF' in refused.value.offered

    # A Lumi step runs, with no arm composed for it.
    protocol, _, _ = _a_bf_and_lumi_protocol(lumi_session)
    run = lumi_session.protocol_runner.start_single_scan(
        protocol, parent_dir=str(tmp_path / 'runs')
    )
    assert run.result(timeout=60).status == 'completed'
