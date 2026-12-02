# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run reads the settings once, at its start, and a user's change during it is theirs.

Two defects with one root, a run reading the live store more than once:

- The composite, autofocus and z-stack members took a snapshot to build
  their protocol, then ``_run`` took a second one for the image mode and
  formats, and the plate position read the live labware. An edit landing
  between the reads gave one run two answers: steps built from one set of
  settings, files saved in another's mode.
- A run snapshotted every layer's autofocus flag and wrote it back at
  cleanup. Nothing in a run reads the flags, so the restore did one thing:
  revert a change the user made while the run was going.
"""

from __future__ import annotations

import copy
import threading
from unittest.mock import MagicMock, PropertyMock

import pytest

import _lumascope.modules.config_helpers as config_helpers
from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.image_mode import ImageMode, OutputFormat
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.test_a_run_needs_every_axis_position import COMPLETION_TIMEOUT, _settings
from tests.test_composite_run_config import _settings as _run_settings
from tests.test_run_refusal_contract import _build_real_protocol, _make_single_step_protocol
from tests.case_walk import failing_cases
from tests.objective_records import objective
from _lumascope.modules.coord_transformations import PlateLocation
from tests.stock_channels import LED1

_POSITION = PlateLocation(x_mm=1.0, y_mm=2.0, z_um=3.0)


def _at_start():
    settings = _run_settings(acquiring=('BF', LED1), sequenced_format=OutputFormat.TIFF)
    settings['image_mode'] = ImageMode.EIGHT_BIT
    settings['zstack'] = {
        'range': 20.0,
        'step_size': 5.0,
        'position': 'center',
    }
    return settings


def _edited():
    """What the store holds once a write lands after the run's first read."""
    settings = _at_start()
    settings['image_mode'] = ImageMode.SCIENTIFIC
    settings['image_output_format']['sequenced'] = OutputFormat.OME_TIFF
    settings['protocol']['labware'] = '6 well microplate'
    return settings


def _runner_over_a_store_edited_after_the_first_read():
    """A ProtocolRunner whose session answers the first settings read with
    the settings at the start and every later read with an edited store."""
    from _lumascope.modules.protocol_runner import ProtocolRunner

    reads = []

    def snapshot():
        reads.append(None)
        return _at_start() if len(reads) == 1 else _edited()

    session = MagicMock()
    session.settings = _edited()
    session.capture_settings_snapshot.side_effect = snapshot
    type(session).settings_snapshot = PropertyMock(side_effect=snapshot)
    session.plate_position_on.return_value = _POSITION
    session.scope.objective_helper.get_objective_info.return_value = objective(magnification=10)
    # No control session is held and the scope is free: the engine's judge
    # and its first gate refuse nothing.
    session._sequenced_capture_runner.control_refusal.return_value = None
    session._sequenced_capture_runner.refuse_a_run_now.return_value = None
    return ProtocolRunner(session, engine=session._sequenced_capture_runner)


_MEMBERS = {
    'composite': lambda runner: runner.start_composite(),
    'autofocus': lambda runner: runner.start_autofocus(channel='BF'),
    'zstack': lambda runner: runner.start_zstack(channel='BF'),
    'single_scan': lambda runner: runner.start_single_scan(protocol=_make_single_step_protocol()),
    'protocol': lambda runner: runner.start_protocol(protocol=_make_single_step_protocol()),
}


def _expected_image_config(member):
    if member == 'composite':
        return config_helpers.get_composite_image_capture_config_from_settings(_at_start())
    return config_helpers.get_image_capture_config_from_settings(_at_start())


class TestEveryRunKindTakesItsSettingsFromOneSnapshot:
    def test_the_image_config_is_the_snapshot_taken_at_the_start(self):
        def check(member):
            runner = _runner_over_a_store_edited_after_the_first_read()
            _MEMBERS[member](runner)
            prepared = runner._executor.prepare.call_args.kwargs
            assert prepared['image_capture_config'] == _expected_image_config(member)

        failed = failing_cases(sorted(_MEMBERS), check)
        assert not failed, failed

    @pytest.mark.parametrize('member', ['composite', 'autofocus', 'zstack'])
    def test_the_position_is_stated_on_the_snapshots_plate(self, member):
        runner = _runner_over_a_store_edited_after_the_first_read()
        _MEMBERS[member](runner)
        runner.session.plate_position_on.assert_called_once_with('96 well microplate')


@pytest.fixture
def session(tmp_path):
    built = ScopeSession.create(
        complete_settings(**_settings(tmp_path), BF={'autofocus': False}), simulate=True
    )
    home_sim_scope(built.scope)
    yield built
    built.shutdown()


def test_a_layers_autofocus_switched_during_a_run_is_still_switched_after_it(session, tmp_path):
    files_written = threading.Event()

    def users_switch(*_scan):
        session.set_channel_settings('BF', autofocus=True)

    run = session.protocol_runner().start_single_scan(
        protocol=_build_real_protocol(
            [copy.deepcopy(_make_single_step_protocol().step_row(step_index=0))]
        ),
        sequence_name='autofocus_switch',
        parent_dir=str(tmp_path),
        events=RunEvents(
            scan_started=users_switch,
            files_written=lambda run_dir, files: files_written.set(),
        ),
    )
    assert files_written.wait(COMPLETION_TIMEOUT), 'the run never finished its files'
    assert run.result(timeout=COMPLETION_TIMEOUT) is not None

    assert session.settings['BF']['autofocus'] is True


@pytest.fixture
def unhomed_session(tmp_path):
    acquiring = {
        layer: {'acquire': 'image' if layer in ('BF', LED1) else None}
        for layer in config_helpers.get_channel_configs(complete_settings())
    }
    built = ScopeSession.create(
        complete_settings(
            **_settings(tmp_path), **acquiring, zstack={'range': 20.0, 'step_size': 5.0}
        ),
        simulate=True,
    )
    yield built
    built.shutdown()


@pytest.mark.parametrize('member', ['composite', 'autofocus', 'zstack'])
def test_before_a_home_the_run_is_refused_as_not_homed(unhomed_session, member):
    """The position is read on the snapshot's plate without asking about
    the axes; the run's own gate answers, as it does for every run kind."""
    runner = unhomed_session.protocol_runner()
    with pytest.raises(ProtocolRunRefusedError) as refused:
        _MEMBERS[member](runner)
    assert refused.value.reason == 'position_unknown'
