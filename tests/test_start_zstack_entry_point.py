# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A headless caller captures a z-stack by naming a layer.

The sibling of start_autofocus, on the same lane selector: one position,
one layer, the stack's shape read from settings. It differs in the four
things that make a stack a stack rather than a focus measurement -- it
expands into slices, it saves them, it does not autofocus, and it puts
the stage back where the stack was centered.

These pin the SURFACE: what reaches the prepare boundary, and what the
selector's config builds when the real protocol builder gets hold of it.
"""

from unittest.mock import MagicMock

import pytest

from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.labware_loader import WellPlateLoader
from _lumascope.modules.lumascope_api.illumination import LedEndPolicy
from _lumascope.modules.protocol_state_machine import SequencedCaptureRunMode
from tests.test_composite_run_config import _settings
from tests.objective_records import objective
from _lumascope.modules.coord_transformations import PlateLocation

# Mid-travel in Z, so a stack around it is inside the travel the build judges.
_POSITION = PlateLocation(x_mm=1.0, y_mm=2.0, z_um=5000.0)


def _zstack_settings(**overrides):
    settings = _settings(acquiring=('BF',))
    # The store keeps the reference under 'position', holding the
    # spinner's display LABEL rather than the config token.
    settings['zstack'] = {
        'range_um': 20.0,
        'step_size_um': 5.0,
        'position': 'center',
    }
    settings.update(overrides)
    return settings


def _runner():
    from _lumascope.modules.protocol_runner import ProtocolRunner

    session = MagicMock()
    session.settings = _zstack_settings()
    session.capture_settings_snapshot.return_value = session.settings
    session.settings_snapshot = session.settings
    session.plate_position_on.return_value = _POSITION
    session.scope.objective_helper.get_objective_info.return_value = objective(magnification=10)
    # No control session is held and the scope is free: the engine's judge
    # and its first gate refuse nothing.
    session._sequenced_capture_runner.control_refusal.return_value = None
    session._sequenced_capture_runner.refuse_a_run_now.return_value = None
    return ProtocolRunner(session, engine=session._sequenced_capture_runner)


def _prepared(runner):
    return runner._executor.prepare.call_args.kwargs


def _built_config(runner):
    create = runner.session.scope.protocols.create_protocol
    return create.call_args.kwargs['input_config']


class TestTheRunIsAZStackOfItsOwn:
    def test_it_prepares_as_a_zstack(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['run_mode'] is SequencedCaptureRunMode.SINGLE_ZSTACK

    def test_it_runs_exactly_one_scan(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['max_scans'] == 1

    def test_the_slices_are_saved(self):
        # The images are the product; a stack that saved nothing would
        # have run the stage for no result.
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['enable_image_saving'] is True

    def test_it_writes_its_run_artifacts(self):
        # Unlike an autofocus: this run produced data a user will come
        # back to, so it leaves the record of what it did.
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['disable_saving_artifacts'] is False

    def test_it_asks_for_no_autofocus_characterization_data(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['save_autofocus_data'] is False

    def test_the_slices_land_under_the_manual_zstack_folder(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        parent = _prepared(runner)['parent_dir']
        assert parent.parts[-2:] == ('Manual', 'Z-Stacks')

    def test_a_stated_parent_dir_wins(self, tmp_path):
        runner = _runner()
        runner.start_zstack(channel='BF', parent_dir=tmp_path)
        assert _prepared(runner)['parent_dir'] == tmp_path

    def test_it_hands_the_illumination_back_as_it_found_it(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['run_mode'].led_end_policy is LedEndPolicy.RETURN_TO_ORIGINAL


class TestTheStageGoesBackWhereTheStackWasCentered:
    def test_the_run_returns_to_the_starting_position(self):
        """A stack ends at whichever end of the range it finished on."""
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _prepared(runner)['return_to_position'] == _POSITION

    def test_the_return_position_is_the_one_the_stack_was_built_around(self):
        # Read once and used for both, so the stack cannot be centered on
        # one position and returned to another.
        runner = _runner()
        runner.start_zstack(channel='BF')
        built = _built_config(runner)['positions'][0]
        returned = _prepared(runner)['return_to_position']
        assert (built['x'], built['y']) == (returned.x_mm, returned.y_mm)


class TestTheStackIsNotFlattenedByAnAutofocus:
    def test_autofocus_is_off_for_the_step(self):
        """Refocusing at each slice re-centers the range being swept."""
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _built_config(runner)['channel_configs']['BF']['autofocus'] is False

    def test_autofocus_stays_off_even_when_the_layer_has_it_stored_on(self):
        runner = _runner()
        runner.session.settings['BF']['autofocus'] = True
        runner.start_zstack(channel='BF')
        assert _built_config(runner)['channel_configs']['BF']['autofocus'] is False

    def test_the_method_offers_no_way_to_turn_it_on(self):
        import inspect

        from _lumascope.modules.protocol_runner import ProtocolRunner

        params = inspect.signature(ProtocolRunner.start_zstack).parameters
        assert 'autofocus' not in params


class TestTheStackIsConfiguredFromSettings:
    def test_zstacking_is_on(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        assert _built_config(runner)['use_zstacking'] is True

    def test_the_stack_parameters_come_from_settings(self):
        runner = _runner()
        runner.start_zstack(channel='BF')
        params = _built_config(runner)['zstack_params']
        assert params['range_um'] == 20.0
        assert params['step_size_um'] == 5.0

    def test_an_unknown_layer_is_refused_by_name(self):
        runner = _runner()
        with pytest.raises(ArgumentRefusedError) as excinfo:
            runner.start_zstack(channel='Purple')
        assert (excinfo.value.reason, excinfo.value.value) == ('channel_unknown', 'Purple')

    def test_an_unknown_layer_refuses_before_the_engine_is_touched(self):
        runner = _runner()
        with pytest.raises(ArgumentRefusedError):
            runner.start_zstack(channel='Purple')
        runner._executor.prepare.assert_not_called()
        runner._executor.start.assert_not_called()


class TestTheConfigActuallyBuildsASliceEach:
    """Fed to the REAL protocol builder.

    The rest of this file mocks the scope, so a config the builder turned
    into one step -- or rejected -- would leave every assertion above
    green while the stack was not a stack.
    """

    def _protocol(self, zstack=None):
        import _lumascope.modules.config_helpers as config_helpers

        settings = _zstack_settings()
        if zstack is not None:
            settings['zstack'] = zstack
        objective_helper = MagicMock()
        objective_helper.get_objective_info.return_value = objective(magnification=10)
        wellplate_loader = WellPlateLoader()

        config = config_helpers.get_standalone_capture_config_from_settings(
            settings,
            objective_helper,
            wellplate_loader,
            channel='BF',
            position=_POSITION,
            position_name='ZStack',
            autofocus=False,
            use_zstacking=True,
        )
        from _lumascope.modules.scope_session import ScopeSession
        from tests.settings_fixtures import complete_settings

        session = ScopeSession.create(complete_settings(), simulate=True)
        try:
            return session.scope.protocols.create_protocol(input_config=config)
        finally:
            session.shutdown()

    def test_a_configured_stack_builds_more_than_one_slice(self):
        protocol = self._protocol()
        assert protocol.num_steps > 1

    def test_every_slice_sits_at_its_own_z(self):
        protocol = self._protocol()
        z_values = protocol.steps()['Z'].tolist()
        assert len(set(z_values)) == len(z_values), 'slices must not share a Z'

    def test_no_slice_autofocuses(self):
        protocol = self._protocol()
        assert not any(protocol.steps()['Auto_Focus'].tolist())


class TestTheMemberCarriesWhatTheGuiStates:
    """What only a running GUI knows reaches the engine as stated; a caller
    that states none of it gets today's headless run. Engineering mode is
    not among them: it is the session's."""

    def test_they_reach_prepare(self):
        runner = _runner()
        runner.session.engineering_mode = True
        runner.start_zstack(
            channel='BF',
            enable_image_saving=False,
        )

        prepared = _prepared(runner)
        assert prepared['engineering_mode'] is True
        assert prepared['enable_image_saving'] is False

    def test_a_headless_caller_keeps_its_defaults(self):
        runner = _runner()
        runner.session.engineering_mode = False
        runner.start_zstack(channel='BF')

        prepared = _prepared(runner)
        assert prepared['engineering_mode'] is False
        assert prepared['enable_image_saving'] is True
