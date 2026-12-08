# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""An argument of another type than its member declares is refused at the ``@api`` door.

Before the door each member met a wrong type its own way, or not at all: a
None axis or layer was a name refused by name, ``True`` was a number some
members refused and others did not, a string slot reached the turret's
range check, a float frame side reached the camera. Now every member's
annotation is held at the call, for every caller, before the body runs:
``ArgumentTypeRefusedError`` (a ``TypeError``, reason
``wrong_argument_type``, the request's). A number is taken by what it means
and reaches the body as the Python number; the door judges the type only.
"""

import inspect
import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from _lumascope.modules.api_surface import api
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ArgumentTypeRefusedError,
    RefusalCause,
)
from _lumascope.modules.scope_session import ScopeSession
from tests.test_a_command_for_absent_motion_hardware_is_refused import _session
from tests.test_run_refusal_contract import _make_single_step_protocol
from _lumascope.modules.lumascope_api.camera import CameraAutoMode


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    s = _session(tmp_path_factory.mktemp('door'), 'LS850T')
    yield s
    s.shutdown()


def _refused(call, member, argument):
    with pytest.raises(ArgumentTypeRefusedError) as refused:
        call()
    assert refused.value.reason == 'wrong_argument_type'
    assert refused.value.cause == RefusalCause.REQUEST
    assert (refused.value.member, refused.value.argument) == (member, argument)
    return refused.value


def test_a_number_reaches_the_member_as_the_python_number_it_means(session):
    camera = session.scope.camera
    camera.set_exposure_ms(np.float64(12.5))
    assert type(camera.exposure_ms) is float
    assert camera.exposure_ms == 12.5
    camera.set_exposure_ms(20)
    assert type(camera.exposure_ms) is float
    assert camera.exposure_ms == 20.0


def test_a_setting_written_as_a_numpy_number_is_stored_as_the_python_one(session):
    session.set_setting('video.max_fps', np.int64(25))
    assert type(session.setting('video.max_fps')) is int
    session.set_setting('video.max_fps', np.float64(30.0))
    assert type(session.setting('video.max_fps')) is float


def test_a_numpy_index_reaches_a_protocol_step_as_an_int():
    """Post-processing hands a step index read from a table, an ``np.int64``."""
    protocol = _make_single_step_protocol()
    assert protocol.step_row(np.int64(0))['Name'] == protocol.step_row(0)['Name']


def test_a_bool_is_never_a_number(session):
    before = session.scope.camera.exposure_ms
    refused = _refused(
        lambda: session.scope.camera.set_exposure_ms(True),
        'CameraAPI.set_exposure_ms',
        'exposure_ms',
    )
    assert refused.declared == 'float'
    assert session.scope.camera.exposure_ms == before


def test_a_float_is_not_a_whole_number(session):
    _refused(
        lambda: session.scope.diagnostics.set_motor_fan_duty(50.0),
        'DiagnosticsAPI.set_motor_fan_duty',
        'duty_pct',
    )
    _refused(
        lambda: session.scope.camera.set_frame_size(math.nan, 400),
        'CameraAPI.set_frame_size',
        'width',
    )


def test_none_is_taken_only_where_the_signature_says_so(session):
    refused = _refused(
        lambda: session.scope.motion.start_home(None), 'MotionAPI.start_home', 'target'
    )
    assert refused.declared == 'HomeTarget'
    _refused(
        lambda: session.channel_settings(None),
        'ScopeSession.channel_settings',
        'channel',
    )


@pytest.mark.parametrize('member', ['start_zstack', 'start_autofocus'])
def test_a_run_given_no_layer_is_told_none_is_selected(session, member):
    """The GUI hands the open drawer's channel, None when no drawer is open:
    these two take None and answer it by name, naming the argument."""
    runner = session.protocol_runner
    with pytest.raises(ArgumentRefusedError) as refused:
        getattr(runner, member)(channel=None)
    assert refused.value.reason == 'no_channel_selected'
    assert refused.value.argument == 'channel'


def test_a_union_takes_each_of_its_types_and_nothing_else():
    """No member of the surface takes a two-type union today, so the door
    is held on a member marked here."""

    class Holder:
        def take(self, value: int | str) -> int | str:
            return value

    take = api(Holder.take)
    holder = Holder()
    assert take(holder, np.int64(3)) == 3
    assert take(holder, 'BF') == 'BF'
    for value in (True, 2.5, None):
        with pytest.raises(ArgumentTypeRefusedError) as refused:
            take(holder, value)
        assert (refused.value.reason, refused.value.argument, refused.value.declared) == (
            'wrong_argument_type',
            'value',
            'int | str',
        )


def test_a_class_is_taken_only_as_itself(session):
    runner = session.protocol_runner
    _refused(
        lambda: runner.start_single_scan(protocol=MagicMock()),
        'ProtocolRunner.start_single_scan',
        'protocol',
    )


def test_a_dictionary_a_callable_and_a_duration_are_held_to_their_kinds(session):
    _refused(
        lambda: session.scope.camera.set_auto_gain(CameraAutoMode.CONTINUOUS, ['not', 'a', 'dict']),
        'CameraAPI.set_auto_gain',
        'settings',
    )
    _refused(
        lambda: session.scope.illumination.add_led_listener(5),
        'IlluminationAPI.add_led_listener',
        'listener',
    )
    protocol = _make_single_step_protocol()
    before = protocol.period_s
    _refused(
        lambda: session.set_protocol_schedule(
            protocol, period_s='5', duration_s=protocol.duration_s
        ),
        'ScopeSession.set_protocol_schedule',
        'period_s',
    )
    assert protocol.period_s == before


def test_the_refusal_says_which_member_takes_what(session):
    refused = _refused(
        lambda: session.select_labware(['96 well microplate']),
        'ScopeSession.select_labware',
        'labware_id',
    )
    assert isinstance(refused, TypeError)
    assert str(refused) == (
        "ScopeSession.select_labware takes labware_id as str; ['96 well microplate'] is a list."
    )


def test_the_refusal_names_the_type_given_with_its_own_article(session):
    """The type is named as a person reads it: "an int", not "a int"."""
    refused = _refused(
        lambda: session.select_labware(96), 'ScopeSession.select_labware', 'labware_id'
    )
    assert str(refused) == 'ScopeSession.select_labware takes labware_id as str; 96 is an int.'


def test_a_member_with_nothing_to_check_is_the_one_marked():
    class Holder:
        def read(self) -> int:
            return 1

        def take(self, n: int) -> int:
            return n

    read, take = Holder.read, Holder.take
    assert api(read) is read
    marked = api(take)
    assert marked is not take
    assert inspect.unwrap(marked) is take


def test_a_static_and_a_class_member_are_still_reached_through_the_class(tmp_path):
    """A path is a ``FilePath``: a ``pathlib.Path`` passes the door and
    reaches the member, which judges the folder."""
    with pytest.raises(ArgumentRefusedError) as refused:
        ScopeSession.load_user_settings(tmp_path)
    assert refused.value.reason == 'not_an_installation'
    _refused(
        lambda: ScopeSession.load_user_settings(7),
        'ScopeSession.load_user_settings',
        'installation_path',
    )
    _refused(
        lambda: ScopeSession.create(settings=7, simulate=True), 'ScopeSession.create', 'settings'
    )


def test_a_marked_module_function_holds_its_first_parameter_too():
    """A function marked at a module's top level has no ``self``: its first
    parameter is an argument, held at the door like any other."""
    from _lumascope.rest.app import build_app

    _refused(lambda: build_app(MagicMock()), 'build_app', 'session')
