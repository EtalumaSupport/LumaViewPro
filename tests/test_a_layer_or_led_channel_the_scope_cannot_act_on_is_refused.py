# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A layer or LED channel no scope can act on is refused as the request's.

A name that was no layer met a different answer at each member: a
ConfigError naming the model's LEDs, another naming the catalogue, a
KeyError, a ValueError calling it a channel, a silent off, a read of
"dark". ``led_on(True)`` lit LED 1, since ``True == 1``, and a still named
for Lumi on a scope with no Lumi was written to disk. Each member now asks
one check first -- ``ArgumentRefusedError`` ``channel_unknown`` offering
the catalogue, ``led_address_unknown`` offering the board's addresses -- and
a layer the model lacks is absent hardware, ``not_on_this_scope`` naming the
layer. A value that is no name and no whole number -- None, a ``bool``, a
float -- is the ``@api`` door's
(``tests/test_an_argument_of_another_type_is_refused_at_the_door.py``),
except for the two runs, whose GUI hands None when no drawer is open:
``no_channel_selected``.
"""

import numpy as np
import pytest

from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ArgumentTypeRefusedError,
    HardwareCommandRefusedError,
    MissingPart,
    RefusalCause,
)
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.channel_record import release_catalog
from _lumascope.modules.lumascope_api.illumination import LedState
from tests.test_a_command_for_absent_motion_hardware_is_refused import _session
from tests.case_walk import failing_cases

CATALOGUE = release_catalog()


@pytest.fixture(scope='module')
def session(tmp_path_factory):
    s = _session(tmp_path_factory.mktemp('c5'), 'LS850')
    yield s
    s.shutdown()


def _refused(call, reason):
    with pytest.raises(ArgumentRefusedError) as refused:
        call()
    assert refused.value.reason == reason
    assert refused.value.cause == RefusalCause.REQUEST
    return refused.value


def _lit(session):
    """Every board address lit, named or not."""
    return [
        reading.address
        for reading in session.scope.illumination.led_states
        if reading.state is LedState.LIT
    ]


NAME_MEMBERS = {
    'led_on': lambda s, v: s.scope.illumination.led_on(v, 10.0),
    'led_off': lambda s, v: s.scope.illumination.led_off(v),
    'led_address_of': lambda s, v: s.scope.illumination.led_address_of(v),
    # set_channel_settings refuses a channel this scope lacks for each field
    # that would act on it: acquiring, auto-gain on, a focus.
    'set_channel_settings acquire': lambda s, v: s.set_channel_settings(v, acquire='image'),
    'set_channel_settings auto_gain': lambda s, v: s.set_channel_settings(v, auto_gain=True),
    'channel_settings': lambda s, v: s.channel_settings(v),
    'set_channel_settings focus': lambda s, v: s.set_channel_settings(v, focus_z_um=0.0),
    'get_channel_configs': lambda s, v: s.get_channel_configs([v]),
    'show_channel': lambda s, v: s.show_channel(v),
    'update_step': lambda s, v: s.update_step(s.create_empty_protocol(), 0, channel=v),
}

# A layer this model lacks, on the members that act on a layer, is absent hardware.
ABSENT_MEMBERS = (
    'set_channel_settings acquire',
    'set_channel_settings auto_gain',
    'set_channel_settings focus',
    'show_channel',
    'update_step',
)


@pytest.mark.parametrize('name', ['Purple', 'bf', ''])
@pytest.mark.parametrize('member', NAME_MEMBERS)
def test_a_name_that_is_no_layer_is_refused_offering_the_catalogue(session, member, name):
    refusal = _refused(lambda: NAME_MEMBERS[member](session, name), 'channel_unknown')

    assert (refusal.value, refusal.offered) == (name, CATALOGUE)
    assert _lit(session) == []


@pytest.mark.parametrize('address', [99, -1, np.int64(99)])
def test_an_address_off_the_boards_table_lights_nothing(session, address):
    refusal = _refused(
        lambda: session.scope.illumination.led_on_by_address(address, 10.0),
        'led_address_unknown',
    )

    assert refusal.offered == (0, 1, 2, 3, 4, 5, 6, 7)
    assert _lit(session) == []


@pytest.mark.parametrize('member', ['led_on', 'led_off'])
def test_an_led_is_lit_and_darkened_by_its_channels_name_not_a_board_address(session, member):
    """C11: an address is the engineering members' (``led_on_by_address``)."""
    call = {
        'led_on': lambda: session.scope.illumination.led_on(3, 10.0),
        'led_off': lambda: session.scope.illumination.led_off(3),
    }[member]

    with pytest.raises(ArgumentTypeRefusedError) as refused:
        call()

    assert (refused.value.reason, refused.value.argument) == ('wrong_argument_type', 'channel')
    assert _lit(session) == []


# A channel the LS850 lacks that offers every control acted on (Lumi offers
# no auto-gain anywhere, so its write is refused for that first).
_ABSENT_LAYER = 'Ex640'


@pytest.mark.parametrize('member', ABSENT_MEMBERS)
def test_a_layer_the_model_lacks_is_absent_hardware(session, member):
    with pytest.raises(HardwareCommandRefusedError) as refused:
        NAME_MEMBERS[member](session, _ABSENT_LAYER)
    assert refused.value.missing == MissingPart(Part.CHANNEL, channel=_ABSENT_LAYER)
    assert not session.manual_recording.is_busy


def test_a_layer_the_model_lacks_is_a_name_and_keeps_its_answers(session):
    """A layer with no LED maps to no address, and turning it off has
    nothing to darken."""
    illumination = session.scope.illumination
    assert illumination.led_address_of('Lumi') is None
    illumination.led_off('Lumi')


def test_a_current_below_zero_is_refused_naming_its_floor_alone(session):
    """The board's maximum is not a limit of the refusal: a current above
    it is lit at it, so the words name only the floor and the refusal
    carries no ``limits``."""
    refusal = _refused(lambda: session.scope.illumination.led_on('BF', -1), 'out_of_range')
    assert (refusal.argument, refusal.limits) == ('illumination_ma', None)
    assert str(refusal) == 'illumination_ma must be at least 0 mA; -1.0 is outside it.'
    assert _lit(session) == []


RUNNERS = {
    'start_autofocus': lambda r, v: r.start_autofocus(channel=v),
    'start_zstack': lambda r, v: r.start_zstack(channel=v),
}


def test_a_name_is_refused_whatever_the_scope_is_doing(tmp_path):
    """Refused at the door, so a shut scope does not answer for the name."""

    def check(member, name, reason):
        s = _session(tmp_path, 'LS850')
        runner = s.protocol_runner
        s.shutdown()
        if member in RUNNERS:
            _refused(lambda: RUNNERS[member](runner, name), reason)
        else:
            _refused(lambda: NAME_MEMBERS[member](s, name), reason)

    failed = failing_cases(
        [
            *((member, 'Purple', 'channel_unknown') for member in ('led_on', 'led_off', *RUNNERS)),
            *((member, None, 'no_channel_selected') for member in RUNNERS),
        ],
        check,
    )
    assert not failed, failed


def test_a_reason_takes_limits_exactly_when_its_words_name_them():
    with pytest.raises(TypeError):
        ArgumentRefusedError('out_of_range', argument='timeout_s', value=-1)
    with pytest.raises(TypeError):
        ArgumentRefusedError('not_a_number', argument='gain_db', value='x', limits=(0, 1))
