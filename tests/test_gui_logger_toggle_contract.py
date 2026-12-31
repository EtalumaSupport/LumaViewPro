"""``gui_logger.toggle`` refuses a state it cannot render correctly.

The emitter renders its second argument by truthiness, and a toolkit's own
state value may be truthy whichever way the control is: a string naming the
state, or a member of an enum such as Qt's ``CheckState``. A caller passing one
through unconverted logs ``ON`` for every gesture, including the ones turning
the control OFF, and the resulting line is indistinguishable from a real press.

That contract was held by convention at every call site until a new one missed
it. These tests pin the refusal so the next caller is told at the call site
instead of producing a silently wrong record.
"""

import logging

import pytest

from _lumascope.modules import gui_logger


def test_a_bool_renders_on_and_off(caplog):
    """The happy path both directions -- the guard must not eat real calls."""
    with caplog.at_level(logging.INFO, logger='LVP.gui_interactions'):
        gui_logger.toggle('SCALE_BAR', True)
        gui_logger.toggle('SCALE_BAR', False)

    assert [r.getMessage() for r in caplog.records] == [
        'TOGGLE SCALE_BAR ON',
        'TOGGLE SCALE_BAR OFF',
    ]


@pytest.mark.parametrize('state', ['down', 'normal'])
def test_a_state_string_is_refused(state):
    """Both strings are truthy, so neither may reach the renderer."""
    with pytest.raises(TypeError) as excinfo:
        gui_logger.toggle('TIMESTAMP_OVERLAY', state)

    message = str(excinfo.value)
    assert 'pass whether it is on' in message, (
        'the refusal must name the conversion, or the caller it stops has to '
        'go read the emitter to find out what it wanted'
    )
    assert 'TIMESTAMP_OVERLAY' in message, 'the refusal must name the control'


def test_a_refused_call_emits_no_record(caplog):
    """A rejected call must not also leave a half-right line behind."""
    with (
        caplog.at_level(logging.INFO, logger='LVP.gui_interactions'),
        pytest.raises(TypeError),
    ):
        gui_logger.toggle('TIMESTAMP_OVERLAY', 'down')

    assert caplog.records == []


def test_truthy_non_bools_are_refused_too():
    """The guard is about the TYPE, not about this one widget's strings."""
    for state in (1, 0, 'true', [], None):
        with pytest.raises(TypeError):
            gui_logger.toggle('SOME_CONTROL', state)


def test_a_dialog_is_recorded_as_a_dialog_with_no_level(caplog):
    """A dialog has no severity: a question asks, and a notice's level is its
    notification's, which the notification center records once."""
    with caplog.at_level(logging.INFO, logger='LVP.gui_interactions'):
        gui_logger.dialog('Confirm Exit', 'A recording is in progress.\nQuit anyway?')

    assert [r.getMessage() for r in caplog.records if r.name == 'LVP.gui_interactions'] == [
        'DIALOG | Confirm Exit | A recording is in progress.\\nQuit anyway?'
    ]
