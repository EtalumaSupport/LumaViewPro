# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Each listener is handed one argument, its event's record.

The clause: an ``add_*_listener`` member marked ``@api(event=Record)`` hands
its listener that record and nothing else, so a field the record gains later
reaches every listener unchanged. The status listener is the one handed
nothing (its edge is told before the camera's answer a ``Status`` holds); the
outcome listener's ``Notification`` is pinned where outcomes are
(``tests/test_outcome_subscription.py``). Neither is this test's subject.

Driven on the simulated LS850T: each event is caused through the member a
caller uses. The listeners take ``*args`` so a spread call is seen as what it
is.
"""

import inspect
import threading

from _lumascope.modules import api_surface
from _lumascope.modules.axes import AxisState
from tests.scope_fakes import drain_objective_question
from tests.stock_channels import LED0, LED1

WAIT_S = 10.0
# Not this test's subject: see the module docstring.
_PINNED_ELSEWHERE = frozenset({'add_status_listener', 'add_outcome_listener'})


def _marked_listeners(owner) -> dict[str, type]:
    return {
        name: api_surface.event_of(member)
        for name, member in inspect.getmembers(type(owner))
        if name.startswith('add_') and api_surface.event_of(member) is not None
    }


def test_each_listener_is_handed_its_events_record(sim_turreted_session):
    session = sim_turreted_session
    scope = session.scope
    owners = [session, scope.motion, scope.illumination, scope.imaging]
    listeners = {
        (owner, name): record
        for owner in owners
        for name, record in _marked_listeners(owner).items()
        if name not in _PINNED_ELSEWHERE
    }
    assert {name for _, name in listeners} == {
        'add_settings_listener',
        'add_shown_channel_listener',
        'add_position_listener',
        'add_turret_listener',
        'add_led_listener',
        'add_frame_listener',
        'add_objective_question_listener',
    }
    # The objective question is told from the startup motion's end on, and a
    # listener added after it is told the answer then.
    session.startup_motion()
    heard: dict[str, list[tuple]] = {name: [] for _, name in listeners}
    framed = threading.Event()
    lock = threading.Lock()

    def recorder(name):
        def heard_it(*args):
            with lock:
                heard[name].append(args)
            if name == 'add_frame_listener':
                framed.set()

        return heard_it

    added = {(owner, name): recorder(name) for owner, name in listeners}
    for (owner, name), listener in added.items():
        getattr(owner, name)(listener)
    try:
        session.set_setting('jpg_quality', 80)
        session.show_channel(LED1 if session.shown_channel.channel == LED0 else LED0)
        scope.illumination.led_on(LED0, 10.0)
        scope.illumination.leds_off()
        scope.motion.move_z(scope.motion.axis_positions['Z'].position_um + 10.0)
        slot = scope.motion.turret_status.slot
        scope.motion.move_turret(1 if slot != 1 else 2)
        assert scope.motion.turret_status.state is AxisState.IDLE
        assert framed.wait(WAIT_S), 'no frame was delivered'
        drain_objective_question(session)
    finally:
        for (owner, name), listener in added.items():
            getattr(owner, name.replace('add_', 'remove_', 1))(listener)

    with lock:
        assert {name for name, calls in heard.items() if not calls} == set()
        records = {name: record for (_, name), record in listeners.items()}
        wrong = {
            name: [tuple(type(arg).__name__ for arg in args) for args in calls]
            for name, calls in heard.items()
            if any(len(args) != 1 or not isinstance(args[0], records[name]) for args in calls)
        }
    assert not wrong, f'handed something other than one record of its event: {wrong}'
