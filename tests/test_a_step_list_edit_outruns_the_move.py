# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A step-list edit made while a step move is still in flight wins.

A step click moves the pointer only once its IO-lane task has moved the
stage. Delete and Add do not wait for that: each rewrites the step list,
places the pointer at once and sends its own move. Clicked faster than
the stage travels, the earlier move's completion used to land after the
edit and write back an index read against the old list.

Two results were seen in the simulator. Twenty rapid Deletes emptied a
protocol and a late completion left the pointer at 0 on no steps; Add then
put it past the end, go_to_step turned that into -1 beside a real step,
and the step panel's next redraw asked the protocol for step -1 and took
the app down. Short of emptying the list, a late completion leaves the
pointer on a step the panel is not showing, so the next Delete removes a
step the user did not pick.

These tests drive the real panel handlers, the real go_to_step and a real
Protocol over a simulated session's own step edits and go-to, with the
lane held so each move's completion lands when the test says.
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


class _StubWidget:
    def __init__(self, **kwargs):
        pass


for _name in (
    'kivy.app',
    'kivy.properties',
    'kivy.uix',
    'kivy.uix.label',
    'kivy.uix.popup',
    'kivy.lang',
    'kivy.metrics',
    'kivy.graphics',
):
    sys.modules.setdefault(_name, MagicMock())

for _name, _attr in (
    ('kivy.uix.floatlayout', 'FloatLayout'),
    ('kivy.uix.boxlayout', 'BoxLayout'),
    ('kivy.uix.scrollview', 'ScrollView'),
    ('kivy.uix.widget', 'Widget'),
):
    if _name not in sys.modules:
        _mod = types.ModuleType(_name)
        setattr(_mod, _attr, _StubWidget)
        sys.modules[_name] = _mod

import ui.protocol_settings as ps
import ui.step_navigation as nav
import ui.ui_helpers as ui_helpers
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.exceptions import ProtocolError
from _lumascope.modules.protocol import StepListChangedError
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.scope_session import ScopeSession
from tests.scope_fakes import home_sim_scope
from tests.stock_channels import LED0, LED2


PLATE = '96 well microplate'
# Step i stands at plate X = BASE_X_MM + i, inside this stage's travel, and
# the stage stands at BASE_X_MM + ADD_X_MM for an Add: every step is known by
# its X past the base, a built one by its index and an added one by 99.
BASE_X_MM = 20.0
ADD_X_MM = 99.0
_MOVE_WAIT_S = 30.0

LAYER_CONFIG = {
    'autofocus': False,
    'false_color': False,
    'illumination_ma': 100.0,
    'gain_db': 0.0,
    'auto_gain': False,
    'exposure_ms': 10.0,
    'frames_summed': 1,
    'acquire': 'image',
    'video_duration_s': 5,
    'focus_z_um': None,
}


def _insert(
    protocol,
    *,
    x,
    objective,
    channel_config=LAYER_CONFIG,
    before_step_index=None,
    after_step_index=None,
):
    return protocol.insert_step(
        channel_group_id=protocol.new_channel_group_id(),
        turret_slot=-1,
        step_name=None,
        channel='BF',
        channel_config=channel_config,
        plate_position=PlateLocation(x_mm=x, y_mm=10.0, z_um=0.0),
        objective_id=objective,
        before_step_index=before_step_index,
        after_step_index=after_step_index,
    )


class _Panel(ps.ProtocolSettings):
    """The real class, with only the widget tree and the redraw trigger stubbed."""

    def __init__(self, curr_step):
        self.ids = {
            'step_number_input': SimpleNamespace(text=''),
            'step_total_input': SimpleNamespace(text=''),
            'step_name_input': SimpleNamespace(text='', hint_text=''),
            'capture_period': SimpleNamespace(text=''),
            'capture_dur': SimpleNamespace(text=''),
            'acquire_zstack_id': SimpleNamespace(active=False),
        }
        self.curr_step = curr_step

    def update_step_ui(self):
        # Kivy's debounced trigger: the test runs the frame itself.
        pass


@pytest.fixture
def env(gui_ctx, monkeypatch, tmp_path):
    """The real panel and go_to_step over a homed simulated session, BF acquiring.

    The panel draws the Session's shown protocol, which each built
    protocol becomes through the Session's own Load (``open_protocol``).

    Each move a click, Delete or Add sends is held until the test lands it:
    the Session goes to the step, then the panel's completion runs, then the
    stage arrives. The stage stands where a step the Session adds is known
    by its X.
    """
    session = gui_ctx.session
    home_sim_scope(session.scope)
    session.set_channel_settings('BF', acquire=AcquireMode.IMAGE)
    session.set_setting('protocol_led_on', False)
    objective = session.scope.runtime_state.get_current_objective_id()
    held = []

    def submit_move(label, *, axes, call, lane=None, on_moved=None):
        held.append((call, on_moved))

    # The X of each step the Session went to, in the order the lane ran
    # them: a superseded click never reaches it.
    loaded = []
    real_go = ScopeSession.start_go_to_step

    def _start_go_to_step(self, protocol, step_index, *, step_list_revision):
        op = real_go(self, protocol, step_index, step_list_revision=step_list_revision)
        loaded.append(protocol.step_row(step_index=step_index)['X'] - BASE_X_MM)
        return op

    monkeypatch.setattr(ScopeSession, 'start_go_to_step', _start_go_to_step)
    monkeypatch.setattr(ui_helpers, 'submit_move', submit_move)
    # The published post reads the queue's post at each call.
    monkeypatch.setattr('_lumascope.modules.ui_queue.schedule_ui', lambda fn: None)
    monkeypatch.setattr(nav, 'go_to_step_update_ui', lambda step: None)
    monkeypatch.setattr(ps.gui_logger, 'protocol_action', lambda *a, **kw: None)
    monkeypatch.setattr(ps.gui_logger, 'text_input', lambda *a, **kw: None)
    gui_ctx.motion_settings = SimpleNamespace(ids={})
    gui_ctx.stage = MagicMock()

    def protocol(num_steps):
        """Open a real protocol whose step i stands at X = i past the base; answer it.

        Saved and opened through the Session, so it is the shown protocol
        the panel draws from here on.
        """
        built = session.create_empty_protocol()
        assert built.labware_id == PLATE
        for i in range(num_steps):
            _insert(
                built,
                x=BASE_X_MM + i,
                objective=objective,
                after_step_index=built.num_steps - 1,
            )
        opened = tmp_path / f'opened_{len(list(tmp_path.glob("opened_*")))}.tsv'
        session.save_protocol(built, opened)
        return session.open_protocol(opened)

    def stand_at_add_x():
        stage = session.scope.runtime_state.plate_to_stage(
            BASE_X_MM + ADD_X_MM, 10.0, labware_id=PLATE
        )
        session.scope.motion.move_xy(stage.x_um, stage.y_um)
        session.scope.motion.wait_until_finished_moving(timeout_s=_MOVE_WAIT_S)

    def panel(num_steps, curr_step):
        protocol(num_steps)
        p = _Panel(curr_step)
        gui_ctx.motion_settings.ids['protocol_settings_id'] = p
        return p

    def land(count=None):
        """Let the held moves run and complete, oldest first, the stage arriving after each."""
        while held and (count is None or count > 0):
            call, on_moved = held.pop(0)
            # As submit_move: a raise is the reporter's, and the completion
            # runs only when the call returned. A click the list outran is
            # the Session's quiet refusal, shown to nobody.
            try:
                call()
            except StepListChangedError:
                pass
            else:
                on_moved()
            session.scope.motion.wait_until_finished_moving(timeout_s=_MOVE_WAIT_S)
            if count is not None:
                count -= 1

    stand_at_add_x()
    return SimpleNamespace(
        panel=panel,
        protocol=protocol,
        land=land,
        stand_at_add_x=stand_at_add_x,
        loaded=loaded,
        session=session,
        objective=objective,
    )


def _xs(protocol):
    return [round(x - BASE_X_MM, 3) for x in protocol.steps()['X']]


def test_deleting_every_step_then_adding_one_points_at_the_new_step(env):
    panel = env.panel(num_steps=3, curr_step=2)

    for _ in range(3):
        panel.delete_step()
    env.land()
    panel.update_step_ui_immediate()

    assert panel._protocol.num_steps == 0
    assert panel.curr_step == -1, 'a move that landed after the list emptied moved the pointer'

    env.stand_at_add_x()
    panel.insert_step_ex(after_current_step=True)
    env.land()
    panel.update_step_ui_immediate()

    assert _xs(panel._protocol) == [99.0]
    assert panel.curr_step == 0


def test_a_delete_the_protocol_refuses_is_reported_and_changes_nothing(env, monkeypatch):
    """A pointer past the end asks the protocol for a step it has not got.

    The protocol's refusal is the answer; the panel hands it to the one
    reporter under the gesture's label and writes no popup of its own.
    """
    from _lumascope.modules.notification_center import notifications

    reported = []
    monkeypatch.setattr(
        notifications,
        'report_outcome',
        lambda exc, **kw: reported.append((type(exc).__name__, kw['category'])),
    )
    panel = env.panel(num_steps=3, curr_step=7)

    panel.delete_step()

    assert reported == [('StepNotFoundError', 'UI:DELETE_STEP')]
    assert _xs(panel._protocol) == [0.0, 1.0, 2.0]
    assert panel.curr_step == 7


@pytest.fixture
def refusals(monkeypatch):
    from _lumascope.modules.notification_center import notifications

    reported = []
    monkeypatch.setattr(
        notifications,
        'report_outcome',
        lambda exc, **kw: reported.append((type(exc).__name__, kw['category'])),
    )
    return reported


def test_a_delete_on_an_empty_protocol_is_the_protocols_refusal(env, refusals):
    """The panel does not decide that there is nothing to delete; the API says so."""
    panel = env.panel(num_steps=0, curr_step=-1)

    panel.delete_step()

    assert refusals == [('StepNotFoundError', 'UI:DELETE_STEP')]
    assert panel.curr_step == -1


def test_a_name_with_nothing_to_keep_is_refused_and_the_step_keeps_its_name(env, refusals):
    panel = env.panel(num_steps=2, curr_step=1)
    panel._protocol.modify_name(step_index=1, step_name='center')
    before = panel._protocol.step_row(1)['Name']
    panel.ids['step_name_input'].text = '!!!'  # what the person typed

    panel.step_name_validation('!!!')
    panel.update_step_ui_immediate()

    assert refusals == [('StepEditRefusedError', 'UI:RENAME_STEP')]
    assert panel._protocol.step_row(1)['Name'] == before
    assert panel.ids['step_name_input'].text == 'center', 'the field still shows the refused text'


def test_a_blank_name_field_keeps_the_name_without_asking_the_protocol(env, refusals):
    panel = env.panel(num_steps=2, curr_step=1)
    before = panel._protocol.step_row(1)['Name']

    panel.step_name_validation('  ')

    assert refusals == []
    assert panel._protocol.step_row(1)['Name'] == before
    assert panel.ids['step_name_input'].text == ''


def test_a_blank_field_on_a_named_step_shows_its_name_again(env, refusals):
    """Blank keeps the name, so the field shows it, not the auto name's hint."""
    panel = env.panel(num_steps=2, curr_step=1)
    panel._protocol.modify_name(step_index=1, step_name='center')
    panel.ids['step_name_input'].text = ''

    panel.step_name_validation('')

    assert refusals == []
    assert panel._protocol.step_row(1)['Label'] == 'center'
    assert panel.ids['step_name_input'].text == 'center'


def test_a_rename_shows_the_label_the_protocol_kept(env, refusals):
    panel = env.panel(num_steps=2, curr_step=1)

    panel.ids['step_name_input'].text = 'my step!'  # what the person typed
    panel.step_name_validation('my step!')
    panel.update_step_ui_immediate()

    assert refusals == []
    assert panel._protocol.step_row(1)['Label'] == 'mystep'
    assert panel.ids['step_name_input'].text == 'mystep'


def test_update_with_a_name_of_nothing_to_keep_is_refused(env):
    """The name field reaches Update as typed; the protocol refuses it, not the panel."""
    panel = env.panel(num_steps=2, curr_step=1)
    before = panel._protocol.step_row(1)['Name']

    with pytest.raises(ProtocolError, match='at least one letter'):
        panel.modify_step_ex('BF', '!!!')

    assert panel._protocol.step_row(1)['Name'] == before


def test_update_with_a_blank_name_field_keeps_the_label(env):
    panel = env.panel(num_steps=2, curr_step=1)
    panel._protocol.modify_name(step_index=1, step_name='mine')

    panel.modify_step_ex('BF', '')

    assert panel._protocol.step_row(1)['Label'] == 'mine'


def test_an_edit_that_leaves_a_step_invalid_gets_no_popup_from_the_panel(
    env, monkeypatch, centre_posts
):
    """The API notices an invalid step; the panel composes nothing of its own."""
    import ui.notification_popup as popup

    composed = []
    monkeypatch.setattr(popup, 'show_notification_popup', lambda **kw: composed.append(kw))
    panel = env.panel(num_steps=0, curr_step=-1)
    # A step a run refuses: an exposure of none, as a hand-edited file can carry.
    _insert(
        panel._protocol,
        x=BASE_X_MM,
        objective=env.objective,
        channel_config={**LAYER_CONFIG, 'exposure_ms': 0.0},
        after_step_index=-1,
    )
    panel.curr_step = 0

    panel.insert_step_ex(after_current_step=True)

    assert [n.category for n in centre_posts] == ['Protocol'], 'the API noticed no invalid step'
    assert composed == []


def test_delete_removes_the_step_the_last_edit_selected(env):
    panel = env.panel(num_steps=5, curr_step=2)

    panel.delete_step()  # removes X=2; the pointer goes to X=1
    panel.delete_step()  # removes X=1; the pointer goes to X=0
    env.land(count=1)  # the first delete's move, to old index 1, completes now

    assert panel.curr_step == 0
    panel.delete_step()
    assert _xs(panel._protocol) == [3.0, 4.0], 'the delete removed a step the user did not pick'


def test_a_superseded_move_does_not_load_its_step_into_the_layer(env):
    panel = env.panel(num_steps=3, curr_step=2)

    panel.delete_step()  # move to index 1 (X=1) held
    panel.delete_step()  # move to index 0 (X=0) held
    env.land()

    assert env.loaded == [0.0]
    assert panel.curr_step == 0


def test_an_add_while_a_move_is_in_flight_keeps_the_added_step(env):
    panel = env.panel(num_steps=3, curr_step=0)

    panel.go_to_step(step_index=2)  # a click on X=2, held
    panel.insert_step_ex(after_current_step=True)  # the new step sits at index 1
    env.land(count=1)  # the click's move completes after the Add

    assert _xs(panel._protocol) == [0.0, 99.0, 1.0, 2.0]
    assert panel.curr_step == 1, 'the late click moved the pointer off the added step'


def test_a_move_for_a_replaced_protocol_does_not_land_on_the_new_one(env):
    panel = env.panel(num_steps=3, curr_step=0)
    replaced = panel._protocol

    panel.go_to_step(step_index=2)  # a click on the old protocol's X=2, held
    # Opened the same way, so its step list is at the same revision: only
    # being a different protocol tells the two apart. The Session's shown
    # protocol is replaced, as a New replaces it, and the panel draws it.
    replacement = env.protocol(3)
    assert replacement.step_list_revision == replaced.step_list_revision
    panel.new_protocol_ex()
    env.land(count=1)

    assert panel._protocol is replacement
    assert panel.curr_step == 0, 'a move sent for the old protocol moved the new one'


def test_a_move_the_list_did_not_change_under_still_lands(env):
    panel = env.panel(num_steps=3, curr_step=0)

    panel.go_to_step(step_index=2)
    assert panel.curr_step == 0, 'the pointer moves only once the stage has'
    env.land()

    assert panel.curr_step == 2
    assert env.loaded == [2.0]


@pytest.mark.parametrize(
    ('shown', 'selected_color'),
    [('BF', 'BF'), (LED0, LED0), (LED2, 'BF')],
)
def test_add_goes_to_the_new_step_of_the_channel_being_viewed(env, shown, selected_color):
    """Adding BF and LED0 while viewing BF stays on BF; nothing on screen changes.

    Going to the last channel added lit LED 0 and moved to its focus on the
    bench (LS850T, 2026-10-02). A viewed channel that acquires nothing gets
    the first step added.
    """
    env.session.set_channel_settings(LED0, acquire=AcquireMode.IMAGE)
    env.session.show_channel(shown)
    panel = env.panel(num_steps=2, curr_step=0)

    panel.insert_step_ex(after_current_step=True)

    assert list(panel._protocol.steps()['channel']) == ['BF', 'BF', LED0, 'BF']
    assert panel.curr_step in (1, 2)
    assert panel._protocol.step_row(panel.curr_step)['channel'] == selected_color
