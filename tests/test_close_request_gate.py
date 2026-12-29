# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window's close: the GUI asks and shows; the Session closes.

The window's X asks, naming what ``session.live_work`` lists, and then
sends ``session.shutdown`` through the session's request door
(``start_request``), so the Kivy thread keeps drawing the progress and
the Discard button stays live; the app stops when the close's request
has settled. The GUI does not stop a run or a recording, wait for
one, or decide what is still draining: the Session's close does each, the
same for every host. Four structural invariants hold it there:

1. The close handler refuses re-entry while a close is in flight. A Kivy
   Popup is modal only for in-canvas touch; ``on_request_close`` is an
   OS-level window event and fires again on a second X.
2. The progress watch is an interval that stops itself by returning
   False, once the close's request has settled.
3. The close runs ``shutdown`` as the window's request, not on the Kivy
   thread.
4. Nothing in the GUI's close stops or waits for a run or recording, or
   reads the drains beneath the Session.

Scanned rather than executed: ``lumaviewpro.py`` builds a Kivy widget
tree at import, which ``test_lumaviewpro_app_smoke`` records as
deliberately out of reach for the suite. The invariants above are
structural, so the structure is what gets parsed.
"""

import ast
import os

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ENTRY_POINT = os.path.join(_REPO_ROOT, 'lumaviewpro.py')
_APP_CLASS = 'LumaViewProApp'
_CLOSE_ATTR = '_close'


def _module_tree():
    with open(_ENTRY_POINT, encoding='utf-8') as handle:
        return ast.parse(handle.read(), filename=_ENTRY_POINT)


def _app_class(tree):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == _APP_CLASS:
            return node
    pytest.fail(f'{_APP_CLASS} not found in lumaviewpro.py (precondition)')


def _method(class_node, name):
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    pytest.fail(f'{_APP_CLASS}.{name} not found (precondition)')


def _interval_callback(method_node):
    """The function handed to ``schedule_ui_interval`` inside ``method_node``."""
    scheduled = None
    for node in ast.walk(method_node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == 'schedule_ui_interval'
            and node.args
            and isinstance(node.args[0], ast.Name)
        ):
            scheduled = node.args[0].id
    if scheduled is None:
        pytest.fail(
            f'{method_node.name} no longer schedules a named interval callback (precondition)'
        )
    for node in ast.walk(method_node):
        if isinstance(node, ast.FunctionDef) and node.name == scheduled:
            return node
    pytest.fail(f'the scheduled callback {scheduled!r} is not defined in {method_node.name}')


def _attrs(node):
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def test_the_close_watch_stops_itself():
    """The interval callback returns False on its terminal path.

    Without it the event repeats forever, calling stop() on every tick.
    """
    watch = _interval_callback(_method(_app_class(_module_tree()), '_run_the_close'))

    returns_false = [
        node
        for node in ast.walk(watch)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
    ]

    assert returns_false, (
        f'{watch.name} must return False on the tick that finds the close ended, so '
        'the Kivy interval stops itself.'
    )


def test_the_close_watch_stops_the_app_when_the_popups_dismiss_raises(centre_posts):
    """Once the close's request has settled, the app stops whatever the dismiss does.

    The watch is scheduled through ``schedule_ui_interval``, where a tick
    that raised runs again: a dismiss that raised would repeat every 0.2 s
    with the close done and the app never stopped. The real ``_watch`` body
    runs here, compiled out of ``_run_the_close`` with the names it closes
    over supplied.
    """
    import types

    from _lumascope.modules.gui_request import run_unasked

    watch = _interval_callback(_method(_app_class(_module_tree()), '_run_the_close'))
    stopped = []

    def _dismiss():
        raise RuntimeError('the popup is already gone')

    # a stand-in by design: the app and its popup are the watch's
    # collaborators, and lumaviewpro.py builds a widget tree at import
    namespace = {
        'self': types.SimpleNamespace(
            _close=types.SimpleNamespace(done=lambda: True),
            stop=lambda: stopped.append(True),
        ),
        'popup': types.SimpleNamespace(dismiss=_dismiss),
        'run_unasked': run_unasked,
    }
    exec(compile(ast.Module(body=[watch], type_ignores=[]), _ENTRY_POINT, 'exec'), namespace)

    answered = namespace[watch.name](0.2)

    assert stopped == [True]
    assert answered is False
    assert [post.category for post in centre_posts] == ['UI:CLOSE_POPUP_DISMISS']


def test_close_request_refuses_re_entry_while_a_close_is_in_flight():
    """on_request_close and the close itself consult the in-flight close.

    A second X while the progress popup is up otherwise starts a second
    close and a second popup.
    """
    class_node = _app_class(_module_tree())
    for name in ('on_request_close', '_close_the_session'):
        assert _CLOSE_ATTR in _attrs(_method(class_node, name)), (
            f'{name} must consult self.{_CLOSE_ATTR} and refuse to start a second '
            'close while one is in flight.'
        )


def test_the_close_attribute_has_a_class_level_default():
    """The guard reads the attribute before any close has set it."""
    class_node = _app_class(_module_tree())

    declared = [
        target.id
        for node in class_node.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id == _CLOSE_ATTR
    ]

    assert declared, f'{_APP_CLASS} must declare {_CLOSE_ATTR} at class level.'


def test_the_window_close_runs_the_sessions_close_as_its_request():
    """The close is sent through the session's request door, so the progress can draw.

    ``_run_the_close`` is every close's: the window's, and one that landed
    during bring-up, handed the session when bring-up brings it up. Its
    request runs ``rest.end_session`` off the Kivy thread, after the
    person's earlier requests.
    """
    close = _method(_app_class(_module_tree()), '_run_the_close')

    requests = [
        node
        for node in ast.walk(close)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'start_request'
    ]
    sent = [_called(arg) for call in requests for arg in call.args]

    assert sent == [['self.rest.end_session']], (
        f'_run_the_close must send one request running rest.end_session: {sent}'
    )
    assert 'shutdown' in _attrs(_method(_app_class(_module_tree()), '_shut_the_session_down'))


def _called(method_node) -> list[str]:
    """Each call's callee, in source order."""
    calls = sorted(
        (node for node in ast.walk(method_node) if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    return [ast.unparse(node.func) for node in calls]


def test_every_close_ends_the_session_through_the_served_rest_server():
    """With REST served beside the GUI, the session closes inside the server's close.

    So its clients are answered and its stream carries the close; with no
    server serving, ``ServedBeside.end_session`` runs the GUI's shutdown
    itself. The window makes its one ``rest`` in build(), before any close,
    with its shutdown; the close thread and on_stop both end the session
    through it.
    """
    class_node = _app_class(_module_tree())
    built = [
        ast.unparse(node)
        for node in ast.walk(_method(class_node, 'build'))
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'self.rest'
    ]

    assert built == ['self.rest = ServedBeside(self._shut_the_session_down)'], built
    assert 'self.rest.end_session' in _called(_method(class_node, 'on_stop'))
    assert 'self._shut_the_session_down' not in _called(_method(class_node, 'on_stop'))


def test_the_close_refuses_rest_calls_before_it_takes_control_back():
    """A client's take_control landing after the take-back would hold the scope
    against the close, and refuse the close popup's Discard; the server stops
    admitting calls first."""
    calls = _called(_method(_app_class(_module_tree()), '_prepare_the_close'))

    refused = calls.index('self.rest.refuse_calls')
    taken_back = next(i for i, c in enumerate(calls) if c == 'run_unasked')
    assert refused < taken_back, calls


def test_the_close_asks_from_the_sessions_live_work_and_discards_through_it():
    """What the close names, and its one escape, are the Session's."""
    class_node = _app_class(_module_tree())

    assert 'live_work' in _attrs(_method(class_node, 'on_request_close'))
    reads = _attrs(_method(class_node, '_close_the_session'))
    assert {'live_work', 'discard_pending_video'} <= reads, (
        "the close must show the session's live_work and discard through discard_pending_video"
    )


def test_the_gui_neither_ends_nor_waits_for_a_run_or_recording_at_close():
    """The Session's close stops and waits; a second copy here drifts from it."""
    class_node = _app_class(_module_tree())
    decided_here = {
        'force_reset',
        'cancel_all_protocols',
        'wait_for_run_idle',
        'is_recording',
        'is_busy',
        'video_drain_busy',
        'sequenced_capture_runner',
        '_sequenced_capture_runner',
    }
    for name in ('on_request_close', '_close_the_session', '_prepare_the_close', 'on_stop'):
        found = _attrs(_method(class_node, name)) & decided_here
        assert not found, f'{name} still decides the close itself: {sorted(found)}'
    stops = [
        node
        for node in ast.walk(class_node)
        if isinstance(node, ast.Attribute)
        and node.attr == 'stop'
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == 'manual_recording'
    ]
    assert not stops, "the GUI stops the recording itself; the Session's close does"


def test_the_apps_stop_ends_the_loop_and_leaves_on_stop_to_run():
    """Every exit runs on_stop once.

    Kivy's App.stop() dispatches on_stop and then run() dispatches it again
    when the loop returns, so an exit made from inside the loop (Confirm
    Exit, the drain close, quit and repair) cancelled, saved and tore down
    twice, the second save after the scope was disconnected. The app's
    stop() only ends the loop, and run() is the one dispatcher.
    """
    stop = _method(_app_class(_module_tree()), 'stop')

    calls = [
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
        for node in ast.walk(stop)
        if isinstance(node, ast.Call)
    ]

    assert 'stopTouchApp' in calls, f'{_APP_CLASS}.stop must end the event loop: {calls}'
    assert not {'dispatch', '_stop', 'stop', 'on_stop'} & set(calls), (
        f'{_APP_CLASS}.stop must not dispatch on_stop itself (it calls {calls}); '
        'run() dispatches it when the loop returns, and a second dispatch repeats '
        'the whole shutdown.'
    )


def test_the_close_stops_the_window_listening_before_the_scope_goes():
    """The window's listeners and position redraws end in _prepare_the_close,
    on the Kivy thread before the session's close, not in on_stop: a crash
    skips on_stop, and a redraw that runs while the scope is torn down reads
    a scope that is going (the LS850T close crash, 2026-10-15)."""
    class_node = _app_class(_module_tree())
    prepare = _method(class_node, '_prepare_the_close')
    calls = [node for node in ast.walk(prepare) if isinstance(node, ast.Call)]
    called = {ast.unparse(node.func) for node in calls}
    cancelled = {
        ast.unparse(node.func.value)
        for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'cancel'
    }
    # The handle each position redraw's schedule was stored in by the fit.
    scheduled_into = {
        ast.unparse(node.value.args[0]): ast.unparse(node.targets[0])
        for node in ast.walk(_method(class_node, '_fit'))
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == 'schedule_ui_interval'
    }

    assert 'ctx.ui_listener_bridge.unregister_all' in called
    redraws = ('ctx.stage.draw_labware', 'ctx.motion_settings.update_xy_stage_control_gui')
    assert {scheduled_into.get(redraw) for redraw in redraws} <= cancelled, (
        scheduled_into,
        cancelled,
    )

    def listener_handed_to(method, member):
        handed = [
            ast.unparse(node.args[0])
            for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == member
            and node.args
        ]
        assert len(handed) == 1, f'{method.name} calls {member} {len(handed)} times'
        return handed[0]

    assert listener_handed_to(prepare, 'remove_status_listener') == listener_handed_to(
        _method(class_node, '_fit'), 'add_status_listener'
    ), 'the close removes a different run-state listener from the one the window added'


class _CloseRequests:
    """The real close-request methods, compiled out of the file, over a window that keeps its popups.

    ``up`` is the popups on screen; ``work`` is what the session is still
    doing; ``closes`` counts the closes begun. Posts are held until
    ``draw``, as Kivy holds them to the next frame.
    """

    def __init__(self):
        import types

        self.up, self.work, self.closes, self._posted = [], [], 0, []
        fitted = object()
        panel = types.SimpleNamespace(
            commit_typed_edits=lambda: True, unsaved_changes_text=lambda: None
        )
        # a stand-in by design: the window, its context, its popups and the
        # Kivy Clock are the handler's collaborators, and lumaviewpro.py
        # builds a widget tree at import
        namespace = {
            '_Phase': types.SimpleNamespace(FITTED=fitted),
            'logger': types.SimpleNamespace(info=lambda *a, **k: None),
            'gui_logger': types.SimpleNamespace(window_event=lambda *a, **k: None),
            'ctx': types.SimpleNamespace(
                session=types.SimpleNamespace(
                    live_work=types.SimpleNamespace(work=self.work),
                    controls_lock=types.SimpleNamespace(named=None),
                ),
                motion_settings=types.SimpleNamespace(ids={'protocol_settings_id': panel}),
            ),
            'Clock': types.SimpleNamespace(schedule_once=self._posted.append),
            'show_confirmation_popup': self._show,
        }
        class_node = _app_class(_module_tree())
        methods = ('on_request_close', '_take_the_exit_question_down')
        body = [_method(class_node, name) for name in methods]
        exec(compile(ast.Module(body=body, type_ignores=[]), _ENTRY_POINT, 'exec'), namespace)

        def _close_the_session(_window, _session):
            self.closes += 1

        self._window = type(
            'Window',
            (),
            {
                **{name: namespace[name] for name in methods},
                '_close_the_session': _close_the_session,
                '_phase': fitted,
                '_close': None,
                '_exit_question': None,
            },
        )()

    def _show(self, *, title, **_question):
        import types

        popup = types.SimpleNamespace(title=title)
        popup.dismiss = lambda: popup in self.up and self.up.remove(popup)
        self.up.append(popup)
        return popup

    def press_x(self):
        assert self._window.on_request_close() is True

    def draw(self):
        while self._posted:
            self._posted.pop(0)(0)

    def titles(self):
        return [popup.title for popup in self.up]


def test_two_close_requests_leave_one_question_up():
    """Two X presses (or Alt-F4 twice) with work live leave one Confirm Exit, before it draws and after.

    A stacked second question needs two Cancels. A Cancel leaves the next
    close request to ask again.
    """
    import types

    window = _CloseRequests()
    window.work.append(types.SimpleNamespace(kind='run', text='a protocol run'))

    window.press_x()
    window.press_x()
    window.draw()
    assert window.titles() == ['Confirm Exit']

    window.press_x()
    window.draw()
    assert window.titles() == ['Confirm Exit']

    window.up[0].dismiss()
    window.press_x()
    window.draw()
    assert window.titles() == ['Confirm Exit']
    assert window.closes == 0


def test_a_close_request_closes_once_the_work_its_question_named_has_ended():
    """A question still up does not leave the window's X dead.

    Homing asked the question and has ended: the next X closes the window,
    the old question gone.
    """
    import types

    window = _CloseRequests()
    window.work.append(types.SimpleNamespace(kind='home', text='Homing'))
    window.press_x()
    window.draw()
    assert window.titles() == ['Confirm Exit']

    window.work.clear()
    window.press_x()
    window.draw()
    assert window.closes == 1
    assert window.titles() == []
