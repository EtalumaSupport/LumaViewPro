# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression: UI starters must commit running-state only between
prepare() and start(), inside the shared refusal boundary.

Contract
--------
SequencedCaptureRunner.run() is retired. Its replacement splits the
start sequence in two:

- prepare(**kwargs) performs every refusal gate (hardware disconnected,
  files still writing, empty or invalid protocol) and RAISES
  ProtocolRunRefusedError instead of returning False. It commits no
  runner state and touches no disk.
- start(plan) is the commitment point; it can only be reached with a
  plan a successful prepare() produced.

Run-state truth is the session claim, committed inside start() and
drawn by each window from what the session tells, so no starter may
write running-state (Event, mirror, motion lock) at all, and a run
button changes nothing ahead of the engine's answer: its redraw draws
what the engine then says. A starter hands its press to the boundary,
submit_reported -- the one place a refusal or a fault from
the API is reported -- and a Stop goes at the Stop's priority, ahead of
queued work.

Test approach
-------------
The windows' classes cannot be instantiated headlessly, so this locks
the call-site structure via AST/source order, in each window: every run
button of the Qt window is one class, ``qt/panels/run_button.py``'s
``RunButton``, so its press, its submit and its redraw stand for them all. The behavioral half of the contract (what prepare() raises and
what the getters answer) lives in
test_protocol_execution.py::TestRunReturnValueContract and
tests/test_run_refusal_contract.py.
"""

from __future__ import annotations

import ast
import pathlib
import re

from tests.ast_seams import REPO_ROOT, gui_files, gui_modules, tracked_files


# A control's one submit, where it marks its request in flight before
# handing the call to submit_reported. A press may reach the boundary
# through its control's own.
SUBMIT_HELPERS = (('qt/panels/run_button.py', 'RequestButton', 'send'),)
_SUBMITTERS = {'submit_reported'} | {name for _, _, name in SUBMIT_HELPERS}


def _method_node(source_file: pathlib.Path, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(source_file.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in ast.walk(node):
                if isinstance(child, ast.FunctionDef) and child.name == method_name:
                    return child
    raise AssertionError(f'{class_name}.{method_name} not found in {source_file}')


def test_the_qt_panels_start_runs_through_the_api():
    """The call the protocol panel hands its button is a member of
    ProtocolRunner, the one a script calls, and never the engine's own
    prepare-and-start."""
    method = _method_node(REPO_ROOT / 'qt/panels/protocol_runs.py', 'ProtocolRuns', '_start_call')
    runner = [
        ast.unparse(n.value)
        for n in ast.walk(method)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'runner'
    ]
    assert runner == ['self.session.protocol_runner'], runner
    members = {
        n.attr
        for n in ast.walk(method)
        if isinstance(n, ast.Attribute) and ast.unparse(n.value) == 'runner'
    }
    assert members == {'start_autofocus_all_steps', 'start_single_scan', 'start_protocol'}, (
        f'_start_call must start its runs through ProtocolRunner; it reads {sorted(members)}'
    )
    engine = [
        ast.unparse(n)
        for n in ast.walk(method)
        if isinstance(n, ast.Attribute) and n.attr in ('prepare', 'start', 'run')
    ]
    assert not engine, f"_start_call must not reach the engine's own start: {engine}"


def _windows(sites) -> dict[str, int]:
    """How many of ``sites`` (each led by its file) each window's folder holds."""
    held = [site[0].split('/')[0] for site in sites]
    return {folder: held.count(folder) for folder in ('qt',)}


def _is_a_stop(call: ast.AST) -> bool:
    """Whether ``call``, handed to a submitter, stops something running.

    A handle's or a recording's own ``stop``, or a lambda that calls one or
    a plugin run's ``stop_run``.
    """
    if isinstance(call, ast.Lambda):
        call = call.body.func if isinstance(call.body, ast.Call) else call.body
    return isinstance(call, ast.Attribute) and call.attr in ('stop', 'stop_run')


def test_every_stop_goes_ahead_of_queued_work():
    """A Stop is submitted at the Stop's priority.

    The pool runs one worker, so a Stop queued behind ordinary work would
    not arrive until that work finished -- which is the thing the person
    is trying to interrupt. Derived: every submitted call that tears a run
    or a recording down must say ahead_of_queue=True.
    """
    stops = []
    for rel, tree in gui_modules():
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, (ast.Name, ast.Attribute))
                and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr)
                in _SUBMITTERS
            ):
                continue
            if not any(_is_a_stop(arg) for arg in node.args):
                continue
            stop = next((kw.value for kw in node.keywords if kw.arg == 'ahead_of_queue'), None)
            stops.append((f'{rel}:{node.lineno}', ast.unparse(node), stop))

    held = _windows(stops)
    assert held['qt'] >= 3, f'derivation found too few Stops -- the AST shapes drifted: {held}'
    slow = [
        (where, src)
        for where, src, stop in stops
        if not (isinstance(stop, ast.Constant) and stop.value is True)
    ]
    assert not slow, (
        f'a Stop submitted without ahead_of_queue=True waits behind queued work: {slow}'
    )


# ---------------------------------------------------------------------------
# Retired-API sweep: no production call site of the old bool-returning
# run() remains anywhere under src/_lumascope/modules/ or in the GUI.
# ---------------------------------------------------------------------------

_RUN_CALL = re.compile(r'\.run\(')


def _balanced_block(src: str, open_paren_idx: int) -> str:
    depth = 0
    for j in range(open_paren_idx, len(src)):
        if src[j] == '(':
            depth += 1
        elif src[j] == ')':
            depth -= 1
            if depth == 0:
                return src[open_paren_idx : j + 1]
    raise AssertionError('unbalanced parens while extracting call block')


def test_no_retired_runner_run_call_sites_remain():
    """The retired API is identified by its own required kwargs: any
    .run( whose argument block carries run_mode= or protocol= is a
    sequenced-capture run() call (subprocess.run and thread run()
    calls carry neither)."""
    offenders = []
    for rel in [*tracked_files(('src/_lumascope/modules',)), *gui_files()]:
        src = (REPO_ROOT / rel).read_text()
        for m in _RUN_CALL.finditer(src):
            block = _balanced_block(src, m.end() - 1)
            if 'run_mode=' in block or 'protocol=' in block:
                offenders.append(f'{rel}: {block[:80]}')
    assert not offenders, (
        'Call sites of the retired SequencedCaptureRunner.run() remain; '
        'migrate them to prepare()/start():\n' + '\n'.join(offenders)
    )


# ---------------------------------------------------------------------------
# Teardown authority
# ---------------------------------------------------------------------------


def _ui_run_stops():
    """Every UI run teardown in the GUI, derived: each `run.stop` and any engine reset.

    A teardown is the Stop of the handle a button's own start returned
    (`run.stop`), or -- the shape this guard exists to keep out -- a
    `<something>runner.reset(...)` / `<something>engine.reset(...)` call
    that asks the engine directly. Derived rather than listed: a hand-kept
    roster of starters had already drifted once.

    Yields (file, source).
    """
    for rel, tree in gui_modules():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == 'stop':
                if isinstance(node.value, ast.Name) and node.value.id == 'run':
                    yield f'{rel}:{node.lineno}', ast.unparse(node)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'reset'
                and any(
                    word in ast.unparse(node.func.value).lower() for word in ('runner', 'engine')
                )
            ):
                yield f'{rel}:{node.lineno}', ast.unparse(node)


def test_every_ui_run_teardown_names_its_run():
    """A UI teardown is the Stop of the handle its own start returned.

    The defect this locks: a stale autofocus toggle reached reset() during
    someone else's scan and destroyed it, because nothing in the call said
    which run it meant. A handle's Stop names its run by construction, so
    every teardown in a window is a held handle's `.stop`, and none asks the
    engine to stop a run it names by passing it back in.
    """
    stops = list(_ui_run_stops())
    # The Qt window's run buttons are one class, so its one Stop is theirs all.
    held = _windows(stops)
    assert held['qt'] >= 1, f'derivation found too few teardowns -- the AST shapes drifted: {held}'
    by_the_engine = [(where, src) for where, src in stops if src != 'run.stop']
    assert not by_the_engine, (
        'a run teardown that asks the engine instead of stopping the handle '
        f'its own start returned: {by_the_engine}'
    )


def _teardown_iotasks():
    """Every IOTask in the GUI whose action is a bound `<runner>.reset`.

    Derived for the same reason as the list above: a hand-kept roster of
    "the tasks that can be refused" is one more mirror to forget.
    """
    for rel, tree in gui_modules():
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == 'IOTask'
            ):
                continue
            action = next((kw.value for kw in node.keywords if kw.arg == 'action'), None)
            if action is None and node.args:
                action = node.args[0]
            if action is None or 'reset' not in ast.unparse(action):
                continue
            yield f'{rel}:{node.lineno}', ast.unparse(action)


def test_a_refused_teardown_is_reported_once():
    """A refused teardown notifies once, not twice.

    reset() refuses a stop naming a run that is not the live one while
    another run is live. A Stop handed to the pool as a bare IOTask met the
    executor's generic failure popup as well as its own report -- two
    notifications for one event, the second titled from the action, which
    for a functools.partial is its repr, heap address included. Every Stop
    now goes through submit_reported, whose one reporter shows a refusal
    once; a teardown task built by hand is a second reporting path.
    """
    bare = list(_teardown_iotasks())
    assert not bare, (
        'a run teardown submitted as a bare IOTask bypasses the one reporter '
        f'submit_reported hands a refusal to: {bare}'
    )
