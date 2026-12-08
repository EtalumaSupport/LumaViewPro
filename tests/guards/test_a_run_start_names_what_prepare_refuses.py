# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A run start publishes what it can be refused for, and nothing it cannot.

A REST integrator codes a run start's error branches from its published
list. The starts quoted no reason, so each was published with all of
``ProtocolRunRefusedError``'s, a third of which belong to building or
editing a protocol and can never answer a scan. What ``prepare`` refuses a
run for is named once beside it, ``RUN_REFUSAL_REASONS`` for every run,
``COMPOSITE_REFUSAL_REASONS`` for a composite besides and
``FIND_FOCUS_REFUSAL_REASONS`` for a Find focus besides, and this holds:

1. **The tuples are the code.** The reasons built by ``prepare`` and every
   function it reaches, read as the refusal census reads them
   (``tests/run_refusal_census.py``), are the three tuples; the
   composite's are those built under ``prepare``'s composite branch, the
   Find focus's those under its ``from_the_floor`` branch.
2. **A start publishes them.** Each start and its waiting form publish the
   run's reasons, a composite's its three besides, an autofocus's the Find
   focus's besides, and beyond them only a
   reason the protocol's build can refuse (``ProtocolsAPI.create_protocol``),
   which a start that builds its own protocol names when its config can
   meet it; that it can is each such reason's own test.
3. **And what else ``prepare`` raises.** Each start publishes every other
   outcome ``prepare`` declares, but the ``ArgumentRefusedError`` of a
   ``return_to_position`` no start takes.
4. **A waiting form enters its start's doors**, so a held control session
   is published on it as on its start.

A static read: no session.
"""

from __future__ import annotations

import ast
import inspect

from _lumascope.modules.api_surface import admitted_by_of
from _lumascope.modules.exceptions import ProtocolRunRefusedError
from _lumascope.modules.protocol_runner import ProtocolRunner
from _lumascope.modules.sequenced_capture_runner import (
    COMPOSITE_REFUSAL_REASONS,
    FIND_FOCUS_REFUSAL_REASONS,
    RUN_REFUSAL_REASONS,
    SequencedCaptureRunner,
)
from _lumascope.rest import problems
from tests import ast_seams
from tests.ast_seams import MemberNames
from tests.guards.test_every_member_states_its_contract import _published
from tests.run_refusal_census import reasons_in

# A name a call is made on that stands for an instance of a known class.
_INSTANCES = {'protocol': 'Protocol', '_protocol': 'Protocol', 'protocols': 'ProtocolsAPI'}
_STARTS = MemberNames(
    'src/_lumascope/modules/protocol_runner.py',
    (
        'start_single_scan',
        'start_protocol',
        'start_autofocus',
        'start_autofocus_all_steps',
        'start_zstack',
        'start_composite',
    ),
)


class _Source:
    """Every function and method under ``modules/``, and the calls that reach one from another."""

    def __init__(self):
        self.functions: dict[tuple[str, str], ast.FunctionDef] = {}
        self.class_module: dict[str, str] = {}
        self.module_functions: dict[str, list[str]] = {}
        for rel, tree in ast_seams.iter_package_modules(('src/_lumascope/modules',)):
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    self.functions[(rel, node.name)] = node
                    self.module_functions.setdefault(node.name, []).append(rel)
                elif isinstance(node, ast.ClassDef):
                    self.class_module[node.name] = rel
                    for member in node.body:
                        if isinstance(member, ast.FunctionDef):
                            self.functions[(node.name, member.name)] = member

    def _callees(self, key: tuple[str, str]):
        owner = key[0]
        own_class = None if owner.endswith('.py') else owner
        module = owner if own_class is None else self.class_module[own_class]
        for node in ast.walk(self.functions[key]):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute):
                on = func.value
                if isinstance(on, ast.Name) and on.id in ('self', 'cls') and own_class:
                    yield own_class, func.attr
                elif isinstance(on, ast.Name) and on.id in self.class_module:
                    yield on.id, func.attr
                elif isinstance(on, ast.Name) and on.id in _INSTANCES:
                    yield _INSTANCES[on.id], func.attr
                elif isinstance(on, ast.Attribute) and on.attr in _INSTANCES:
                    yield _INSTANCES[on.attr], func.attr
            elif isinstance(func, ast.Name):
                if (module, func.id) in self.functions:
                    yield module, func.id
                elif len(self.module_functions.get(func.id, ())) == 1:
                    yield self.module_functions[func.id][0], func.id

    def reached(self, start: tuple[str, str]) -> set[tuple[str, str]]:
        """``start`` and every function its calls reach."""
        seen, todo = set(), [start]
        while todo:
            key = todo.pop()
            if key in seen or key not in self.functions:
                continue
            seen.add(key)
            todo.extend(self._callees(key))
        return seen

    def reasons(self, keys) -> tuple[set[str], list[str]]:
        """The refusal's reasons built in ``keys``: a crashed check's fault the census also reads is not one."""
        raised, unread = set(), []
        for key in keys:
            found, missed = reasons_in(f'{key[0]}.{key[1]}', self.functions[key])
            raised |= found & set(ProtocolRunRefusedError.causes)
            unread += missed
        return raised, unread


def _branches(prepare: ast.FunctionDef, on: str) -> list[ast.If]:
    """The ``if`` statements of ``prepare`` whose test names ``on``."""
    return [
        node
        for node in ast.walk(prepare)
        if isinstance(node, ast.If) and on in ast.unparse(node.test)
    ]


def _built_under(prepare: ast.FunctionDef, on: str) -> set[str]:
    built = set()
    for branch in _branches(prepare, on):
        built |= reasons_in('prepare', branch)[0]
    return built


def test_the_tuples_are_what_prepare_and_what_it_calls_raise():
    source = _Source()
    key = ('SequencedCaptureRunner', 'prepare')
    reached = source.reached(key)
    raised, unread = source.reasons(reached)
    assert unread == [], unread
    # The instrument on known positives: reasons built in a helper of the
    # runner's and in one of the protocols API's, reached by their calls.
    assert {'position_unknown', 'step_position_missing'} <= raised, sorted(raised)

    composite = _built_under(source.functions[key], 'SINGLE_COMPOSITE')
    find_focus = _built_under(source.functions[key], 'from_the_floor')
    assert composite == set(COMPOSITE_REFUSAL_REASONS), sorted(composite)
    assert find_focus == set(FIND_FOCUS_REFUSAL_REASONS), sorted(find_focus)
    every_run = raised - composite - find_focus
    assert every_run == set(RUN_REFUSAL_REASONS), (
        f'raised, not named: {sorted(every_run - set(RUN_REFUSAL_REASONS))}; '
        f'named, not raised: {sorted(set(RUN_REFUSAL_REASONS) - every_run)}'
    )


def _doc(member: str) -> str:
    return inspect.getdoc(getattr(ProtocolRunner, member)) or ''


def _waiting_form(start: str) -> str:
    return 'run_' + start.removeprefix('start_')


def test_a_start_and_its_waiting_form_publish_what_the_run_can_be_refused_for():
    source = _Source()
    built = source.reasons(source.reached(('ProtocolsAPI', 'create_protocol')))[0]
    wrong = []
    for start in sorted(_STARTS):
        besides = {
            'start_composite': COMPOSITE_REFUSAL_REASONS,
            'start_autofocus': FIND_FOCUS_REFUSAL_REASONS,
        }
        run = set(RUN_REFUSAL_REASONS) | set(besides.get(start, ()))
        for member in (start, _waiting_form(start)):
            published = _published(_doc(member)).get('ProtocolRunRefusedError', frozenset())
            if not run <= published or not published - run <= built:
                wrong.append(
                    f'{member}: lacks {sorted(run - published)}, '
                    f'names what no run or build refuses {sorted(published - run - built)}'
                )
    assert wrong == [], '\n'.join(wrong)


def test_a_start_publishes_every_other_outcome_prepare_declares():
    # A NaN return_to_position is refused by prepare; no start takes one.
    others = {
        name: reasons
        for name, reasons in _published(inspect.getdoc(SequencedCaptureRunner.prepare)).items()
        if name not in ('ProtocolRunRefusedError', 'ArgumentRefusedError')
    }
    lacking = []
    for start in sorted(_STARTS):
        for member in (start, _waiting_form(start)):
            function = getattr(ProtocolRunner, member)
            published = problems.declared(
                _doc(member),
                problems.outcome_classes(),
                admitted_by_of(function),
                on_the_wire=False,
            )
            said = {}
            for response in published.values():
                for name, reasons in response['x-outcomes'].items():
                    said.setdefault(name, set()).update(reasons)
            for name, reasons in others.items():
                if not reasons <= said.get(name, set()):
                    lacking.append(f'{member}: {name} {sorted(reasons - said.get(name, set()))}')
    assert lacking == [], '\n'.join(lacking)


def test_a_waiting_form_enters_its_starts_doors():
    differ = [
        start
        for start in sorted(_STARTS)
        if admitted_by_of(getattr(ProtocolRunner, _waiting_form(start)))
        != admitted_by_of(getattr(ProtocolRunner, start))
    ]
    assert differ == [], differ
    held = problems.declared(
        _doc('run_single_scan'),
        problems.outcome_classes(),
        admitted_by_of(ProtocolRunner.run_single_scan),
        on_the_wire=False,
    )
    assert held[409]['x-outcomes']['ControlSessionRefusedError'] == ['control_session_held']
