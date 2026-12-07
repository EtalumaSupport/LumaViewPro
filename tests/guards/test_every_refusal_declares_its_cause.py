# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every refusal declares whether retrying it can help, and a reason no cause answers is never built.

A REST server answers a refusal 422 when the request as sent cannot succeed
on this scope and 409 when the scope's state refused it, and a polling
client retries only the second. Nothing on a refusal said which, so a
server would have decided per exception, and a client retrying on a 409
would retry a bad argument for ever. Each type now maps every reason it
carries to its cause in ``causes``, checked where the type is defined
(``tests/guards/test_a_reason_means_one_thing.py``), and refuses to be
built with a reason its table lacks.

The tables are held to the raise sites both ways: for
``ProtocolRunRefusedError`` by ``test_every_runner_refusal_reason_is_covered``
(``tests/test_run_refusal_contract.py``), for the other two mixed types here.
``HardwareCommandRefusedError``'s reasons arrive from four modules and a
driver, so a reason handed on from a part or from the stage's interlock is
resolved to the set its source declares: a part's own, and for an
interlock the refusal before motion its ``REFUSED_BEFORE_MOTION`` names.
The drivers' interlock literals are held to the interlocks' one list
(``INTERLOCK_TITLES``), whose keys the driver's fault carries.

Every outcome class, of every kind, is also held one way, at its literal
reasons: a reason written at a construction site, or as a constructor's
default, is one its class declares.
"""

import ast
import importlib
import inspect
from types import MappingProxyType

import pytest

from _lumascope.lib.stage_interlock import INTERLOCK_TITLES
from _lumascope.modules.exceptions import (
    INTERLOCK_REASONS,
    AlreadyStartedError,
    BlockingCallRefusedError,
    CameraDriverRepairRefusedError,
    ConfigurationDefectError,
    ControlSessionRefusedError,
    HardwareCommandRefusedError,
    InputFramesUnusableError,
    PathRefusedError,
    MissingPart,
    PostProcessingOperation,
    PostProcessingRefusedError,
    ProtocolRunRefusedError,
    Quiet,
    Refusal,
    RefusalCause,
)
from _lumascope.modules.scope_parts import MISSING_PART_REASONS, Part
from _lumascope.modules.axes import StageAxis
from tests import ast_seams
from tests.guards.test_every_refusal_states_its_reason import (
    _base_name,
    _classes,
    _outcome_classes,
)
from tests.case_walk import failing_cases


def _types_mixing_in(mixin):
    """Every production class below ``mixin``, imported, by the AST walk the reason guard uses."""
    classes = _classes()
    names = {mixin.__name__}
    grew = True
    while grew:
        grew = False
        for name, (_, node) in classes.items():
            if name not in names and any(_base_name(b) in names for b in node.bases):
                names.add(name)
                grew = True
    names.discard(mixin.__name__)
    found = {}
    for name in names:
        rel = classes[name][0]
        module = importlib.import_module(ast_seams.module_name(rel))
        found[name] = getattr(module, name)
    return found


# How to build each type whose reasons differ in cause with a given reason.
_FACTORIES = {
    'AlreadyStartedError': lambda reason: AlreadyStartedError(reason, 'm'),
    'CameraDriverRepairRefusedError': CameraDriverRepairRefusedError,
    'ControlSessionRefusedError': ControlSessionRefusedError,
    'PathRefusedError': lambda reason: PathRefusedError(reason, 'n', 'm'),
    'ProtocolRunRefusedError': lambda reason: ProtocolRunRefusedError(reason, 'm'),
    'HardwareCommandRefusedError': lambda reason: HardwareCommandRefusedError(reason, 'member'),
    'BlockingCallRefusedError': lambda reason: BlockingCallRefusedError(reason, 'member'),
    'PostProcessingRefusedError': lambda reason: PostProcessingRefusedError(
        operation=PostProcessingOperation.STITCH, reason=reason, message='m'
    ),
}


def test_the_walk_finds_both_kinds():
    # The instrument on known positives: one refusal of one reason, one
    # built through a factory, and the quiet type.
    refusals = _types_mixing_in(Refusal)
    for name in ('StepNotFoundError', 'ProtocolScheduleRefusedError', *_FACTORIES):
        assert name in refusals, name
    assert 'OperationWaitExpiredError' in _types_mixing_in(Quiet)


def test_a_refusal_is_not_built_with_a_reason_it_declares_no_cause_for():
    def check(name):
        with pytest.raises(TypeError, match="declares no reason 'no_such_reason'"):
            _FACTORIES[name]('no_such_reason')

    failed = failing_cases(sorted(_FACTORIES), check)
    assert not failed, failed


def test_a_mixed_types_cause_follows_its_reason():
    assert HardwareCommandRefusedError('exclusive_activity_running', 'm').cause == (
        RefusalCause.STATE
    )
    absent = HardwareCommandRefusedError(
        'axis_absent', 'm', missing=MissingPart(Part.AXIS, axis=StageAxis.X)
    )
    assert absent.cause == RefusalCause.REQUEST
    assert PathRefusedError('capture_location_unusable', 'n', 'm').cause == (RefusalCause.STATE)
    assert PathRefusedError('outside_live_folder', 'n', 'm').cause == (RefusalCause.REQUEST)


def _missing_part_reasons():
    return MISSING_PART_REASONS


class _RaisedReasons(ast.NodeVisitor):
    """The reasons a module builds ``type_name`` with, a handed-on reason resolved to its source's set.

    A reason is the ``reason`` keyword or the first argument. A name's
    ``.reason`` resolves to the missing parts' reasons when the call passes
    ``missing=``. When the name is bound to a ``MotionInterlockError`` (an
    ``except ... as`` or an annotated parameter), its ``.reason`` resolves to
    the interlocks' own list, and ``REFUSED_BEFORE_MOTION[name.reason]`` to
    ``INTERLOCK_REASONS``. Anything else is unread, and fails the census.
    """

    def __init__(self, rel, type_name, raised, unread):
        self.rel = rel
        self.type_name = type_name
        self.raised = raised
        self.unread = unread
        self.interlocks = [set()]

    def _visit_def(self, node):
        args = node.args
        bound = {
            a.arg
            for a in args.posonlyargs + args.args + args.kwonlyargs
            if a.annotation is not None and _base_name(a.annotation) == 'MotionInterlockError'
        }
        self.interlocks.append(bound)
        self.generic_visit(node)
        self.interlocks.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _visit_def

    def visit_ExceptHandler(self, node):
        if node.name and node.type is not None and _base_name(node.type) == 'MotionInterlockError':
            self.interlocks[-1].add(node.name)
            self.generic_visit(node)
            self.interlocks[-1].discard(node.name)
        else:
            self.generic_visit(node)

    def visit_Call(self, node):
        callee = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
        if callee == self.type_name:
            reason = next((kw.value for kw in node.keywords if kw.arg == 'reason'), None)
            if reason is None and node.args:
                reason = node.args[0]
            self._resolve(node, reason)
        self.generic_visit(node)

    def _resolve(self, node, reason):
        if isinstance(reason, ast.Constant) and isinstance(reason.value, str):
            self.raised.add(reason.value)
            return
        handed_on = (
            isinstance(reason, ast.Attribute)
            and reason.attr == 'reason'
            and isinstance(reason.value, ast.Name)
        )
        before_motion = (
            isinstance(reason, ast.Subscript)
            and _base_name(reason.value) == 'REFUSED_BEFORE_MOTION'
            and isinstance(reason.slice, ast.Attribute)
            and reason.slice.attr == 'reason'
            and isinstance(reason.slice.value, ast.Name)
            and reason.slice.value.id in self.interlocks[-1]
        )
        if handed_on and any(kw.arg == 'missing' for kw in node.keywords):
            self.raised.update(_missing_part_reasons())
        elif handed_on and reason.value.id in self.interlocks[-1]:
            self.raised.update(INTERLOCK_TITLES)
        elif before_motion:
            self.raised.update(INTERLOCK_REASONS)
        else:
            text = ast.unparse(reason) if reason is not None else '(none)'
            self.unread.append(f'{self.rel}:{node.lineno} reason={text}')


def _raised(type_name):
    raised, unread = set(), []
    for rel, tree in ast_seams.iter_package_modules(('src/_lumascope/modules',)):
        _RaisedReasons(rel, type_name, raised, unread).visit(tree)
    return raised, unread


@pytest.mark.parametrize('cls', [PathRefusedError, HardwareCommandRefusedError])
def test_the_raise_sites_and_the_table_agree(cls):
    raised, unread = _raised(cls.__name__)
    assert raised, f'found no {cls.__name__} raise sites; the census is broken'
    assert unread == [], (
        f'{cls.__name__} reasons this census cannot read: {unread}. Pass the reason as a '
        "literal, a part's (missing=part), or a MotionInterlockError's."
    )
    assert raised - set(cls.causes) == set(), 'raised with no cause declared'
    assert set(cls.causes) - raised == set(), 'declared, and nothing raises it'


def test_the_drivers_interlock_reasons_are_the_tables():
    raised, unread = set(), []
    for rel, tree in ast_seams.iter_package_modules(('src/_lumascope/drivers',)):
        _RaisedReasons(rel, 'MotionInterlockError', raised, unread).visit(tree)
    assert unread == [], unread
    assert raised == set(INTERLOCK_TITLES)
    assert set(HardwareCommandRefusedError.causes) >= INTERLOCK_REASONS


# -- Every literal reason an outcome is built with is one its class declares.
#
# An outcome built with a reason its class does not declare fails where it is
# built, as a TypeError naming the reason, in place of the outcome: the
# caller meets a crash where a refusal or a fault was meant. A raise no test
# reaches carries it unseen, as ``ConfigurationDefectError('record_schemas_differ')``
# did. Every construction site of every outcome class is read here, the
# reason found where the class's own constructor takes it (a message first,
# the reason second, is read so), and every literal reason, a choice between
# two literals and a constructor's default reason among them, is held to the
# class's ``causes``. A reason handed on from another outcome or a table is
# not a literal and is not read here; the raise checks it where it is built.


def _outcomes_by_name():
    """Every outcome class in production code, imported, by name."""
    found = {}
    for name, (rel, _) in _outcome_classes().items():
        found[name] = getattr(importlib.import_module(ast_seams.module_name(rel)), name)
    return found


def _construction_modules():
    """Every module that can build an outcome: the package, the GUI and the entry script."""
    yield from ast_seams.iter_package_modules(('src/_lumascope', 'ui'))
    yield 'lumaviewpro.py', ast_seams.parse_module('lumaviewpro.py')


def _literal_reasons(node):
    """The strings a reason expression can be when every branch is a literal, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.IfExp):
        body, orelse = _literal_reasons(node.body), _literal_reasons(node.orelse)
        if body is not None and orelse is not None:
            return body | orelse
    return None


def _reason_argument(call, parameters):
    """The expression ``call`` hands its outcome as the reason, where the constructor takes it."""
    for keyword in call.keywords:
        if keyword.arg == 'reason':
            return keyword.value
    positional = [
        p.name
        for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if 'reason' not in positional:
        return None
    index = positional.index('reason')
    if len(call.args) <= index or any(isinstance(a, ast.Starred) for a in call.args[: index + 1]):
        return None
    return call.args[index]


def _undeclared_literal_reasons(modules, outcomes):
    """``(offenders, read)``: each literal reason no class declares, and how many sites were read."""
    parameters = {
        name: list(inspect.signature(cls.__init__).parameters.values())[1:]
        for name, cls in outcomes.items()
    }
    offenders, read = [], 0
    for name, params in sorted(parameters.items()):
        for p in params:
            if (
                p.name == 'reason'
                and isinstance(p.default, str)
                and p.default not in outcomes[name].causes
            ):
                offenders.append(f'{name}.__init__ default reason {p.default!r}')
    for rel, tree in modules:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
            if name not in outcomes:
                continue
            reasons = _literal_reasons(_reason_argument(node, parameters[name]))
            if reasons is None:
                continue
            read += 1
            for reason in sorted(reasons - set(outcomes[name].causes)):
                offenders.append(f'{rel}:{node.lineno} {name}({reason!r})')
    return offenders, read


def test_every_literal_reason_an_outcome_is_built_with_is_declared():
    offenders, read = _undeclared_literal_reasons(_construction_modules(), _outcomes_by_name())
    assert read, 'read no literal reason at any construction site; the census is broken'
    assert offenders == [], (
        'built with a reason its class does not declare, which raises TypeError where the '
        f"outcome is built: declare it in the class's causes, or name a declared one: {offenders}"
    )


def test_the_literal_reason_census_reads_where_each_constructor_takes_it():
    # The instrument on known positives: a reason first, a message first and
    # the reason second, a choice between two literals, a keyword, a reason
    # handed on (not read), and a class whose default reason it does not declare.
    class _DefaultsUndeclared:
        causes = MappingProxyType({'declared': None})

        def __init__(self, message, reason='undeclared_default'):
            pass

    planted = ast.parse(
        "ConfigurationDefectError('no_such_reason', 'message')\n"
        "InputFramesUnusableError('a message, not a reason', 'image_unreadable')\n"
        "InputFramesUnusableError('m', 'no_such_second' if flag else 'image_unreadable')\n"
        "InputFramesUnusableError(message='m', reason='no_such_keyword')\n"
        "InputFramesUnusableError('m', other.reason)\n"
        "_DefaultsUndeclared('m')\n"
    )
    outcomes = {
        'ConfigurationDefectError': ConfigurationDefectError,
        'InputFramesUnusableError': InputFramesUnusableError,
        '_DefaultsUndeclared': _DefaultsUndeclared,
    }

    offenders, read = _undeclared_literal_reasons([('planted.py', planted)], outcomes)

    assert offenders == [
        "_DefaultsUndeclared.__init__ default reason 'undeclared_default'",
        "planted.py:1 ConfigurationDefectError('no_such_reason')",
        "planted.py:3 InputFramesUnusableError('no_such_second')",
        "planted.py:4 InputFramesUnusableError('no_such_keyword')",
    ]
    assert read == 4
