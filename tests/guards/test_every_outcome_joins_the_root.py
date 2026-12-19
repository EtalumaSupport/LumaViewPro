# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every exception the API raises is a LumascopeError, and says which kind it is.

A caller catching what the scope raises, in Python or behind a REST server,
needs one base to catch and one answer to "what is this": a refusal (declined;
nothing broke), a notice (information), a quiet outcome (recorded, never
shown) or a fault (something failed). The answer is the class's, read by the
one reporter (``notification_center.outcome_of``), so a class with no kind
reads as a fault by default and a class with two reads as whichever the
reporter asks about first.

The umbrellas (each class that names ``_Umbrella`` among its bases, such as
``ConfigError``) name a subject, not a kind: each child states its own.

Discovered, not listed: every class in ``src/_lumascope/lib/``,
``src/_lumascope/modules/``, ``src/_lumascope/drivers/`` and
``src/_lumascope/rest/`` whose bases reach a built-in exception. The
simulator walker's two (``ui/``) never reach an API caller and are not read, and neither does the
simulated boards' MicroPython side (``src/_lumascope/drivers/sim_wire/mp/``), which runs
in the board's own process and imports what only MicroPython has. One class
is named outside the root: the Python-floor refusal (``OUTSIDE_THE_ROOT``).
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import textwrap

import pytest

from _lumascope.lib.lumascope_error import Fault, LumascopeError
from _lumascope.modules.exceptions import (
    CaptureError,
    ConfigError,
    InstallationFileError,
    Notice,
    Quiet,
    Refusal,
    _Umbrella,
)
from tests.ast_seams import REPO_ROOT, MemberNames, module_name, tracked_files

KINDS = (Refusal, Notice, Quiet, Fault)
_BUILTIN_EXCEPTIONS = {
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
}

_MICROPYTHON_SIDE = REPO_ROOT / 'src/_lumascope/drivers/sim_wire/mp'
# lib holds the root and the outcomes raised before modules/ can load (the
# package's own import refuses a run whose packages are not as pinned).
LAYERS = (
    'src/_lumascope/lib',
    'src/_lumascope/modules',
    'src/_lumascope/drivers',
    'src/_lumascope/rest',
)
# The one exception the API raises outside the root: the Python-floor
# refusal is raised before the root's module can load (it imports StrEnum,
# which an older Python lacks), so it is a plain exception by construction
# (Eric, 2026-12-06).
OUTSIDE_THE_ROOT = {('_lumascope.lib.python_floor', 'PythonBelowFloorError')}


def _exception_classes():
    """(module name, class name) for every exception class the API's layers define."""
    found = []
    for layer in LAYERS:
        for path in [REPO_ROOT / rel for rel in tracked_files((layer,))]:
            if path.is_relative_to(_MICROPYTHON_SIDE):
                continue
            tree = ast.parse(path.read_text(encoding='utf-8'))
            classes = {
                node.name: [ast.unparse(base).split('.')[-1] for base in node.bases]
                for node in ast.walk(tree)
                if isinstance(node, ast.ClassDef)
            }
            module = module_name(path.relative_to(REPO_ROOT).as_posix())
            found.extend(
                (module, name)
                for name, bases in classes.items()
                if bases and (module, name) not in OUTSIDE_THE_ROOT
            )
    return found


def _resolved():
    classes = []
    for module, name in _exception_classes():
        cls = getattr(importlib.import_module(module), name, None)
        # The root, the kinds and the umbrella mixin; none is an outcome.
        if cls in KINDS or cls is _Umbrella or cls is LumascopeError:
            continue
        if isinstance(cls, type) and issubclass(cls, BaseException):
            classes.append(cls)
    return classes


EXCEPTION_CLASSES = _resolved()
UMBRELLAS = tuple(cls for cls in EXCEPTION_CLASSES if _Umbrella in cls.__bases__)


def test_the_discovery_finds_the_api_s_exceptions():
    assert len(EXCEPTION_CLASSES) >= 100, 'the AST walk drifted and found too few classes'
    names = {cls.__name__ for cls in EXCEPTION_CLASSES}
    # One from each layer the walk reads.
    assert {
        'HardwareError',
        'PackagesNotAsPinnedError',
        'ProtocolRunRefusedError',
        'ServerRefusedError',
    } <= names
    # The exemption names a class that exists, so a rename cannot leave it naming nothing.
    for module, name in OUTSIDE_THE_ROOT:
        assert isinstance(getattr(importlib.import_module(module), name, None), type)


def _named(classes):
    return [f'{cls.__module__}.{cls.__qualname__}' for cls in classes]


def test_every_exception_is_a_lumascope_error():
    outside = [cls for cls in EXCEPTION_CLASSES if not issubclass(cls, LumascopeError)]
    assert outside == [], (
        f'not LumascopeErrors, so a caller catching what the scope raises misses them: '
        f'{_named(outside)}'
    )


def test_every_exception_has_exactly_one_kind_or_is_an_umbrella():
    wrong = []
    for cls in EXCEPTION_CLASSES:
        kinds = [kind.__name__ for kind in KINDS if issubclass(cls, kind)]
        expected = 0 if cls in UMBRELLAS else 1
        if len(kinds) != expected:
            wrong.append(f'{cls.__module__}.{cls.__qualname__}: {kinds or "none"}')
    assert wrong == [], (
        'each must be exactly one of Refusal, Notice, Quiet or Fault, and an umbrella '
        f'none: {wrong}'
    )


def test_except_exception_still_catches_every_one():
    """Joining the root moves no class out of an existing ``except Exception``."""
    left = [cls for cls in EXCEPTION_CLASSES if not issubclass(cls, Exception)]
    assert left == [], f'every except Exception would stop catching these: {_named(left)}'


def test_no_exception_defines_new():
    """A ``__new__`` anywhere in a ``TimeoutError`` child's chain hands its
    arguments to ``OSError``, which reads two of them as an errno and its
    words: ``str()`` became ``[Errno Z] still_moving``. So kinds, umbrellas
    and outcomes construct in ``__init__`` only."""
    defining = [
        f'{cls.__module__}.{cls.__qualname__}'
        for cls in (*EXCEPTION_CLASSES, *KINDS, _Umbrella)
        if '__new__' in vars(cls)
    ]
    assert defining == [], f'construct in __init__, not __new__: {defining}'


def test_no_umbrella_can_be_raised():
    """A raise of the subject alone has no kind, no reason and no title to answer with."""
    assert {
        'ConfigError',
        'ProtocolError',
        'CaptureError',
        'AutofocusAborted',
        'MoveNotCompletedError',
        'HomingFailedError',
        'HardwareError',
    } <= {cls.__name__ for cls in UMBRELLAS}, 'the umbrella discovery drifted'
    constructed = []
    for umbrella in UMBRELLAS:
        # Refused before the umbrella reads its arguments, so any of the
        # right number will do, each passed as it is declared.
        required = [
            param
            for name, param in inspect.signature(umbrella.__init__).parameters.items()
            if name != 'self'
            and param.default is param.empty
            and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        ]
        positional = ['x' for param in required if param.kind != param.KEYWORD_ONLY]
        keyword = {param.name: 'x' for param in required if param.kind == param.KEYWORD_ONLY}
        try:
            umbrella(*positional, **keyword)
        except TypeError as refused:
            if 'never raised' in str(refused):
                continue
        constructed.append(umbrella.__name__)
    assert constructed == [], f'these umbrellas can be raised themselves: {constructed}'


def _constructions(names):
    """``path:line`` of every call in production code to a class in ``names``, by its name."""
    paths = [REPO_ROOT / 'lumaviewpro.py']
    for layer in (
        'src/_lumascope/modules',
        'src/_lumascope/drivers',
        'src/_lumascope/rest',
        'ui',
        'src/_lumascope/lib',
        'tools',
    ):
        paths.extend([REPO_ROOT / rel for rel in tracked_files((layer,))])
    found = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] in names:
                found.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}')
    return found


def test_no_production_code_builds_an_umbrella():
    """An umbrella refuses construction only on the path that runs it: a
    raise of ``HardwareError`` in a driver's failure branch would reach its
    caller as a ``TypeError``, past every ``except HardwareError`` -- the
    capability probe at bring-up among them. So the build fails on the line."""
    assert _constructions({cls.__name__ for cls in UMBRELLAS}) == []


def test_an_umbrella_s_children_are_still_caught_by_it():
    from _lumascope.modules.exceptions import CaptureFailedError, ConfigurationDefectError

    assert isinstance(ConfigurationDefectError('settings_not_prepared', 'x'), ConfigError)
    assert isinstance(CaptureFailedError('no_frame'), CaptureError)


def test_a_configuration_defect_outside_its_vocabulary_fails_where_it_is_raised():
    from _lumascope.modules.exceptions import ConfigurationDefectError

    with pytest.raises(TypeError, match='nope'):
        ConfigurationDefectError('nope', 'x')


def test_a_capture_failure_outside_its_vocabulary_fails_where_it_is_raised():
    from _lumascope.modules.exceptions import CaptureFailedError

    with pytest.raises(TypeError, match='nope'):
        CaptureFailedError('nope')


def test_a_defect_s_words_are_shown_only_where_they_are_written_for_the_person():
    from _lumascope.modules.exceptions import CaptureFailedError, ConfigurationDefectError
    from _lumascope.modules.notification_center import outcome_of

    assert outcome_of(ConfigurationDefectError('settings_not_prepared', 'x')).for_person is False
    assert outcome_of(ConfigurationDefectError('channels_unresolved', 'x')).for_person is True
    assert outcome_of(CaptureFailedError('no_frame')).for_person is True
    assert outcome_of(CaptureFailedError('unknown_save_encoding', encoding='x')).for_person is False


def test_no_kind_is_itself_an_exception():
    """A kind is a mixin on the root, so naming one never widens what ``except Exception`` catches."""
    for kind in (*KINDS, LumascopeError):
        assert not issubclass(kind, Exception), kind.__name__
        assert kind.__name__ not in _BUILTIN_EXCEPTIONS


def test_a_fault_s_words_reach_the_person_only_when_its_type_says_so():
    """Whose words a fault's are is its class's, not a list kept beside the reporter."""
    from _lumascope.drivers.exceptions import CameraReadFailedError, LedFirmwareWedgedError
    from _lumascope.modules.notification_center import outcome_of

    # Written for the person, and now shown as written: the file and what is
    # wrong with it, where a generic sentence stood before.
    installation = outcome_of(InstallationFileError('/x/objectives.json', 'is missing'))
    assert installation.kind == 'fault'
    assert installation.for_person is True

    wedged = LedFirmwareWedgedError('LED firmware wedged. Power-cycle the unit.')
    assert outcome_of(wedged).for_person is True
    # A driver fault carrying the SDK's text: the person reads its title.
    read = CameraReadFailedError('BlackLevel read failed: RuntimeException: node not readable')
    assert outcome_of(read).for_person is False
    # A Python error's words are a developer's: the person reads the generic sentence.
    assert outcome_of(RuntimeError('list index out of range')).for_person is False


# ---------------------------------------------------------------------------
# A title on the type, and a reason, on every one (W0 (d1), R1)
# ---------------------------------------------------------------------------

RAISABLE = tuple(
    cls for cls in EXCEPTION_CLASSES if issubclass(cls, LumascopeError) and cls not in UMBRELLAS
)


_OURS = tuple(layer.removeprefix('src/').replace('/', '.') + '.' for layer in LAYERS)


def _ours(cls):
    """The classes in ``cls``'s chain that this codebase defines."""
    return [k for k in cls.__mro__ if k.__module__.startswith(_OURS)]


def _init_sets_reason(cls):
    for k in _ours(cls):
        init = vars(k).get('__init__')
        if init is None:
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(
                    isinstance(t, ast.Attribute)
                    and t.attr == 'reason'
                    and ast.unparse(t.value) == 'self'
                    for t in targets
                ):
                    return True
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith('__init__')
                and (any(kw.arg == 'reason' for kw in node.keywords) or len(node.args) >= 2)
            ):
                return True
    return False


def test_every_raisable_outcome_has_a_title_on_its_type():
    """A title is the class's, or its table's by reason: never chosen where it is raised.

    The root's own ``title`` reads ``titles``; a class that reaches it with
    no ``titles`` has no title at all."""
    untitled = [
        cls
        for cls in RAISABLE
        if _owner(cls, 'title') in (None, LumascopeError) and getattr(cls, 'titles', None) is None
    ]
    assert untitled == [], (
        f'state a title in the class body, or titles keyed by reason: {_named(untitled)}'
    )


def test_a_class_with_several_reasons_sets_its_reason_where_it_is_built():
    """A class with one reason answers it; one with several cannot know which
    was meant, so the reason is set where the outcome is built, and the root
    refuses one the class does not declare (``_lumascope.lib.lumascope_error``)."""
    unset = [cls for cls in RAISABLE if len(cls.causes) > 1 and not _init_sets_reason(cls)]
    assert unset == [], f'set self.reason in __init__, or pass reason up: {_named(unset)}'


def _owner(cls, attr):
    """The class along ``cls``'s MRO whose own body declares ``attr``, or None."""
    return next((k for k in cls.__mro__ if attr in vars(k)), None)


def test_every_title_is_the_class_s_own():
    """A title a class only inherits passes the title guard above on its
    parent's value, so a class that lost its own declaration answered with
    its parent's heading and every guard stayed green. Each is declared in
    the class's own body, or read by the root from the class's ``titles``; a
    class that shares its parent's says so in one line (``title =
    Parent.title``). Its reasons are held the same way by
    ``test_every_refusal_states_its_reason.py``."""
    inherited = [
        f'{cls.__qualname__}.title <- {_owner(cls, "title").__qualname__}'
        for cls in RAISABLE
        if _owner(cls, 'title') not in (None, cls, LumascopeError)
    ]
    assert inherited == [], f'declare it in the class, or read it from its own table: {inherited}'


def test_no_outcome_sets_a_title_per_instance():
    """No outcome's constructor assigns ``self.title``, so a title cannot be chosen per raise.

    The root refuses the write on a class with ``titles``; on a class with a
    title in its body the write would land, so this is what holds it there."""
    per_instance = []

    def names_self_title(target):
        if isinstance(target, ast.Tuple):
            return any(names_self_title(element) for element in target.elts)
        return (
            isinstance(target, ast.Attribute)
            and target.attr == 'title'
            and ast.unparse(target.value) == 'self'
        )

    for cls in (*RAISABLE, *UMBRELLAS):
        init = vars(cls).get('__init__')
        if init is None:
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        for node in ast.walk(tree):
            # A tuple target too: ``self.title, message = ...``.
            sets_title = isinstance(node, ast.Assign) and any(
                names_self_title(t) for t in node.targets
            )
            if sets_title:
                per_instance.append(f'{cls.__qualname__}: {ast.unparse(node)}')
    assert per_instance == [], f'a title set per instance: {per_instance}'


def test_no_production_call_passes_a_title_to_an_outcome():
    names = {cls.__name__ for cls in (*RAISABLE, *UMBRELLAS)}
    passing = []
    for layer in ('src/_lumascope/modules', 'src/_lumascope/drivers', 'src/_lumascope/rest', 'ui'):
        for path in [REPO_ROOT / rel for rel in tracked_files((layer,))]:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if (
                    isinstance(node, ast.Call)
                    and ast.unparse(node.func).split('.')[-1] in names
                    and any(kw.arg == 'title' for kw in node.keywords)
                ):
                    passing.append(f'{path.relative_to(REPO_ROOT)}:{node.lineno}')
    assert passing == [], f'a title passed where an outcome is built: {passing}'


_REASON_TABLES = MemberNames(
    ('src/_lumascope/modules/exceptions.py', 'src/_lumascope/drivers/exceptions.py'),
    {'titles', '_WORDS', '_SENTENCES', '_ADVICE', '_WHY'},
)


def test_every_reason_keyed_table_holds_every_reason_its_class_declares():
    """A reason the class declares and one of its tables lacks fails where it is
    raised: a refusal turned crash, a KeyError at the raise. A table may hold
    more, where it is a store its class shares (the run's faults title their
    failures from every run ending's title)."""
    short = []
    for cls in RAISABLE:
        # A table keyed by anything but plain reason strings is keyed by
        # something else: PostProcessingRefusedError's _ADVICE is keyed by
        # (operation, reason).
        for name in _REASON_TABLES:
            table = vars(cls).get(name)
            if table is None or not all(type(key) is str for key in table):
                continue
            missing = sorted(set(cls.causes) - set(table))
            if missing:
                short.append(f'{cls.__qualname__}.{name} lacks {missing}')
    assert short == [], f'each table lacks the reasons named: {short}'
