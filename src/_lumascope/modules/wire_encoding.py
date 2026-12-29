# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""How each value an API member hands out or takes in crosses a wire.

The one declaration of the wire forms, read two ways: ``wire_gaps`` walks
the API from the Session, edge by edge, and names every edge whose type
has no form, so a member that would hand a wire client something it
cannot carry fails the build (``tests/guards/test_every_wire_edge_has_a_form``);
``encode`` turns a value into JSON-ready data for a host that carries it,
the REST server; ``plain`` walks it the same way for a caller in the same
process, keeping what only a wire needs converted (a record's ``to_dict()``).

The forms:

- ``str``, ``int``, ``float``, ``bool``, None: themselves.
- ``datetime``: ISO 8601.
- A ``StrEnum``: its value; any other enum: its name.
- A record (``api_surface.is_record``): an object by its published field
  names, its wire-marked properties among them.
- A path, out: ``{"name": <live-folder name> | null, "host_path": <path>}``,
  ``name`` set when the path is inside the live folder, both compared
  resolved, so a path stored in either form (``/var`` or ``/private/var``)
  is named. A path, in: a live-folder name, which the host resolves
  through ``ScopeSession.live_folder_path``.
- A tuple, list, set, frozenset or iterable: an array, a set sorted.
- A dict, mapping or ``pandas.Series``: an object, keys as strings (an
  enum key in its own form).
- An ``Operation``: a job, from the host's job registry.
- An outcome (an exception of a kind on the root, ``LumascopeError``: a
  refusal, a notice, a quiet outcome or a fault): an object as REST sends
  a refused or failed call's problem, its ``kind``, ``reason``, ``title``,
  ``detail`` and ``remedy`` beside the fields its type publishes
  (``outcome_fields``); in the same process, the exception itself.
- Any other object with wire members: a handle, from the host's registry.
- A callable parameter (an ``on_progress``, a run's ``RunEvents``): not
  on the wire; the host passes its own.

No form: an image array, a table (``DataFrame``), a callable anywhere but
a parameter, ``Any`` or ``object``, a thread, a ``timedelta`` (a duration
is a float of seconds, its name ending ``_s``, so a client reads its unit
from its name). A member that hands one out is marked in-process.

Inbound, a parameter's value comes back the same way: an object a
record, a handle's id its live object, a job's id its operation, a
live-folder name an absolute path. An enum a client sends is a
``StrEnum``, and its string is handed through as sent: the member's door,
or the record built from it, judges it as it judges a Python caller's
(``closed_sets``), so a value outside the set has one refusal wherever it
came from. ``wire_members`` describes each member a host routes to,
and ``decode`` turns what a client sent into what the member takes. A
parameter type with no inbound form -- a future that is no operation, a
path inside an array, a union a value could be read as either side of --
is refused when the host is built, never guessed at a call.

Outbound, ``outbound`` reads a member's return type into the form its
answer takes, from the same table, so a host can describe each answer
before it is sent: what ``encode`` makes of a value is what ``outbound``
says of its type.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import enum
import functools
import importlib
import inspect
import math
import pathlib
import pkgutil
import typing
import warnings
from collections.abc import Callable, Iterable, Mapping

from _lumascope.lib.lumascope_error import (
    INTERNAL_FAULT_SENTENCE,
    Fault,
    LumascopeError,
    RefusalCause,
)
from _lumascope.modules.api_surface import (
    API,
    Admission,
    admitted_by_of,
    field_descriptions,
    fields_of,
    in_process_arguments_of,
    is_record,
    is_stop_of,
    mark_of,
    reads_of,
    sets_of,
    wire_allowed_by_of,
)
from _lumascope.modules.notification_center import UNTYPED_FAULT_TITLE, outcome_of
from _lumascope.modules.operation import Operation

# The forms a value takes on the wire.
SCALAR = 'scalar'
ISO8601 = 'iso8601'
ENUM = 'enum'
RECORD = 'record'
PATH = 'path'
ARRAY = 'array'
OBJECT = 'object'
JOB = 'job'
HANDLE = 'handle'
OUTCOME = 'outcome'
SERVER_SUPPLIED = 'server_supplied'

# The forms of the names an annotation uses that are not project classes,
# read by their last part (``pathlib.Path`` is ``Path``).
NAMED_FORMS = {
    'str': SCALAR,
    'int': SCALAR,
    'float': SCALAR,
    'bool': SCALAR,
    'None': SCALAR,
    'datetime': ISO8601,
    'Path': PATH,
    'PurePath': PATH,
    'FilePath': PATH,
    'ExistingPath': PATH,
    'PathLike': PATH,
    'tuple': ARRAY,
    'list': ARRAY,
    'set': ARRAY,
    'frozenset': ARRAY,
    'Iterable': ARRAY,
    'Sequence': ARRAY,
    'dict': OBJECT,
    'Mapping': OBJECT,
    'Series': OBJECT,
}
# Names that wrap a type without changing its form; a ``Literal`` of a
# closed set's members has the set's.
_TRANSPARENT = {'ClassVar', 'Literal', 'Optional', 'Union'}
# A parameter of one of these types is filled by the host, never sent: a
# callback, or the bundle of a run's event handlers.
_HOST_FILLED = {'Callable', 'ProgressCallback', 'RunEvents'}


class NoWireFormError(Fault, TypeError):
    """A value whose type has no wire form was to be sent over the wire."""

    causes: typing.ClassVar[dict[str, RefusalCause | None]] = {'no_wire_form': None}
    title = 'No Wire Form'
    person_words = INTERNAL_FAULT_SENTENCE
    # Where in the walked value it was found, each container prefixing its
    # step as the fault passes back up; the walk's top names it whole.
    _at = ''


class _NotHandedOutError(NoWireFormError):
    """A parameter takes only a live object no wire member hands out, so no client can name one."""

    causes: typing.ClassVar[dict[str, RefusalCause | None]] = {'not_handed_out': None}
    title = 'Not Handed Out'


# The repository's top-level import names: a class defined in one of them is
# a project class. Read from the module's name, never its file, because a
# frozen build puts every module's file, numpy's and the standard library's
# too, in the one folder that holds ``_lumascope/``.
PROJECT_PACKAGES = frozenset(
    {
        '_lumascope',
        'ui',
        'tools',
        'lumaviewpro',
        'startup_window',
    }
)


def _import_modules() -> None:
    import _lumascope.modules

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        for info in pkgutil.walk_packages(_lumascope.modules.__path__, '_lumascope.modules.'):
            importlib.import_module(info.name)


def _defined_under_modules() -> set[type]:
    _import_modules()
    return {
        obj
        for name, module in list(importlib.sys.modules.items())
        if name.startswith('_lumascope.modules')
        for obj in vars(module).values()
        if inspect.isclass(obj) and obj.__module__ == name
    }


def _classes_in(hint: object) -> Iterable[type]:
    """Each class a resolved annotation holds: through unions, generics, a ``Callable``'s arguments and aliases."""
    if isinstance(hint, typing.TypeAliasType):
        yield from _classes_in(hint.__value__)
        return
    if isinstance(hint, list):
        # A ``Callable``'s argument list.
        for argument in hint:
            yield from _classes_in(argument)
        return
    origin = typing.get_origin(hint)
    if origin is not None:
        yield from _classes_in(origin)
    elif inspect.isclass(hint):
        yield hint
    for argument in typing.get_args(hint):
        yield from _classes_in(argument)


def resolved_hints(declared: type | Callable, namespace: dict[str, object]) -> dict[str, object]:
    """Each annotation of *declared*, a class or a function, resolved: *namespace* for the names its module does not bind.

    A generic's own type parameters (``R`` in ``def f[R]``) are handed in
    by name: ``typing.get_type_hints`` does not look them up in Python
    3.12's first releases, 3.12.3 (Ubuntu 24.04's own) among them.

    Raises:
        NameError: an annotation names something that does not resolve.
    """
    own = {parameter.__name__: parameter for parameter in declared.__type_params__}
    return typing.get_type_hints(declared, localns={**namespace, **own})


def _published_hints(cls: type, namespace: dict[str, object]) -> list[object]:
    """The resolved annotation of each member *cls* marks and each field it publishes."""
    hints = []
    if fields_of(cls):
        try:
            resolved = resolved_hints(cls, namespace)
        except NameError as e:
            raise NameError(f'{cls.__qualname__}: {e}', name=e.name) from e
        hints += [resolved[name] for name in fields_of(cls) if name in resolved]
    for name, value in vars(cls).items():
        if mark_of(value) is None:
            continue
        function = value.fget if isinstance(value, property) else getattr(value, '__func__', value)
        try:
            resolved = resolved_hints(inspect.unwrap(function), namespace)
        except NameError as e:
            raise NameError(f'{cls.__qualname__}.{name}: {e}', name=e.name) from e
        hints += resolved.values()
    return hints


def closure(roots: Iterable[type], namespace: dict[str, object]) -> dict[str, type]:
    """*roots* and every project class their marked members and published fields resolve to, by name.

    Each annotation is resolved, with *namespace* for the names its module
    does not bind, and followed; the members of every project class it
    reaches are read in turn, until nothing new is reached. A project class
    is one defined in ``PROJECT_PACKAGES``.

    Raises:
        NameError: an annotation names something that does not resolve.
        TypeError: two classes share a name, which an annotation cannot
            tell apart.
    """
    found = set(roots)
    pending = list(found)
    while pending:
        for hint in _published_hints(pending.pop(), namespace):
            for cls in _classes_in(hint):
                if cls not in found and cls.__module__.partition('.')[0] in PROJECT_PACKAGES:
                    found.add(cls)
                    pending.append(cls)
    by_name: dict[str, list[type]] = {}
    for cls in found:
        by_name.setdefault(cls.__name__, []).append(cls)
    shared = sorted(
        f'{name}: {sorted(f"{c.__module__}.{c.__qualname__}" for c in classes)}'
        for name, classes in by_name.items()
        if len(classes) > 1
    )
    if shared:
        raise TypeError(
            'two classes share each of these names, which an annotation cannot tell '
            f'apart: {shared}'
        )
    return {name: classes[0] for name, classes in by_name.items()}


def project_classes() -> dict[str, type]:
    """Every class the API can name, by name: each defined under ``src/_lumascope/modules/`` and its ``closure``.

    So a driver's record the API hands out (a frame listener's ``Frame``)
    is judged and described as one defined under ``src/_lumascope/modules/`` is.

    Raises:
        NameError: as ``closure`` says.
        TypeError: as ``closure`` says.
    """
    return dict(_project_classes())


def project_type_aliases() -> dict[str, typing.TypeAliasType]:
    """Every ``type`` alias defined under ``src/_lumascope/modules/``, by name, as the alias itself."""
    return dict(_project_type_aliases())


def project_aliases() -> dict[str, str]:
    """Every ``type`` alias defined under ``src/_lumascope/modules/``, by name, as the text of its value."""
    return dict(_project_aliases())


# The three tables are built once a process: every module under
# ``_lumascope.modules`` is imported by the first build, and none is added
# after it. A REST server's build asks for each dozens of times, and each
# build re-walks the package and the closure. Each public function hands out
# a copy, so no caller changes the one table.
@functools.cache
def _project_classes() -> dict[str, type]:
    defined = _defined_under_modules()
    return closure(defined, {cls.__name__: cls for cls in defined} | _project_type_aliases())


@functools.cache
def _project_type_aliases() -> dict[str, typing.TypeAliasType]:
    _import_modules()
    found = {}
    for name, module in list(importlib.sys.modules.items()):
        if not name.startswith('_lumascope.modules'):
            continue
        for alias_name, obj in vars(module).items():
            if isinstance(obj, typing.TypeAliasType):
                found[alias_name] = obj
    return found


@functools.cache
def _project_aliases() -> dict[str, str]:
    return {
        name: annotation_text(alias.__value__) for name, alias in _project_type_aliases().items()
    }


def _marked(cls: type) -> dict[str, object]:
    """Each member *cls* or a project base marks, by name, nearest first."""
    members = {}
    for klass in reversed(cls.__mro__):
        if klass is object:
            continue
        for name, value in vars(klass).items():
            if mark_of(value) is not None:
                members[name] = value
    return members


def _fields(cls: type) -> tuple[str, ...]:
    names = []
    for klass in reversed(cls.__mro__):
        names += [n for n in fields_of(klass) if n not in names]
    return tuple(names)


def _wire_properties(cls: type) -> list[str]:
    return [n for n, v in _marked(cls).items() if isinstance(v, property) and mark_of(v) == API]


def wire_keys(cls: type) -> tuple[str, ...]:
    """The keys a record crosses the wire with: its published fields, then its wire-marked properties.

    The one list of them: a record's answer, its described form and an
    event's data each read it, so a record crosses in one shape whatever
    carries it.
    """
    return _fields(cls) + tuple(_wire_properties(cls))


def _wire_methods(cls: type) -> list[str]:
    return [n for n, v in _marked(cls).items() if not isinstance(v, property) and mark_of(v) == API]


def class_form(cls: type) -> str | None:
    """The form a project class crosses in, or None when it has none.

    An ``Operation`` of any class is a running call, a job, whatever
    members it marks: ``encode`` sends it as one by ``isinstance``, and a
    description that called it a handle would promise the client routes no
    answer reaches.
    """
    if issubclass(cls, Operation):
        return JOB
    if issubclass(cls, LumascopeError):
        return OUTCOME
    if issubclass(cls, enum.Enum):
        return ENUM
    if is_record(cls):
        return RECORD
    if _wire_methods(cls) or _wire_properties(cls) or _fields(cls):
        return HANDLE
    return None


# --- The static half: every wire edge has a form -----------------------------


def annotation_text(annotation: object) -> str | None:
    """An annotation as the text ``inbound`` and ``outbound`` read; None for none declared."""
    if annotation is inspect.Parameter.empty:
        return None
    if isinstance(annotation, str):
        return annotation
    if typing.get_origin(annotation) is typing.Literal:
        # Spelled as the source names its members, which a member's repr is not.
        members = typing.get_args(annotation)
        return f'Literal[{", ".join(f"{type(m).__name__}.{m.name}" for m in members)}]'
    return inspect.formatannotation(annotation)


def _names(text: str) -> list[str]:
    """The type names an annotation uses, each by its last part, forward references read."""
    found = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                found.extend(_names(node.value))
            elif node.value is None:
                found.append('None')
            return
        if isinstance(node, ast.Attribute):
            found.append(node.attr)
            return
        if isinstance(node, ast.Name):
            found.append(node.id)
            return
        if isinstance(node, ast.Subscript):
            base = node.value.attr if isinstance(node.value, ast.Attribute) else node.value.id
            found.append(base)
            if base in _HOST_FILLED:
                return
            if base == 'Literal':
                # ``Set.MEMBER``: the type it names is the set, not the member.
                parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                found.extend(
                    p.value.id
                    for p in parts
                    if isinstance(p, ast.Attribute) and isinstance(p.value, ast.Name)
                )
                return
            visit(node.slice)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(text, mode='eval').body)
    return found


def _edges(cls: type, name: str, member: object) -> list[tuple[str, str, str | None]]:
    """``(edge, direction, annotation text)`` for one wire member."""
    if isinstance(member, property):
        function = member.fget
        return [('return', 'out', annotation_text(function.__annotations__.get('return')))]
    function = inspect.unwrap(getattr(member, '__func__', member))
    annotations = function.__annotations__
    edges = [('return', 'out', annotation_text(annotations.get('return', inspect.Parameter.empty)))]
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name in ('self', 'cls'):
            continue
        edges.append(
            (
                f'parameter {parameter.name}',
                'in',
                annotation_text(annotations.get(parameter.name, inspect.Parameter.empty)),
            )
        )
    return edges


def field_annotation(cls: type, name: str) -> object:
    """The annotation ``cls`` or the nearest base declares for field ``name``; ``inspect.Parameter.empty`` when none does.

    A marked property's is its return annotation, so each of ``wire_keys``
    has one. Read through ``inspect.get_annotations``: from Python 3.14 a
    class's annotations are made when first asked for and are no longer in
    its namespace, so ``vars(klass)['__annotations__']`` reads nothing there.
    """
    for klass in cls.__mro__:
        annotations = inspect.get_annotations(klass)
        if name in annotations:
            return annotations[name]
    member = _marked(cls).get(name)
    if isinstance(member, property):
        return member.fget.__annotations__.get('return', inspect.Parameter.empty)
    return inspect.Parameter.empty


def field_text(cls: type, name: str) -> str | None:
    """The declared type of ``cls``'s field ``name`` as ``annotation_text``; None when undeclared."""
    return annotation_text(field_annotation(cls, name))


def wire_gaps(root: type, classes: dict[str, type], aliases: dict[str, str]) -> list[str]:
    """Every wire edge reachable from *root* whose type has no form, and every record method on the wire.

    Follows each wire-marked member and published field of each class it
    reaches, through the project classes their annotations name; a name
    that is neither a project class nor in ``NAMED_FORMS`` -- an image
    array, a table, a thread, ``Any`` -- is a gap, as is a callable in
    anything but a parameter, and a record with a wire-marked method (a
    record has no address to call it at).
    """
    gaps, seen, queue = [], set(), [root]
    while queue:
        cls = queue.pop()
        if cls in seen:
            continue
        seen.add(cls)
        form = class_form(cls)
        if form == RECORD:
            gaps += [f'{cls.__name__}.{m}: a method of a record' for m in _wire_methods(cls)]
        edges = []
        for name, member in _marked(cls).items():
            if mark_of(member) != API:
                continue
            if form == RECORD and not isinstance(member, property):
                continue
            edges += [(f'{cls.__name__}.{name} {e}', d, t) for e, d, t in _edges(cls, name, member)]
        edges += [(f'{cls.__name__}.{f} field', 'out', field_text(cls, f)) for f in _fields(cls)]
        for where, direction, text in edges:
            if text is None:
                gaps.append(f'{where}: no annotation')
                continue
            used_names = _names(text)
            for used in used_names:
                if used in aliases and used not in NAMED_FORMS:
                    used_names += _names(aliases[used])
                    continue
                if used in _TRANSPARENT or used in NAMED_FORMS:
                    continue
                if used in _HOST_FILLED:
                    if direction != 'in':
                        gaps.append(f'{where}: {used} is not on the wire')
                    continue
                target = classes.get(used)
                if target is None or class_form(target) is None:
                    gaps.append(f'{where}: {used} has no wire form')
                    continue
                queue.append(target)
    reachable = handed_out(root, classes, aliases)
    for cls in seen:
        if class_form(cls) == RECORD:
            continue
        try:
            wire_members(cls, classes, aliases, handed_out=reachable)
        except (NoWireFormError, TypeError) as e:
            gaps.append(f'{cls.__name__}: {e}')
    return sorted(gaps)


def handed_out(root: type, classes: dict[str, type], aliases: dict[str, str]) -> frozenset[type]:
    """Every live object's class a wire client can be handed, walking from *root*.

    One a wire member returns, or a read or record holds, other than a
    sub-object the routes pass through (a read whose type is that one
    class), which a client reaches by its path and never holds.
    """
    found, seen, queue = set(), set(), [root]
    while queue:
        cls = queue.pop()
        if cls in seen:
            continue
        seen.add(cls)
        texts = [(field_text(cls, f), True) for f in _fields(cls)]
        for name, member in _marked(cls).items():
            if mark_of(member) != API:
                continue
            for _edge, direction, text in _edges(cls, name, member):
                if direction == 'out':
                    texts.append((text, isinstance(member, property)))
        for text, read in texts:
            if text is None:
                continue
            segment = _segment(text, classes) if read else None
            used_names = _names(text)
            for used in used_names:
                if used in aliases and used not in NAMED_FORMS:
                    used_names += _names(aliases[used])
                    continue
                target = classes.get(used) if used not in NAMED_FORMS else None
                if target is None or class_form(target) not in (HANDLE, RECORD):
                    continue
                if class_form(target) == HANDLE and target is not segment:
                    found.add(target)
                queue.append(target)
    return frozenset(found)


def _segment(text: str, classes: dict[str, type]) -> type | None:
    """The live object's class a read of type *text* leads to as a sub-object, or None.

    A sub-object is a read whose type is one live object's class, or that
    class or None.
    """
    live = [n for n in (_base(a) for a in _alternatives(text)) if n != 'None']
    target = classes.get(live[0]) if len(live) == 1 and live[0] not in NAMED_FORMS else None
    return target if target is not None and class_form(target) == HANDLE else None


# --- The runtime half: encode a value -----------------------------------------


def _path(value: pathlib.PurePath, live_folder: pathlib.Path) -> dict:
    host = pathlib.Path(value).absolute()
    resolved, root = host.resolve(), pathlib.Path(live_folder).resolve()
    name = resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else None
    return {'name': name, 'host_path': str(host)}


def _key(key: object) -> str:
    if isinstance(key, enum.StrEnum):
        return key.value
    if isinstance(key, enum.Enum):
        return key.name
    return str(key)


def encode(
    value: object,
    *,
    live_folder: pathlib.Path,
    handle: Callable[[object], object],
    job: Callable[[Operation], object],
) -> object:
    """*value* in its wire form, JSON-ready.

    ``handle`` and ``job`` are the host's registries: they give the wire
    form of a live object and of a call still running.

    Raises:
        NoWireFormError: *value*, or something in it, has no wire form --
            a NaN or an infinity among them: JSON has none, and the answer
            is refused here, where the call ends, rather than when it is
            rendered, after a job may already hold it; or a record that
            publishes no field, which would cross as ``{}``.
    """
    return _walk(value, wire=True, live_folder=live_folder, handle=handle, job=job)


def plain(value: object) -> object:
    """*value* as plain Python data, for a caller in the same process: what a record's ``to_dict()`` answers.

    The same walk as ``encode``, so a record's fields, its wire-marked
    properties among them, are the ones a wire client gets: a record
    becomes a dict, an enum its wire form, a tuple, list, set or series a
    list or dict. What only a wire needs turned into something else stays
    as it is: a path, a handle and a running call are the live objects
    the caller can use, a NaN is a NaN, a time is a ``datetime``, and a
    key keeps its type.

    Raises:
        NoWireFormError: something in *value* is a ``timedelta``, or a
            record that publishes no field; neither has a form in either
            walk.
    """
    return _walk(value, wire=False, live_folder=None, handle=None, job=None)


def outcome_fields(exception: BaseException, form: Callable[[object], object]) -> dict[str, object]:
    """What a wire client is told of *exception*: each field its type publishes, then the outcome its type declares.

    The one composition of the keys a REST problem carries for an
    outcome and a record carries for an outcome it holds: ``kind``,
    ``reason`` (None when the type declares none), ``cause`` (the
    ``RefusalCause``, whether the same request could succeed later; None
    for a fault and a notice that has none), ``notice_level`` (the
    ``NoticeLevel`` a notice's type declares; None for every other kind),
    ``title`` (the generic
    fault heading when it declares none), ``detail`` (the words a person
    reads: a developer's words go to the log, never to the client) and
    ``remedy``.
    *form* gives each value its wire form.
    """
    found: dict[str, object] = {}
    for klass in type(exception).__mro__:
        for name in fields_of(klass):
            if name not in found:
                found[name] = form(getattr(exception, name))
    outcome = outcome_of(exception)
    return {
        **found,
        'kind': outcome.kind.value,
        'reason': outcome.reason or None,
        'cause': form(outcome.cause),
        'notice_level': form(outcome.notice_level),
        'title': outcome.title or UNTYPED_FAULT_TITLE,
        'detail': outcome.shown_words,
        'remedy': form(outcome.remedy),
    }


def _walk(
    value: object,
    *,
    wire: bool,
    live_folder: pathlib.Path | None,
    handle: Callable[[object], object] | None,
    job: Callable[[Operation], object] | None,
) -> object:
    def key(k: object) -> object:
        return _key(k) if wire else k

    def form(v: object) -> object:
        # An enum before a scalar: an IntEnum is an int, and would cross as
        # its number where the rule above says its name.
        if isinstance(v, enum.StrEnum):
            return v.value
        if isinstance(v, enum.Enum):
            return v.name
        if wire and isinstance(v, float) and not math.isfinite(v):
            raise NoWireFormError(f'{v!r} is not a finite number, and JSON carries no other')
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, datetime.timedelta):
            # Refused in both walks, so a duration left unconverted is found
            # by whichever reads it first, not by a later client's REST read.
            raise NoWireFormError(
                f'{v!r} is a timedelta, which has no form: a duration is a float of '
                'seconds, its name ending _s'
            )
        if isinstance(v, (datetime.datetime, datetime.date)):
            return v.isoformat() if wire else v
        if isinstance(v, pathlib.PurePath):
            return _path(v, live_folder) if wire else v
        if isinstance(v, Operation):
            return job(v) if wire else v
        if isinstance(v, LumascopeError):
            return outcome_fields(v, form) if wire else v
        cls = type(v)
        if is_record(cls):
            names = wire_keys(cls)
            if not names:
                # Refused in both walks: an unpublished record would cross
                # as {}, a plausible empty answer where its data was meant.
                raise NoWireFormError(
                    f'{cls.__module__}.{cls.__qualname__} publishes no field '
                    '(@api_fields), so it has no form'
                )
            return {n: at(f'.{n}', getattr(v, n)) for n in names}
        if cls.__module__ == 'numpy' and getattr(v, 'shape', None) == ():
            # A numpy scalar where the annotation says int or float.
            return form(v.item())
        if type(v).__name__ == 'Series' and type(v).__module__.startswith('pandas'):
            return {key(k): at(f'[{k!r}]', x) for k, x in v.items()}
        if isinstance(v, Mapping):
            return {key(k): at(f'[{k!r}]', x) for k, x in v.items()}
        if isinstance(v, (set, frozenset)):
            return sorted(at('[]', x) for x in v)
        if isinstance(v, (tuple, list)):
            return [at(f'[{i}]', x) for i, x in enumerate(v)]
        if cls.__module__.startswith('_lumascope.modules') and class_form(cls) == HANDLE:
            return handle(v) if wire else v
        if (
            isinstance(v, Iterable)
            and not isinstance(v, (bytes, bytearray))
            and not hasattr(v, 'shape')
        ):
            return [at(f'[{i}]', x) for i, x in enumerate(v)]
        if not wire:
            # An array, a table, anything else the caller holds: it is
            # already the caller's own kind of object.
            return v
        raise NoWireFormError(f'{cls.__module__}.{cls.__qualname__} has no wire form')

    def at(step: str, v: object) -> object:
        try:
            return form(v)
        except NoWireFormError as gap:
            gap._at = step + gap._at
            raise

    try:
        return form(value)
    except NoWireFormError as gap:
        if not gap._at:
            raise
        raise NoWireFormError(f'{type(value).__name__}{gap._at}: {gap}') from gap


# --- The inbound half: a value a wire client sends -----------------------------

# The forms whose value is turned into something else on the way in; every
# other inbound form is taken as the client sent it.
_CONVERTED = {PATH, ENUM, RECORD, HANDLE, JOB}
# The array types a JSON array becomes, by the name the annotation uses.
_ARRAY_TYPES = {'tuple': tuple, 'set': set, 'frozenset': frozenset}


@dataclasses.dataclass(frozen=True)
class Inbound:
    """One alternative of a parameter's type, as a wire client sends it.

    Attributes:
        form: The wire form.
        name: The type's name, by its last part (``str``, ``FilePath``,
            ``Remedy``).
        cls: The project class, for an enum, a record or a handle.
        items: An array's or object's value alternatives, scalars or records; empty
            when the annotation does not say.
        fields: A record's published fields, each with its alternatives.
        within: For a ``Literal`` of a closed set's members, the members it
            takes; empty for the whole set.
    """

    form: str
    name: str
    cls: type | None = None
    items: tuple[Inbound, ...] = ()
    fields: tuple[tuple[str, tuple[Inbound, ...]], ...] = ()
    within: tuple[enum.StrEnum, ...] = ()

    @property
    def offered(self) -> tuple[enum.StrEnum, ...]:
        """A closed set's members this alternative takes: the ``Literal``'s, else the whole set's."""
        return self.within or tuple(self.cls)


@dataclasses.dataclass(frozen=True)
class Outbound:
    """One alternative of a return type, as a wire client is sent it.

    Attributes:
        form: The wire form.
        name: The type's name, by its last part (``float``, ``Path``,
            ``AxisPosition``).
        cls: The project class, for an enum, a record or a handle.
        items: An array's or object's value alternatives; empty when the
            annotation does not say.
        parts: A fixed-shape tuple's parts, each with its alternatives, in
            order; empty for any other array.
        fields: A record's keys -- its published fields, then its wire-marked
            properties -- each with its alternatives.
        result: An operation's: the alternatives of what its job ends with,
            the ``T`` of ``Operation[T]``; empty when the annotation does
            not say.
    """

    form: str
    name: str
    cls: type | None = None
    items: tuple[Outbound, ...] = ()
    parts: tuple[tuple[Outbound, ...], ...] = ()
    fields: tuple[tuple[str, tuple[Outbound, ...]], ...] = ()
    result: tuple[Outbound, ...] = ()


# The kind of a None alternative, as ``kinds`` gives it.
NONE_KIND = (SCALAR, 'None', None)


def kinds(alternatives: typing.Iterable[Outbound | Inbound]) -> set[tuple[str, str, type | None]]:
    """What each alternative is, sent or answered, by its form, its name and its class.

    Two members take or answer alike when their alternatives' kinds are the
    same: a setter and the read it pairs with are judged by them.
    """
    return {(a.form, a.name, a.cls) for a in alternatives}


@dataclasses.dataclass(frozen=True)
class WireParameter:
    """A parameter a wire client sends by name.

    Attributes:
        name: The Python parameter name, the JSON key.
        alternatives: What the value may be.
        required: Whether the client must send it; one it leaves out takes
            the member's own default.
        default: The member's default, for a description; None when required.
    """

    name: str
    alternatives: tuple[Inbound, ...]
    required: bool
    default: object = None


@dataclasses.dataclass(frozen=True)
class WireMember:
    """A member a host routes a wire client to.

    Attributes:
        name: The Python name, the route's last segment.
        read: A property or published field, read rather than called.
        reads: A method marked ``reads``: it changes nothing, so a host
            answers it to ``GET`` with its arguments in the query string.
        sets: The read, on the same class, whose setting a method marked
            ``sets`` writes: a host serves the method as ``PUT`` on the
            read's path, and answers the read after the write. None
            otherwise.
        is_stop: A method marked ``is_stop``: every caller may make it, so
            a host carries it in no control session.
        parameters: What a call takes from the client; the parameters the
            host fills (a callback, a run's handlers) are not among them.
        segment: The live object's class a read leads to, when the member is
            a sub-object the route continues through; None otherwise.
        doc: The member's docstring.
        admitted_by: The doors its mark says it enters, whose refusals a
            host adds to the docstring's (``api_surface.Admission``).
        hands_out: Whether its answer can carry a live object a client is
            handed; known only when ``wire_members`` is given ``handed_out``.
        returns_job: Whether its answer can carry a running call (a
            ``Operation``), which a host hands out as a job.
        progress: The parameter a host fills with its own ``ProgressCallback``
            to hear how far the call has got; None when it takes none.
        run_events: The parameter a host fills with its own ``RunEvents`` to
            hear the run the call starts; None when it takes none.
        returns: What its answer can be, each alternative in the form it
            crosses in (``outbound``).
        wire_allowed_by: The ``rest_api`` key its mark says must be true for
            a host to serve it; None when it names none.
    """

    name: str
    read: bool
    returns: tuple[Outbound, ...]
    parameters: tuple[WireParameter, ...] = ()
    reads: bool = False
    sets: str | None = None
    is_stop: bool = False
    segment: type | None = None
    doc: str = ''
    admitted_by: tuple[Admission, ...] = ()
    hands_out: bool = False
    returns_job: bool = False
    progress: str | None = None
    run_events: str | None = None
    wire_allowed_by: str | None = None


def _alternatives(text: str) -> list[ast.AST]:
    """The top-level alternatives of an annotation's union, forward references read."""

    def split(node: ast.AST) -> list[ast.AST]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return split(node.left) + split(node.right)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return split(ast.parse(node.value, mode='eval').body)
        if isinstance(node, ast.Subscript) and _base(node) in ('Optional', 'Union'):
            inner = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            found = [n for e in inner for n in split(e)]
            return found + ([ast.Constant(None)] if _base(node) == 'Optional' else [])
        return [node]

    return split(ast.parse(text, mode='eval').body)


def _base(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and node.value is None:
        return 'None'
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    raise NoWireFormError(f'{ast.unparse(node)} is not a type a wire carries')


def inbound(
    text: str,
    classes: dict[str, type],
    aliases: dict[str, str],
    *,
    handed_out: frozenset[type] | None = None,
) -> tuple[Inbound, ...]:
    """The alternatives a parameter annotated *text* takes from a wire client.

    Empty when the host fills the parameter (a callback, a run's handlers).
    Given ``handed_out``, the live objects a client can be handed
    (``handed_out``), a live object's class outside it is no alternative: a
    client has no id to send for one.

    Raises:
        NoWireFormError: the type has no inbound form -- a future that is
            no operation, a thread, a path inside an array -- or is a union
            a sent value could be read as either side of (a name or a path),
            so which one the client meant is not knowable.
        _NotHandedOutError: every alternative but None is a live object no
            wire member hands out.
    """
    found: list[Inbound] = []
    unobtainable = []
    for node in _alternatives(text):
        name = _base(node)
        if name in _HOST_FILLED:
            return ()
        if name in aliases and name not in NAMED_FORMS:
            found += inbound(aliases[name], classes, aliases, handed_out=handed_out)
            continue
        if name == 'Literal':
            found.append(_part_of_a_set(node, text, classes))
            continue
        form = NAMED_FORMS.get(name)
        cls = classes.get(name) if form is None else None
        if cls is not None:
            form = class_form(cls)
        if form in (ARRAY, OBJECT):
            found.append(Inbound(form, name, items=_items(node, text, classes, aliases)))
        elif form == RECORD:
            fields = tuple(
                (
                    f,
                    inbound(
                        field_text(cls, f) or 'object', classes, aliases, handed_out=handed_out
                    ),
                )
                for f in _fields(cls)
            )
            found.append(Inbound(form, name, cls, fields=fields))
        elif form == HANDLE and handed_out is not None and cls not in handed_out:
            unobtainable.append(name)
        elif form == ENUM and not issubclass(cls, enum.StrEnum):
            # Sent by name, it would be judged by no door; a closed set a
            # client sends is a StrEnum.
            raise NoWireFormError(f'{text}: {name} is an enum a client sends, so a StrEnum')
        elif form in (SCALAR, PATH, ENUM, HANDLE, JOB):
            found.append(Inbound(form, name, cls))
        else:
            raise NoWireFormError(f'{text}: {name} has no inbound form')
    if unobtainable and all(a.name == 'None' for a in found):
        raise _NotHandedOutError(
            f'{text}: no wire member hands out the live object {unobtainable[0]}'
        )
    converted = [a for a in found if a.form in _CONVERTED]
    others = [a for a in found if a not in converted and a.name != 'None']
    if converted and (len(converted) > 1 or others):
        raise NoWireFormError(f'{text}: a sent value could be read as more than one of its types')
    return tuple(found)


def _part_of_a_set(node: ast.Subscript, text: str, classes: dict[str, type]) -> Inbound:
    """A ``Literal`` of one closed set's members, as the part of the set it takes.

    Raises:
        NoWireFormError: the ``Literal`` holds anything but members of one
            closed set, each named as ``Set.MEMBER``.
    """
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    named = [
        (p.value.id, p.attr)
        for p in parts
        if isinstance(p, ast.Attribute) and isinstance(p.value, ast.Name)
    ]
    sets = {set_name for set_name, _ in named}
    cls = classes.get(next(iter(sets))) if len(named) == len(parts) and len(sets) == 1 else None
    if cls is None or not issubclass(cls, enum.StrEnum):
        raise NoWireFormError(f"{text}: a Literal is sent only as one closed set's members")
    return Inbound(ENUM, cls.__name__, cls, within=tuple(cls[member] for _, member in named))


def _items(
    node: ast.AST, text: str, classes: dict[str, type], aliases: dict[str, str]
) -> tuple[Inbound, ...]:
    """An array's or object's value alternatives: scalars, closed sets, records, or nothing said."""
    if not isinstance(node, ast.Subscript):
        return ()
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    # A mapping's value is its last part; a tuple's ``...`` says nothing.
    parts = [p for p in parts if not (isinstance(p, ast.Constant) and p.value is Ellipsis)]
    if _base(node) == 'tuple' and len(parts) > 1:
        # A fixed-shape tuple's parts each have their own type, which one item
        # type would misdescribe.
        raise NoWireFormError(f'{text}: a tuple of fixed shape is not sent')
    items = inbound(ast.unparse(parts[-1]), classes, aliases)
    if any(i.form not in (SCALAR, ENUM, RECORD) for i in items):
        raise NoWireFormError(
            f'{text}: an array or object of anything but scalars, closed sets or records is not sent'
        )
    return items


def outbound(
    text: str | None, classes: dict[str, type], aliases: dict[str, str]
) -> tuple[Outbound, ...]:
    """The alternatives a value of return type *text* is sent to a wire client as.

    Read from ``NAMED_FORMS`` and ``class_form``, the table ``encode``
    follows, so each alternative is the form ``encode`` gives a value of
    that type: a record by its published fields and wire properties, a
    live object as its handle, an ``Operation`` as its job (with what the
    job ends with, when the annotation says), a path as its
    live-folder name and host path, an array or object by its items, a
    fixed-shape tuple by its parts.

    Raises:
        NoWireFormError: *text* is missing, or names a type with no form.
    """
    if text is None:
        raise NoWireFormError('a return type is not annotated')
    found: list[Outbound] = []
    for node in _alternatives(text):
        name = _base(node)
        if name in _TRANSPARENT:
            found += outbound(ast.unparse(node.slice), classes, aliases)
            continue
        if name in aliases and name not in NAMED_FORMS:
            found += outbound(aliases[name], classes, aliases)
            continue
        form = NAMED_FORMS.get(name)
        cls = classes.get(name) if form is None else None
        if cls is not None:
            form = class_form(cls)
        if form is None:
            raise NoWireFormError(f'{text}: {name} has no wire form')
        if form in (ARRAY, OBJECT):
            found.append(_outbound_items(node, form, name, classes, aliases))
        elif form == RECORD:
            fields = tuple(
                (k, outbound(field_text(cls, k), classes, aliases)) for k in wire_keys(cls)
            )
            found.append(Outbound(form, name, cls, fields=fields))
        elif form == JOB and isinstance(node, ast.Subscript):
            result = outbound(ast.unparse(node.slice), classes, aliases)
            found.append(Outbound(form, name, cls, result=result))
        else:
            found.append(Outbound(form, name, cls))
    return tuple(found)


def _outbound_items(
    node: ast.AST, form: str, name: str, classes: dict[str, type], aliases: dict[str, str]
) -> Outbound:
    """An array or object, with its items or a fixed-shape tuple's parts when the annotation says."""
    if not isinstance(node, ast.Subscript):
        return Outbound(form, name)
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    # A mapping's value is its last part; a tuple's ``...`` says nothing.
    parts = [p for p in parts if not (isinstance(p, ast.Constant) and p.value is Ellipsis)]
    if name == 'tuple' and len(parts) > 1:
        return Outbound(
            form, name, parts=tuple(outbound(ast.unparse(p), classes, aliases) for p in parts)
        )
    return Outbound(form, name, items=outbound(ast.unparse(parts[-1]), classes, aliases))


def wire_members(
    cls: type,
    classes: dict[str, type],
    aliases: dict[str, str],
    *,
    handed_out: frozenset[type] | None = None,
) -> list[WireMember]:
    """Each member of *cls* a wire client reaches, sorted by name.

    Given ``handed_out``, a parameter with a default that takes only a live
    object no wire member hands out is not sent: its default stands. Nor is
    a parameter the member marks in-process (``in_process_arguments``).

    Raises:
        NoWireFormError: a parameter's type has no inbound form, a return
            type has no outbound form, or a parameter without a default
            takes only a live object no wire member hands out
            (``_NotHandedOutError``).
        TypeError: a method takes ``*args`` or ``**kwargs``, which a client
            cannot name.
    """
    members = []
    for name, member in _marked(cls).items():
        if mark_of(member) != API:
            continue
        if isinstance(member, property):
            fget = member.fget
            text = annotation_text(fget.__annotations__.get('return', inspect.Parameter.empty))
            members.append(
                _read(name, text, fget, fget.__doc__ or '', classes, aliases, handed_out)
            )
            continue
        function = inspect.unwrap(getattr(member, '__func__', member))
        parameters = []
        progress = None
        run_events = None
        off_wire = in_process_arguments_of(member)
        for p in inspect.signature(function).parameters.values():
            if p.name in ('self', 'cls') or p.name in off_wire:
                continue
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TypeError(
                    f'{cls.__name__}.{name} takes *{p.name}, which a client cannot name'
                )
            text = annotation_text(function.__annotations__.get(p.name, p.empty))
            required = p.default is p.empty
            try:
                alternatives = inbound(text, classes, aliases, handed_out=handed_out)
            except _NotHandedOutError as e:
                if required:
                    raise _NotHandedOutError(
                        f'{cls.__name__}.{name} parameter {p.name}: {e}'
                    ) from e
                continue
            if not alternatives:
                if 'ProgressCallback' in _names(text):
                    progress = p.name
                elif 'RunEvents' in _names(text):
                    run_events = p.name
                continue
            parameters.append(
                WireParameter(p.name, alternatives, required, None if required else p.default)
            )
        returns = annotation_text(function.__annotations__.get('return', inspect.Parameter.empty))
        members.append(
            WireMember(
                name,
                read=False,
                returns=outbound(returns, classes, aliases),
                parameters=tuple(parameters),
                reads=reads_of(member),
                sets=sets_of(member),
                is_stop=is_stop_of(member),
                doc=function.__doc__ or '',
                admitted_by=admitted_by_of(member),
                hands_out=_hands_out(returns, handed_out, aliases),
                returns_job=_returns_job(returns, classes, aliases),
                progress=progress,
                run_events=run_events,
                wire_allowed_by=wire_allowed_by_of(member),
            )
        )
    described = field_descriptions(cls)
    members += [
        _read(f, field_text(cls, f), None, described.get(f, ''), classes, aliases, handed_out)
        for f in _fields(cls)
    ]
    return sorted(members, key=lambda m: m.name)


def _read(
    name: str,
    text: str | None,
    function: object,
    doc: str,
    classes: dict[str, type],
    aliases: dict[str, str],
    handed_out: frozenset[type] | None,
) -> WireMember:
    """A read member, with the live object's class it leads to when it is a sub-object.

    *doc* is its words: a property's docstring, a field's ``Attributes:``
    entry; a field has no function to read them from.
    """
    segment = _segment(text, classes) if text else None
    return WireMember(
        name,
        read=True,
        # A sub-object is a path segment, never an answer.
        returns=() if segment is not None else outbound(text, classes, aliases),
        segment=segment,
        doc=doc,
        admitted_by=admitted_by_of(function) if function is not None else (),
        hands_out=_hands_out(text, handed_out, aliases),
        returns_job=_returns_job(text, classes, aliases),
    )


def _returns_job(text: str | None, classes: dict[str, type], aliases: dict[str, str]) -> bool:
    """Whether a value of type *text* can carry a running call, which crosses as a job."""
    if not text:
        return False
    used_names = _names(text)
    for used in used_names:
        if used in aliases and used not in NAMED_FORMS:
            used_names += _names(aliases[used])
    return any(n in classes and class_form(classes[n]) == JOB for n in used_names)


def _hands_out(
    text: str | None, handed_out: frozenset[type] | None, aliases: dict[str, str]
) -> bool:
    """Whether a value of type *text* can carry a live object in *handed_out*."""
    if not text or not handed_out:
        return False
    names = {c.__name__ for c in handed_out}
    used_names = _names(text)
    for used in used_names:
        if used in aliases and used not in NAMED_FORMS:
            used_names += _names(aliases[used])
    return bool(names & set(used_names))


def decode(
    value: object,
    alternatives: tuple[Inbound, ...],
    *,
    resolve_path: Callable[[str], pathlib.Path],
    handle: Callable[[str, type], object],
    job: Callable[[str], Operation],
) -> object:
    """What a member takes for *value*, sent by a wire client for a parameter of *alternatives*.

    The value's JSON type is the host's to have checked against the
    alternatives (``inbound`` admits only unions a value picks one side
    of); this turns it into the Python value. A closed set's string is
    handed through, for the door or the record to judge.

    ``resolve_path`` turns a live-folder name into an absolute path, refusing
    a name outside the live folder; ``handle`` turns a handle's id into its
    live object of the given class, refusing an unknown id; ``job`` turns a
    job's id into its operation, refusing an unknown id and a job that holds
    none.
    """
    converted = [a for a in alternatives if a.form in _CONVERTED]
    if value is None or not converted:
        # An array's or object's items are decoded as their own values: a
        # record inside one is built as a record alone is.
        array = next((a for a in alternatives if a.form == ARRAY), None)
        if isinstance(value, list) and array is not None:
            items = [
                decode(x, array.items, resolve_path=resolve_path, handle=handle, job=job)
                for x in value
            ]
            return _ARRAY_TYPES[array.name](items) if array.name in _ARRAY_TYPES else items
        mapping = next((a for a in alternatives if a.form == OBJECT), None)
        if isinstance(value, dict) and mapping is not None:
            return {
                k: decode(x, mapping.items, resolve_path=resolve_path, handle=handle, job=job)
                for k, x in value.items()
            }
        return value
    (a,) = converted
    if a.form == PATH:
        return resolve_path(value)
    if a.form == ENUM:
        return value
    if a.form == HANDLE:
        return handle(value, a.cls)
    if a.form == JOB:
        return job(value)
    return a.cls(
        **{
            f: decode(value[f], alts, resolve_path=resolve_path, handle=handle, job=job)
            for f, alts in a.fields
            if f in value
        }
    )
