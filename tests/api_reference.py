# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""``docs/api-reference.md``: the declared API, rendered from the marks and the docstrings.

Every owner of a marked member or published field, with how a caller
reaches it; every member's signature, marks, route and docstring, a member
marked ``engineering`` aside -- a bench or support member, outside what a
researcher's client needs, left out of the public reference; and the
refusals its ``Raises:`` and its doors declare with the REST status each
answers (``_lumascope.rest.problems.declared``); every closed set a marked annotation
names, with its values; every outcome class with its kind, reasons, causes
and status -- a notice's only when a member's ``Raises:`` declares it, since
no other notice is ever an answer; and the tables a reader looks things up in -- the routes, the
events, the facts a saved file states. A fact here has its home in the
code: the file is regenerated, never edited, and
``tests/guards/test_the_api_is_declared.py`` holds it equal to a fresh
render.

The render is the same text on every interpreter the suite runs on: an
annotation is written by ``annotation_text`` rather than ``inspect``,
whose form of a class changes between Python versions, and a default by
``_value_text``.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import functools
import inspect
import json
import re
import sys
import types
import typing

from _lumascope.lib.lumascope_error import (
    Fault,
    LumascopeError,
    RemedyLike,
    _stated,
    defined_classes,
)
from _lumascope.modules import common_utils, settings_paths, wire_encoding
from _lumascope.modules.api_surface import (
    API,
    IN_PROCESS,
    MADE_WHEN_BUILT,
    RAISES_SECTION,
    Admission,
    _to_dict,
    admitted_by_of,
    event_of,
    field_descriptions,
    fields_of,
    field_event,
    is_engineering,
    is_record,
    mark_of,
    markdown_of,
    record_default,
    own_doc,
    raises_of,
    reads_of,
    sets_of,
    stop_of,
)
from _lumascope.modules.exceptions import Notice, Quiet, Refusal, Remedy, ServerRefusedError
from _lumascope.modules.image_utils import _FORMER_KEYS_READ_BACK, FILE_FACTS, FactKind
from _lumascope.modules.lumascope_api.frame_record import FrameRecord
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.run_outcome import RunEndReason
from _lumascope.modules.scope_session import ScopeSession, _owner_of, owned_setting_read
from _lumascope.rest import problems
from _lumascope.rest.app import PREFIX, served
from _lumascope.rest.events import _OFF_THE_STREAM, STREAM_EVENTS, _event_name
from _lumascope.rest.routes import Route, routes
from _lumascope.rest.served import TAKES as SERVED_TAKES
from tests.ast_seams import REPO_ROOT
from tests.hand_written_routes import called_by_a_route
from tests.marked_set import Marked
from tests.settings_fixtures import shipped_template

REFERENCE = REPO_ROOT / 'docs' / 'api-reference.md'
# Set, the guard writes the render to REFERENCE instead of comparing it.
WRITE = 'LVP_WRITE_API_REFERENCE'
REGENERATE = f'{WRITE}=1 python3 -m pytest tests/guards/test_the_api_is_declared.py -k reference'
# A signature longer than this is written one parameter a line.
_LINE = 88
# A path a user cannot import or open: the private package, or the
# checkout's source folder. What a reader is told to use is ``lumascope``.
PRIVATE_PATH = re.compile(r'\b_lumascope\b|(?<![\w/.])src/')
# The fields an outcome carries by its kind: the root's, on every outcome.
# The reference publishes them in the root's entry, never with
# ``@api_fields``: each is a member every REST problem carries already,
# which a published field would add twice
# (``tests/guards/test_an_outcomes_published_fields_reach_its_problem.py``),
# and the root is on the floor layer, which may not import the marker.
OUTCOME_FIELDS: dict[type, tuple[str, ...]] = {
    LumascopeError: ('reason', 'cause', 'title', 'notice_level', 'remedy'),
}

# Each door a member's marks can name, with its meaning, from ``Admission``.
_DOORS = '\n'.join(f'- `{door.value}`: {door.meaning}.' for door in Admission)

_PREFACE = f"""\
# LumaViewPro API reference

<!-- Generated from the code; do not edit. Regenerate: {REGENERATE} -->

Every member and field of the API, rendered from the source: a member is API when it carries `@api` and is not marked `engineering` (a bench or support member, which this reference leaves out), a field when its class names it in `@api_fields`. Anything else is not API, whatever its name, and can change in any release. A member marked *in-process* is API for a caller in the same process (Python) and is kept off the wire. How the API fits together, and how to use it, is the guide: [`api-guide.md`](api-guide.md), and the files its map names under `guide/`. A word used here in a sense of its own (lane, door, holder, activity, arm, committed, chained and the rest) is defined in [Words this guide uses](guide/concepts.md#words-this-guide-uses).

Every name with a section of its own is imported from `lumascope`, as its heading says: `from lumascope import ScopeSession`.

Every entry has an anchor: `<a id="ScopeSession">` for a class, a function or an outcome, `<a id="ScopeSession.create">` for a member or a field. Read the one entry a task needs by its anchor, not the whole file; a class's section opens with a table of its members.

A member's **Raises** is its contract: each outcome class it raises, with the reasons it quotes; a member that raises nothing says so beside its marks, *of its own* when its doors' outcomes are listed. A routed member's *in-process arguments*, beside its marks, are parameters its route does not take: a REST client that sends one is refused [`invalid_request`](#reason-invalid_request). Over REST a run's events are [the event stream](guide/rest.md#the-event-stream), and a call's progress is its job's `progress` ([Jobs](guide/rest.md#jobs)). **Outcomes** lists those with the outcomes of the doors the member enters (a hardware lane, a guarded write, a post-processing build's admission), refusals and faults alike; for a member on the wire, or an in-process one whose entry names the route that carries it, they are **Outcomes by REST status**, under the HTTP status each answers, which leaves out what no route can meet (a `BlockingCallRefusedError`: a REST call runs its member on a thread of its own). A request can also be refused by the server before its member runs: [`invalid_request`](#reason-invalid_request) (422), arguments that do not fit the member, a NaN or an infinity among them, and the other reasons [Every reason](#every-reason) says the server answers; no route lists those. Every outcome a caller can catch by its class, with each reason's cause and status, is under [Outcomes](#outcomes), and every reason, caught or only reported, under [Every reason](#every-reason).

A member's doors are named beside its marks (`enters:`):

{_DOORS}

"""

# How a record crosses, after the preface and its type aliases.
_RECORDS = f"""\
<a id="to_dict"></a>A **record** crosses the wire as its data, unless its entry says it is in-process only; a property it publishes, unless marked in-process, crosses with its fields under its own name. A field shown with `= value` takes that value when it is left out, by a Python maker and in a wire body alike, and one shown with `= ...` a value the record makes as it is built, as its description says; every other field is required. In the same process every record also answers `to_dict()`, *in-process*, for a caller that takes a dict and not a record, such as MATLAB's `struct()`:

{markdown_of(inspect.getdoc(_to_dict))}
"""


def annotation_text(annotation: object) -> str:
    """An annotation as source text, the same on every Python version.

    A string annotation is the source as written; any other is written from
    its parts, a class by its qualified name.

    Raises:
        TypeError: an annotation of a kind this does not write.
    """
    if isinstance(annotation, str):
        return annotation
    if annotation is None or annotation is type(None):
        return 'None'
    if annotation is Ellipsis:
        return '...'
    if isinstance(annotation, (typing.TypeAliasType, typing.TypeVar)):
        return annotation.__name__
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return ' | '.join(annotation_text(a) for a in args)
    if origin is typing.Annotated:
        return annotation_text(args[0])
    if origin is typing.Literal:
        return f'Literal[{", ".join(_value_text(a) for a in args)}]'
    if origin is not None:
        if not args:
            return annotation_text(origin)
        inner = ', '.join(
            f'[{", ".join(annotation_text(i) for i in a)}]'
            if isinstance(a, list)
            else annotation_text(a)
            for a in args
        )
        return f'{annotation_text(origin)}[{inner}]'
    if isinstance(annotation, type):
        # The root declares its remedy by a protocol, since it may not
        # import the one class that satisfies it, which is the published one.
        return Remedy.__name__ if annotation is RemedyLike else annotation.__qualname__
    # A special form (``ClassVar``, ``Final``) is written by typing as its dotted name.
    if repr(annotation).startswith('typing.'):
        return repr(annotation).removeprefix('typing.')
    raise TypeError(f'no source text for the annotation {annotation!r}')


def _value_text(value: object) -> str:
    """A default or a literal as source text: an enum member by its class and name."""
    if isinstance(value, enum.Enum):
        return f'{type(value).__qualname__}.{value.name}'
    # A record made with no arguments is named so: its fields' own defaults
    # are under its entry, not spelled out again here.
    cls = type(value)
    if (
        is_record(cls)
        and all(
            p.default is not inspect.Parameter.empty
            for p in inspect.signature(cls).parameters.values()
        )
        and cls() == value
    ):
        return f'{cls.__qualname__}()'
    text = repr(value)
    if ' at 0x' in text:
        raise TypeError(f'no source text for the value {text}, which names an address')
    return text


def _uses(text: str, aliases: dict[str, str]) -> set[str]:
    """Every name an annotation's text uses, through the aliases it names."""
    found = _names(text)
    for alias in found & aliases.keys():
        found |= _uses(aliases[alias], aliases)
    return found


def _names(text: str) -> set[str]:
    """Every name an annotation's text uses."""
    found = set()
    for node in ast.walk(ast.parse(text, mode='eval')):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found |= _names(node.value)
    return found


def _callback_arguments(text: str) -> set[str]:
    """Every name an annotation's text uses as an argument of a ``Callable`` in it."""
    inside = set()
    for node in ast.walk(ast.parse(text, mode='eval')):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == 'Callable'
            and isinstance(node.slice, ast.Tuple)
            and isinstance(node.slice.elts[0], ast.List)
        ):
            inside |= {n for arg in node.slice.elts[0].elts for n in _names(ast.unparse(arg))}
    return inside


def member_function(value: object) -> typing.Callable | None:
    """The function a member's value calls: a property's getter, a classmethod's function; None for a field."""
    if isinstance(value, property):
        return value.fget
    if isinstance(value, (classmethod, staticmethod)):
        return value.__func__
    return value if inspect.isfunction(value) else None


def _field_annotation(cls: type, name: str) -> str | None:
    """A field's declared type, read as the wire reads it and written by this module's ``annotation_text``."""
    annotation = wire_encoding.field_annotation(cls, name)
    return None if annotation is inspect.Parameter.empty else annotation_text(annotation)


def _parameter(parameter: inspect.Parameter) -> str:
    text = parameter.name
    if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
        text = f'*{text}'
    elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
        text = f'**{text}'
    annotated = parameter.annotation is not inspect.Parameter.empty
    if annotated:
        text += f': {annotation_text(parameter.annotation)}'
    if parameter.default is not inspect.Parameter.empty:
        text += (
            f' = {_value_text(parameter.default)}'
            if annotated
            else f'={_value_text(parameter.default)}'
        )
    return text


def signature_text(name: str, function: typing.Callable, *, decorator: str | None = None) -> str:
    """A member's signature as a ``def`` line, wrapped one parameter a line when long."""
    signature = inspect.signature(function)
    parts, starred, positional_only = [], False, False
    for parameter in signature.parameters.values():
        if positional_only and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY:
            parts.append('/')
            positional_only = False
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            positional_only = True
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY and not starred:
            parts.append('*')
        if parameter.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_POSITIONAL):
            starred = True
        parts.append(_parameter(parameter))
    if positional_only:
        parts.append('/')
    returned = signature.return_annotation
    tail = '' if returned is inspect.Signature.empty else f' -> {annotation_text(returned)}'
    line = f'def {name}({", ".join(parts)}){tail}'
    if len(line) > _LINE:
        line = f'def {name}(\n' + ''.join(f'    {p},\n' for p in parts) + f'){tail}'
    return line if decorator is None else f'@{decorator}\n{line}'


@dataclasses.dataclass(frozen=True)
class _Owner:
    """A section of the reference: a class, or a module's functions."""

    owner: type | types.ModuleType
    name: str
    items: tuple[Marked, ...]


@dataclasses.dataclass
class _Index:
    """What the render looks up across owners, built once from the declared API."""

    universe: dict[str, type]
    outcomes: dict[str, type[LumascopeError]]
    # Each class's name -> the marked items whose annotations name it, by edge.
    named_by: dict[str, dict[str, list[str]]]
    # (owner class, member name) -> its routes.
    routes: dict[tuple[type, str], list[Route]]
    # Each sub-object's class -> its Python path and its wire path.
    reached: dict[type, tuple[str, str]]
    handed_out: frozenset[type]
    # Each record's name -> the members and fields that deliver it as an event.
    delivers: dict[str, list[str]]
    # Every outcome class a member's ``Raises:`` names: what a member can answer.
    answers: frozenset[str]
    # The outcome classes ``lumascope`` publishes (``published_outcomes``),
    # by name: what a caller can catch.
    published_outcomes: dict[str, type[LumascopeError]]
    # Each record that has no wire form -> what in it has none, by the
    # wire encoder's own verdict (``wire_gaps``), its own fields by name.
    in_process_only: dict[type, list[str]]


def _edges(item: Marked) -> list[tuple[str, str]]:
    """``(edge, annotation text)``: a field's annotation, or a member's return and parameters."""
    function = member_function(item.value)
    if item.field or function is None:
        text = _field_annotation(item.owner, item.member)
        return [] if text is None else [('field', text)]
    signature = inspect.signature(function)
    edges = []
    if signature.return_annotation is not inspect.Signature.empty:
        edges.append(('return', annotation_text(signature.return_annotation)))
    for parameter in signature.parameters.values():
        if parameter.annotation is not inspect.Parameter.empty:
            edges.append(('parameter', annotation_text(parameter.annotation)))
    return edges


def outcome_classes() -> dict[str, type[LumascopeError]]:
    """Every outcome class a project module defines at its top level, by name, a private one aside.

    Only those: a class a test defines under the root is held by Python
    while the suite runs, and is no part of the API; a private one is its
    module's own (a driver's fault caught inside the driver, the umbrella
    mixin).
    """
    found = {}
    for cls in defined_classes():
        if cls.__name__.startswith('_'):
            continue
        module = sys.modules.get(cls.__module__)
        if cls.__module__.split('.')[0] not in wire_encoding.PROJECT_PACKAGES:
            continue
        if module is None or getattr(module, cls.__qualname__, None) is not cls:
            continue
        found[cls.__name__] = cls
    return found


def _index(marked: dict[str, Marked], universe: dict[str, type], aliases: dict[str, str]) -> _Index:
    named_by: dict[str, dict[str, list[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    delivers: dict[str, list[str]] = collections.defaultdict(list)
    answers: set[str] = set()
    entered: set[Admission] = set()
    for item in (marked[k] for k in sorted(marked)):
        key = entry_key(item)
        function = None if item.field else member_function(item.value)
        if function is not None:
            answers |= {name for name, _ in raises_of(inspect.getdoc(function) or '')}
            entered |= set(admitted_by_of(item.value))
        for edge, text in _edges(item):
            handed = _callback_arguments(text) if edge == 'parameter' else set()
            for used in sorted(_uses(text, aliases) & universe.keys()):
                # A parameter that is a callback taking the record hands
                # the record out; the member does not take one.
                named = 'callback' if used in handed else edge
                if key not in named_by[used][named]:
                    named_by[used][named].append(key)
        record = None if item.field else event_of(item.value)
        if record is not None:
            delivers[record.__name__].append(key)
    for field in dataclasses.fields(RunEvents):
        record = field_event(RunEvents, field.name)
        if record is not None:
            delivers[record.__name__].append(f'RunEvents.{field.name}')
    classes, project_aliases = wire_encoding.project_classes(), wire_encoding.project_aliases()
    handed_out = wire_encoding.handed_out(ScopeSession, classes, project_aliases)
    found_routes: dict[tuple[type, str], list[Route]] = collections.defaultdict(list)
    for root in (ScopeSession, *sorted(handed_out, key=lambda c: c.__name__)):
        for route in routes(root, handed_out=handed_out):
            found_routes[(route.owner, route.member.name)].append(route)
    reached = {ScopeSession: ('session', f'{PREFIX}/')}
    queue = collections.deque([ScopeSession])
    while queue:
        cls = queue.popleft()
        path, wire = reached[cls]
        for member in wire_encoding.wire_members(cls, classes, project_aliases):
            if member.segment is not None and member.segment not in reached:
                reached[member.segment] = (f'{path}.{member.name}', f'{wire}{member.name}/')
                queue.append(member.segment)
    in_process_only = {}
    for cls in universe.values():
        if is_record(cls):
            held = _without_wire_form(cls, wire_encoding.wire_gaps(cls, classes, project_aliases))
            if held:
                in_process_only[cls] = held
    outcomes = outcome_classes()
    doors = {
        name
        for door in entered
        for name, _ in raises_of(inspect.getdoc(problems.DOORS[door]) or '')
    }
    return _Index(
        universe=universe,
        outcomes=outcomes,
        named_by=named_by,
        routes=found_routes,
        reached=reached,
        handed_out=handed_out,
        delivers=delivers,
        answers=frozenset(answers),
        published_outcomes=published_outcomes(
            answers
            | doors
            | {n for n, edges in named_by.items() if n in outcomes and edges.get('return')},
            outcomes,
        ),
        in_process_only=in_process_only,
    )


# Raised before a member's body runs, so named in no member's ``Raises:``,
# yet met by an in-process caller: each published, with where it is met.
# ``tests/guards/test_the_public_face_is_generated.py`` holds each still
# raised there.
RAISED_BEFORE_A_BODY = {
    'ArgumentTypeRefusedError': 'the argument check every member runs before its body',
    'NoWireFormError': "a record's `to_dict()`",
}


def published_outcomes(
    declared: set[str], outcomes: dict[str, type[LumascopeError]]
) -> dict[str, type[LumascopeError]]:
    """The outcome classes a caller can catch or is handed, by name: what ``lumascope`` publishes.

    A class a published member's ``Raises:`` or a door it enters names, or
    a member returns (*declared*), one ``RAISED_BEFORE_A_BODY``
    lists, every base of those, and the root. Every other outcome reaches
    no caller as its class: it is only reported, as a ``Notification`` that
    carries its reason and title, or caught inside the API. Its reasons are
    still rows of the reference's reason table.
    """
    found = {LumascopeError.__name__: LumascopeError}
    for name in sorted(declared | RAISED_BEFORE_A_BODY.keys()):
        for base in outcomes[name].__mro__:
            if base.__name__ in outcomes and outcomes[base.__name__] is base:
                found[base.__name__] = base
    return found


def _without_wire_form(cls: type, gaps: list[str]) -> list[str]:
    """What each gap names, ``Owner.name``, or ``name`` for one of *cls*'s own; in order, once."""
    names = []
    for gap in gaps:
        where = gap.split(':', 1)[0].split(' ', 1)[0]
        owner, _, name = where.partition('.')
        shown = name if name and owner == cls.__name__ else where
        if shown not in names:
            names.append(shown)
    return names


def entry_key(item: Marked) -> str:
    """An item's name in the reference: a function by its own name, which is its name in ``lumascope``; a member or field by its class's."""
    return item.member if item.at_top_level else f'{item.owner_name}.{item.member}'


def _anchor(key: str) -> str:
    return f'<a id="{key}"></a>'


def _links(keys: list[str]) -> str:
    return ', '.join(f'[`{k}`](#{k})' for k in keys)


def _has_a_section(owner: str, index: _Index) -> bool:
    """Whether *owner*, a name that keys an item, has a section: every name but an outcome the rule leaves out."""
    return owner not in index.outcomes or owner in index.published_outcomes


def _reached(cls: type, index: _Index) -> list[str]:
    """How a caller comes to hold *cls*: its path from the session, its handle, and what names it."""
    lines = []
    if cls in index.reached and cls is not ScopeSession:
        path, wire = index.reached[cls]
        lines.append(f'Reached through `{path}`; on the wire, `{wire}`.')
    if cls is ScopeSession:
        lines.append(
            'Made by [`ScopeSession.create`](#ScopeSession.create); every member below is on '
            f'the wire under `{PREFIX}/` unless it is in-process.'
        )
    if cls in index.handed_out:
        lines.append(
            f'A wire client holds one as a handle: `{PREFIX}/handles/{cls.__name__}/{{handle_id}}/`.'
        )
    named = index.named_by.get(cls.__name__, {})
    delivered = index.delivers.get(cls.__name__, [])
    for edge, words in (
        ('return', 'Returned by'),
        ('field', 'Held in'),
        ('parameter', 'Taken by'),
        ('callback', 'Handed to a callback of'),
    ):
        # A member or field that delivers the record is named once, as its
        # deliverer; a field of an outcome with no section is not linked.
        keys = [
            k
            for k in named.get(edge, [])
            if not k.startswith(f'{cls.__name__}.')
            and k not in delivered
            and _has_a_section(k.partition('.')[0], index)
        ]
        if keys:
            lines.append(f'{words}: {_links(keys)}.')
    if delivered:
        lines.append(f'Delivered by: {_links(delivered)}.')
    return lines


def _untaken(item: Marked, routes: list[Route]) -> list[str]:
    """A routed member's parameters its route does not take: its signature's, less those a wire client sends.

    The wire drops a parameter three ways (declared in-process, filled by the
    host, a live object no route hands out); this reads what the route takes,
    so it names every one of them.
    """
    if not routes or isinstance(item.value, property):
        return []
    taken = {p.name for route in routes for p in route.member.parameters}
    signature = inspect.signature(member_function(item.value))
    return [n for n in signature.parameters if n not in ('self', 'cls') and n not in taken]


def _marks(item: Marked, routes: list[Route]) -> list[str]:
    value = item.value
    marks = []
    if item.tag == IN_PROCESS:
        marks.append('in-process')
    if reads_of(value):
        marks.append('reads (changes nothing)')
    if sets_of(value):
        marks.append(f'sets [`{sets_of(value)}`](#{item.owner_name}.{sets_of(value)})')
    if stop_of(value):
        marks.append(f'stopped by [`{stop_of(value)}`](#{stop_of(value)})')
    untaken = _untaken(item, routes)
    if untaken:
        names = ', '.join(f'`{n}`' for n in untaken)
        marks.append(f'in-process arguments: {names}')
    if admitted_by_of(value):
        doors = ', '.join(f'`{d.value}`' for d in admitted_by_of(value))
        marks.append(f'enters: {doors}')
    record = event_of(value)
    if record is not None:
        marks.append(f'event: [`{record.__name__}`](#{record.__name__})')
    return marks


def _route_text(route: Route) -> str:
    """A route as the reference names it, ``METHOD /path``."""
    return f'{route.method.upper()} {PREFIX}/{served(route)[0]}'


def _route_fact(route: Route, item: Marked) -> str:
    """The route's line: a setter's ``PUT`` answers its read after the write, not the setter's own return."""
    line = f'Route: `{_route_text(route)}`'
    if route.sets is None:
        return line + '.'
    read = f'[`{route.sets.name}`](#{item.owner_name}.{route.sets.name})'
    return f'{line}; it answers {read} as read after the write, not what this member returns.'


# Said before a job route's outcomes: the route answers the job whatever the
# operation meets, so a status listed is the route's only when the call raises it.
JOB_OUTCOMES = (
    "The route answers the operation's job, `202` while it runs and `200` once it has "
    'ended. An outcome below is the '
    "route's answer when the call raises it, and otherwise the error the job ends with "
    "([Jobs](guide/rest.md#jobs)); the member's **Raises** says which."
)


def _reason_link(reason: str) -> str:
    """*reason* linked to its row of the reason table."""
    return f'[`{reason}`](#reason-{reason})'


def _said(name: str, reasons: list[str]) -> str:
    return f'[`{name}`](#{name})' + (
        f': {", ".join(map(_reason_link, reasons))}' if reasons else ''
    )


def _outcomes(doc: str, item: Marked, index: _Index) -> str:
    """The outcomes a member's ``Raises:`` and its doors declare: by the REST status each answers, for a member on the wire."""
    found = index.routes.get((item.owner, item.member), [])
    on_the_wire = bool(found) or (item.owner, item.member) in called_by_a_route()
    declared = problems.declared(
        doc, index.outcomes, admitted_by_of(item.value), on_the_wire=on_the_wire
    )
    if not declared:
        return ''
    if on_the_wire:
        lines = [
            f'- {status}: ' + '; '.join(_said(n, r) for n, r in response['x-outcomes'].items())
            for status, response in declared.items()
        ]
        lead = [JOB_OUTCOMES] if any(r.member.returns_job for r in found) else []
        return '\n\n'.join(['**Outcomes by REST status**', *lead, '\n'.join(lines)])
    merged: dict[str, list[str]] = {}
    for response in declared.values():
        for name, reasons in response['x-outcomes'].items():
            said = merged.setdefault(name, [])
            said += [r for r in reasons if r not in said]
    return '**Outcomes**\n\n' + '\n'.join(f'- {_said(n, r)}' for n, r in merged.items())


def _member(item: Marked, index: _Index) -> str:
    key = entry_key(item)
    value = item.value
    function = member_function(value)
    if isinstance(value, property):
        returned = inspect.signature(function).return_annotation
        code = f'{item.member}: {annotation_text(returned)}  # property'
    else:
        decorator = (
            'classmethod'
            if isinstance(value, classmethod)
            else 'staticmethod'
            if isinstance(value, staticmethod)
            else None
        )
        code = signature_text(item.member, function, decorator=decorator)
    heading = f'## `lumascope.{key}`' if item.at_top_level else f'### `{key}`'
    parts = [f'{_anchor(key)}\n{heading}', f'```python\n{code}\n```']
    facts = []
    routes = index.routes.get((item.owner, item.member), [])
    marks = _marks(item, routes)
    if marks:
        facts.append('Marks: ' + '; '.join(marks) + '.')
    for route in routes:
        facts.append(_route_fact(route, item))
    doc = inspect.getdoc(function) or ''
    # A section that is the one line ``Nothing.`` is said with the facts, not as a heading of its own.
    section = RAISES_SECTION.search(doc)
    raises_nothing = section is not None and section.group(1).strip() == 'Nothing.'
    outcomes = _outcomes(doc, item, index)
    # A member that raises nothing itself can still meet its doors' outcomes,
    # and an entry is read alone, so its first word on failure names them.
    if raises_nothing:
        facts.append('Raises nothing of its own; see Outcomes.' if outcomes else 'Raises nothing.')
    if facts:
        parts.append('  \n'.join(facts))
    if doc:
        parts.append(markdown_of(doc, leave_out=('Raises',) if raises_nothing else ()))
    if outcomes:
        parts.append(outcomes)
    return '\n\n'.join(parts)


def _fields(owner: _Owner) -> str:
    fields = [i for i in owner.items if i.field]
    if not fields:
        return ''
    described = field_descriptions(owner.owner)
    record = is_record(owner.owner)
    lines = []
    for item in fields:
        key = f'{owner.name}.{item.member}'
        text = _field_annotation(owner.owner, item.member)
        default = record_default(owner.owner, item.member) if record else inspect.Parameter.empty
        if text is not None and default is MADE_WHEN_BUILT:
            text += ' = ...'
        elif text is not None and default is not inspect.Parameter.empty:
            text += f' = {_value_text(default)}'
        typed = f': `{text}`' if text is not None else ''
        words = (
            markdown_of(described[item.member]) if item.member in described else '(no description)'
        )
        lines.append(f'- {_anchor(key)}`{item.member}`{typed} -- {words}')
    return '**Fields**\n\n' + '\n'.join(lines)


def _members_table(owner: _Owner) -> str:
    """A table of *owner*'s members, each linked to its entry beside its docstring's first paragraph.

    The first paragraph, not the first line: a summary that wraps would
    otherwise end mid-sentence.
    """
    members = [i for i in owner.items if not i.field]
    if not members:
        return ''
    rows = []
    for item in members:
        key = entry_key(item)
        summary = (inspect.getdoc(member_function(item.value)) or '').split('\n\n')[0]
        cell = markdown_of(summary).replace('\n', ' ').replace('|', '\\|')
        rows.append(f'| [`{item.member}`](#{key}) | {cell} |')
    return '| Member | Summary |\n|---|---|\n' + '\n'.join(rows)


def _kind(cls: type) -> str:
    for kind, words in (
        (Quiet, 'quiet outcome'),
        (Refusal, 'refusal'),
        (Notice, 'notice'),
        (Fault, 'fault'),
    ):
        if issubclass(cls, kind):
            return f'the {words} kind' if cls is kind else f'a {words}'
    return 'a subject: never raised itself'


def _with_kind_fields(owner: _Owner) -> _Owner:
    """*owner* with the fields its class carries by its kind (``OUTCOME_FIELDS``) added to its own."""
    carried = OUTCOME_FIELDS.get(owner.owner, ())
    fields = tuple(Marked(owner.owner, owner.name, f, API, field=True) for f in carried)
    return _Owner(owner.owner, owner.name, owner.items + fields)


def _root() -> str:
    """The root's entry: the first paragraph of its docstring, and the fields every outcome carries."""
    name = LumascopeError.__name__
    return '\n\n'.join(
        [
            f'{_anchor(name)}\n### `lumascope.{name}`',
            'Bases `BaseException`. Every outcome class carries its fields.',
            markdown_of(own_doc(LumascopeError).split('\n\n')[0]),
            _fields(_with_kind_fields(_Owner(LumascopeError, name, ()))),
        ]
    )


def _reasons(cls: type, index: _Index) -> str:
    """Each reason's cause, and its REST status -- none for a notice no member's ``Raises:`` names, which is only reported.

    One line when every reason shares its cause and status, as a fault's
    and most classes' do; a table only where they differ.
    """
    # A subclass carries its parent's reasons; a kind and a subject carry none.
    causes = getattr(cls, 'causes', None)
    if not causes:
        return ''
    reported = issubclass(cls, Notice) and cls.__name__ not in index.answers
    # Each reason -> (its cause's value, or None; its REST status, or None when only reported).
    answers = {
        reason: (
            None if cause is None else cause.value,
            None if reported else problems._status_of(cls, reason),
        )
        for reason, cause in sorted(causes.items())
    }
    if len(set(answers.values())) == 1:
        cause, status = next(iter(answers.values()))
        named = ', '.join(f'`{reason}`' for reason in answers)
        label = 'Reason' if len(answers) == 1 else 'Reasons'
        said_cause = 'no cause' if cause is None else f'cause {cause}'
        said_status = 'reported, never an answer' if status is None else f'REST {status}'
        return f'{label} {named}: {said_cause}, {said_status}.'
    rows = [
        f'| `{reason}` | {cause or "--"} | {status or "reported, never an answer"} |'
        for reason, (cause, status) in answers.items()
    ]
    return '| Reason | Cause | REST status |\n|---|---|---|\n' + '\n'.join(rows)


# Outcomes met by a caller who cannot catch them by name, each said by where
# it is met in place of a REST status: the server's own refusals carry their
# statuses (``problems._SERVER_STATUS``), and the import's refusal is raised
# before ``lumascope`` exists.
_MET_BEFORE_A_MEMBER = {
    'PackagesNotAsPinnedError': 'refuses `import lumascope`',
}


# What a reason only a listener and the log are given says in the *Answer* column.
_REPORTED = 'reported, never an answer'


def _answer(reason: str, carriers: list[type], index: _Index) -> str:
    """What *reason* is to a caller: the REST status a member or the server answers it with, or reported only."""
    for cls in carriers:
        if cls.__name__ in _MET_BEFORE_A_MEMBER:
            return _MET_BEFORE_A_MEMBER[cls.__name__]
        server = issubclass(cls, ServerRefusedError)
        if server or cls.__name__ in index.published_outcomes:
            if issubclass(cls, Notice) and cls.__name__ not in index.answers:
                continue
            return f'REST {problems._status_of(cls, reason)}' + (', the server' if server else '')
    return _REPORTED


# Where one entry of a class's reason list ends and the next begins: a reason
# named at the start of a list item or of a sentence.
_NEXT_REASON = re.compile(r"(?:^|\n|(?<=[.;:]) )(?:- )?(?=``'\w+'``)")
_LISTED_REASON = re.compile(r"``'(\w+)'`` -- (.+)", re.DOTALL)


def _listed_reasons(cls: type) -> dict[str, str]:
    """What each reason means where *cls*'s docstring lists it: in its ``reason`` attribute."""
    words = field_descriptions(cls).get('reason', '')
    entries = (_LISTED_REASON.match(part) for part in _NEXT_REASON.split(words))
    return dict(entry.groups() for entry in entries if entry)


def _first_sentence(doc: str) -> str:
    return re.split(r'(?<=\.)\s', ' '.join(doc.split('\n\n')[0].split()))[0]


def _as_a_sentence(words: str) -> str:
    return f'{words[0].upper()}{words[1:].rstrip(".;")}.'


def _reason_meaning(reason: str, carriers: list[type]) -> str:
    """What a reported-only *reason* means, from where the code says it.

    Its class's reason list; else, for each class carrying that reason
    alone, the class's first sentence; else, for the way a run ended,
    ``RunEndReason``'s meaning.

    Raises:
        ValueError: none of the three says it, so the reference would list
            a reason no reader can look up.
    """
    for cls in carriers:
        if reason in (listed := _listed_reasons(cls)):
            return _as_a_sentence(listed[reason])
    alone = [own_doc(cls) for cls in carriers if list(cls.causes) == [reason]]
    if said := ' '.join(_first_sentence(doc) for doc in alone if doc):
        return said
    if reason in set(RunEndReason):
        return _as_a_sentence(RunEndReason(reason).meaning)
    raise ValueError(
        f'{reason!r} is only reported and nothing says what it means: write it in the '
        f'reason list of {", ".join(c.__name__ for c in carriers)}'
    )


def _reason_table(index: _Index) -> str:
    """Every reason any outcome carries, published class or not: its kind, cause, answer, title and level, and what a reported-only one means.

    A reason means one thing wherever it is carried (``LumascopeError``'s
    check), so one row says it; a class a caller can catch is named beside
    it.
    """
    carried: dict[str, list[type]] = collections.defaultdict(list)
    for _, cls in sorted(index.outcomes.items()):
        for reason in getattr(cls, 'causes', None) or {}:
            if cls not in carried[reason]:
                carried[reason].append(cls)
    rows = []
    for reason, carriers in sorted(carried.items()):
        first = carriers[0]
        kind = _kind(first).removeprefix('a ')
        cause = first.causes[reason]
        title = next(
            (t for c in carriers if (t := _stated(c, reason, 'title', 'titles')) is not None),
            None,
        )
        level = _stated(first, reason, 'notice_level', 'notice_levels')
        named = ', '.join(
            f'[`{c.__name__}`](#{c.__name__})'
            for c in carriers
            if c.__name__ in index.published_outcomes
        )
        answer = _answer(reason, carriers, index)
        means = _reason_meaning(reason, carriers) if answer == _REPORTED else None
        cells = [
            f'<a id="reason-{reason}"></a>`{reason}`',
            kind,
            '--' if cause is None else cause.value,
            answer,
            '--' if title is None else title.replace('|', '\\|'),
            '--' if level is None else level.value,
            named or '--',
            '--' if means is None else markdown_of(means).replace('|', '\\|'),
        ]
        rows.append('| ' + ' | '.join(cells) + ' |')
    head = (
        '| Reason | Kind | Cause | Answer | Title | Level | Class | Means |\n'
        '|---|---|---|---|---|---|---|---|\n'
    )
    return head + '\n'.join(rows)


def _class(owner: _Owner, index: _Index, *, outcome: bool = False) -> str:
    cls = owner.owner
    level = '###' if outcome else '##'
    parts = [f'{_anchor(owner.name)}\n{level} `lumascope.{owner.name}`']
    facts = []
    if outcome:
        bases = ', '.join(
            f'`{b.__name__}`' for b in cls.__bases__ if not b.__name__.startswith('_')
        )
        kind = _kind(cls)
        facts.append(f'{kind[0].upper()}{kind[1:]}; bases {bases}.')
    elif cls in index.in_process_only:
        held = index.in_process_only[cls]
        delivering = {k for keys in index.delivers.values() for k in keys}
        callbacks = [n for n in held if f'{owner.name}.{n}' in delivering]
        others = [n for n in held if n not in callbacks]
        if others:
            verb = 'has' if len(others) == 1 else 'have'
            names = ', '.join(f'`{n}`' for n in others)
            facts.append(f'In-process only: {names} {verb} no wire form.')
        if callbacks:
            names = ', '.join(f'`{n}`' for n in callbacks)
            facts.append(
                f'In-process only: {names}, callbacks a Python caller hands the run. '
                'A REST client hears their events as [Events](#events) says, '
                'most on the event stream.'
            )
    elif is_record(cls):
        facts.append('A record ([`to_dict()`](#to_dict)).')
    facts += _reached(cls, index)
    if facts:
        parts.append('  \n'.join(facts))
    doc = own_doc(cls)
    if doc:
        # A published field is told once, under Fields with its type: an
        # outcome's Attributes keeps what Fields does not list (its reasons,
        # an unpublished ``value``).
        published = {i.member for i in owner.items if i.field}
        leave_out = () if outcome else ('Attributes',)
        parts.append(markdown_of(doc, leave_out=leave_out, leave_out_attributes=published))
    for text in (_members_table(owner), _fields(owner), _reasons(cls, index) if outcome else ''):
        if text:
            parts.append(text)
    for item in owner.items:
        if not item.field:
            parts.append(_member(item, index))
    return '\n\n'.join(parts)


def _closed_sets(index: _Index) -> list[type[enum.Enum]]:
    """Every enum a marked annotation names, by name."""
    found = [index.universe[n] for n in index.named_by if n in index.universe]
    return sorted((c for c in found if issubclass(c, enum.Enum)), key=lambda c: c.__name__)


def _closed_set(cls: type[enum.Enum], index: _Index) -> str:
    parts = [f'{_anchor(cls.__name__)}\n### `lumascope.{cls.__name__}`']
    facts = _reached(cls, index)
    if facts:
        parts.append('  \n'.join(facts))
    doc = own_doc(cls)
    if doc:
        parts.append(markdown_of(doc))
    parts.append('\n'.join(_closed_value(m) for m in cls))
    return '\n\n'.join(parts)


def _closed_value(member: enum.Enum) -> str:
    """A closed set's value, its member's name where spelled otherwise, and its meaning where it carries one."""
    line = f'- `{member.value}`'
    if member.name != member.value.upper():
        line += f' (`{member.name}`)'
    meaning = getattr(member, 'meaning', None)
    return line if meaning is None else f'{line} -- {markdown_of(meaning)}.'


def _routes_table(index: _Index) -> str:
    rows = []
    for (owner, member), found in index.routes.items():
        for route in found:
            method, path = _route_text(route).split(' ', 1)
            rows.append(
                (path, method, f'[`{owner.__name__}.{member}`](#{owner.__name__}.{member})')
            )
    lines = [f'| `{method}` | `{path}` | {member} |' for path, method, member in sorted(rows)]
    return '| Method | Path | Member |\n|---|---|---|\n' + '\n'.join(lines)


# What carries an event to a REST client, as the Events table's last cell says it.
_CARRIED_BY = {
    'event stream': 'event stream',
    'live view': 'live view ([The live view and files](guide/rest.md#the-live-view-and-files))',
    'files': (
        "not sent; a run's images are its files "
        '([The live view and files](guide/rest.md#the-live-view-and-files))'
    ),
}


def _events_table(index: _Index) -> str:
    rows = []
    for record, keys in index.delivers.items():
        for key in keys:
            member = key.rsplit('.', 1)[1]
            name = _event_name(member)
            stream = _CARRIED_BY[_OFF_THE_STREAM.get(name, 'event stream')]
            rows.append((name, key, record, stream))
    lines = [
        f'| `{name}` | [`{key}`](#{key}) | [`{record}`](#{record}) | {stream} |'
        for name, key, record, stream in sorted(rows)
    ]
    own = [f'| `{name}` | {words} |' for name, words in sorted(STREAM_EVENTS.items())]
    return (
        'Each event, the member or `RunEvents` field that delivers it, its record (the one argument '
        "its callback is handed; the status listener's is handed none and reads `status`), and what "
        'carries it to a REST client.\n\n'
        '| Event | Delivered by | Record | Over REST |\n|---|---|---|---|\n'
        + '\n'.join(lines)
        + '\n\nThe events the event stream sends of its own, which no member delivers.\n\n'
        '| Event | What it says |\n|---|---|\n' + '\n'.join(own)
    )


def _fact_fields(fact) -> str:
    """A structured fact's fields, and what an entry is keyed by, for its row."""
    fields = ', '.join(f'`{field}`' for field in fact.fields)
    if fact.keyed_by is None:
        return fields or '--'
    return f'keyed by {fact.keyed_by}' + (f': {fields}' if fields else '')


def _fact_formerly(fact) -> str:
    """The keys a shipped file states a fact under other than its own, each
    with the last build that wrote it, the fields it named otherwise,
    and whether LumaViewPro reads it."""
    return (
        '; '.join(
            f'`{former.key}` through {former.through}, '
            + ''.join(f'`{then}` as `{today}`, ' for then, today in former.fields)
            + ('read back' if former.key in _FORMER_KEYS_READ_BACK else 'in the view only')
            for former in fact.formerly
        )
        or '--'
    )


def _fact_means(key: str, fact) -> str:
    """What a fact is: the ``FrameRecord`` field of its key, linked, or its own ``means``.

    Raises:
        ValueError: The fact has both, so the table would say it twice, or
            neither, so the table would not say it.
    """
    field = key in fields_of(FrameRecord)
    if field == (fact.means is not None):
        said = 'both a FrameRecord field and its own means' if field else 'neither'
        raise ValueError(f'the file fact {key} has {said}; give it exactly one')
    return f'[`FrameRecord.{key}`](#FrameRecord.{key})' if field else fact.means


def _file_facts_table() -> str:
    lines = [
        f'| `{key}` | {_fact_means(key, fact)} | {fact.kind.value} | '
        f'{f"`{fact.plane}`" if fact.plane else "--"} | '
        f'{fact.unit or "--"} | {"yes" if fact.dropped_by_a_sum else "no"} | {_fact_fields(fact)} | '
        f'{_fact_formerly(fact)} |'
        for key, fact in FILE_FACTS.items()
    ]
    kinds = '\n'.join(f'- `{kind.value}`: {kind.meaning}.' for kind in FactKind)
    return (
        "Every fact a saved file's record can state, one row each, in the order the writer "
        'writes them. The columns:\n\n'
        "- **Key**: the fact's name in the record.\n"
        '- **Means**: what the fact is; a link is the `FrameRecord` field of the same key, '
        'which says.\n'
        '- **Kind**: what the fact describes, one of the kinds below.\n'
        "- **Plane key** and **Unit**: its name in the file's Plane block, and the unit written "
        'beside it there. `--` under Plane key is a fact kept elsewhere in the file, or one '
        'whose Means names its Plane keys; its unit, where it has one, is in its key.\n'
        '- **Dropped by a sum**: whether an image made by adding frames leaves it out.\n'
        '- **Fields**: the parts of a fact that has several. A file states a field only when it '
        'has a value, and shows a person each as its own `key.field` pair '
        '(`labware.well_label`; an entry of a keyed fact `key.<key>.field`).\n'
        '- **Formerly**: a key older files state it under. *Read back*: '
        "`read_file_record` returns it under today's key and fields. *In the view only*: "
        'only the `key = value` text a person reads has the old key.\n\n'
        'The kinds:\n\n' + kinds + '\n\n'
        '| Key | Means | Kind | Plane key | Unit | Dropped by a sum | Fields | Formerly |\n'
        '|---|---|---|---|---|---|---|---|\n' + '\n'.join(lines)
    )


def _number(value: float) -> str:
    return f'{value:g}'


def _takes(rule: typing.Callable) -> str:
    """What a setting's range rule takes, from the row's own numbers or its ``takes``.

    Raises:
        ValueError: a row neither its numbers nor a ``takes`` says, so the
            reference cannot render without one.
    """
    if isinstance(rule, functools.partial):
        found, func = rule.keywords, rule.func
        if 'takes' in found:
            return found['takes']
        if func is settings_paths._or_none:
            return 'None, or ' + _takes(rule.args[0])
        if func is settings_paths._refuse_below:
            return ('at least ' if found['inclusive'] else 'above ') + _number(found['floor'])
        if func is settings_paths._refuse_non_count:
            return 'a whole number of at least 1'
        if func is settings_paths._refuse_outside:
            low, high = (_number(n) for n in found['limits'])
            span = (
                f'above {low} and at most {high}'
                if found.get('low_open')
                else f'between {low} and {high}'
            )
            whole = found.get('whole') or found.get('count')
            return f'a whole number {span}' if whole else span
        if func is settings_paths._refuse_unless_member:
            offered = found.get('within') or tuple(found['closed_set'])
            return 'one of ' + ', '.join(f'`{m.value}`' for m in offered)
    raise ValueError(f'a range row with no words: {rule!r}; give it a takes')


def _setting_kind(path: str, shipped: object) -> str:
    kind = settings_paths._kind(shipped)
    if kind != 'null':
        return kind
    return ' or '.join([*(settings_paths.nullable_kinds_for(path) or ()), 'null'])


def _setting_takes(path: str, shipped: object) -> str:
    rule = settings_paths._range_for(path)
    if rule is not None:
        return _takes(rule)
    if path in SERVED_TAKES:
        return SERVED_TAKES[path]
    if _setting_kind(path, shipped) == 'bool':
        return 'true or false'
    if path in settings_paths.BOUND_AT_USE:
        return 'any finite number; a move past travel is refused ([`MotionAPI.axis_limits`](#MotionAPI.axis_limits))'
    return '--'


def setting_member_mark(path: str) -> str | None:
    """The mark of the member that writes *path*: ``API`` or ``IN_PROCESS`` when the reference has its entry, which says what the setting means; None when no member writes it or the one that does is unpublished."""
    member = settings_paths.member_for(path)
    if member is None:
        return None
    return mark_of(getattr(_owner_of(member), member.name))


def _written_by(path: str) -> str:
    member = settings_paths.member_for(path)
    if member is not None:
        # As set_setting refuses it: a member no wire carries is the host's.
        mark = setting_member_mark(path)
        key = f'{member.owner}.{member.name}'
        if mark == API:
            return f'[`{key}`](#{key})'
        if mark == IN_PROCESS:
            return f'[`{key}`](#{key}), in-process: the application hosting the scope only'
        return 'the application hosting the scope only'
    if settings_paths.is_installation_only(path):
        return "the installation's settings file only"
    written = '[`set_setting`](#ScopeSession.set_setting)'
    return written + ', a preference' if path in settings_paths.PREFERENCES else written


def _read_by(path: str) -> str:
    """The read that answers *path*: its member's, which ``setting`` refuses it for, or ``setting``."""
    owned = owned_setting_read(path)
    if owned is None:
        return '[`setting`](#ScopeSession.setting)'
    member, read = owned
    return f'[`{member.path_of(read)}`](#{member.owner}.{read})'


def _json(value: object) -> str:
    return f'`{json.dumps(value)}`'


def _new_install(path: str, shipped: object) -> str:
    """A setting's value on a new install: both of a stage's values (``SHIPPED_BY_STAGE``), never the template's one."""
    staged = settings_paths.SHIPPED_BY_STAGE.get(path)
    if staged is None:
        return _json(shipped)
    return (
        f'{_json(staged.before_release)} until a release; {_json(staged.on_release)} on a release'
    )


def _settings_table() -> str:
    """Every setting a new install holds: one row a path, and one a channel key for every channel's."""
    channels = common_utils.get_channels()
    rows, by_channel_key = [], collections.defaultdict(list)
    for path, shipped in settings_paths._leaf_paths(shipped_template()):
        channel, _, key = path.partition('.')
        if path in settings_paths.UNPUBLISHED_SETTINGS or (
            channel in channels and f'*.{key}' in settings_paths.UNPUBLISHED_SETTINGS
        ):
            continue
        if channel in channels:
            by_channel_key[key].append((channel, shipped))
            continue
        meaning = settings_paths.SETTING_MEANINGS.get(path, '--')
        rows.append(
            f'| <a id="setting.{path}"></a>`{path}` | {_new_install(path, shipped)} | {_setting_kind(path, shipped)} | '
            f'{_setting_takes(path, shipped)} | {_written_by(path)} | {_read_by(path)} | {meaning} |'
        )
    for key, held in by_channel_key.items():
        shipped_values = collections.defaultdict(list)
        for channel, shipped in held:
            shipped_values[json.dumps(shipped)].append(channel)
        new_install = '; '.join(
            f'{", ".join(names)} `{value}`' for value, names in shipped_values.items()
        )
        field = f'ChannelSettings.{key}'
        rows.append(
            f'| <a id="setting.channel.{key}"></a>`<channel>.{key}` | {new_install} | '
            f'{_setting_kind(f"{held[0][0]}.{key}", held[0][1])} | '
            f'{_setting_takes(f"{held[0][0]}.{key}", held[0][1])} | '
            f'{_written_by(f"{held[0][0]}.{key}")} as [`{field}`](#{field}) | '
            f'{_read_by(f"{held[0][0]}.{key}")} | -- |'
        )
    return (
        'Every setting a new install holds, one row each. The columns:\n\n'
        "- **Path**: the setting's name.\n"
        '- **New install** and **Kind**: its value on a new install, and the kind of value '
        'it holds.\n'
        '- **Takes**: the values a write of it takes; `--` where the member that writes it, or '
        'its meaning, says. A camera or LED limit is not here: a value past the attached '
        "hardware's is clamped at the write and told.\n"
        '- **Written by**: the member that writes it, or '
        '[`set_setting`](#ScopeSession.set_setting). A preference is written by any client, '
        "even while another holds the control session. One only the installation's settings "
        'file sets is refused to every write: edit it in `data/current.json` with LumaViewPro '
        'and the REST server closed '
        '([The installation](guide/concepts.md#the-installation)); the `rest_api` settings are '
        'read as [Serving it](guide/rest.md#serving-it) says.\n'
        '- **Read by**: the read that answers it. [`setting`](#ScopeSession.setting) refuses a '
        "setting with a read of its own, `'has_member'`, naming that read.\n"
        "- **Meaning**: what it is; `--` where its member's entry says.\n\n"
        '`<channel>` is any of '
        f"{', '.join(f'`{c}`' for c in channels)}; a channel's settings are written together "
        'by [`ScopeSession.set_channel_settings`](#ScopeSession.set_channel_settings), each as '
        'the field named.\n\n'
        '| Path | New install | Kind | Takes | Written by | Read by | Meaning |\n'
        '|---|---|---|---|---|---|---|\n' + '\n'.join(rows)
    )


def _beside_its_wait(key: str, marked: dict[str, Marked]) -> tuple[str, str, bool]:
    """*key*'s place in its owner: by name, a ``start_<x>`` right after the ``<x>`` that waits on it.

    A ``start_`` member with no such twin keeps its own name's place.
    """
    owner, _, name = key.rpartition('.')
    waited = name.removeprefix('start_')
    if waited != name and f'{owner}.{waited}' in marked:
        return owner, waited, True
    return owner, name, False


def _owners(
    marked: dict[str, Marked], index: _Index
) -> tuple[list[_Owner], list[_Owner], dict[str, _Owner]]:
    """The class owners in the reference's order, the module owners, and the outcome classes' owners by name."""
    grouped: dict[int, list[Marked]] = collections.defaultdict(list)
    for key in sorted(marked, key=lambda k: _beside_its_wait(k, marked)):
        grouped[id(marked[key].owner)].append(marked[key])
    classes, modules, outcomes = [], [], {}
    for items in grouped.values():
        first = items[0]
        owner = _Owner(first.owner, first.owner_name, tuple(items))
        if first.at_top_level:
            modules.append(owner)
        elif issubclass(first.owner, BaseException):
            outcomes[owner.name] = owner
        else:
            classes.append(owner)
    walk = list(index.reached)
    classes.sort(
        key=lambda o: (walk.index(o.owner) if o.owner in index.reached else len(walk), o.name)
    )
    modules.sort(key=lambda o: o.name)
    return classes, modules, outcomes


@dataclasses.dataclass(frozen=True)
class Declared:
    """The reference's sections, built once from the declared API: what ``render`` writes and ``published`` names."""

    index: _Index
    classes: list[_Owner]
    modules: list[_Owner]
    outcome_owners: dict[str, _Owner]
    closed: list[type[enum.Enum]]
    # Each public ``type`` alias, by name -> its value as a signature writes it.
    aliases: dict[str, str]


def declared(
    marked: dict[str, Marked], universe: dict[str, type], aliases: dict[str, str]
) -> Declared:
    """The reference's sections for the declared API *marked*, over the classes it can name."""
    # Left out before anything is indexed, so no other member's entry links to one.
    marked = _without_engineering(marked, universe, aliases)
    index = _index(marked, universe, aliases)
    classes, modules, outcome_owners = _owners(marked, index)
    public_aliases = {
        name: annotation_text(alias.__value__)
        for name, alias in wire_encoding.project_type_aliases().items()
        if not name.startswith('_')
    }
    return Declared(index, classes, modules, outcome_owners, _closed_sets(index), public_aliases)


def _without_engineering(
    marked: dict[str, Marked], universe: dict[str, type], aliases: dict[str, str]
) -> dict[str, Marked]:
    """*marked* without its engineering members, and without the fields of the records only they reach.

    A record is reached from a member's signature and from the fields of the
    records it reaches, through the ``type`` aliases they name (*aliases*,
    each alias's value as text), and from the event a member delivers. One that an
    engineering member's signature leads to and nothing else does is part of
    that bench surface, and leaves the reference with it (``CameraNodeValue``,
    the camera node a diagnostics read answers). An outcome's fields are a
    root: an outcome is published whatever raises it.
    """
    engineering = {k for k, m in marked.items() if not m.field and is_engineering(m.value)}
    fields_of: dict[str, list[Marked]] = collections.defaultdict(list)
    for item in marked.values():
        if item.field:
            fields_of[item.owner_name].append(item)

    def reached(roots: list[Marked]) -> set[str]:
        seen: set[str] = set()
        frontier = [
            name for item in roots for _, text in _edges(item) for name in _uses(text, aliases)
        ]
        frontier += [
            record.__name__
            for item in roots
            if not item.field and (record := event_of(item.value)) is not None
        ]
        while frontier:
            name = frontier.pop()
            if name in seen or name not in universe:
                continue
            seen.add(name)
            frontier += [
                n for f in fields_of[name] for _, text in _edges(f) for n in _uses(text, aliases)
            ]
        return seen

    others = [
        m
        for k, m in marked.items()
        if k not in engineering and (not m.field or issubclass(m.owner, BaseException))
    ]
    # A record nothing published reaches leaves as well: one whose only
    # reach is an unpublished field (a ``SimulatedScope`` fault's record).
    records = {
        m.owner_name for m in marked.values() if m.field and not issubclass(m.owner, BaseException)
    } - {m.owner_name for m in marked.values() if not m.field}
    only_engineering = (reached([marked[k] for k in engineering]) | records) - reached(others)
    return {
        k: m
        for k, m in marked.items()
        if k not in engineering and not (m.field and m.owner_name in only_engineering)
    }


def published(sections: Declared) -> dict[str, object]:
    """Every name the reference has a section for, and the root it names only as a base, each by its object.

    A class's section and an outcome's are the class; a module's section
    is its functions, each under its own name.

    Raises:
        ValueError: Two sections name different objects by one name, so one
            namespace cannot hold both.
    """
    found: dict[str, object] = {'LumascopeError': LumascopeError}
    entries = [(o.name, o.owner) for o in sections.classes]
    entries += [(item.member, item.value) for o in sections.modules for item in o.items]
    entries += [(c.__name__, c) for c in sections.closed]
    entries += sorted(sections.index.published_outcomes.items())
    for name, value in entries:
        if found.setdefault(name, value) is not value:
            raise ValueError(f'two published objects are named {name}: {found[name]!r}, {value!r}')
    return found


def render(sections: Declared) -> str:
    """The reference's text for the declared API's *sections*."""
    index, classes, modules = sections.index, sections.classes, sections.modules
    outcome_owners, closed, aliases = sections.outcome_owners, sections.closed, sections.aliases
    functions = sorted((item for o in modules for item in o.items), key=lambda i: i.member)
    # A record is listed with the records unless a caller holds it as an API object.
    held = index.reached.keys() | index.handed_out
    records = [o.name for o in classes if is_record(o.owner) and o.owner not in held]
    groups = [
        ('**Classes**', [o.name for o in classes if o.name not in records]),
        ('**Functions**', [i.member for i in functions]),
        ('**Records**', records),
        ('**[Closed sets](#closed-sets)**', [c.__name__ for c in closed]),
        (
            '**[Outcomes](#outcomes)**',
            [
                LumascopeError.__name__,
                *sorted(index.published_outcomes.keys() - {'LumascopeError'}),
            ],
        ),
    ]
    contents = ['## Contents']
    contents += [
        f'{label}\n\n' + '\n'.join(f'- [`{n}`](#{n})' for n in names) for label, names in groups
    ]
    contents += [
        '**Tables**\n\n- [Routes](#routes)\n- [Events](#events)\n- [Saved-file facts](#saved-file-facts)\n'
        '- [Settings](#settings)'
    ]
    sections = [_PREFACE, '\n\n'.join(contents)]
    sections += [_class(o, index) for o in classes]
    sections += [_member(i, index) for i in functions]
    sections.append(
        "## Closed sets\n\nA closed set crosses the wire as its value, and in Python equals its value's string. "
        'Each value is listed as it is sent; its Python member is the value upper-cased, or named in '
        'parentheses where it is spelled otherwise.'
    )
    sections += [_closed_set(c, index) for c in closed]
    sections.append(
        '## Outcomes\n\nEvery outcome a caller can catch by its class: its kind, its reasons, '
        "whether the same request could succeed later (each reason's cause), and the HTTP status "
        'REST answers it with. An outcome no member raises to its caller is only reported: a '
        'listener is handed it as a `Notification` carrying its reason and title, never as its '
        'class, so it has no class here and no status; its reasons are rows of '
        '[Every reason](#every-reason) with the rest.\n\nUnder each class, **Fields** are '
        'published: a REST problem carries them, and they keep their meaning across releases. '
        '**Attributes** are what the Python exception also holds; a REST problem does not carry '
        'them.'
    )
    sections.append(_root())
    for name, cls in sorted(index.published_outcomes.items()):
        if cls is LumascopeError:
            continue
        owner = outcome_owners.get(name, _Owner(cls, name, ()))
        sections.append(_class(_with_kind_fields(owner), index, outcome=True))
    sections.append(
        '### Every reason\n\nEvery reason an outcome carries, whether a caller can catch its '
        'class or not: a reason means one thing wherever it is carried. *Answer* is the HTTP '
        'status a member or the server answers it with, or that it is only reported, to a '
        'listener and the log; *Class* the published classes that carry it, '
        'which explain the reasons a caller can catch; *Means* what one that is only reported '
        'means. The reasons the '
        'server answers are explained in [Problems](guide/rest.md#problems).\n\n'
        + _reason_table(index)
    )
    sections.append(
        "## Routes\n\nEach member's route. The server also answers routes of its own, which no "
        'member has:\n\n'
        '- `GET /api`, the API versions served; `GET /docs`, a page that lists and tries every '
        'route; `GET /api/v1/openapi.json`, the same as an OpenAPI description '
        '([Routes](guide/rest.md#routes)).\n'
        '- `/api/v1/jobs`, a running call or operation ([Jobs](guide/rest.md#jobs)), and '
        '`/api/v1/handles`, the objects a client holds ([Handles](guide/rest.md#handles)).\n'
        '- `/api/v1/events` and `/api/v1/events/held` '
        '([The event stream](guide/rest.md#the-event-stream)).\n'
        '- `/api/v1/live`, `/api/v1/live.jpg`, `/api/v1/files/{name}`, `/api/v1/previews/{name}` '
        'and `POST /api/v1/still` '
        '([The live view and files](guide/rest.md#the-live-view-and-files)).\n\n'
        + _routes_table(index)
    )
    sections.append(
        '## Events\n\nHow a listener is registered is in [Events and listeners]'
        '(guide/python.md#events-and-listeners), and how REST carries an event in '
        '[The event stream](guide/rest.md#the-event-stream).\n\n' + _events_table(index)
    )
    sections.append(
        '## Saved-file facts\n\nWhat a saved file holds is in [Saved files]'
        '(guide/captures-and-files.md#saved-files). [`read_file_record`](#read_file_record) '
        "reads a saved file's record, keyed by these facts.\n\n" + _file_facts_table()
    )
    sections.append('## Settings\n\n' + _settings_table())
    body = '\n\n'.join(sections[1:])
    named = [n for n in sorted(aliases) if re.search(rf'\b{n}\b', body)]
    if named:
        sections[0] += (
            'A name in a signature with no section of its own is a type alias: it stands for '
            'the type beside it, and `lumascope` does not export it.\n\n'
            + '\n'.join(f'- <a id="{n}"></a>`{n}`: `{aliases[n]}`' for n in named)
            + '\n\n'
        )
    sections[0] += _RECORDS.rstrip('\n')
    return '\n\n'.join(sections) + '\n'
