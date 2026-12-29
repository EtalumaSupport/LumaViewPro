# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The API is the marked set, the reference is its current render, and it is closed.

A member is API when it carries ``@api``; a class publishes the data
attributes its ``@api_fields`` names (``src/_lumascope/modules/api_surface.py``). Before the
marker, the surface was inferred from names, so whoever named a member decided
whether it was API, and nothing asked what a published member hands out. This
guard holds twelve things over the declared API (``tests.marked_set``): the
marked members and fields of every class the API can name
(``wire_encoding.project_classes``: each defined under ``src/_lumascope/modules/``, and each
project class a marked annotation resolves to, a driver's record among them),
and every marked top-level function of a project module, keyed by its dotted
path (``_lumascope.rest.app.build_app``):

1. **Current.** ``docs/api-reference.md`` is the render of the marked set
   and its docstrings (``tests.api_reference``), byte for byte, on every
   interpreter the suite runs on: a member renamed, a docstring changed, a
   mark added or a route removed without regenerating it fails, naming the
   command that regenerates it. Run with ``LVP_WRITE_API_REFERENCE=1``,
   the rule writes the render instead.
2. **Real.** Every published field is a field the class has: a dataclass or
   NamedTuple field, a class attribute, or assigned as ``self.<name>`` in the
   class body.
3. **Typed.** Every marked member and field says what it hands out and takes
   in: a return annotation, every parameter's, the field's. No ``Any`` or
   ``object`` appears in one and every ``Callable`` names its arguments, a
   callback's included. The one exception is ``object`` as a callback's
   return, the typing idiom for a return the API ignores.
4. **Closed.** Every project class an annotation names is an enum, an
   exception, or a class with marked members or fields, so nothing published
   hands out or asks for an object whose own members are not API. Rules 3
   and 4 read a ``type`` alias as its value, so an alias cannot hide either.
5. **Paths declared.** A parameter of a member on the wire (marked, not
   in-process) that takes a file-system path is annotated exactly
   ``FilePath`` or ``FilePath | None``, so a wire client can tell a path
   from a string and pass it through ``ScopeSession.live_folder_path``.
6. **One vocabulary.** No marked member's parameter and no published field
   is named in a word the API retired for another (``layer`` for
   ``channel``, ``position`` for a turret ``slot``, ``plate_key`` for
   ``labware_id``, ``idx`` for ``step_index``, ...), so a member written
   later cannot bring one back.
7. **Every quantity names its unit.** A marked member's ``float``
   parameter and a published ``float`` field end in a unit suffix
   (``UNIT_SUFFIXES``), or are in ``UNITLESS`` with the reason they carry
   none; a float inside a ``Callable`` or a ``dict`` has no name of its own
   and is not judged. No marked annotation names ``timedelta``: a duration
   is a float of seconds. A return's unit is in its member's name or its
   record, so a return is not judged by name.
8. **Every fixed word is a closed set.** No marked member's parameter or
   return and no published field names a plain ``Enum`` or an ``IntEnum``:
   a closed set is a ``StrEnum``, so it crosses the wire as its word and
   equals its plain string. Every one that holds a ``str`` -- a parameter,
   a return, a field, a dict's key or a callback's argument -- is in
   ``OPEN_STRINGS`` with the reason its words are open (a channel key, a
   catalogue key, a reason word, words a person reads, a camera's, board's
   or OS's own word, ...), so a fixed list of words written later as a
   ``str`` fails here until it is a ``StrEnum`` or its reason is given.
9. **An LED is lit by its channel's name.** No marked member outside
   ``engineering=True`` takes an LED board address: an ``int`` parameter of
   an ``IlluminationAPI`` member or one named for an address, or a record
   that holds an ``address`` (``LedReading``, and a record holding one), so
   an address-taking LED member written later fails here until it is an
   engineering member. ``LED_ADDRESS_TAKERS`` names the one exception and
   its reason. An answer keeps the address, a listener's callback's
   arguments among them.
10. **Nothing private in the reference.** No code span of the render
    outside a signature names a private member (``_name``, ``owner._name``):
    a reader cannot call it, so a published docstring says what it would
    have pointed to. No line of it names a private path (``_lumascope``, a
    file under ``src/``): every name a reader is shown is imported from
    ``lumascope``, as its heading says (``lumascope.ScopeSession``). No code
    span names a public member a published class has but does not publish,
    nor a project module's function that is not marked: neither is on the
    wire nor in the reference, so the reader is sent where no client reaches.
11. **Every parameter is described.** Every parameter of a marked member
    has an entry in its docstring's ``Args:`` section.
12. **Every field is described.** Every published field has an entry in
    its class's ``Attributes:`` section (``field_descriptions``, a base's
    entry counting for a subclass), so the reference and the OpenAPI give
    a reader the field's words wherever it is shown.

Beside the twelve, two hold the set itself whole. A module's function is
never marked for the wire, since nothing routes a function: it is
``in_process``. And every class defined in a project module that carries a
mark is in the table, by identity, so no mark sits where the rules cannot
see it.

The rules read annotations as strings and look each name up in that table,
which resolves them once, so a class an annotation names cannot be missing
from it unseen: the table raises instead. Rules 3, 4 and 8 are shown on
fixtures to catch a class from outside ``src/_lumascope/modules/``. A static read: no session.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import enum
import inspect
import os
import re
import sys
import types
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from _lumascope.lib.lumascope_error import Fault, LumascopeError
from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import API, Admission, api, entries_of, own_doc
from _lumascope.modules.image_utils import FILE_FACTS, FactKind
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.rest.events import STREAM_EVENTS
from _lumascope.rest.routes import routes
from tests.api_reference import (
    JOB_OUTCOMES,
    PRIVATE_PATH,
    REFERENCE,
    REGENERATE,
    OUTCOME_FIELDS,
    WRITE,
    Declared,
    annotation_text,
    declared,
    entry_key,
    member_function,
    outcome_classes,
    render,
)
from tests.ast_seams import REPO_ROOT, RetiredNames, Words, tracked_files
from tests.hand_written_routes import called_by_a_route
from tests.marked_set import (
    Marked,
    declared_classes,
    marked_classes_outside,
    marked_functions,
    marked_members,
    marked_set,
    project_modules,
)

# Members whose absence would mean the walk lost its way, one per kind of
# owner: a Session member, a sub-API member, a run handle's, a run outcome's
# field, an outcome delivered to a listener, and a module's function.
NOT_VACUOUS = {
    'ScopeSession.add_step',
    'CameraAPI.set_gain_db',
    'Operation.stop',
    'RunOutcome.status',
    'Notification.kind',
    '_lumascope.rest.app.build_app',
}

_BLIND = Words({'Any', 'object'})


@pytest.fixture(scope='module')
def universe() -> dict[str, type]:
    """Every class the API can name, by name (``marked_set.declared_classes``)."""
    return declared_classes()


@pytest.fixture(scope='module')
def aliases() -> dict[str, str]:
    return wire_encoding.project_aliases()


@pytest.fixture(scope='module')
def marked(universe: dict[str, type]) -> dict[str, Marked]:
    """The declared API (``tests.marked_set``): *universe*'s marks and every marked function."""
    return marked_set(universe)


@pytest.fixture(scope='module')
def sections(
    marked: dict[str, Marked], universe: dict[str, type], aliases: dict[str, str]
) -> Declared:
    """The reference's sections, built now from the marks and the docstrings."""
    return declared(marked, universe, aliases)


@pytest.fixture(scope='module')
def rendered(sections: Declared) -> str:
    """The reference's text, rendered now from the marks and the docstrings."""
    return render(sections)


def test_no_marked_name_is_private(marked: dict[str, Marked]) -> None:
    private = sorted(name for name, m in marked.items() if m.member.startswith('_'))
    assert not private, f'members marked as API whose names say private: {private}'


def test_the_reference_is_current(rendered: str) -> None:
    if os.environ.get(WRITE):
        REFERENCE.write_text(rendered, encoding='utf-8', newline='\n')
        return
    committed = REFERENCE.read_text(encoding='utf-8') if REFERENCE.exists() else ''
    changed = list(
        difflib.unified_diff(
            committed.splitlines(), rendered.splitlines(), 'committed', 'rendered', lineterm='', n=1
        )
    )
    assert not changed, (
        f'{REFERENCE.name} is not the render of the marks and docstrings; regenerate it:\n'
        f'  {REGENERATE}\n' + '\n'.join(changed[:60])
    )


def test_a_reported_only_reason_with_no_meaning_stops_the_render(sections: Declared) -> None:
    """A listener handed a reason looks its meaning up in "Every reason": one
    its class does not explain is refused, by name."""

    class _UnexplainedError(Fault, Exception):
        """Two reasons, one of them explained.

        Attributes:
            reason: ``'explained_here'`` -- what it means.
        """

        causes: ClassVar = {'explained_here': None, 'explained_nowhere': None}
        titles: ClassVar = {'explained_here': 'One', 'explained_nowhere': 'Two'}

    index = dataclasses.replace(
        sections.index, outcomes={**sections.index.outcomes, '_UnexplainedError': _UnexplainedError}
    )

    with pytest.raises(ValueError, match="'explained_nowhere' is only reported"):
        render(dataclasses.replace(sections, index=index))


def test_the_reference_names_no_internal_tool(rendered: str) -> None:
    """The reference is public and the engineering plugin is internal: no
    published docstring names the plugin or its panel."""
    found = [
        line
        for line in rendered.splitlines()
        if re.search(r'engineering (plugin|panel)', line, re.I)
    ]
    assert not found, 'the reference names an internal tool:\n' + '\n'.join(found)


def test_the_reference_writes_a_name_as_code(rendered: str) -> None:
    """A parameter, field or reason is a code span (``folder``, ``'no_data'``),
    which a reader or an agent copies as the name; an italic (*folder*) or a
    reason written unquoted after the word "reason" is not, and reads as a
    second spelling."""
    # Over the whole text: a docstring's line break can fall between the
    # word "reason" and its name.
    found = [
        match.group(0)
        for match in re.finditer(
            r'(?<![*\w])\*[a-z_][a-z0-9_]*\*(?![*\w])|\breason\s+`[a-z_]+`', rendered
        )
    ]
    assert not found, (
        f'the reference writes {len(found)} names in italics or reasons unquoted; '
        "write ``name`` and ``'reason'`` in the docstring:\n" + '\n'.join(found)
    )


def test_the_reference_names_no_engineering_member(
    marked: dict[str, Marked], rendered: str
) -> None:
    """A member marked ``engineering`` -- a bench or support member -- is
    callable from Python and absent from the public reference: no entry,
    no link, and no code span names it, by its key or its bare name."""
    from _lumascope.modules.api_surface import is_engineering

    engineering = {k: m for k, m in marked.items() if not m.field and is_engineering(m.value)}
    # The walk reached them: the camera's, the LEDs', the imaging pair,
    # diagnostics' and the simulator's seventeen faults.
    assert len(engineering) >= 36, sorted(engineering)
    # A bare name another published member also has is that member's, not this one's.
    public = {m.member for k, m in marked.items() if k not in engineering}
    spans = set(re.findall(r'`([\w.]+)`', rendered))
    named = sorted(
        key
        for key, m in engineering.items()
        if key in spans
        or f'id="{key}"' in rendered
        or (m.member not in public and m.member in spans)
    )
    assert not named, f'the reference names engineering members: {named}'


# A code span naming a private member, ``_name`` or ``owner._name``; the
# signature blocks are left out, where a private default's name is source. A
# module path is read from its module on: ``_lumascope.`` is the package every
# one starts with, not a member.
_FENCE = re.compile(r'^```.*?^```$', re.M | re.S)
_PRIVATE_SPAN = re.compile(
    r'`(?:_lumascope\.(?=[a-z])|(?!_lumascope\.[a-z]))(?:[\w.]*\.)?(_[A-Za-z]\w*)[^`]*`'
)
_ANCHOR = re.compile(r'<a id="([^"]+)"></a>')


def test_the_reference_names_nothing_private(rendered: str) -> None:
    named: dict[str, set[str]] = {}
    entry = 'the preface'
    for line in _FENCE.sub('', rendered).splitlines():
        entry = (_ANCHOR.findall(line) or [entry])[-1]
        for name in _PRIVATE_SPAN.findall(line):
            named.setdefault(entry, set()).add(name)
    assert not named, (
        'the reference sends its reader to a name that is not API; say in the published '
        'docstring what the private one does:\n'
        + ''.join(f'  {entry}: {sorted(names)}\n' for entry, names in sorted(named.items()))
    )


# A code span naming one name or a dotted one, a call's ``()`` aside; a
# quoted span is a word, such as a reason, never a name.
_NAME_SPAN = re.compile(r'`([A-Za-z_][\w.]*?)(?:\(\))?`')


def _public_attributes(cls: type) -> set[str]:
    """Every public name *cls* or a project base defines or annotates."""
    names: set[str] = set()
    for klass in cls.__mro__:
        if klass.__module__.partition('.')[0] in wire_encoding.PROJECT_PACKAGES:
            names |= set(vars(klass)) | set(inspect.get_annotations(klass))
    return {n for n in names if not n.startswith('_')}


def test_the_reference_names_only_published_members(
    marked: dict[str, Marked], rendered: str
) -> None:
    """No published docstring sends its reader to a member no client reaches.

    A span ``Owner.name`` whose owner is a published class names one of its
    published members or fields, or a name it does not have; a bare span
    in a class's entry is read as that class's. A span ``module.name`` of a
    project module names a marked function, a class, or nothing the module
    holds. Published means marked on the class or a base, a field its kind
    carries (``OUTCOME_FIELDS``), or a name the reference anchors
    (``to_dict``). A bare span that is the entry's parameter, a closed
    set's value or one of its class's own reasons is a word of the entry,
    not a member. Shown first on the stale slip it was written for: before
    it, ``MotionAPI`` sent five refusals to ``refuse_absent``.
    """
    published = {m.owner_name: m.owner for m in marked.values() if not m.at_top_level}
    published |= outcome_classes() | {LumascopeError.__name__: LumascopeError}
    anchored = set(_ANCHOR.findall(rendered))
    closed = {
        str(member.value)
        for cls in wire_encoding.project_classes().values()
        if isinstance(cls, type) and issubclass(cls, enum.Enum)
        for member in cls
    }
    modules: dict[str, list[types.ModuleType]] = {}
    for module in project_modules():
        modules.setdefault(module.__name__.rpartition('.')[2], []).append(module)

    def is_published(cls: type, name: str) -> bool:
        if any(issubclass(cls, kind) and name in f for kind, f in OUTCOME_FIELDS.items()):
            return True
        return name in anchored or any(f'{k.__name__}.{name}' in marked for k in cls.__mro__)

    def unpublished_member(cls: type, name: str) -> bool:
        return name in _public_attributes(cls) and not is_published(cls, name)

    def unmarked_function(head: str, name: str) -> bool:
        return any(
            hasattr(module, name)
            and not isinstance(getattr(module, name), (type, types.ModuleType))
            and f'{module.__name__}.{name}' not in marked
            for module in modules.get(head, ())
        )

    def words_of(entry: str, cls: type) -> set[str]:
        item = marked.get(entry)
        function = member_function(item.value) if item is not None else None
        parameters = (
            set(inspect.signature(inspect.unwrap(function)).parameters) if function else set()
        )
        return parameters | closed | set(getattr(cls, 'causes', None) or ())

    named: dict[str, set[str]] = {}
    entry = 'the preface'
    for line in _FENCE.sub('', rendered).splitlines():
        entry = (_ANCHOR.findall(line) or [entry])[-1]
        owner = published.get(entry.partition('.')[0])
        for span in _NAME_SPAN.findall(line):
            *heads, name = span.split('.')
            if heads and heads[-1] in published:
                slip = unpublished_member(published[heads[-1]], name)
            elif len(heads) == 1 and heads[0] in modules:
                slip = unmarked_function(heads[0], name)
            elif not heads and owner is not None:
                slip = unpublished_member(owner, name) and name not in words_of(entry, owner)
            else:
                slip = False
            if slip:
                named.setdefault(entry, set()).add(span)
    assert not named, (
        'the reference sends its reader to a member that is not published; say in the '
        'published docstring what it does, or name the published member:\n'
        + ''.join(f'  {entry}: {sorted(spans)}\n' for entry, spans in sorted(named.items()))
    )


def test_the_reference_names_no_private_path(rendered: str) -> None:
    """Every name the reference shows is imported from ``lumascope``: no
    heading, link or published docstring sends its reader to ``_lumascope``
    or to a file under ``src/``, which a user cannot import or open."""
    entry, named = 'the preface', []
    for line in rendered.splitlines():
        entry = (_ANCHOR.findall(line) or [entry])[-1]
        if PRIVATE_PATH.search(line):
            named.append(f'  {entry}: {line.strip()[:120]}')
    assert not named, (
        'the reference names a private path; name the home, `lumascope`, or say what '
        'the private code does:\n' + '\n'.join(named)
    )


def test_a_route_that_answers_other_than_its_member_says_so(rendered: str) -> None:
    """A REST client reads the route's answer from the member's entry, so where
    the two differ the entry says it: a job route's outcomes are the route's
    answer only when the call raises them, else the job's error (a still with
    another LED lit answers 202 and its job fails 409), and a setter's ``PUT``
    answers its read after the write, not the setter's return
    (``select_labware`` returns a bool, ``PUT /labware_id`` the plate's name)."""
    handed_out = wire_encoding.handed_out(
        ScopeSession, wire_encoding.project_classes(), wire_encoding.project_aliases()
    )
    wrong, jobs, puts = [], 0, 0
    for root in (ScopeSession, *handed_out):
        for route in routes(root, handed_out=handed_out):
            key = f'{route.owner.__name__}.{route.member.name}'
            heading = f'<a id="{key}"></a>\n'
            if heading not in rendered:
                # A published field, a read listed under its class's Fields.
                assert not route.member.returns_job and route.sets is None, f'{key}: no entry'
                continue
            entry = rendered.split(heading, 1)[1].split('\n<a id="', 1)[0]
            led = JOB_OUTCOMES in entry
            if route.member.returns_job and '**Outcomes by REST status**' in entry:
                jobs += 1
                if not led:
                    wrong.append(f"{key}: a job route's outcomes without the lead-in")
            elif led:
                wrong.append(f'{key}: the job lead-in on a route that is no job')
            if route.sets is not None:
                puts += 1
                if f'it answers [`{route.sets.name}`]' not in entry:
                    wrong.append(f'{key}: a PUT that does not say it answers {route.sets.name}')
    assert jobs and puts, 'no job route with outcomes, or no PUT setter: the walk found nothing'
    assert not wrong, '\n'.join(wrong)


def test_a_member_a_hand_written_route_calls_lists_its_outcomes_by_status(rendered: str) -> None:
    """Its entry names the route and gives each outcome the status that route answers, as a generated route's member does."""
    carried = called_by_a_route()
    assert (ScopeSession, 'capture_still') in carried
    lacking = []
    for cls, member in sorted(carried, key=lambda of: of[1]):
        entry = rendered.split(f'### `{cls.__name__}.{member}`\n', 1)[1].split('\n<a id=', 1)[0]
        for said in ('**Outcomes by REST status**', 'On the wire it is'):
            if said not in ' '.join(entry.split()):
                lacking.append(f'{cls.__name__}.{member}: {said}')
    assert not lacking, lacking


def test_every_type_alias_the_reference_names_says_what_it_stands_for(rendered: str) -> None:
    """A signature's ``FilePath`` is a ``type`` alias that ``lumascope`` does
    not export: the reference states, at an anchor of its own, the type each
    alias it names stands for, so a reader knows what to pass."""
    unsaid = []
    for name, alias in sorted(wire_encoding.project_type_aliases().items()):
        if name.startswith('_') or not re.search(rf'\b{name}\b', rendered):
            continue
        line = f'- <a id="{name}"></a>`{name}`: `{annotation_text(alias.__value__)}`'
        if line not in rendered.splitlines():
            unsaid.append(name)
    assert not unsaid, f'the reference names a type alias without what it stands for: {unsaid}'


def test_a_closed_value_names_its_member_only_where_it_is_spelled_otherwise(rendered: str) -> None:
    """The closed sets' preface says a value's Python member is the value
    upper-cased unless it is named in parentheses: a member named there that
    is the value upper-cased, `X` (`X`), says nothing."""
    closed = rendered.split('\n## Closed sets\n', 1)[1].split('\n## Outcomes\n', 1)[0]
    repeated = [
        value
        for value, member in re.findall(r'^- `([^`]+)` \(`([^`]+)`\)$', closed, re.M)
        if member == value.upper()
    ]
    assert not repeated, (
        f'closed values naming the member their upper-casing already is: {repeated}'
    )


def _names_the_source_defines() -> set[str]:
    """Every name a module under ``src/`` defines at its top or in a class body."""
    found: set[str] = set()

    def walk(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                found.add(node.name)
            if isinstance(node, ast.ClassDef):
                walk(node.body)
            elif isinstance(node, ast.Assign):
                found.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                found.add(node.target.id)
            elif isinstance(node, ast.TypeAlias):
                found.add(node.name.id)
            elif isinstance(node, (ast.If, ast.Try)):
                walk(node.body)

    for path in tracked_files(['src']):
        walk(ast.parse((REPO_ROOT / path).read_text(encoding='utf-8')).body)
    return found


def test_every_project_name_the_reference_shows_is_anchored(
    rendered: str, sections: Declared, marked: dict[str, Marked]
) -> None:
    """A backticked bare name the code defines sends a reader looking for it:
    the reference anchors it, as an entry or a member, or it is a word the
    entry itself defines, a parameter, an outcome's attribute, a closed
    value, a reason, an event the stream sends or a saved file's key, its
    own, a former one its facts table row names, or its Plane block's
    (``FrameValidity``, ``judgments``'s). Any other is a name from inside
    the code the reader cannot look up (``grab_record``,
    ``HANDLER_BUDGET_MS``)."""
    anchors = set(_ANCHOR.findall(rendered))
    words = anchors | {anchor.rsplit('.', 1)[-1] for anchor in anchors}
    words |= {r for cls in outcome_classes().values() for r in getattr(cls, 'causes', None) or {}}
    words |= {
        a for cls in outcome_classes().values() for a in entries_of(own_doc(cls), 'Attributes')
    }
    words |= set(FILE_FACTS) | set(STREAM_EVENTS)
    words |= {former.key for fact in FILE_FACTS.values() for former in fact.formerly}
    words |= {fact.plane for fact in FILE_FACTS.values() if fact.plane}
    words |= {
        str(said)
        for closed in (*sections.closed, Admission, FactKind)
        for member in closed
        for said in (member.value, member.name)
    }
    for item in marked.values():
        function = None if item.field else member_function(item.value)
        if function is not None:
            words |= set(inspect.signature(function).parameters)
    shown = set(re.findall(r'`([A-Za-z_]\w*)(?:\(\))?`', _FENCE.sub('', rendered)))
    unanchored = (shown & _names_the_source_defines()) - words
    assert not unanchored, (
        'the reference shows a name from inside the code with no anchor; say in the published '
        f'docstring what it is: {sorted(unanchored)}'
    )


def test_every_parameter_is_described(marked: dict[str, Marked]) -> None:
    undescribed = {}
    for key, item in sorted(marked.items()):
        if item.field or isinstance(item.value, property):
            continue
        function = member_function(item.value)
        described = {n.lstrip('*') for n in entries_of(inspect.getdoc(function) or '', 'Args')}
        missing = [
            name
            for name in inspect.signature(function).parameters
            if name not in ('self', 'cls') and name not in described
        ]
        if missing:
            undescribed[key] = missing
    assert not undescribed, (
        f'{len(undescribed)} members take a parameter their docstring has no Args: entry for:\n'
        + ''.join(f'  {key}: {names}\n' for key, names in undescribed.items())
    )


def test_a_raises_section_names_each_class_once(marked: dict[str, Marked]) -> None:
    """A reader, or a script, that finds a class's bullet finds every reason it is raised for there."""
    twice = {}
    for key, item in sorted(marked.items()):
        if item.field:
            continue
        doc = inspect.getdoc(
            item.value if isinstance(item.value, property) else member_function(item.value)
        )
        try:
            entries_of(doc or '', 'Raises')
        except ValueError as given_twice:
            twice[key] = str(given_twice)
    assert not twice, (
        f'{len(twice)} members list one class in two Raises bullets; join its reasons in one:\n'
        + ''.join(f'  {key}: {words}\n' for key, words in twice.items())
    )


def test_every_field_is_described(marked: dict[str, Marked]) -> None:
    from _lumascope.modules.api_surface import field_descriptions

    undescribed = sorted(
        key
        for key, item in marked.items()
        if item.field and item.member not in field_descriptions(item.owner)
    )
    assert not undescribed, (
        f'{len(undescribed)} published fields have no Attributes: entry on their class:\n'
        + ''.join(f'  {key}\n' for key in undescribed)
    )


def _self_assigned(cls: type) -> set[str]:
    """Names the class body assigns as ``self.<name>``, read from its source."""
    try:
        tree = ast.parse(inspect.getsource(cls).lstrip())
    except (OSError, TypeError):
        return set()
    return {
        target.attr
        for node in ast.walk(tree)
        for target in (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, (ast.AnnAssign, ast.AugAssign))
            else []
        )
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == 'self'
    }


def test_every_published_field_exists(universe: dict[str, type]) -> None:
    from _lumascope.modules.api_surface import fields_of

    missing = []
    for cname, cls in universe.items():
        names = fields_of(cls)
        if not names:
            continue
        known = set(getattr(cls, '_fields', ())) | _self_assigned(cls)
        if dataclasses.is_dataclass(cls):
            known |= {f.name for f in dataclasses.fields(cls)}
        known |= {
            name
            for name in dir(cls)
            if not callable(inspect.getattr_static(cls, name))
            and not isinstance(
                inspect.getattr_static(cls, name), (property, classmethod, staticmethod)
            )
        }
        missing += [f'{cname}.{name}' for name in names if name not in known]
    assert not missing, f'@api_fields names a field the class does not have: {missing}'


def _edges(owner: type | types.ModuleType, member: str) -> list[tuple[str, str | None]]:
    """(edge, annotation text) for a marked member or function: its return and parameters, or the field."""
    value = vars(owner).get(member)
    function = value.fget if isinstance(value, property) else getattr(value, '__func__', value)
    if value is None or not callable(function) or inspect.isclass(function):
        return [('field', wire_encoding.field_text(owner, member))]
    function = inspect.unwrap(function)
    annotations = function.__annotations__
    edges = [
        (
            'return',
            wire_encoding.annotation_text(annotations.get('return', inspect.Parameter.empty)),
        )
    ]
    for parameter in inspect.signature(function).parameters.values():
        if parameter.name in ('self', 'cls'):
            continue
        edges.append(
            (
                f'parameter {parameter.name}',
                wire_encoding.annotation_text(
                    annotations.get(parameter.name, inspect.Parameter.empty)
                ),
            )
        )
    return edges


def _named(text: str, *, holds_callbacks: bool = True) -> tuple[set[str], set[str]]:
    """(blind names, every name) an annotation uses.

    ``Any`` and ``object`` say nothing, and neither does a ``Callable`` that
    does not name the arguments it is called with. ``object`` as a
    ``Callable[[...], R]``'s ``R`` is the idiom for a return the API ignores,
    so there it is not counted blind when the annotation is one that hands
    the API a callback -- a parameter's or a field's (``holds_callbacks``) --
    and ``object`` is the whole return; nested in it, in what a member
    returns, or as ``Any`` anywhere, it is.
    """
    blind, names = set(), set()

    def visit(node: ast.AST, in_callback_return: bool) -> None:
        if isinstance(node, ast.Subscript):
            base = (
                node.value.attr
                if isinstance(node.value, ast.Attribute)
                else getattr(node.value, 'id', '')
            )
            if (
                base == 'Callable'
                and isinstance(node.slice, ast.Tuple)
                and len(node.slice.elts) == 2
            ):
                names.add(base)
                arguments, returned = node.slice.elts
                if isinstance(arguments, ast.Constant):
                    blind.add('Callable[..., R]')
                visit(arguments, in_callback_return)
                # Only the callback's own return may be a bare ``object``;
                # ``list[object]`` or ``object | None`` there still says nothing.
                bare_object = isinstance(returned, ast.Name) and returned.id == 'object'
                visit(returned, holds_callbacks and bare_object)
                return
            visit(node.value, in_callback_return)
            visit(node.slice, in_callback_return)
            return
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            names.add(name)
            ignored_return = in_callback_return and name == 'object'
            if (name in _BLIND or name == 'Callable') and not ignored_return:
                blind.add(name)
            if isinstance(node, ast.Attribute):
                visit(node.value, in_callback_return)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            inner_blind, inner = _named(node.value, holds_callbacks=holds_callbacks)
            names.update(inner)
            blind.update(inner_blind - ({'object'} if in_callback_return else set()))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, in_callback_return)

    visit(ast.parse(text, mode='eval'), False)
    return blind, names


def _named_through_aliases(
    text: str, aliases: dict[str, str], *, holds_callbacks: bool
) -> tuple[set[str], set[str]]:
    """``_named``, with each ``type`` alias it uses read as its value too."""
    blind, names = _named(text, holds_callbacks=holds_callbacks)
    read, pending = set(), names & aliases.keys()
    while pending:
        alias = pending.pop()
        read.add(alias)
        inner_blind, inner = _named(aliases[alias], holds_callbacks=holds_callbacks)
        blind |= inner_blind
        names |= inner
        pending |= (inner & aliases.keys()) - read
    return blind, names


def test_the_api_is_typed_and_closed(
    universe: dict[str, type], marked: dict[str, Marked], aliases: dict[str, str]
) -> None:
    owners = {m.owner_name for m in marked.values()}
    untyped, blind, unpublished = [], [], {}
    for name in sorted(marked):
        member = marked[name].member
        for edge, text in _edges(marked[name].owner, member):
            if text is None:
                untyped.append(f'{name} {edge}')
                continue
            blind_names, names = _named_through_aliases(
                text, aliases, holds_callbacks=edge != 'return'
            )
            if blind_names:
                blind.append(f'{name} {edge}: {text}')
            for used in names & universe.keys():
                cls = universe[used]
                if used in owners or issubclass(cls, (enum.Enum, BaseException)):
                    continue
                unpublished.setdefault(used, []).append(f'{name} {edge}')
    assert not (untyped or blind or unpublished), (
        'The API must say what every published member hands out and takes in, '
        'and publish every type it names.\n'
        f'  no annotation: {untyped}\n'
        f'  Any or object: {blind}\n'
        + ''.join(
            f'  {cls} is named by {where} but has no marked member\n'
            for cls, where in sorted(unpublished.items())
        )
    )


def _bare_operations(text: str) -> bool:
    """Whether an annotation names ``Operation`` without saying what its ``result()`` returns."""
    tree = ast.parse(text, mode='eval')
    said = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Subscript)}
    return any(
        (isinstance(node, ast.Name) and node.id == 'Operation')
        or (isinstance(node, ast.Attribute) and node.attr == 'Operation')
        for node in ast.walk(tree)
        if id(node) not in said
    )


def test_every_operation_handed_out_names_its_result(marked: dict[str, Marked]) -> None:
    # An Operation's result is a record only through its T: unsaid, the
    # closure above never reaches what a still or a run's files hand back.
    bare, said = [], {}
    for name in sorted(marked):
        for edge, text in _edges(marked[name].owner, marked[name].member):
            if text is None or edge.startswith('parameter'):
                continue
            said[f'{name} {edge}'] = _named(text)[1]
            if _bare_operations(text):
                bare.append(f'{name} {edge}: {text}')
    assert not bare, f'an Operation handed out says no result type (Operation[T]): {bare}'
    assert 'SavedStill' in said['ManualCaptureController.start_save_still return']
    assert 'RunFiles' in said['Operation.files field']


def test_no_function_is_marked_for_the_wire(marked: dict[str, Marked]) -> None:
    wire = sorted(name for name, m in marked.items() if m.at_top_level and m.tag == API)
    assert not wire, (
        f'a function marked for the wire, which routes only class members; mark it '
        f'@api(in_process=True): {wire}'
    )


def test_every_marked_class_is_in_the_table(universe: dict[str, type]) -> None:
    outside = marked_classes_outside(universe)
    assert not outside, (
        'a class carries a mark the rules cannot see, since no class under src/_lumascope/modules/ names '
        f'it: define it under src/_lumascope/modules/, or name it from a marked annotation: {outside}'
    )


def test_the_walk_is_not_vacuous(marked: dict[str, Marked], rendered: str) -> None:
    assert marked.keys() >= NOT_VACUOUS, f'marks not found: {sorted(NOT_VACUOUS - marked.keys())}'
    unrendered = sorted(
        name for name in NOT_VACUOUS if f'<a id="{entry_key(marked[name])}"></a>' not in rendered
    )
    assert not unrendered, f'reference entries not found: {unrendered}'


# A parameter naming one of these takes a file-system path.
_PATH_NAMES = Words({'Path', 'PathLike', 'FilePath', 'ExistingPath'})
_DECLARED_PATH = {'FilePath', 'FilePath | None', 'ExistingPath', 'ExistingPath | None'}
# A wire path parameter whose absence would mean the walk lost its way.
KNOWN_WIRE_PATH = 'ScopeSession.load_protocol parameter file_path'


def test_every_wire_path_is_declared(universe: dict[str, type], marked: dict[str, Marked]) -> None:
    seen, undeclared = set(), []
    for name in sorted(n for n, m in marked.items() if m.tag == 'api'):
        member = marked[name].member
        for edge, text in _edges(marked[name].owner, member):
            if not edge.startswith('parameter ') or text is None:
                continue
            if not _named(text)[1] & _PATH_NAMES:
                continue
            seen.add(f'{name} {edge}')
            if text not in _DECLARED_PATH:
                undeclared.append(f'{name} {edge}: {text}')
    assert KNOWN_WIRE_PATH in seen, f'the walk did not reach {KNOWN_WIRE_PATH}'
    assert not undeclared, (
        'A path parameter on the wire must be annotated FilePath or ExistingPath, or either | None '
        '(_lumascope.modules.api_surface), so a wire client knows which arguments are paths:\n  '
        + '\n  '.join(undeclared)
    )


# Words the API retired for one name each (W5a): a channel is a channel, a
# step or a scan is counted by its index, a plate is named by its labware_id,
# the turret's place is a slot, a period is period_s.
RETIRED_WORDS = RetiredNames(
    {
        'layer',
        'layers',
        'idx',
        'step_idx',
        'scan',
        'scan_number',
        'interval',
        'plate_key',
        'labware_name',
        'position',
        'turret_position',
    }
)
# A published name the rename that retires its word has not reached yet,
# with the part that renames it. Each entry must still be a hit, so the
# rename that lands deletes it here.
NOT_YET_RENAMED: dict[str, str] = {}
# A parameter whose absence would mean the walk lost its way.
KNOWN_PARAMETER = 'ScopeSession.add_step parameter protocol'


def test_the_api_speaks_one_vocabulary(
    universe: dict[str, type], marked: dict[str, Marked]
) -> None:
    seen, hits = set(), set()
    for name in sorted(marked):
        member = marked[name].member
        for edge, _ in _edges(marked[name].owner, member):
            if edge == 'field':
                word, where = member, f'{name} field'
            elif edge.startswith('parameter '):
                word, where = edge.removeprefix('parameter '), f'{name} {edge}'
            else:
                continue
            seen.add(where)
            if word in RETIRED_WORDS:
                hits.add(where)
    assert KNOWN_PARAMETER in seen, f'the walk did not reach {KNOWN_PARAMETER}'
    stale = sorted(set(NOT_YET_RENAMED) - hits)
    assert not stale, f'renamed now, so delete them from NOT_YET_RENAMED: {stale}'
    offenders = sorted(hits - set(NOT_YET_RENAMED))
    assert not offenders, (
        'A published parameter or field is named in a retired word; use its one name '
        '(channel, step_index, scan_index, labware_id, slot, turret_slot, period_s):\n  '
        + '\n  '.join(offenders)
    )


# The unit suffixes a published float may end in (W5a): the unit is always
# last, so a reader of the name (Micro-Manager, PyDevice) finds it there.
UNIT_SUFFIXES = Words(
    {
        '_um',
        '_mm',
        '_um2',
        '_px2',
        '_s',
        '_ms',
        '_us',
        '_ns',
        '_ma',
        '_v',
        '_db',
        '_nm',
        '_hz',
        '_pct',
        '_fps',
        '_bytes',
        '_mb',
        '_mbps',
        '_degc',
        '_rpm',
    }
)
# A published float that carries no unit, with the reason. Each entry is
# read one by one, none admitted by pattern, and each must still be a hit,
# so a rename that gives it a unit deletes it here.
UNITLESS: dict[str, str] = {
    'NumberField.default field': "the plugin's own number, whose unit its label says",
    # concurrent.futures.Future's name, kept so an Operation is waited on as any Future is.
    'Operation.exception parameter timeout': "the Future's name for a wait in seconds",
    'Operation.result parameter timeout': "the Future's name for a wait in seconds",
    'Limits.min field': "a range's lowest value, in the value's unit",
    'Limits.max field': "a range's highest value, in the value's unit",
    'SettingRange.choices field': "a setting's values, in the setting's own unit",
    'CameraSettingFailedError.requested field': "a camera setting's value, in the unit its setting names",
    'CameraSettingFailedError.in_effect field': "a camera setting's value, in the unit its setting names",
    'PositionOutOfRangeError.requested field': (
        'um, mm or slot, the unit its sibling unit names: one field holds three quantities'
    ),
    'CameraNodeValue.value field': "the camera's value, in the unit its node states beside it",
    'CameraAPI.set_black_level parameter level': 'a raw sensor level',
    'FrameRecord.black_level field': 'a raw sensor level',
    'SensorExposure.black_level field': 'a raw sensor level',
    'SensorExposure.light field': (
        "the simulated scene's light per second of exposure at unity gain, in its own scale"
    ),
    'FrameRecord.saturated_fraction field': "a fraction of the frame's pixels",
    'AutoGainSettings.target_brightness field': (
        'a fraction of full-scale brightness, judged by the stored auto_gain.target_fraction rule'
    ),
    'SimulationAPI.start_hold_axis parameter at_fraction': "a fraction of the move's travel",
    'MotionAPI.start_jog parameter steps': "a count of the active objective's jog steps",
    'MotionAPI.start_center_on parameter x_fraction': "a fraction of the frame's width",
    'MotionAPI.start_center_on parameter y_fraction': "a fraction of the frame's height",
    'RuntimeState.frame_point_distance parameter x_fraction': "a fraction of the frame's width",
    'RuntimeState.frame_point_distance parameter y_fraction': "a fraction of the frame's height",
    'RuntimeState.frame_point_plate parameter x_fraction': "a fraction of the frame's width",
    'RuntimeState.frame_point_plate parameter y_fraction': "a fraction of the frame's height",
    'CameraLink.link_speed field': (
        'in the unit the camera declares (link_speed_unit), carried and never converted'
    ),
    'CellCounts.total_object_intensity field': (
        'pixel area times mean intensity in percent of full scale: an integrated '
        'intensity with no physical unit'
    ),
    'FrameMeasures.focus_score field': 'a focus score, in no unit',
    'ImageStatistics.mean field': "the image's counts",
    'ImageStatistics.standard_deviation field': "the image's counts",
    'Objective.magnification field': 'a ratio',
    'Objective.numerical_aperture field': 'a ratio',
    'SensorExposure.numerical_aperture field': 'a ratio',
    'FilterBounds.min field': 'in the unit of the CellCountFilters field it bounds',
    'FilterBounds.max field': 'in the unit of the CellCountFilters field it bounds',
    'SliderSpan.min field': 'in the unit of the ChannelSliders field it spans',
    'SliderSpan.max field': 'in the unit of the ChannelSliders field it spans',
    'SliderSpan.step field': 'in the unit of the ChannelSliders field it spans',
    'SliderSpan.nudge field': 'in the unit of the ChannelSliders field it spans',
    'SizeSliderStops.positions field': 'slider positions',
    'SizeSliderStops.size_at parameter positions': 'slider positions',
    'SizeSliderStops.reach field': "a size in the measure's scale, um or px by the image's scale",
    'SizeSliderStops.sizes field': "sizes in the measure's scale, um or px by the image's scale",
    'SizeSliderStops.positions_of parameter sizes': (
        "sizes in the measure's scale, um or px by the image's scale"
    ),
}
# A float whose absence from the walk would mean it lost its way.
KNOWN_QUANTITY = 'AppliedExposure.applied_ms field'
_UNNAMED = Words({'Callable', 'dict', 'Mapping'})


def _names_a_float(text: str) -> bool:
    """Whether an annotation holds a float with a name of its own: not inside a Callable or a dict."""

    def visit(node: ast.AST) -> bool:
        if isinstance(node, ast.Subscript):
            base = (
                node.value.attr
                if isinstance(node.value, ast.Attribute)
                else getattr(node.value, 'id', '')
            )
            if base in _UNNAMED:
                return False
        if isinstance(node, ast.Name):
            return node.id == 'float'
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return _names_a_float(node.value)
        return any(visit(child) for child in ast.iter_child_nodes(node))

    return visit(ast.parse(text, mode='eval'))


def test_every_quantity_names_its_unit(
    universe: dict[str, type], marked: dict[str, Marked]
) -> None:
    seen, hits, durations = set(), set(), []
    for name in sorted(marked):
        member = marked[name].member
        for edge, text in _edges(marked[name].owner, member):
            if text is None:
                continue
            if 'timedelta' in _named(text)[1]:
                durations.append(f'{name} {edge}')
            if edge == 'field':
                word, where = member, f'{name} field'
            elif edge.startswith('parameter '):
                word, where = edge.removeprefix('parameter '), f'{name} {edge}'
            else:
                continue
            if not _names_a_float(text):
                continue
            seen.add(where)
            if not any(word.endswith(suffix) for suffix in UNIT_SUFFIXES):
                hits.add(where)
    assert KNOWN_QUANTITY in seen, f'the walk did not reach {KNOWN_QUANTITY}'
    assert not durations, f'a duration is a float of seconds, never a timedelta: {durations}'
    stale = sorted(set(UNITLESS) - hits)
    assert not stale, f'these carry a unit or are gone now, so delete them from UNITLESS: {stale}'
    offenders = sorted(hits - set(UNITLESS))
    assert not offenders, (
        "A published float's name says no unit; end it in one of UNIT_SUFFIXES, or, when it "
        'has none, enter it in UNITLESS with the reason:\n  ' + '\n  '.join(offenders)
    )


# The reasons a published str is open: its words are not a fixed list the
# API owns. Each entry below is read one by one, none admitted by pattern,
# and each must still be a hit, so a str made a StrEnum deletes it here.
_CHANNEL = "a channel key, the release's layer vocabulary (W5c)"
_OBJECTIVE = 'an objective catalog key'
_LABWARE = 'a labware catalog key'
_MODEL = 'a model catalog key'
_TILING = 'a tiling catalog key'
_TILING_READ = 'a tiling catalog key, or the mixed label for steps of more than one grid'
_FILTERSET = 'a filterset, as the catalog or the board names it'
_CATALOGUE_TEXT = 'catalog text, as the installation file writes it'
_WELL = 'a well label of the selected plate'
_TILE = "a tile label of the step's grid"
_STEP = "a protocol step's name or label"
_NAME = 'a name the caller gives'
_PROSE = 'words a person reads'
_REASON = 'a reason word: why a thing happened is a string; what it is, an enum'
_SETTING = 'a settings path'
_MEMBER = "an API member's or argument's name"
_TYPE = 'a type, as source text'
_OFFERED = "the values offered for the refused argument, any set's"
_PATH = 'a file-system path or file name, in process'
_CAMERA = "the camera's or its SDK's own word"
_BOARD = "the board's own report, as its firmware gives it"
_OS = "the operating system's own word"
_SERIAL_PORT = "a serial port's name, as the operating system gives it"
_PLUGIN = "a plugin's name, namespace or version, or the host callback it failed in"
_CONTROL = "a control session's name or id"
_VERSION = 'a version, as its source writes it'
_FIRMWARE_BUILD = "a firmware build's name, as its package's manifest states it"
_COLOUR = 'a colour as text, or a channel key naming one'
_NUMBER_TEXT = 'a number given as its text'
_COLUMN = 'a column of the results file read'
_PROVENANCE = "the measuring run's record, as the characterization writes it"
_LISTENER = "a listener's own name"
_TAG = "the caller's tag for a snapshot"
_CATEGORY = "composed from the GUI's label and the executor's action, the dedup identity"
_KEY = "an outcome's operation key, the caller's"
_READER = "the REST request reader's own word: where it found an argument, or its code for why"
_CAPABILITY = 'an API surface a plugin declares it uses, as a dotted path the plugin writes'
_REQUIREMENT = "a requirement on LumaViewPro's version, as the plugin writes it"
_URL = 'a web address'
_HOST_ADDRESS = 'an address of this computer, as the rest_api settings name it'
_PANEL_KEY = "a key or run name a plugin's panel names its control by"
_PANEL_VALUE = "a control's value: an option the plugin's choice offers, or a box's text"

OPEN_STRINGS: dict[str, str] = {
    'ArgumentRefusedError.argument field': _MEMBER,
    'SimulatedScope.slide_images field': _PATH,
    'ArgumentRefusedError.board field': _PROSE,
    'ArgumentRefusedError.member field': _MEMBER,
    'ArgumentRefusedError.labware_id field': _LABWARE,
    'ArgumentRefusedError.takes field': _PROSE,
    'HoldingProcess.command field': _OS,
    'CompositeFailedError.merge_failure field': _REASON,
    'CompositeFailedError.run_ending field': _REASON,
    'ArgumentRefusedError.offered field': _OFFERED,
    'SettingRange.choices field': "a setting's values, any setting's",
    'ArgumentTypeRefusedError.argument field': _MEMBER,
    'ArgumentTypeRefusedError.declared field': _TYPE,
    'ArgumentTypeRefusedError.member field': _MEMBER,
    'BuildResult.message field': _PROSE,
    'BuildsResult.message field': _PROSE,
    'CameraAPI.pixel_format return': _CAMERA,
    'CameraAPI.read_pixel_format return': _CAMERA,
    'CameraAPI.save_camera_state parameter tag': _TAG,
    'CameraLink.host_address field': _CAMERA,
    'CameraLink.link_speed_unit field': _CAMERA,
    'CameraLink.transport field': _CAMERA,
    'CameraNodeValue.unit field': _CAMERA,
    'CameraNodeValue.value field': _CAMERA,
    'CameraSettingFailedError.setting field': (
        "a held camera setting's name; a combined refusal's names, comma-separated"
    ),
    'CameraSettingFailedError.requested field': "a pixel format's or a mode's name, the camera's",
    'CameraSettingFailedError.in_effect field': "a pixel format's or a mode's name, the camera's",
    'CatalogNameRefusedError.argument field': _MEMBER,
    'CatalogNameRefusedError.offered field': _OFFERED,
    'CellCountResult.message field': _PROSE,
    'ChannelIdentity.filterset field': _FILTERSET,
    'ChannelIdentity.find parameter key_name': _CHANNEL,
    'ChannelIdentity.model field': _MODEL,
    'ChannelRecord.display_name field': _PROSE,
    'ChannelRecord.key_name field': _CHANNEL,
    'ChannelRecord.label field': _PROSE,
    'ChannelSettings.display_color field': _COLOUR,
    'ControlSession.name field': _CONTROL,
    'ControlSessionRefusedError.control_session_name field': _CONTROL,
    'ControlTaken.control_session_id field': _CONTROL,
    'ControlsLock.control_named field': _PROSE,
    'ControlsLock.named return': _PROSE,
    'ControlsLock.run_named field': _PROSE,
    'DegradedOutput.fallback_message field': _PROSE,
    'DisconnectFailure.reason field': _REASON,
    'DiagnosticsAPI.read_camera_temperatures_degc return': _CAMERA,
    'DiagnosticsAPI.read_camera_node parameter name': _CAMERA,
    'DiagnosticsAPI.read_camera_node parameter node_map': _CAMERA,
    'LedBoardState.job field': _BOARD,
    'LedSenseRefusal.board_words field': _BOARD,
    'LedSelftest.ended_short field': _BOARD,
    'EnhanceResult.message field': _PROSE,
    'FailedCapture.message field': _PROSE,
    'FirmwareOffer.installed field': _BOARD,
    'FirmwareOffer.needs_lvp field': _VERSION,
    'FirmwareOffer.package_build field': _FIRMWARE_BUILD,
    'FirmwareUpdateRequest.build field': _FIRMWARE_BUILD,
    'FirmwareUpdateRequest.port field': _SERIAL_PORT,
    'FirmwareUpdateRequest.uid field': _BOARD,
    'FailedCapture.step_name field': _STEP,
    'FocusFailure.message field': _PROSE,
    'FocusFailure.step_name field': _STEP,
    'Frame.chunks field': _CAMERA,
    'FrameCaptured.channel field': _CHANNEL,
    'FrameRecord.camera_model field': _CAMERA,
    'FrameRecord.held_channel field': _CHANNEL,
    'FrameRule.provenance field': _PROVENANCE,
    'GraphOptions.x_axes field': _COLUMN,
    'GraphOptions.y_axes field': _COLUMN,
    'GraphResult.message field': _PROSE,
    'IlluminationAPI.led_off parameter channel': _CHANNEL,
    'IlluminationAPI.led_on parameter channel': _CHANNEL,
    'ImagingAPI.add_frame_listener parameter name': _LISTENER,
    'ImagingAPI.capture_still parameter channel': _CHANNEL,
    'InjectedFault.arguments field': _MEMBER,
    'InjectedFault.member field': _MEMBER,
    'Labware.id field': _LABWARE,
    'Labware.standard field': _CATALOGUE_TEXT,
    'LedBoardIdentity.build field': _BOARD,
    'LedBoardIdentity.port field': _SERIAL_PORT,
    'LedBoardIdentity.uid field': _BOARD,
    'LedBoardInfo.build field': _BOARD,
    'LedBoardInfo.firmware_date field': _BOARD,
    'LedBoardInfo.firmware_version field': _BOARD,
    'LedBoardInfo.reset_cause field': _BOARD,
    'LedBoardInfo.uid field': _BOARD,
    'LedReading.channel field': _CHANNEL,
    'LiveFolderEntry.name field': _PATH,
    'Lumascope.labware parameter labware_id': _LABWARE,
    'Lumascope.objective parameter objective_id': _OBJECTIVE,
    'MissingPart.channel field': _CHANNEL,
    'MotionAPI.move_to_well parameter well': _WELL,
    'MotionAPI.max_safe_z_um parameter objective_id': _OBJECTIVE,
    'MotionAPI.plate_reach parameter labware_id': _LABWARE,
    'MotionAPI.start_move_to_well parameter well': _WELL,
    'MotorBoardInfo.build field': _BOARD,
    'MotorBoardInfo.firmware_date field': _BOARD,
    'MotorBoardInfo.firmware_version field': _BOARD,
    'MotorBoardInfo.model field': _BOARD,
    'MotorBoardInfo.reset_cause field': _BOARD,
    'MotorBoardInfo.serial_number field': _BOARD,
    'MotorBoardInfo.uid field': _BOARD,
    'NamespaceHealth.namespace field': _PLUGIN,
    'Notification.category field': _CATEGORY,
    'Notification.detail field': _PROSE,
    'Notification.heading return': _PROSE,
    'Notification.operation_key field': _KEY,
    'Notification.reason field': _REASON,
    'Notification.title field': _PROSE,
    'Outcome.reason field': _REASON,
    'Outcome.shown_words field': _PROSE,
    'Outcome.title field': _PROSE,
    'Outcome.words field': _PROSE,
    'Objective.description field': _PROSE,
    'Objective.id field': _OBJECTIVE,
    'Objective.manufacturer field': _CATALOGUE_TEXT,
    'Objective.short_name field': _CATALOGUE_TEXT,
    'ObjectiveQuestion.choices field': _OBJECTIVE,
    'ObjectiveQuestion.proposed field': _OBJECTIVE,
    'PartStatus.detail field': _PROSE,
    'PlateWell.label field': _WELL,
    'PluginNotLoaded.message field': _PROSE,
    'PluginNotLoaded.name field': _PLUGIN,
    'PluginNotLoaded.version field': _PLUGIN,
    'Check.key field': _PANEL_KEY,
    'Check.label field': _PROSE,
    'Choice.default field': _PANEL_VALUE,
    'Choice.key field': _PANEL_KEY,
    'Choice.label field': _PROSE,
    'Choice.options field': _PANEL_VALUE,
    'Facts.read field': _PROSE,
    'Folded.title field': _PROSE,
    'NumberField.hint field': _PROSE,
    'DescribedProcessor.button field': _PROSE,
    'DescribedProcessor.plugin_name field': _PLUGIN,
    'DescribedProcessor.title field': _PROSE,
    'PostProcessingAPI.start_processor parameter plugin_name': _PLUGIN,
    'PostProcessingAPI.start_processor parameter values': _PANEL_VALUE,
    'PostProcessor.button field': _PROSE,
    'PostProcessor.title field': _PROSE,
    'ProcessorInputs.manifest field': "the run's protocol name, its folder and who started it",
    'ProcessorInputs.progress parameter status': _PROSE,
    'ProcessorInputs.values field': _PANEL_VALUE,
    'NumberField.key field': _PANEL_KEY,
    'NumberField.label field': _PROSE,
    'Panel.title field': _PROSE,
    'PanelQuestion.message field': _PROSE,
    'PanelRegistry.answer parameter plugin_name': _PLUGIN,
    'PanelRegistry.panels return': _PLUGIN,
    'PanelRegistry.panel_state parameter plugin_name': _PLUGIN,
    'PanelRegistry.start_run parameter plugin_name': _PLUGIN,
    'PanelRegistry.start_run parameter run_name': _PANEL_KEY,
    'PanelRegistry.start_run parameter values': _PANEL_VALUE,
    'PanelRegistry.stop_run parameter plugin_name': _PLUGIN,
    'PanelRunState.plugin_name field': _PLUGIN,
    'PanelRunState.run_name field': _PANEL_KEY,
    'PanelRunState.run_label field': _PROSE,
    'PanelRunState.status field': _PROSE,
    'RunButton.label field': _PROSE,
    'RunButton.name field': _PANEL_KEY,
    'PanelRunInputs.ask parameter message': _PROSE,
    'PanelRunInputs.progress parameter status': _PROSE,
    'PanelRunInputs.values field': _PANEL_VALUE,
    'PanelRunResult.message field': _PROSE,
    'Tab.title field': _PROSE,
    'TextField.hint field': _PROSE,
    'TextField.key field': _PANEL_KEY,
    'TextField.label field': _PROSE,
    'PluginRunRefusedError.plugin_name field': _PLUGIN,
    'PluginRunRefusedError.run_label field': _PROSE,
    'PluginRunRefusedError.live_plugin_name field': _PLUGIN,
    'PluginRunRefusedError.live_run_label field': _PROSE,
    'PanelRunStoppedError.plugin_name field': _PLUGIN,
    'PanelRunStoppedError.run_label field': _PROSE,
    'PluginSpec.author field': _PROSE,
    'PluginSpec.capabilities field': _CAPABILITY,
    'PluginSpec.description field': _PROSE,
    'PluginSpec.name field': _PLUGIN,
    'PluginSpec.requires_lvp_version field': _REQUIREMENT,
    'PluginSpec.url field': _URL,
    'PluginSpec.version field': _PLUGIN,
    'PluginRuntimeFailure.exc_type field': _TYPE,
    'PluginRuntimeFailure.hook field': _PLUGIN,
    'PluginRuntimeFailure.message field': _PROSE,
    'PluginRuntimeFailure.namespace field': _PLUGIN,
    'PluginRuntimeFailure.plugin_name field': _PLUGIN,
    'PluginStatus.name field': _PLUGIN,
    'PluginStatus.namespace field': _PLUGIN,
    'PluginStatus.version field': _PLUGIN,
    'PostProcessingRegistry.get parameter name': _PLUGIN,
    'PostProcessingRegistry.get return': _PATH,
    'PostProcessingRegistry.names return': _PLUGIN,
    'PostProcessingRegistry.register parameter processor': _PATH,
    'ProcessorResult.message field': _PROSE,
    'PostProcessingAPI.count_cells parameter channel': _CHANNEL,
    'PostProcessingAPI.start_count_cells parameter channel': _CHANNEL,
    'PostProcessingAPI.with_pixels_per_um parameter pixels_per_um': _NUMBER_TEXT,
    'CellCountImage.channel field': _CHANNEL,
    'PostProcessingAPI.graph parameter x': _COLUMN,
    'PostProcessingAPI.graph parameter y': _COLUMN,
    'PostProcessingAPI.graph parameter x_label': _PROSE,
    'ProgramCpu.name field': _OS,
    'DrawingGpu.vendor field': _OS,
    'DrawingGpu.renderer field': _OS,
    'GpuAdapter.description field': _OS,
    'PostProcessingAPI.graph parameter y_label': _PROSE,
    'PostProcessingAPI.graph parameter title': _PROSE,
    'PostProcessingAPI.draw_graph parameter x': _COLUMN,
    'PostProcessingAPI.draw_graph parameter y': _COLUMN,
    'PostProcessingAPI.draw_graph parameter x_label': _PROSE,
    'PostProcessingAPI.draw_graph parameter y_label': _PROSE,
    'PostProcessingAPI.draw_graph parameter title': _PROSE,
    'PostProcessingAPI.graph_options parameter x': _COLUMN,
    'PostProcessingAPI.graph_options parameter y': _COLUMN,
    'Protocol.file_name_prefix return': _PATH,
    'Protocol.channel_settings return': _CHANNEL,
    'Protocol.labware_id return': _LABWARE,
    'Protocol.tiling return': _TILING_READ,
    'ProtocolRunner.run_autofocus parameter channel': _CHANNEL,
    'ProtocolRunner.run_zstack parameter channel': _CHANNEL,
    'ProtocolRunner.start_autofocus parameter channel': _CHANNEL,
    'ProtocolRunner.start_zstack parameter channel': _CHANNEL,
    'ProtocolSizeAdvisory.message field': _PROSE,
    'MotionAPI.positions_to_keep parameter then': _PROSE,
    'OpticsStatus.objective field': _OBJECTIVE,
    'Reach.address field': _HOST_ADDRESS,
    'Reach.url return': _URL,
    'Remedy.cancel_text field': _PROSE,
    'Remedy.confirm_text field': _PROSE,
    'RunFiles.not_written_reason field': _REASON,
    'RunProgress.files_stuck_write field': _PROSE,
    'RunOutcome.cleanup_failures field': _PROSE,
    'RunOutcome.merge_failure field': _REASON,
    'RunOutcome.message field': _PROSE,
    'RunOutcome.title field': _PROSE,
    'RuntimeState.plate_to_stage parameter labware_id': _LABWARE,
    'RuntimeState.stage_to_plate parameter labware_id': _LABWARE,
    'RuntimeState.target_well parameter labware_id': _LABWARE,
    'SavedStill.channel field': _CHANNEL,
    'SavedStill.objective_id field': _OBJECTIVE,
    'SavedStill.well_label field': _WELL,
    'ScopeCapabilities.camera_firmware_version field': _CAMERA,
    'ScopeCapabilities.camera_model field': _CAMERA,
    'ScopeCapabilities.camera_pixel_formats field': _CAMERA,
    'ScopeCapabilities.camera_sdk_version field': _CAMERA,
    'ScopeCapabilities.camera_sensor field': _CAMERA,
    'ScopeCapabilities.camera_serial_number field': _CAMERA,
    'ScopeCapabilities.led_channels field': _CHANNEL,
    'ScopeModel.filterset field': _FILTERSET,
    'ScopeModel.id field': _MODEL,
    'ScopeSession.acting_in_control parameter control_session_id': _CONTROL,
    'ScopeSession.add_step parameter channels': _CHANNEL,
    'ScopeSession.app_version return': _VERSION,
    'ScopeSession.apply_focus_to_channel_steps parameter channel': _CHANNEL,
    'ScopeSession.apply_tiling parameter tiling': _TILING,
    'ScopeSession.assign_turret_objective parameter objective_id': _OBJECTIVE,
    'ScopeSession.assign_turret_objective return': _OBJECTIVE,
    'ScopeSession.capture_still parameter channel': _CHANNEL,
    'ScopeSession.channel_auto_gain_lock parameter channel': _CHANNEL,
    'ScopeSession.clamped_channels return': _CHANNEL,
    'ScopeSession.channel_colors return': _CHANNEL,
    'ScopeSession.channel_settings parameter channel': _CHANNEL,
    'ScopeSession.depth_advisories parameter channel': _CHANNEL,
    'ScopeSession.channel_sliders parameter channel': _CHANNEL,
    'ScopeSession.confirm_objective parameter objective_id': _OBJECTIVE,
    'ScopeSession.end_control parameter control_session_id': _CONTROL,
    'ScopeSession.setting parameter path': _SETTING,
    'ScopeSession.setting_range parameter path': _SETTING,
    'ScopeSession.labware_id return': _LABWARE,
    'ScopeSession.live_folder_listing parameter name': _PATH,
    'ScopeSession.live_folder_path parameter name': _PATH,
    'ScopeSession.live_folder_preview parameter name': _PATH,
    'ScopeSession.save_channel_focus parameter channel': _CHANNEL,
    'ScopeSession.selected_model return': _MODEL,
    'ScopeSession.model_at_next_start return': _MODEL,
    'ScopeSession.new_protocol parameter tiling': _TILING,
    'ScopeSession.objective_id return': _OBJECTIVE,
    'ScopeSession.point_steps_at_turret_slot parameter objective_id': _OBJECTIVE,
    'ScopeSession.put_live_folder_file parameter name': _PATH,
    'ScopeSession.rename_step return': _STEP,
    'ScopeSession.rename_step parameter label': _STEP,
    'ScopeSession.renew_control parameter control_session_id': _CONTROL,
    'ScopeSession.request_firmware_update parameter confirmed_needs_lvp': _VERSION,
    'ScopeSession.request_firmware_updates parameter confirmed_needs_lvp': _VERSION,
    'ScopeSession.select_labware return': _LABWARE,
    'ScopeSession.select_labware parameter labware_id': _LABWARE,
    'ScopeSession.select_model return': _MODEL,
    'ScopeSession.select_model parameter model': _MODEL,
    'ScopeSession.select_objective return': _OBJECTIVE,
    'ScopeSession.select_objective parameter objective_id': _OBJECTIVE,
    'ScopeSession.set_channel_settings parameter channel': _CHANNEL,
    'ScopeSession.set_channel_settings parameter display_color': _COLOUR,
    'ScopeSession.set_protocol_file_name_prefix parameter prefix': _PATH,
    'ScopeSession.set_protocol_labware return': _LABWARE,
    'ScopeSession.set_protocol_labware parameter labware_id': _LABWARE,
    'ScopeSession.show_channel parameter channel': _CHANNEL,
    'ScopeSession.start_go_to_channel_focus parameter channel': _CHANNEL,
    'ScopeSession.start_request parameter label': _NAME,
    'ScopeSession.start_select_objective return': _OBJECTIVE,
    'ScopeSession.start_select_objective parameter objective_id': _OBJECTIVE,
    'ScopeSession.take_control parameter name': _CONTROL,
    'ScopeSession.turret_objective return': _OBJECTIVE,
    'ScopeSession.turret_objectives return': _OBJECTIVE,
    'ScopeSession.set_setting parameter path': _SETTING,
    'ScopeSession.update_step return': _STEP,
    'ScopeSession.update_step parameter channel': _CHANNEL,
    'ScopeSession.update_step parameter label': _STEP,
    'SettingRefusedError.member field': _MEMBER,
    'SettingRefusedError.path field': _SETTING,
    'SettingsChanged.paths field': _SETTING,
    'SettingsSetAside.message field': _PROSE,
    'ShownChannel.channel field': _CHANNEL,
    'SimulatedModelAnswer.model field': _MODEL,
    'SimulatedScope.model field': _MODEL,
    'SimulatedScope.unit_config field': _BOARD,
    'SimulatedScope.motor_fan field': _BOARD,
    'SimulatedUsbBinding.hardware_id field': _OS,
    'SimulatedUsbBinding.service field': _OS,
    'SimulationAPI.answer_model parameter model': _MODEL,
    'SimulationAPI.bind_camera_usb_driver parameter hardware_id': _OS,
    'SimulationAPI.bind_camera_usb_driver parameter service': _OS,
    'SimulationAPI.drop_replies parameter command': _BOARD,
    'SkippedBuild.message field': _PROSE,
    'StepFrames.step_name field': _STEP,
    'StepRecord.channel field': _CHANNEL,
    'StepRecord.label field': _STEP,
    'StepRecord.name field': _STEP,
    'StepRecord.objective_id field': _OBJECTIVE,
    'StepRecord.tile field': _TILE,
    'StepRecord.well_label field': _WELL,
    'Substitution.setting field': _SETTING,
    'SupportReportSaved.message return': _PROSE,
    'SupportReportSaved.title return': _PROSE,
    'TilingConfig.available field': _TILING,
    'TilingConfig.default field': _TILING,
    'TurretSlotQuestion.message return': _PROSE,
    'TurretSlotQuestion.objective_id field': _OBJECTIVE,
    'UnfitArgument.loc field': _READER,
    'UnfitArgument.msg field': _PROSE,
    'UnfitArgument.type field': _READER,
    'UsbBoundDriver.date field': _OS,
    'UsbBoundDriver.inf field': _OS,
    'UsbBoundDriver.interface_guids field': _OS,
    'UsbBoundDriver.parent field': _OS,
    'UsbBoundDriver.provider field': _OS,
    'UsbBoundDriver.service field': _OS,
    'UsbBoundDriver.unreadable field': _PROSE,
    'UsbBoundDriver.version field': _OS,
    'UsbBusCensus.source field': _PROSE,
    'UsbBusCensus.unreadable field': _PROSE,
    'UsbCensusDevice.instance_id field': _OS,
    'UsbCensusDevice.location field': _OS,
    'UsbCensusDevice.product_id field': _OS,
    'UsbCensusDevice.unreadable field': _PROSE,
    'UsbCensusDevice.vendor field': _PROSE,
    'UsbCensusDevice.vendor_id field': _OS,
    'UsbDeviceBinding.date field': _OS,
    'UsbDeviceBinding.inf field': _OS,
    'UsbDeviceBinding.interface_guids field': _OS,
    'UsbDeviceBinding.instance_id field': _OS,
    'UsbDeviceBinding.location field': _OS,
    'UsbDeviceBinding.parent field': _OS,
    'UsbDeviceBinding.provider field': _OS,
    'UsbDeviceBinding.service field': _OS,
    'UsbDeviceBinding.unreadable field': _PROSE,
    'UsbDeviceBinding.version field': _OS,
    'UsbIdentityBindings.hardware_id field': _OS,
    'UsbIdentityBindings.name field': _OS,
    'Video.frame_rate_fps field': _NUMBER_TEXT,
    'LiveWork.exit_warning return': _PROSE,
    'WorkItem.name field': _PROSE,
    'WorkItem.text return': _PROSE,
    'WorkItem.stuck_write field': _PROSE,
}
# A string whose absence from the walk would mean it lost its way.
KNOWN_OPEN = 'Notification.category field'


def test_every_fixed_word_is_a_closed_set(
    universe: dict[str, type], marked: dict[str, Marked]
) -> None:
    loose, hits = [], set()
    for name in sorted(marked):
        member = marked[name].member
        for edge, text in _edges(marked[name].owner, member):
            if text is None:
                continue
            names = _named(text, holds_callbacks=edge != 'return')[1]
            for used in names & universe.keys():
                cls = universe[used]
                if issubclass(cls, enum.Enum) and not issubclass(cls, enum.StrEnum):
                    loose.append(f'{name} {edge}: {used}')
            if 'str' in names:
                hits.add(f'{name} {edge}')
    assert KNOWN_OPEN in hits, f'the walk did not reach {KNOWN_OPEN}'
    assert not loose, f'a closed set the API names is a StrEnum, never an Enum or IntEnum: {loose}'
    stale = sorted(set(OPEN_STRINGS) - hits)
    assert not stale, (
        f'these are a closed set or gone now, so delete them from OPEN_STRINGS: {stale}'
    )
    offenders = sorted(hits - set(OPEN_STRINGS))
    assert not offenders, (
        'A published str takes or answers a word: make its fixed list a StrEnum, or, when '
        'its words are open, enter it in OPEN_STRINGS with the reason:\n  ' + '\n  '.join(offenders)
    )


# The members outside engineering that take an LED address, each with its reason.
LED_ADDRESS_TAKERS = {
    'IlluminationAPI.restore_led_state parameter readings': (
        "the readings are the API's own answer (led_states) handed back; restoring them "
        'by address keeps a lit address the identity cannot name'
    ),
}
_LED_OWNER = 'IlluminationAPI'


def _holds_an_address(universe: dict[str, type]) -> set[str]:
    """The published records with an ``address`` field, and every record holding one."""
    from _lumascope.modules.api_surface import fields_of

    holders = {
        cname
        for cname, cls in universe.items()
        if 'address' in fields_of(cls) and wire_encoding.field_text(cls, 'address') == 'int'
    }
    grown = True
    while grown:
        grown = False
        for cname, cls in universe.items():
            if cname in holders:
                continue
            for field in fields_of(cls):
                text = wire_encoding.field_text(cls, field)
                if text is not None and _named(text)[1] & holders:
                    holders.add(cname)
                    grown = True
                    break
    return holders


def _is_a_callback(text: str) -> bool:
    """A callback parameter: what it is called with is an answer, the API's to give."""
    node = ast.parse(text, mode='eval').body
    base = node.value if isinstance(node, ast.Subscript) else None
    return getattr(base, 'id', getattr(base, 'attr', None)) == 'Callable'


def _is_an_address(owner: str, parameter: str, names: set[str], holders: set[str]) -> bool:
    if names & holders:
        return True
    if 'int' not in names:
        return False
    return owner == _LED_OWNER or parameter == 'address' or parameter.endswith('_address')


def test_an_led_is_lit_by_its_channels_name(
    universe: dict[str, type], marked: dict[str, Marked]
) -> None:
    from _lumascope.modules.api_surface import is_engineering

    holders = _holds_an_address(universe)
    assert 'LedReading' in holders, f'the walk lost the LED record: {holders}'
    takers, engineering = set(), set()
    for name in sorted(marked):
        cname, member, value = marked[name].owner_name, marked[name].member, marked[name].value
        for edge, text in _edges(marked[name].owner, member):
            if not edge.startswith('parameter ') or text is None or _is_a_callback(text):
                continue
            parameter = edge.removeprefix('parameter ')
            if not _is_an_address(cname, parameter, _named(text)[1], holders):
                continue
            (engineering if is_engineering(value) else takers).add(f'{name} {edge}')
    assert 'IlluminationAPI.led_on_by_address parameter address' in engineering, (
        f'the walk did not reach the engineering members: {sorted(engineering)}'
    )
    stale = sorted(set(LED_ADDRESS_TAKERS) - takers)
    assert not stale, f'these no longer take an LED address, so delete them: {stale}'
    offenders = sorted(takers - set(LED_ADDRESS_TAKERS))
    assert not offenders, (
        "A member outside engineering takes an LED address: take the channel's name, or mark "
        'it engineering=True (C11):\n  ' + '\n  '.join(offenders)
    )


# --- The table is what the API names -----------------------------------------
# Each fixture is a class from outside src/_lumascope/modules/ that a marked member names,
# added to the real API's table through the one walk that builds it, so the
# rule's own reach checks hold and the fixture is the only offender.


class _DriverRecord:
    """Handed out by a marked member, with no marked member of its own."""

    __module__ = '_lumascope.drivers.fixture'


class _DriverWord(enum.Enum):
    """A driver's closed set that is not a StrEnum."""

    __module__ = '_lumascope.drivers.fixture'
    ONE = 'one'


type _HidesAny = dict[str, Any]


class _HandsOutADriverRecord:
    @api
    def record(self) -> _DriverRecord:
        raise NotImplementedError


class _AnswersADriverWord:
    @api
    def word(self) -> _DriverWord:
        raise NotImplementedError


class _AnswersAnAlias:
    @api
    def hidden(self) -> _HidesAny:
        raise NotImplementedError


class _NamesNothing:
    @api
    def nowhere(self) -> _Nowhere:  # noqa: F821 -- the name that resolves to nothing
        raise NotImplementedError


def _with(root: type) -> dict[str, type]:
    return wire_encoding.project_classes() | wire_encoding.closure({root}, {})


def test_an_unpublished_class_from_outside_modules_is_not_closed() -> None:
    universe = _with(_HandsOutADriverRecord)
    assert universe['_DriverRecord'] is _DriverRecord

    with pytest.raises(
        AssertionError,
        match=r"_DriverRecord is named by \['_HandsOutADriverRecord\.record return'\]",
    ):
        test_the_api_is_typed_and_closed(
            universe, marked_set(universe), wire_encoding.project_aliases()
        )


def test_a_drivers_plain_enum_is_not_a_closed_set() -> None:
    universe = _with(_AnswersADriverWord)

    with pytest.raises(AssertionError, match=r"_AnswersADriverWord\.word return: _DriverWord'\]"):
        test_every_fixed_word_is_a_closed_set(universe, marked_set(universe))


def test_an_alias_cannot_hide_any() -> None:
    universe = _with(_AnswersAnAlias)
    aliases = wire_encoding.project_aliases() | {'_HidesAny': 'dict[str, Any]'}

    with pytest.raises(AssertionError, match=r'_AnswersAnAlias\.hidden return: _HidesAny'):
        test_the_api_is_typed_and_closed(universe, marked_set(universe), aliases)


def test_a_name_that_resolves_to_nothing_raises() -> None:
    with pytest.raises(NameError, match=r'_NamesNothing\.nowhere'):
        wire_encoding.closure({_NamesNothing}, {})


def test_two_classes_under_one_name_raise() -> None:
    first = type('_Twin', (), {'__module__': '_lumascope.drivers.one'})
    second = type('_Twin', (), {'__module__': '_lumascope.drivers.two'})

    with pytest.raises(
        TypeError,
        match=r"_Twin: \['_lumascope.drivers.one._Twin', '_lumascope.drivers.two._Twin'\]",
    ):
        wire_encoding.closure({first, second}, {})


# --- The set is every mark -----------------------------------------------------
# Functions of this module, read as a project module's would be: the rules
# reach a function, not only a class's member.


@api(in_process=True)
def _takes_anything(value: Any) -> None:
    raise NotImplementedError


@api
def _on_the_wire(count: int) -> int:
    raise NotImplementedError


def _this_module() -> tuple[types.ModuleType, ...]:
    return (sys.modules[__name__],)


def test_a_function_is_judged_by_the_rules(universe: dict[str, type]) -> None:
    marked = marked_set(universe) | marked_functions(_this_module())

    with pytest.raises(AssertionError, match=r'_takes_anything parameter value: Any'):
        test_the_api_is_typed_and_closed(universe, marked, wire_encoding.project_aliases())


def test_a_function_marked_for_the_wire_is_named() -> None:
    with pytest.raises(AssertionError, match=r'_on_the_wire'):
        test_no_function_is_marked_for_the_wire(marked_functions(_this_module()))


def test_a_stand_in_answering_a_mark_is_not_one() -> None:
    """The conftest's stand-ins answer any attribute, a mark among them (a kivy property on a widget)."""
    # a stand-in by design: the conftest's own kind, the thing the seam must not read as a mark
    widget = type('_Widget', (), {'bg_color': MagicMock(), '__module__': 'ui.fixture'})

    assert marked_members({'_Widget': widget}) == {}
