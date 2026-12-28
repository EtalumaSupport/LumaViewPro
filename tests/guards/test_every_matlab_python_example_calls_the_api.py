# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every MATLAB example that calls LumaViewPro's Python calls members the API has.

The suite has no MATLAB, so the ``.m`` files under
``docs/api_examples/matlab/python/`` are not run here. A member renamed in the
API breaks the copy a customer made of one, so each is read instead, its local
functions and the guide page's ``matlab`` fences with it:

- every member read off the session or the scope, and off a variable or a
  result taken from them, is one the API publishes (``@api``,
  ``@api_fields``), as the class it is read from declares it;
- every call takes the arguments it is given, by position and by name;
- no plain number goes to an argument that takes a whole number, written in
  the call or in a variable set to one: MATLAB sends it as a ``float``, which
  the API refuses (``wrong_argument_type``);
- every ``lvpy.`` call names a method of ``lvpy.m`` and gives it no more
  arguments than it takes;
- every file is linked from the examples' README and the guide's MATLAB page,
  and its opening comment carries its printout.

A value's class is followed through annotations, as
``test_no_client_reads_an_unmarked_member`` follows them. A name handed to a
local function is followed by its name: ``session`` and ``scope`` are always
the session and its scope. What cannot be typed (``py.`` calls, MATLAB's own
objects) is not judged.
"""

from __future__ import annotations

import inspect
import re

from tests.ast_seams import REPO_ROOT, tracked_files
from tests.guards.test_every_matlab_example_calls_what_is_served import (
    GUIDE_PAGE,
    README,
    _args,
    _code,
    _guide_fences,
    _unquoted,
)
from tests.guards.test_no_client_reads_an_unmarked_member import (
    Instance,
    Method,
    _returns,
    declared,
    has_member,
    member_of,
)

from _lumascope.modules.lumascope_api import Lumascope
from _lumascope.modules.scope_session import ScopeSession

FOLDER = 'docs/api_examples/matlab/python'
HELPER = REPO_ROOT / FOLDER / 'lvpy.m'

_ROOTS = {'session': Instance(ScopeSession), 'scope': Instance(Lumascope)}
_NUMBER = re.compile(r'[-+]?\d+(\.\d*)?([eE][-+]?\d+)?')
_NAMED = re.compile(r'(\w+)\s*=(?!=)\s*(.*)', re.S)
_ASSIGNED = re.compile(r'\s*(\w+)\s*=(?!=)\s*(.*)', re.S)
_CHAIN = re.compile(r'(?<![\w.])([A-Za-z]\w*)(?=\.\w)')
_HELPER_CALL = re.compile(r'(?<![\w.])lvpy\.(\w+)(\()?')
_METHOD = re.compile(r'^\s*function\s+(?:\w+\s*=\s*)?(\w+)\(([^)]*)\)', re.M)


def _statements(source):
    """Each statement with the line it starts on, comments dropped and ``...`` lines joined."""
    start, carried = 1, ''
    for line_no, line in enumerate(source.splitlines(), 1):
        code = _code(line).rstrip()
        if not carried:
            start = line_no
        if code.endswith('...'):
            carried += code[:-3] + ' '
            continue
        if (carried + code).strip():
            yield start, carried + code
        carried = ''


def _takes_whole_numbers(parameter):
    annotation = parameter.annotation
    names = annotation if isinstance(annotation, str) else getattr(annotation, '__name__', '')
    names = names or str(annotation)
    return 'int' in re.split(r'[^\w]+', names) and 'float' not in names


def _call_failures(method, arguments, numbers, called):
    """What is wrong with ``arguments``, the call's as written, for ``method``."""
    signature = inspect.signature(inspect.unwrap(method.function))
    parameters = [p for name, p in signature.parameters.items() if name not in ('self', 'cls')]
    positional, named = [], {}
    for argument in arguments:
        by_name = _NAMED.fullmatch(argument)
        if by_name:
            named[by_name.group(1)] = by_name.group(2)
        elif argument:
            positional.append(argument)
    try:
        bound = signature.replace(parameters=parameters).bind(*positional, **named)
    except TypeError as wrong:
        return [f'{called}  {wrong}']
    return [
        f'{called}  {name} takes a whole number: write int32({value})'
        for name, value in bound.arguments.items()
        if isinstance(value, str)
        and _takes_whole_numbers(signature.parameters[name])
        and (_NUMBER.fullmatch(value) or value in numbers)
    ]


def api_failures(source, label):
    """``(failures, members read)`` of one ``.m`` text."""
    failures, read = [], 0
    held, numbers = dict(_ROOTS), set()

    def follow(code, at, value, walked, line_no):
        """The value of the chain that goes on at ``at``, each member judged on the way."""
        nonlocal read
        while step := re.compile(r'\.(\w+)').match(code, at):
            name, at = step.group(1), step.end()
            walked += f'.{name}'
            if not isinstance(value, Instance):
                return None, at
            if not has_member(value.cls, name) or not declared(value.cls, name):
                failures.append(f'{label}:{line_no}  {walked}  not a member the API publishes')
                return None, at
            read += 1
            value = member_of(value.cls, name)
            if at < len(code) and code[at] == '(' and isinstance(value, Method):
                arguments, end = _args(code, at + 1)
                failures.extend(
                    f'{label}:{line_no}  {problem}'
                    for problem in _call_failures(value, arguments, numbers, walked)
                )
                at = end + 1
            if isinstance(value, Method):
                returned = _returns(value.function, value.module)
                value = Instance(returned) if returned else None
        return value, at

    for line_no, code in _statements(source):
        if re.match(r'\s*function\b', code):
            # A local function's names are its own.
            held, numbers = dict(_ROOTS), set()
            continue
        blanked = _blank_strings(code)
        for found in _CHAIN.finditer(blanked):
            if found.group(1) in held:
                follow(code, found.end(), held[found.group(1)], found.group(1), line_no)
        assigned = _ASSIGNED.fullmatch(code)
        if not assigned:
            continue
        name, given = assigned.group(1), assigned.group(2).strip().rstrip(';').strip()
        numbers.discard(name)
        if name not in _ROOTS:
            held.pop(name, None)
        if _NUMBER.fullmatch(given):
            numbers.add(name)
        root = re.match(r'(\w+)(?=\.)', given)
        if root and root.group(1) in held and name not in _ROOTS:
            count, before = read, len(failures)
            value, end = follow(given, root.end(), held[root.group(1)], root.group(1), line_no)
            # The same chain was judged above; this walk only types the name.
            read = count
            del failures[before:]
            if isinstance(value, Instance) and end == len(given):
                held[name] = value
    return failures, read


def _blank_strings(code):
    """``code`` at its own length, each string's contents spaces."""
    out, rest = [], _unquoted(code)
    at = 0
    for ch in code:
        if at < len(rest) and ch == rest[at]:
            out.append(ch)
            at += 1
        else:
            out.append(' ')
    return ''.join(out)


def helper_failures(source, label, methods):
    """Every ``lvpy.`` call ``lvpy.m`` has no method for, or gives too many arguments."""
    failures = []
    for line_no, code in _statements(source):
        for called in _HELPER_CALL.finditer(_blank_strings(code)):
            name = called.group(1)
            if name not in methods:
                failures.append(f'{label}:{line_no}  lvpy.{name}  not a method of lvpy.m')
                continue
            given = _args(code, called.end())[0] if called.group(2) else []
            if len([a for a in given if a]) > methods[name]:
                failures.append(f'{label}:{line_no}  lvpy.{name}  takes {methods[name]} arguments')
    return failures


def _helper_methods():
    """Each method of ``lvpy.m``, with how many arguments it takes."""
    return {
        name: len([p for p in parameters.split(',') if p.strip()])
        for name, parameters in _METHOD.findall(HELPER.read_text(encoding='utf-8'))
    }


def _files():
    files = [REPO_ROOT / name for name in tracked_files((FOLDER,), '*.m')]
    assert HELPER in files and len(files) > 1, f'no .m example found under {FOLDER}'
    return files


def test_every_example_calls_published_members_with_arguments_they_take():
    failures, methods = [], _helper_methods()
    for path in _files():
        source = path.read_text(encoding='utf-8')
        found, read = api_failures(source, path.name)
        failures += found + helper_failures(source, path.name, methods)
        if not read:
            failures.append(f'{path.name}  no member of the session or the scope was read')
    for fence in _guide_fences():
        failures += api_failures(fence, GUIDE_PAGE.name)[0]
        failures += helper_failures(fence, GUIDE_PAGE.name, methods)
    assert not failures, 'A MATLAB example calls what the API does not have:\n' + '\n'.join(
        failures
    )


def test_every_example_is_listed_and_opens_with_its_printout():
    readme, page = (p.read_text(encoding='utf-8') for p in (README, GUIDE_PAGE))
    failures = []
    for path in _files():
        name = path.name
        if f'[`{name}`](matlab/python/{name})' not in readme:
            failures.append(f'{name}  not linked from the README')
        if f'[`{name}`](../api_examples/matlab/python/{name})' not in page:
            failures.append(f'{name}  not linked from docs/guide/matlab.md')
        source = path.read_text(encoding='utf-8')
        opening = re.match(r'(?:classdef \w+\n)?((?:%.*\n)+)', source)
        if not opening or not re.search(r'^%   \S', opening.group(1), re.M):
            failures.append(f'{name}  its opening comment carries no printout')
        # The reader of these files knows MATLAB's single-quoted strings alone.
        if any('"' in _blank_strings(code) for _, code in _statements(source)):
            failures.append(f'{name}  holds a double-quoted string; use single quotes')
    assert not failures, '\n'.join(failures)


_PLANTED = """\
slot = 2;
scope = session.scope;
motion = scope.motion;
motion.move_turret(slot);
motion.move_turret(int32(2));
scope.camera.set_exposure(5);
lvpy.conect('simulate');
light(scope);

function light(scope)
    dark = onCleanup(@() lvpy.lights_off(1));
    scope.illumination.led_on('BF, 100%');
    still = session.capture_still(frames_summed=4);
    fprintf('it is scope.nothing');
    x = still.pixels;
    f = scope.imaging.buffered_image();
end
"""


def test_each_planted_mistake_is_reported():
    assert api_failures(_PLANTED, 'p.m')[0] == [
        'p.m:4  motion.move_turret  slot takes a whole number: write int32(slot)',
        'p.m:6  scope.camera.set_exposure  not a member the API publishes',
        "p.m:12  scope.illumination.led_on  missing a required argument: 'illumination_ma'",
        'p.m:13  session.capture_still  frames_summed takes a whole number: write int32(4)',
        'p.m:15  still.pixels  not a member the API publishes',
        'p.m:16  scope.imaging.buffered_image  not a member the API publishes',
    ]
    assert helper_failures(_PLANTED, 'p.m', {'connect': 1, 'lights_off': 0}) == [
        'p.m:7  lvpy.conect  not a method of lvpy.m',
        'p.m:11  lvpy.lights_off  takes 0 arguments',
    ]
