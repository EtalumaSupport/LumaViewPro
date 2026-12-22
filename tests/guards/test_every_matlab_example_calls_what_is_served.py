# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every MATLAB example calls routes the app serves, with the keys their records have.

The suite has no MATLAB, so the ``.m`` examples under ``docs/api_examples/``
are not run here. What a rename breaks in them is read here instead, as a
rename fails a Python example's run:

- every request a ``.m`` sends through the helper class ``lvp.m`` --
  ``lvp.call``, ``lvp.request`` or ``lvp.download``, its method and path --
  matches a route of the app, as the app's router matches it, and so does
  the route of each helper that sends a request of its own, wherever it is
  called, read from the helper with its method: ``lvp.live_frame``'s
  ``lvp.send('GET', '/live.jpg', ...)`` and ``lvp.still``'s
  ``lvp.send('POST', '/still', ...)``;
- every request goes through ``lvp.send``, never ``webread`` or
  ``webwrite``, which raise on a refusal with its status alone, so a script
  could not tell a frame that is late from a camera that is gone;
- every key of a body it sends, a ``struct(...)`` built in the call or in a
  variable before it, is a field of that route's request record, and every
  field that record requires is sent: a body left out, or ``[]``, sends none;
  a helper's own request sends its first argument as the body;
- every key it reads off an answer, followed through structs, arrays and
  variables taken from it (``still = job.result(1)``), is a field of that
  route's answer record, the lowest success status's: a job read back by its
  id (``['/jobs/' job.id]``) answers the record of the job it was read off,
  and ``lvp.still``, whose route answers bytes, answers the struct it builds
  (``image``, ``record``, a ``FrameRecord``, and ``significant_bits``);
  an answer of ``request``, which may be a refusal, is also read as a
  ``Problem``. A key read below a record that declares no fields (a job's
  untyped ``result``, an event's ``data``) is not judged;
- the helpers' own reads, ``lvp.m``'s and an example's local functions', of
  a ``job`` and a ``problem``, are fields of ``Job`` and ``Problem``;
- ``lvp.m`` keeps each answer's bytes: with ``ConvertResponse`` off, MATLAB
  empties ``Body.Payload`` unless ``SavePayload`` is on, and every answer
  then reads as empty;
- the same of every ``matlab`` fence on the guide's MATLAB page, each read
  where it stands on the page;
- every ``.m`` is in the README's table and on the guide's MATLAB page, and
  its opening comment carries its printout (lines indented under ``%``);
  ``lvp.m`` is named on both.
"""

from __future__ import annotations

import re

import pytest

from tests.ast_seams import REPO_ROOT, tracked_files

EXAMPLES_DIR = REPO_ROOT / 'docs' / 'api_examples'
README = EXAMPLES_DIR / 'README.md'
HELPER = EXAMPLES_DIR / 'lvp.m'
GUIDE_PAGE = REPO_ROOT / 'docs' / 'guide' / 'matlab.md'
API = '/api/v1'

# The helpers' parameters and the records they are handed.
_HELPER_RECORDS = {'job': 'Job', 'problem': 'Problem'}
# What a helper whose route answers no JSON answers instead: each field, with
# the record it holds, or None for a field that is no record (an array, a number).
_HELPER_ANSWERS = {'still': {'image': None, 'record': 'FrameRecord', 'significant_bits': None}}

_SENDS = re.compile(r"\b(call|request|download)\(\s*(?:'(GET|POST|PUT|DELETE)',\s*)?")
_OWN_SEND = re.compile(r"lvp\.send\(\s*'(GET|POST|PUT|DELETE)',\s*'([^']+)'")
_DROPS_THE_REASON = re.compile(r'\b(webread|webwrite)\s*\(')
_FUNCTION = re.compile(r'^\s*function\s+(?:[^=\n]+=\s*)?(\w+)\(', re.M)
_ASSIGNED = re.compile(r'^\s*(?:\[[^\]]*,\s*(\w+)\]|(\w+))\s*=\s*(.*)$')
_STRUCT_FIELD = re.compile(r'^\s*(\w+)\.(\w+)\s*=')


def _is_quote(text, at, quoted):
    """Whether the ``'`` at ``at`` opens or closes a string: right after a name,
    a closing bracket, a dot or another ``'`` outside a string it is MATLAB's
    transpose (``bytes(:)'``)."""
    if text[at] != "'":
        return False
    if quoted:
        return True
    return not (at and re.match(r"[\w)\]}.']", text[at - 1]))


def _code(line):
    """``line`` without its comment: the first ``%`` outside a quoted string on."""
    quoted = False
    for at, ch in enumerate(line):
        if _is_quote(line, at, quoted):
            quoted = not quoted
        elif ch == '%' and not quoted:
            return line[:at]
    return line


def _unquoted(code):
    """``code`` with every string's contents blanked, so a file name is not read as a key."""
    kept, quoted = [], False
    for at, ch in enumerate(code):
        if _is_quote(code, at, quoted):
            quoted = not quoted
            kept.append(ch)
        elif not quoted:
            kept.append(ch)
    return ''.join(kept)


def _args(text, start):
    """The top-level arguments of the call whose ``(`` is just before ``start``, and its end."""
    depth, quoted, args, begin = 0, False, [], start
    for at in range(start, len(text)):
        ch = text[at]
        if _is_quote(text, at, quoted):
            quoted = not quoted
        elif quoted:
            continue
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            if depth == 0:
                args.append(text[begin:at].strip())
                return args, at
            depth -= 1
        elif ch == ',' and depth == 0:
            args.append(text[begin:at].strip())
            begin = at + 1
    raise ValueError(f'unclosed call at {start}')


def _path(expr):
    """The path an expression builds, each piece that is not a literal as ``X``, its query dropped."""
    expr = expr.strip()
    format_call = re.fullmatch(r"sprintf\(\s*'([^']*)'.*\)", expr, re.S)
    if format_call:
        path = re.sub(r'%\w', 'X', format_call.group(1))
    elif expr.startswith('['):
        pieces = re.findall(r"'([^']*)'|([^'\s]+)", expr[1:-1])
        path = ''.join(literal if literal else 'X' for literal, _ in pieces)
    elif expr.startswith("'"):
        path = expr.strip("'")
    else:
        return None
    return path.split('?')[0]


def _path_variable(expr):
    """The expression a ``['/jobs/' <expr>]`` path reads its id from, or None."""
    found = re.fullmatch(r"\[\s*'/jobs/'\s+([\w.]+)\s*\]", expr.strip())
    return found.group(1) if found else None


def _struct_keys(expr):
    """The keys of a ``struct('key', value, ...)`` expression, or None if it is not one."""
    found = re.fullmatch(r'struct\((.*)\)', expr.strip(), re.S)
    if not found:
        return None
    args, _ = _args(found.group(1) + ')', 0)
    return [a.strip("'") for a in args[0::2] if a]


class _Schemas:
    """Walks keys through the description's records."""

    def __init__(self, described):
        self.described = described
        self.components = described['components']['schemas']

    def named(self, name):
        return {'$ref': f'#/components/schemas/{name}'}

    def _branches(self, schema):
        """The concrete schemas a schema may be: its ref resolved, its anyOf spread, null left out."""
        if schema is None:
            return []
        if '$ref' in schema:
            return self._branches(self.components[schema['$ref'].split('/')[-1]])
        if 'anyOf' in schema or 'oneOf' in schema:
            return [b for s in schema.get('anyOf', schema.get('oneOf')) for b in self._branches(s)]
        if schema.get('type') == 'null':
            return []
        return [schema]

    def step(self, schema, key):
        """``(schema at key, judged)``: judged False when no branch declares fields."""
        branches = self._branches(schema)
        # A JSON list decodes to an array MATLAB indexes or reads through.
        branches = [
            b
            for s in branches
            for b in (self._branches(s['items']) if s.get('type') == 'array' else [s])
        ]
        if key is None:
            return {'anyOf': branches}, True
        declaring = [b for b in branches if 'properties' in b]
        if not declaring:
            return None, False
        held = [b['properties'][key] for b in declaring if key in b['properties']]
        if not held:
            return None, True
        return {'anyOf': held}, True

    def fields(self, schema):
        return {k for b in self._branches(schema) for k in b.get('properties', {})}

    def required(self, schema):
        """The fields every branch of ``schema`` that declares fields requires."""
        declaring = [b for b in self._branches(schema) if 'properties' in b]
        if not declaring:
            return set()
        return set.intersection(*(set(b.get('required', ())) for b in declaring))


def _route(app, method, path):
    """The route the app's router matches ``method path`` to, as the description names its path."""
    for route in app.routes:
        if method in getattr(route, 'methods', ()) and route.path_regex.match(API + path):
            return route.path_format
    return None


def _answer_schema(operation, schemas, may_refuse):
    """The answer record of the lowest success status, and a Problem as well when it may be refused."""
    successes = sorted(c for c in operation['responses'] if c.startswith('2'))
    held = []
    for code in successes[:1]:
        content = operation['responses'][code].get('content', {})
        if 'application/json' in content:
            held.append(content['application/json']['schema'])
    if may_refuse:
        held.append(schemas.named('Problem'))
    return {'anyOf': held} if held else None


def _reads(text, names):
    """Every ``(name, [key | None, ...])`` read off one of ``names`` in ``text``; None is an index."""
    for name in names:
        for chain in re.findall(rf'(?<![\w.]){name}((?:\.\w+|\([^()]*\))+)', text):
            keys = [
                None if part.startswith('(') else part.lstrip('.')
                for part in re.findall(r'\.\w+|\([^()]*\)', chain)
            ]
            yield name, keys


def _judge_reads(text, line_no, bound, schemas, label, failures, checked):
    """Every key ``text`` reads off a name in ``bound`` that its record lacks, into ``failures``."""
    for name, keys in _reads(_unquoted(text), list(bound)):
        if not any(keys):
            continue
        schema = bound[name]
        walked = name
        for key in keys:
            schema, judged = schemas.step(schema, key)
            walked += f'.{key}' if key else '(k)'
            if not judged:
                break
            if schema is None:
                failures.append(f'{label}:{line_no}  {walked}  no such field in its answer')
                break
            if key:
                checked['keys'] += 1


def helper_failures(source, label, described, first_line=1):
    """Every read of a helper's ``job`` or ``problem`` in ``source`` that ``Job`` or ``Problem`` lacks."""
    schemas = _Schemas(described)
    failures, checked = [], {'requests': 0, 'keys': 0}
    bound = {name: schemas.named(record) for name, record in _HELPER_RECORDS.items()}
    for offset, line in enumerate(source.splitlines()):
        _judge_reads(_code(line), first_line + offset, bound, schemas, label, failures, checked)
    return failures, checked


def own_route_helpers():
    """Each ``lvp.m`` helper that sends a request of its own, by name, with its method and path.

    ``lvp.send('<method>', '<path>', ...)`` names both.
    """
    source = '\n'.join(_code(line) for line in HELPER.read_text(encoding='utf-8').splitlines())
    starts = list(_FUNCTION.finditer(source))
    helpers = {}
    for at, start in enumerate(starts):
        end = starts[at + 1].start() if at + 1 < len(starts) else len(source)
        body = source[start.end() : end]
        for method, path in _OWN_SEND.findall(body):
            helpers[start.group(1)] = (method, path)
    return helpers


def _helper_answer(name, schemas):
    """The struct a helper whose route answers no JSON builds, as a record, or None."""
    fields = _HELPER_ANSWERS.get(name)
    if fields is None:
        return None
    return {
        'type': 'object',
        'properties': {
            field: schemas.named(record) if record else {} for field, record in fields.items()
        },
    }


def _body_failures(body_arg, operation, struct_keys, schemas, where, checked):
    """Every key the body ``body_arg`` sends that its route's request record lacks, and every one it requires left out."""
    if not body_arg or body_arg == '[]':
        sent = []
    else:
        sent = _struct_keys(body_arg)
        if sent is None and body_arg in struct_keys:
            sent = struct_keys[body_arg]
    if sent is None:
        return []
    content = operation.get('requestBody', {}).get('content', {}).get('application/json')
    takes = schemas.fields(content['schema']) if content else set()
    failures = []
    for key in sent:
        checked['keys'] += 1
        if key not in takes:
            failures.append(f'{where}  sends {key!r}, not a field of its body')
    needs = schemas.required(content['schema']) if content else set()
    for key in sorted(needs - set(sent)):
        failures.append(f'{where}  leaves out {key!r}, a field its body requires')
    return failures


def matlab_failures(source, label, app, described, own_routes=None):
    """Every request, sent key and read key of one ``.m`` that the app does not have.

    ``own_routes`` is the helpers that send a request of their own, as
    ``own_route_helpers`` reads them from ``lvp.m`` when not given.
    """
    schemas = _Schemas(described)
    failures, checked = [], {'requests': 0, 'keys': 0, 'own_route': 0}
    if own_routes is None:
        own_routes = own_route_helpers()
    script, _, helpers = source.partition('\nfunction ')
    bound, struct_keys = {}, {}

    def judge_reads(text, line_no):
        _judge_reads(text, line_no, bound, schemas, label, failures, checked)

    lines = script.splitlines()
    statements, carried = [], ''
    for line_no, line in enumerate(lines, 1):
        code = _code(line)
        if not carried:
            start = line_no
        # A statement continued with ``...`` is read whole, at its first line.
        if code.rstrip().endswith('...'):
            carried += code.rstrip()[:-3] + ' '
            continue
        statements.append((start, carried + code))
        carried = ''
    for line_no, code in statements:
        if not code.strip():
            continue
        field = _STRUCT_FIELD.match(code)
        if field and field.group(1) in struct_keys:
            struct_keys[field.group(1)].append(field.group(2))
        answer = None
        for name, (method, path) in own_routes.items():
            for call in re.finditer(rf'\blvp\.{name}\(', code):
                checked['requests'] += 1
                checked['own_route'] += 1
                route = _route(app, method, path)
                if route is None:
                    failures.append(
                        f'{label}:{line_no}  {method} {path} ({name})  no route serves it'
                    )
                    continue
                if method != 'GET':
                    args, _ = _args(code, call.end())
                    failures += _body_failures(
                        args[0],
                        described['paths'][route][method.lower()],
                        struct_keys,
                        schemas,
                        f'{label}:{line_no}  {method} {route} ({name})',
                        checked,
                    )
                if answer is None:
                    answer = _helper_answer(name, schemas)
        for send in _SENDS.finditer(code):
            helper, method = send.group(1), send.group(2) or 'GET'
            args, _ = _args(code, send.end())
            path_arg = args[0]
            path = _path(path_arg)
            route = _route(app, method, path) if path else None
            checked['requests'] += 1
            if route is None:
                failures.append(
                    f'{label}:{line_no}  {method} {path or path_arg}  no route serves it'
                )
                continue
            operation = described['paths'][route][method.lower()]
            body_arg = args[1] if len(args) > 1 else None
            if helper != 'download':
                failures += _body_failures(
                    body_arg,
                    operation,
                    struct_keys,
                    schemas,
                    f'{label}:{line_no}  {method} {route}',
                    checked,
                )
            if helper == 'download' or answer is not None:
                continue
            read_off = (
                _path_variable(path_arg)
                if route == f'{API}/jobs/{{job_id}}' and method == 'GET'
                else None
            )
            if read_off:
                base, *keys = read_off.split('.')
                schema = bound.get(base)
                for key in keys[:-1]:
                    schema, _ = schemas.step(schema, key)
                answer = schema
            else:
                answer = _answer_schema(operation, schemas, helper == 'request')
        judge_reads(code, line_no)
        assigned = _ASSIGNED.match(code)
        if assigned:
            name = assigned.group(1) or assigned.group(2)
            value = assigned.group(3)
            if answer is not None:
                bound[name] = answer
            elif _struct_keys(value) is not None:
                struct_keys[name] = _struct_keys(value)
            else:
                taken = re.fullmatch(r'\s*(\w+)((?:\.\w+|\([^()]*\))+)\s*;?\s*', value)
                if taken and taken.group(1) in bound:
                    schema = bound[taken.group(1)]
                    for _, keys in _reads(value, [taken.group(1)]):
                        for key in keys:
                            schema, judged = schemas.step(schema, key)
                            if not judged or schema is None:
                                break
                        break
                    if schema is not None:
                        bound[name] = schema

    if helpers:
        # The first helper's line: the script's lines, then the one ``\nfunction`` split on.
        found, read = helper_failures(
            'function ' + helpers, label, described, script.count('\n') + 2
        )
        failures += found
        checked['keys'] += read['keys']
    return failures, checked


@pytest.fixture(scope='module')
def served(tmp_path_factory):
    """The app a simulated session serves, and its description."""
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.app import build_app
    from tests.settings_fixtures import complete_settings

    live = tmp_path_factory.mktemp('live')
    session = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    try:
        app = build_app(session)
        described = app.openapi()
    finally:
        session.shutdown()
    return app, described


def _examples():
    """Every ``.m`` under ``docs/api_examples/`` but the helper class they call."""
    return [
        REPO_ROOT / name
        for name in tracked_files(('docs/api_examples',), '*.m')
        if REPO_ROOT / name != HELPER
    ]


def _guide_fences():
    """Each ``matlab`` fence of the guide's MATLAB page, blank lines above it so its lines count as the page's."""
    lines = GUIDE_PAGE.read_text(encoding='utf-8').splitlines()
    fences, opened = [], None
    for at, line in enumerate(lines):
        if opened is None and line.strip() == '```matlab':
            opened = at + 1
        elif opened is not None and line.strip() == '```':
            fences.append('\n' * opened + '\n'.join(lines[opened:at]) + '\n')
            opened = None
    return fences


def test_every_matlab_fence_on_the_guide_page_calls_routes_served_with_their_records_keys(served):
    app, described = served
    fences = _guide_fences()
    assert fences, f'no matlab fence found on {GUIDE_PAGE.name}'
    failures = []
    for fence in fences:
        failures += matlab_failures(fence, GUIDE_PAGE.name, app, described)[0]
    assert not failures, 'A MATLAB fence names what the app does not serve:\n' + '\n'.join(failures)


def test_every_matlab_example_calls_routes_served_with_their_records_keys(served):
    app, described = served
    failures = []
    examples = _examples()
    assert examples, 'no .m example found under docs/api_examples/'
    for path in examples:
        found, checked = matlab_failures(
            path.read_text(encoding='utf-8'), path.name, app, described
        )
        failures += found
        # An example whose every request is a helper's own route (the live
        # view's frames) sends and reads no record, so has no key to read.
        reads_records = checked['requests'] > checked['own_route']
        assert checked['requests'] and (checked['keys'] or not reads_records), (
            f'{path.name}: no request or key was read'
        )
    assert not failures, 'A MATLAB example names what the app does not serve:\n' + '\n'.join(
        failures
    )


def test_the_helper_class_reads_only_fields_of_job_and_problem(served):
    _, described = served
    failures, checked = helper_failures(HELPER.read_text(encoding='utf-8'), HELPER.name, described)
    assert checked['keys'], f'{HELPER.name}: no key of a job or problem was read'
    assert not failures, '\n'.join(failures)


def test_the_helper_class_keeps_each_answers_bytes():
    options = [
        _code(line)
        for line in HELPER.read_text(encoding='utf-8').splitlines()
        if 'HTTPOptions(' in _code(line)
    ]
    assert len(options) == 1, options
    assert "'ConvertResponse', false" in options[0], options[0]
    assert "'SavePayload', true" in options[0], options[0]


def test_every_matlab_request_keeps_the_reason_of_a_refusal():
    sources = [HELPER, *_examples()]
    failures = [
        f'{path.name}:{line_no}  {found.group(1)}'
        for path in sources
        for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1)
        for found in _DROPS_THE_REASON.finditer(_code(line))
    ]
    assert not failures, (
        "A MATLAB request drops a refusal's reason; send it through lvp.send:\n"
        + '\n'.join(failures)
    )


def test_every_matlab_example_is_listed_and_opens_with_its_printout():
    readme = README.read_text(encoding='utf-8')
    page = GUIDE_PAGE.read_text(encoding='utf-8')
    failures = []
    if f'({HELPER.name})' not in readme:
        failures.append(f'{HELPER.name}  not linked from the README')
    if f'(../api_examples/{HELPER.name})' not in page:
        failures.append(f'{HELPER.name}  not linked from docs/guide/matlab.md')
    for path in _examples():
        name = path.name
        if not re.search(
            rf'^\|.*\| \[`{re.escape(name)}`\]\({re.escape(name)}\) \|$', readme, re.M
        ):
            failures.append(f"{name}  not in the README table's MATLAB column")
        if f'(../api_examples/{name})' not in page:
            failures.append(f'{name}  not linked from docs/guide/matlab.md')
        opening = []
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.startswith('%'):
                break
            opening.append(line)
        if not any(line.startswith('%   ') and line.strip('% ') for line in opening):
            failures.append(f'{name}  its opening comment carries no printout')
    assert not failures, '\n'.join(failures)


_PLANTED = """\
% A planted example.
%
%   Saved nothing
job = call('POST', '/manual_capture/start_save_still', struct('chanel', 'BF', 'bullseye', false));
job = completed(call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'));
still = job.result(1);
fprintf('%s\\n', still.file.nmae);
call('POST', '/no_such_route', struct());


function job = completed(job)
    if ~strcmp(job.stauts, 'completed')
        error('x');
    end
end
"""


def test_a_planted_route_sent_key_and_read_key_are_reported(served):
    app, described = served
    failures, _ = matlab_failures(_PLANTED, 'planted.m', app, described)
    assert failures == [
        "planted.m:4  POST /api/v1/manual_capture/start_save_still  sends 'chanel', not a field of its body",
        "planted.m:4  POST /api/v1/manual_capture/start_save_still  leaves out 'crosshairs', a field its body requires",
        'planted.m:7  still.file.nmae  no such field in its answer',
        'planted.m:8  POST /no_such_route  no route serves it',
        'planted.m:12  job.stauts  no such field in its answer',
    ]


def test_a_helpers_own_route_is_read_from_the_helper_and_judged_where_it_is_called(served):
    app, described = served
    assert own_route_helpers() == {'live_frame': ('GET', '/live.jpg'), 'still': ('POST', '/still')}
    source = 'shown = imagesc(lvp.live_frame());\nshown.CData = lvp.live_frame();\n'
    failures, checked = matlab_failures(
        source, 'planted.m', app, described, own_routes={'live_frame': ('GET', '/no_such_frame')}
    )
    assert failures == [
        'planted.m:1  GET /no_such_frame (live_frame)  no route serves it',
        'planted.m:2  GET /no_such_frame (live_frame)  no route serves it',
    ]
    assert checked['requests'] == checked['own_route'] == 2


_PLANTED_STILL = """\
still = lvp.still(struct('chanel', 'BF'));
fprintf('%g ms\\n', still.record.exposure);
fprintf('%d bits, %d\\n', still.significant_bits, max(still.imag(:)));
fprintf('%s\\n', still.record.held_channel);
"""


def test_a_helpers_own_request_is_judged_for_its_body_and_its_answer(served):
    """``lvp.still`` sends its body to ``POST /still`` and answers the struct it builds, its ``record`` a ``FrameRecord``."""
    app, described = served
    failures, checked = matlab_failures(_PLANTED_STILL, 'planted.m', app, described)
    assert failures == [
        "planted.m:1  POST /api/v1/still (still)  sends 'chanel', not a field of its body",
        'planted.m:2  still.record.exposure  no such field in its answer',
        'planted.m:3  still.imag  no such field in its answer',
    ]
    assert checked['own_route'] == 1
