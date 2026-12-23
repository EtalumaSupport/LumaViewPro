# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every public member that writes a setting or a file is a guarded write, or says why not.

While a control session is held, a write that is not its holder's is refused
before it writes, and a write running is counted so no take lands mid-way
(``activity_claim.guarded_write``). A member that reached a write without the
guard would write past the session: its setting writes are refused by the
store's own check but not counted, and its file writes not refused at all.

So the walk follows each public member of the six owners of such writes,
through the same-class members it names (``self._x(...)``, and
``IOTask(action=self._x)`` alike), to the writes themselves -- the settings
stores, a protocol file, an edit of a protocol a caller holds, a recording's
pending frames, the file writer's recovery, the driver install, the support
artefacts, a build put on the post-processing lane, a cell-count method
file -- and every member that
reaches one is guarded, by the decorator or by ``a_guarded_write`` in its
body, or named below with why not. A guarded member covers what it reaches.
"""

from __future__ import annotations

import ast

from tests.ast_seams import parse_module

# The calls that write, by the attribute they are named by.
_WRITES = {
    '_store_setting': "the Session's settings store, one leaf",
    '_store_settings': "the Session's settings store, several leaves",
    'to_file': 'a protocol file',
    'discard_pending': "a recording's pending frames given up",
    'replace_stuck_worker': "the file writer's recovery, which gives up its queued files",
    'run_as_administrator': 'the camera driver install',
    'generate': 'a support report',
    'generate_logs_only': 'a logs zip',
    'write_new_file': 'a file put into the live folder',
    'insert_step': 'a step added to a protocol',
    'delete_step': 'a step removed from a protocol',
    'modify_step': "a protocol step's settings",
    'modify_name': "a protocol step's name",
    'modify_labware': "a protocol's plate",
    'apply_tiling': "a protocol's steps tiled",
    'apply_zstacking': "a protocol's steps stacked",
    'set_turret_slot': "a protocol step's turret slot",
    'apply_focus_all_channel_steps': "a protocol channel's steps' Z",
    '_on_lane': 'a build put on the post-processing lane, which writes its files',
    'save_cell_count_method': 'a cell-count method file',
}

_OWNERS = (
    ('src/_lumascope/modules/scope_session.py', 'ScopeSession'),
    ('src/_lumascope/modules/lumascope_api/camera.py', 'CameraAPI'),
    ('src/_lumascope/modules/manual_recording.py', 'ManualRecordingController'),
    ('src/_lumascope/modules/lumascope_api/protocols.py', 'ProtocolsAPI'),
    ('src/_lumascope/modules/lumascope_api/motion.py', 'MotionAPI'),
    ('src/_lumascope/modules/post_processing_api.py', 'PostProcessingAPI'),
)

# Public members that reach a write unguarded, each with why that is right.
_NOT_GUARDED = {
    'ScopeSession.make_support_report': (
        'writes a support artefact, under the diagnostic claim it takes for its tests, '
        'which refuses it while anything else holds the scope'
    ),
    'ScopeSession.make_logs_zip': (
        'writes a support artefact and changes no scope state; made by anyone'
    ),
    'ScopeSession.start_make_support_report': (
        'make_support_report started on the diagnostics lane: the same artefact'
    ),
    'ScopeSession.start_make_logs_zip': (
        'make_logs_zip started on the diagnostics lane: the same artefact'
    ),
    'ProtocolsAPI.create_protocol': (
        'builds a protocol only its caller holds; edits nothing anyone else has'
    ),
    'ProtocolsAPI.load_protocol': (
        'builds a protocol only its caller holds; edits nothing anyone else has'
    ),
    'PostProcessingAPI.run_hyperstack': (
        "a run's own build, asked by the run holding the scope, which a session admits "
        'only for its holder'
    ),
    'PostProcessingAPI.run_composite': (
        "a run's own merge, asked by the run holding the scope, which a session admits "
        'only for its holder'
    ),
    'PostProcessingAPI.recording_hyperstack': (
        "a recording's own stack, asked by the recording holding the scope, which a "
        'session admits only for its holder'
    ),
}


def _is_guarded(fn: ast.FunctionDef) -> bool:
    if any(isinstance(d, ast.Name) and d.id == '_guarded_write' for d in fn.decorator_list):
        return True
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'a_guarded_write'
        for node in ast.walk(fn)
    )


def _walk(rel_path: str, class_name: str):
    """Per public member, the writes it reaches unguarded; and every write reached at all."""
    tree = parse_module(rel_path)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    members: dict[str, list[ast.FunctionDef]] = {}
    for node in cls.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A property's getter and setter share a name; both are the member.
            members.setdefault(node.name, []).append(node)

    guarded, writes, names = {}, {}, {}
    for name, defs in members.items():
        guarded[name] = any(_is_guarded(fn) for fn in defs)
        writes[name], names[name] = set(), set()
        for fn in defs:
            for node in ast.walk(fn):
                if not isinstance(node, ast.Attribute):
                    continue
                if node.attr in _WRITES:
                    writes[name].add(node.attr)
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id in ('self', 'cls')
                    and node.attr in members
                    and node.attr != name
                ):
                    names[name].add(node.attr)

    def reached(name: str, through: frozenset[str]) -> set[str]:
        found = set(writes[name])
        for other in names[name] - through:
            if not guarded[other]:
                found |= reached(other, through | {name})
        return found

    unguarded = {
        f'{class_name}.{name}': found
        for name in members
        if not name.startswith('_') and not guarded[name]
        for found in [reached(name, frozenset())]
        if found
    }
    return unguarded, set().union(*writes.values())


def test_every_member_that_writes_is_guarded_or_says_why_not():
    unguarded, reached_at_all = {}, set()
    for rel_path, class_name in _OWNERS:
        found, writes = _walk(rel_path, class_name)
        unguarded |= found
        reached_at_all |= writes

    # The walk sees each write it looks for, or a rename has blinded it.
    assert reached_at_all == set(_WRITES), (
        f'writes no member calls: {set(_WRITES) - reached_at_all}'
    )
    past_the_session = {
        member: sorted(_WRITES[w] for w in found)
        for member, found in unguarded.items()
        if member not in _NOT_GUARDED
    }
    assert not past_the_session, (
        f'writes past a control session, each to be guarded or named with why: {past_the_session}'
    )
    stale = set(_NOT_GUARDED) - set(unguarded)
    assert not stale, f'named as unguarded writers, and no longer are: {stale}'


def _takes_a_protocol(fn: ast.FunctionDef) -> bool:
    args = fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    return any(
        a.annotation is not None and ast.unparse(a.annotation).strip('\'"') == 'Protocol'
        for a in args
    )


def _api_marks(fn: ast.FunctionDef) -> list[ast.expr] | None:
    """The ``@api`` decorator's keywords, or None when the member is not ``@api``."""
    for d in fn.decorator_list:
        if isinstance(d, ast.Name) and d.id == 'api':
            return []
        if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == 'api':
            return d.keywords
    return None


def _marked_a_read(marks: list[ast.expr]) -> bool:
    return any(
        k.arg == 'reads' and isinstance(k.value, ast.Constant) and k.value.value for k in marks
    )


def _is_a_property(fn: ast.FunctionDef) -> bool:
    """A property is a read by its kind and carries no read mark."""
    return any(isinstance(d, ast.Name) and d.id == 'property' for d in fn.decorator_list)


def test_every_session_member_given_a_protocol_reads_it_or_is_a_guarded_write():
    """An edit of a protocol is a write past a control session unless it is guarded.

    The walk above follows a protocol's edits by the ``Protocol`` member
    each is named by; this rule is by what the member is given, so an edit
    by any other name is caught too: every ``@api`` Session member that
    takes a ``Protocol`` is marked a read or is guarded.
    """
    tree = parse_module('src/_lumascope/modules/scope_session.py')
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ScopeSession')
    unguarded = []
    for fn in cls.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not _takes_a_protocol(fn):
            continue
        marks = _api_marks(fn)
        if marks is None:
            continue
        if not _marked_a_read(marks) and not _is_guarded(fn):
            unguarded.append(fn.name)
    assert not unguarded, (
        f'protocol edits past a control session, each to be guarded or marked a read: {unguarded}'
    )


def test_every_fault_injection_is_a_guarded_write():
    """A fault and its take-back change what the scope answers, as a write does.

    So while a control session is held, another caller's fault is refused
    like any write of theirs: every ``@api`` member of ``SimulationAPI``
    that is not marked a read is guarded, in-process or on the wire, and a
    fault added unguarded fails here.
    """
    tree = parse_module('src/_lumascope/modules/lumascope_api/simulation.py')
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SimulationAPI')
    unguarded, walked = [], 0
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        marks = _api_marks(fn)
        if marks is None or _marked_a_read(marks) or _is_a_property(fn):
            continue
        walked += 1
        if not _is_guarded(fn):
            unguarded.append(fn.name)
    # The walk sees the faults, or a rename of the marker has blinded it.
    assert walked, 'no SimulationAPI member read as a fault'
    assert not unguarded, f'faults injected past a control session, each to be guarded: {unguarded}'
