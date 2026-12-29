# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A published member handed a path to read that names nothing is refused ``path_not_found``.

A parameter the member reads, a file or folder that must already be there,
is annotated ``ExistingPath`` (``_lumascope.modules.api_surface``), so the
set of reading members is read from the signatures: a new member is held
by its annotation, never by an entry here. Each is called with a path that
names nothing, through the surface a caller uses, and must be refused
``PathRefusedError('path_not_found')``, never its own reason for a file it
could not read: a caller who mistyped a name is told so, whatever member
it called. A start form's refusal is what its ``Operation`` settles with.

The calls are a table because each member takes its own other arguments;
a member with an ``ExistingPath`` and no call fails the guard by name.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

from _lumascope.modules.cell_count_method import CellCountMethod
from _lumascope.modules.exceptions import PathRefusedError
from _lumascope.modules.image_utils import read_file_record
from _lumascope.modules.plugins.processor import PostProcessor
from tests.test_a_person_runs_a_plugins_post_processor import _load, _writes_its_values
from _lumascope.modules.operation import Operation
from tests.guards.test_the_api_is_declared import _PATH_NAMES, _edges, _named
from tests.marked_set import declared_classes, marked_set

# Parameters that take a path the session reads yet are not ExistingPath,
# each with why. Not refused path_not_found: their own fact is another.
READ_ELSEWHERE = {
    'ScopeSession.create parameter installation_path': (
        "a folder whose fact is whether it is an installation, 'not_an_installation'"
    ),
    'ScopeSession.start_window_bring_up parameter installation_path': (
        "a folder whose fact is whether it is an installation, 'not_an_installation'"
    ),
    'ScopeSession.load_user_settings parameter installation_path': (
        "a folder whose fact is whether it is an installation, 'not_an_installation'"
    ),
    'ScopeSession.user_settings_file parameter installation_path': (
        'a folder the answer is named under, read nowhere'
    ),
    'ScopeSession.create parameter settings_file': (
        'the file the session writes each accepted setting to; it need not exist yet'
    ),
    'ScopeSession.start_window_bring_up parameter settings_file': (
        'the file the session writes each accepted setting to; it need not exist yet'
    ),
}


def _calls(session, nothing: pathlib.Path) -> dict[str, Callable[[], object]]:
    """Each reading member called with ``nothing`` for its read path."""
    pp = session.post_processing
    method = CellCountMethod()
    return {
        'ScopeSession.load_protocol': lambda: session.load_protocol(nothing),
        '_lumascope.modules.image_utils.read_file_record': lambda: read_file_record(nothing),
        'PostProcessingAPI.build': lambda: pp.build(nothing, composite=True),
        'PostProcessingAPI.start_build': lambda: pp.start_build(nothing, composite=True),
        'PostProcessingAPI.enhance': lambda: pp.enhance(nothing),
        'PostProcessingAPI.start_enhance': lambda: pp.start_enhance(nothing),
        'PostProcessingAPI.count_cells': lambda: pp.count_cells(nothing, method=method),
        'PostProcessingAPI.start_count_cells': lambda: pp.start_count_cells(nothing, method=method),
        'PostProcessingAPI.start_processor': lambda: pp.start_processor('blur', nothing),
        'PostProcessingAPI.read_cell_count_image': lambda: pp.read_cell_count_image(nothing),
        'PostProcessingAPI.load_cell_count_method': lambda: pp.load_cell_count_method(nothing),
        'PostProcessingAPI.graph_options': lambda: pp.graph_options(nothing),
        'PostProcessingAPI.graph': lambda: pp.graph(
            nothing, nothing.parent / 'graph.png', x='a', y='b'
        ),
    }


def _path_parameters() -> dict[str, str]:
    """Every published member's path parameter, as ``'<member> parameter <name>'``, to its annotation."""
    marked = marked_set(declared_classes())
    found = {}
    for name in sorted(marked):
        for edge, text in _edges(marked[name].owner, marked[name].member):
            if edge.startswith('parameter ') and text and _named(text)[1] & _PATH_NAMES:
                found[f'{name} {edge}'] = text
    return found


def _refusal(call: Callable[[], object]) -> BaseException | None:
    try:
        answer = call()
        if isinstance(answer, Operation):
            answer.result(30)
    except Exception as raised:
        return raised
    return None


def test_every_read_path_that_names_nothing_is_refused_path_not_found(sim_session, tmp_path):
    nothing = tmp_path / 'nothing here' / 'B2_BF_000001.tiff'
    # start_processor names its plugin first, so there is one to name.
    _load(sim_session, blur=PostProcessor('Blur', _writes_its_values))
    calls = _calls(sim_session, nothing)
    readers = sorted(
        {
            key.split(' parameter ')[0]
            for key, text in _path_parameters().items()
            if 'ExistingPath' in _named(text)[1]
        }
    )
    assert 'ScopeSession.load_protocol' in readers, 'the walk found no ExistingPath'

    wrong = []
    for member in readers:
        if member not in calls:
            wrong.append(f'{member}: takes an ExistingPath and has no call in _calls')
            continue
        refusal = _refusal(calls[member])
        if not (isinstance(refusal, PathRefusedError) and refusal.reason == 'path_not_found'):
            wrong.append(f'{member}: {type(refusal).__name__} {getattr(refusal, "reason", "")}')
    assert not wrong, 'a read path that names nothing must be refused path_not_found:\n  ' + (
        '\n  '.join(wrong)
    )


def test_each_path_read_elsewhere_is_still_a_path_parameter():
    """The exemptions name parameters that exist, so none outlives its member."""
    parameters = _path_parameters()
    gone = sorted(key for key in READ_ELSEWHERE if key not in parameters)
    assert not gone, f'exempted parameters no member takes: {gone}'
