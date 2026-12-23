"""A bound a published docstring states as a number is the constant's value.

A caller reads the reference for how long a call may wait or how long a
listener has, and the reference prints the docstring; a constant changed
without its docstring would leave every reader with the old number.
"""

from __future__ import annotations

import inspect
import re

from _lumascope.modules.lumascope_api.camera import CameraAPI
from _lumascope.modules.lumascope_api.diagnostics import DiagnosticsAPI
from _lumascope.modules.lumascope_api.imaging import (
    HANDLER_BUDGET_MS,
    HANDLER_DROP_K,
    ImagingAPI,
)

# A camera read's own bound, counted from its turn, is the restore's.
_LANE_WAIT = re.compile(r'queued camera work,\s+then\s+up\s+to\s+(\d+)\s+s')


def _docstrings(*classes: type) -> dict[str, str]:
    return {
        f'{cls.__name__}.{name}': inspect.getdoc(member) or ''
        for cls in classes
        for name, member in vars(cls).items()
        if not name.startswith('__') and (inspect.getdoc(member) or '')
    }


def test_every_stated_bound_is_its_constant() -> None:
    """Each number a docstring states for a wait or a budget is the constant
    the code waits on, and a camera read's lane wait is the restore's bound."""
    restore_s = int(CameraAPI._CAMERA_RESTORE_TIMEOUT_S)
    stated = {
        'ImagingAPI.add_frame_listener': (
            f'Each call has {HANDLER_BUDGET_MS} ms',
            f'it {HANDLER_DROP_K} calls in a row, or raises {HANDLER_DROP_K} calls in a row',
        ),
        'ImagingAPI.enable_streaming': (f'up to {int(CameraAPI._CAMERA_GEOMETRY_TIMEOUT_S)} s',),
    }
    docs = _docstrings(ImagingAPI)
    wrong = [
        f'{owner}: {phrase!r}'
        for owner, phrases in stated.items()
        for phrase in phrases
        if phrase not in ' '.join(docs[owner].split())
    ]
    lane_waits = {
        owner: [int(n) for n in _LANE_WAIT.findall(doc)]
        for owner, doc in _docstrings(CameraAPI, DiagnosticsAPI).items()
        if _LANE_WAIT.search(doc)
    }
    assert lane_waits, 'no camera read states its lane wait; the pattern no longer matches'
    wrong += [
        f'{owner}: up to {n} s, not {restore_s} s'
        for owner, numbers in lane_waits.items()
        for n in numbers
        if n != restore_s
    ]
    assert not wrong, 'a docstring states a bound other than its constant: ' + '; '.join(wrong)
