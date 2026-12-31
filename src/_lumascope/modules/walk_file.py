"""A walk file: the steps ``--walk`` performs, read and checked whole.

Read beside ``--simulate`` by each GUI's launcher, before its window starts,
so a malformed walk stops the launch before anything does; hence no GUI
toolkit is imported here, and the reader sits below the GUI, where every
GUI's driver reads the same script. The drivers, which perform the steps,
are ``qt.walk`` and ``ui.walk``.

A walk is a JSON list of steps, each an object with ``do`` naming the action
and the keys that action takes. Any step may carry ``settle_s`` (seconds to
let the app answer before the next step, default 0.3) and ``note`` (free text
carried into the record). A walk whose step 1 is ``keep_startup_notices``
leaves the notices bring-up raised for its own steps; any other has them
pressed OK before its step 1.
"""

import importlib.util
import inspect
import json
import os
import pathlib
from typing import ClassVar

from _lumascope.lib.lumascope_error import RefusalCause
from _lumascope.lib.real_numbers import is_finite_number
from _lumascope.modules.exceptions import Refusal

DEFAULT_SETTLE_S = 0.3

# For each action: the keys it needs, and the ones it may carry.
_ACTIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    'press': (frozenset({'path'}), frozenset()),
    'type': (frozenset({'path', 'text'}), frozenset({'commit'})),
    'select': (frozenset({'path', 'value'}), frozenset()),
    'answer': (frozenset({'button'}), frozenset({'optional', 'timeout_s'})),
    'choose': (frozenset({'path'}), frozenset({'file', 'cancel'})),
    'read': (frozenset({'path', 'props'}), frozenset()),
    'shot': (frozenset({'name'}), frozenset({'path'})),
    'wait': (frozenset(), frozenset({'timeout_s'})),
    'hold': (frozenset({'seconds'}), frozenset()),
    'inject': (frozenset({'fault'}), frozenset({'args'})),
    'close': (frozenset(), frozenset()),
    'quit': (frozenset(), frozenset()),
    'keep_startup_notices': (frozenset(), frozenset()),
}
_EVERY_STEP = frozenset({'do', 'settle_s', 'note'})


class WalkFileError(Refusal, ValueError):
    """A walk file that cannot be performed as written; the message names the step.

    Refused at launch, before anything starts: the same walk can be
    performed once its file is mended. A ``ValueError``, as a malformed
    argument is.

    Attributes:
        reason: ``'walk_file_refused'``.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'walk_file_refused': RefusalCause.REQUEST}
    title = 'Walk File Refused'


def take_walk_flag(
    argv: list[str], *, simulate: bool, needs: tuple[str, str]
) -> tuple[pathlib.Path, list[dict]] | None:
    """The walk ``--walk=<file>`` names, as (its resolved path, its steps).

    Every ``--walk=`` argument is removed from ``argv`` first, refused or
    not, because the launch's own parser exits on a flag it does not know.
    None when none is given.

    Args:
        argv: The launch's arguments.
        simulate: Whether the launch is on the simulator.
        needs: The module the launcher's driver cannot run without, and what
            a launch without it is told it needs.

    Raises:
        WalkFileError: given more than once, a walk with an ``inject`` step
            without ``simulate`` (a real scope presents no simulator
            faults), or without the module ``needs`` names.
        OSError, ValueError: from ``read_walk``.
    """
    flags = [arg for arg in argv if arg.startswith('--walk=')]
    for flag in flags:
        argv.remove(flag)
    if not flags:
        return None
    if len(flags) > 1:
        raise WalkFileError('give --walk once')
    # Looked up, not imported, so the flag is still read before the window toolkit loads.
    module, told = needs
    if importlib.util.find_spec(module) is None:
        raise WalkFileError(f'--walk needs {told}')
    path = pathlib.Path(flags[0].split('=', 1)[1]).resolve()
    steps = read_walk(path)
    # Refused at launch, not at the step: on a real scope the walk would
    # otherwise move the stage through every step before it.
    if not simulate:
        for number, step in enumerate(steps, start=1):
            if step['do'] == 'inject':
                raise WalkFileError(f"{path}: step {number}: 'inject' needs --simulate")
    return path, steps


def read_walk(path: pathlib.Path) -> list[dict]:
    """The steps in the walk file at ``path``.

    Raises:
        OSError: the file cannot be read.
        ValueError: the file is not JSON (``json.JSONDecodeError``), or a step
            is malformed (``WalkFileError``).
    """
    return parse_walk(pathlib.Path(path).read_text(encoding='utf-8'), source=str(path))


def parse_walk(text: str, *, source: str) -> list[dict]:
    """The steps in a walk's JSON text, each checked against its action.

    Raises:
        json.JSONDecodeError: the text is not JSON.
        WalkFileError: not a list of steps, a step whose action is unknown,
            lacks a key it needs, or carries one it does not take, or two
            shots that would write the same file.
    """
    steps = json.loads(text)
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
        raise WalkFileError(f'{source}: a walk is a list of steps, each a JSON object')
    for number, step in enumerate(steps, start=1):
        _check_step(step, f'{source}: step {number}')
        if step['do'] == 'quit' and number != len(steps):
            raise WalkFileError(f'{source}: step {number}: quit ends a walk; it is the last step')
        if step['do'] == 'keep_startup_notices' and number != 1:
            raise WalkFileError(
                f'{source}: step {number}: keep_startup_notices says what happens before '
                f'step 1; it is step 1'
            )
    # A shot writes exactly its name, replacing what is there, so a second
    # shot of the same name would silently take the first one's place.
    written: dict[str, int] = {}
    for number, step in enumerate(steps, start=1):
        if step['do'] != 'shot':
            continue
        file = os.path.normpath(step['name'])
        if file in written:
            raise WalkFileError(
                f'{source}: step {number}: shot {step["name"]!r} writes the file '
                f'step {written[file]} writes'
            )
        written[file] = number
    return steps


def clears_startup_notices(steps: list[dict]) -> bool:
    """Whether the walk presses OK on the notices bring-up raised before its step 1.

    Every walk does but one that tests such a notice, whose step 1 is
    ``keep_startup_notices``: the notice is then left for its steps.
    """
    return not steps or steps[0]['do'] != 'keep_startup_notices'


def ends_in_quit(steps: list[dict]) -> bool:
    """Whether the walk stops the app at its end: one that ends in ``quit``."""
    return bool(steps) and steps[-1]['do'] == 'quit'


def unattended(steps: list[dict]) -> bool:
    """Whether the walk is run with nobody at the screen.

    One that ends in ``quit``, or that closes the window itself (``close``):
    either ends the app, so a walk that stops at a failed step stops the app
    too rather than leave it open behind a popup nobody will answer.
    """
    return ends_in_quit(steps) or any(step['do'] == 'close' for step in steps)


def _check_step(step: dict, where: str) -> None:
    action = step.get('do')
    if action not in _ACTIONS:
        raise WalkFileError(
            f'{where}: unknown action {action!r} (one of {", ".join(sorted(_ACTIONS))})'
        )
    needs, may = _ACTIONS[action]
    missing = sorted(needs - step.keys())
    if missing:
        raise WalkFileError(f'{where}: {action!r} needs {", ".join(missing)}')
    unknown = sorted(step.keys() - needs - may - _EVERY_STEP)
    if unknown:
        raise WalkFileError(f'{where}: unknown key {unknown[0]!r} for {action!r}')
    if action == 'choose' and ('file' in step) == bool(step.get('cancel')):
        raise WalkFileError(f"{where}: 'choose' needs file or cancel: true, not both")
    if action == 'read' and not (
        isinstance(step['props'], list)
        and step['props']
        and all(isinstance(p, str) for p in step['props'])
    ):
        raise WalkFileError(f"{where}: 'read' props is a non-empty list of property names")
    for key in ('path', 'text', 'value', 'button', 'file', 'name', 'fault'):
        if key in step and not isinstance(step[key], str):
            raise WalkFileError(f'{where}: {key} is text')
    # JSON reads Infinity, and a bool is an int to Python: neither is a wait.
    for key in ('settle_s', 'timeout_s', 'seconds'):
        if key in step and not (is_finite_number(step[key]) and step[key] >= 0):
            raise WalkFileError(f'{where}: {key} is a finite number of seconds, not negative')
    if action == 'inject':
        _check_fault(step, where)


def injectable_faults() -> dict:
    """The simulator faults a walk may inject, by name: every write a caller may make.

    ``SimulationAPI``'s marked members that are not reads, as their own
    marks say: those REST serves and the engineering ones a caller in the
    process makes, which the walk is; the walk adds no rule of its own. Imported
    here rather than at the top: the scope's modules load the project's
    logger, which a walk that injects nothing need not load before the app
    sets up.
    """
    from _lumascope.modules import api_surface
    from _lumascope.modules.lumascope_api.simulation import SimulationAPI

    return {
        name: member
        for name, member in vars(SimulationAPI).items()
        if api_surface.mark_of(member) is not None and not api_surface.reads_of(member)
    }


def _check_fault(step: dict, where: str) -> None:
    # Checked here, so a misspelt fault or argument stops the launch, not the
    # walk at its step after whatever ran before it. The values are the
    # member's door's to judge when the step calls it.
    args = step.get('args', {})
    if not isinstance(args, dict):
        raise WalkFileError(f"{where}: 'inject' args is an object of the fault's arguments")
    faults = injectable_faults()
    fault = step['fault']
    if fault not in faults:
        raise WalkFileError(
            f'{where}: unknown fault {fault!r} (one of {", ".join(sorted(faults))})'
        )
    # The fault's parameters after self; none takes *args or **kwargs.
    parameters = list(inspect.signature(faults[fault]).parameters.values())[1:]
    missing = [p.name for p in parameters if p.default is p.empty and p.name not in args]
    if missing:
        raise WalkFileError(f'{where}: {fault!r} needs {", ".join(missing)}')
    unknown = sorted(args.keys() - {p.name for p in parameters})
    if unknown:
        raise WalkFileError(f'{where}: unknown argument {unknown[0]!r} for {fault!r}')
