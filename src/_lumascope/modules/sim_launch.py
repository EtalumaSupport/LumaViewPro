# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The simulated scope a GUI launch names with its ``--sim-*`` flags.

Every GUI host reads its flags here, beside ``--simulate`` and before its
toolkit starts, so a malformed value stops the launch before anything
starts and each host takes the same flags in the same spellings. A launch
flag is the host's, not the API's: headless REST takes no simulated-scope
launch options.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

from _lumascope.drivers.simulated_camera import SimulatedStall
from _lumascope.drivers.simulated_specimen import Slide
from _lumascope.lib.lumascope_error import RefusalCause
from _lumascope.modules.app_environment import take_sim_launch_value
from _lumascope.modules.exceptions import ArgumentTypeRefusedError, Refusal
from _lumascope.modules.lumascope_api.simulation import (
    CameraReadAnswer,
    CameraReadNode,
    CameraWriteAnswer,
    CameraWriteNode,
    SimulatedCameraReadRefusal,
    SimulatedCameraWriteRefusal,
    SimulatedScope,
)
from _lumascope.modules.scope_parts import Board


class SimLaunchFlagError(Refusal, ValueError):
    """A ``--sim-*`` launch flag that cannot be used; the message names the flag and its spellings.

    Refused at launch, before anything starts: the same launch succeeds once
    the flag is mended. A ``ValueError``, as a malformed argument is.

    Attributes:
        reason: ``'sim_launch_flag_refused'``.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'sim_launch_flag_refused': RefusalCause.REQUEST
    }
    title = 'Simulator Launch Flag Refused'


@dataclass(frozen=True)
class _SimLaunchFlag:
    """One ``--<name>=<value>`` flag: its value's spellings, and the scope fields a value sets."""

    name: str
    usage: str
    fields: Callable[[str], dict[str, object]]


def _stall(field: str) -> Callable[[str], dict[str, object]]:
    def fields(value: str) -> dict[str, object]:
        after_s, for_s = value.split(',')
        return {field: SimulatedStall(after_s=float(after_s), for_s=float(for_s))}

    return fields


def _camera_refusal(
    field: str, record: type, node: type, answer: type
) -> Callable[[str], dict[str, object]]:
    def fields(value: str) -> dict[str, object]:
        given_node, given_answer, *count = value.split(',')
        if len(count) > 1:
            raise ValueError(f'{value!r} is not NODE,ANSWER[,COUNT]')
        return {
            field: (record(node(given_node), answer(given_answer), int(count[0]) if count else 1),)
        }

    return fields


def _camera(value: str) -> dict[str, object]:
    if value == 'absent':
        return {'camera_present': False}
    if value == 'hcg':
        return {'camera_supports_high_conversion_gain': True}
    raise ValueError(f'{value!r} is not absent or hcg')


def _slide(value: str) -> dict[str, object]:
    name, _, given = value.partition(':')
    slide = Slide(name)
    if given and slide == Slide.IMAGES:
        return {'slide': slide, 'slide_images': given}
    if given:
        return {'slide': slide, 'ronchi_lines_per_mm': float(given)}
    return {'slide': slide}


def _scene(value: str) -> dict[str, object]:
    if value not in ('still', 'drift'):
        raise ValueError(f'{value!r} is not still or drift')
    return {'drift': value == 'drift'}


def _unit_config(value: str) -> dict[str, object]:
    with open(value, encoding='utf-8') as unit:
        return {'unit_config': json.load(unit)}


def _no_firmware(value: str) -> dict[str, object]:
    boards = value.split(',')
    for board in boards:
        if board not in (Board.LED, Board.MOTOR):
            raise ValueError(f'{board!r} is not led or motor')
    return {'boards_without_firmware': frozenset(Board(board) for board in boards)}


SIM_LAUNCH_FLAGS: tuple[_SimLaunchFlag, ...] = (
    # Stops the simulated camera's frames AFTER seconds into the session, for
    # FOR seconds, the camera staying connected and grabbing: a stalled
    # stream, shown without hardware.
    _SimLaunchFlag('sim-camera-stall', 'AFTER,FOR (seconds)', _stall('camera_stall')),
    # Holds the file lane's worker AFTER seconds into the session, for FOR
    # seconds: a save drive that stops answering, so a stalled file writer is
    # shown without one.
    _SimLaunchFlag('sim-file-stall', 'AFTER,FOR (seconds)', _stall('file_stall')),
    # Draws the simulated sample's focus once within UM of where bring-up
    # leaves the stage, so the session needs a real autofocus; without it the
    # sample is in focus there. The simulated camera's alone: a model
    # simulated with an FX2 refuses it. A number here; its range is the
    # simulated scope record's.
    _SimLaunchFlag('sim-focal-spread', 'UM', lambda value: {'focal_spread_um': float(value)}),
    # Has the simulated camera refuse its next COUNT writes of NODE (1 when
    # not given) from bring-up on, so a camera that does not take a setting at
    # bring-up is shown without hardware. The simulated camera's alone: an
    # FX2 refuses it.
    _SimLaunchFlag(
        'sim-refused-camera-write',
        'NODE,ANSWER[,COUNT]',
        _camera_refusal(
            'refused_camera_writes', SimulatedCameraWriteRefusal, CameraWriteNode, CameraWriteAnswer
        ),
    ),
    # Has the simulated camera fail its next COUNT reads of NODE from
    # bring-up on, so a camera whose read fails at bring-up is shown without
    # hardware: minimum_exposure,failed,3 fails the gain and exposure range
    # bring-up reads after each readout write. The simulated camera's alone:
    # an FX2 refuses it.
    _SimLaunchFlag(
        'sim-refused-camera-read',
        'NODE,ANSWER[,COUNT]',
        _camera_refusal(
            'refused_camera_reads', SimulatedCameraReadRefusal, CameraReadNode, CameraReadAnswer
        ),
    ),
    # absent brings the simulated scope up with its camera unplugged, so a
    # launch with no camera is shown without hardware; hcg with a camera that
    # has a switchable conversion gain, so its toggle and a run in each mode
    # are shown without one.
    _SimLaunchFlag('sim-camera', 'absent|hcg', _camera),
    # ronchi puts the bench's 40 lines/mm Ronchi ruling on the simulated
    # stage in place of the cells, so a Ronchi run is shown without a bench;
    # ronchi:100 a ruling of that pitch. The record refuses a pitch that is
    # not a ruling's. images:<folder> shows each lit channel's own JPG from
    # the folder, for the manual's screenshots of the live view; the record
    # refuses a folder it cannot show.
    _SimLaunchFlag('sim-slide', 'cells|ronchi[:LINES_PER_MM]|images:<folder>', _slide),
    # The GUI simulator's slide drifts a pixel a frame, so its live display
    # shows a running stream; still holds it still, as a bench holds one, for
    # a measurement run through the GUI.
    _SimLaunchFlag('sim-scene', 'still|drift', _scene),
    # Brings the simulated scope up as the unit whose motorconfig.json the
    # file is, an OEM unit's included, on the simulated motor firmware: the
    # unit's name, axes and optics are shown without it.
    _SimLaunchFlag('sim-unit-config', '<file>', _unit_config),
    # Brings the simulated scope up with the named boards at their
    # MicroPython and no firmware, as a new board or a cut install is, on
    # the firmware and realistic tiers: the bring-up's words for it and the
    # LED board's update offer are shown without a bare board.
    _SimLaunchFlag('sim-no-firmware', 'led|motor|led,motor', _no_firmware),
)


def take_simulated_scope(argv: list[str], *, simulate: bool) -> SimulatedScope | None:
    """The simulated scope the ``--sim-*`` flags in ``argv`` name; None for a real scope.

    Each flag of ``SIM_LAUNCH_FLAGS`` is taken out of ``argv`` as
    ``take_sim_launch_value`` takes it. A flag not given leaves the record's
    default, except the slide's drift: a GUI's simulated slide drifts unless
    ``--sim-scene=still``.

    Raises:
        SimLaunchFlagError: a flag given twice, without ``simulate``, or
            with a value it cannot take, named with its spellings
            (``--sim-scene=still|drift: 'x' is not still or drift``); or a
            value the record refuses (a pitch that is not a ruling's, a unit
            config file holding no object), named ``--simulate``.
    """
    fields: dict[str, object] = {'drift': True}
    for flag in SIM_LAUNCH_FLAGS:
        try:
            value = take_sim_launch_value(argv, flag.name, simulate=simulate)
            if value is not None:
                fields.update(flag.fields(value))
        except (OSError, ValueError) as error:
            raise SimLaunchFlagError(f'--{flag.name}={flag.usage}: {error}') from error
    if not simulate:
        return None
    try:
        return SimulatedScope(**fields)
    except (ArgumentTypeRefusedError, ValueError) as error:
        raise SimLaunchFlagError(f'--simulate: {error}') from error
