# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""ProtocolsAPI -- protocol-author surface: construct Protocol objects.

The protocol constructors need one thing the Protocol data class cannot
hold for itself: the installation's tiling grids. They are a property of
the running INSTALLATION, not of any protocol, so the constructors hand
every protocol the scope's one copy and callers never pass it by hand.

The installation folder is the scope's own, given at its construction; the
tiling grids and the labware catalog a loaded protocol is judged
against both come from it, so a protocol is never built against another
installation's files.

This surface BUILDS protocols; it does not run them. The runner is
`ScopeSession.protocol_runner`.

It also owns the one rule that decides whether a protocol is admissible
on this scope at all -- whether the scope can put the glass it names in
the light path. That rule lives here because the facts it needs are the
scope's, and because every moment that admits a protocol (run, load,
new, navigating to a step) has to ask the SAME question. They used to
ask four different ones.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import pathlib
import time
import typing
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import _lumascope.modules.common_utils as common_utils
from _lumascope.lvp_logger import logger
import _lumascope.modules.path_utils as path_utils
from _lumascope.modules.activity_claim import guarded_write
from _lumascope.modules.finite_number import SUM_COUNT_RANGE, refuse_unless_finite_number
from _lumascope.modules.coord_transformations import AxisLimits, PlateLocation, StageOffset
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    CameraReadFailedError,
    MissingPart,
    PositionOutOfRangeError,
    ProtocolRunRefusedError,
    ProtocolStepsInvalidNotice,
    unknown_positions_sentence,
)
from _lumascope.modules.axes import Axis, AxisState, StageAxis
from _lumascope.modules.scope_parts import Part
from _lumascope.modules.zstack_config import ZStackReference
from _lumascope.modules.lumascope_api.runtime_state import slots_holding
from _lumascope.modules.api_surface import api, api_fields

if TYPE_CHECKING:
    import pandas as pd

    from _lumascope.modules.lumascope_api._lumascope import Lumascope
    from _lumascope.modules.protocol import Protocol
    from _lumascope.modules.tiling_config import TilingConfig, TilingGrids

_api_log = logging.getLogger('LVP.api')

# An edit of a protocol a caller holds, admitted and counted by the session's
# claim (``guarded_write``); a scope no session composes has none.
_guarded_write = guarded_write(lambda protocols: protocols._scope._activity_claim)


@dataclasses.dataclass(frozen=True)
class StepTargets:
    """Where a protocol step puts the scope, in the frames the motors take.

    ``turret_slot`` is None on a scope with no turret. ``x_um`` and ``y_um``
    are stage micrometers on the protocol's own plate; ``z_um`` is the step's. An
    axis the scope has no motor for is None (``stage_targets``).
    """

    turret_slot: int | None
    x_um: float | None
    y_um: float | None
    z_um: float | None


@api_fields('objective_id', 'step_indexes', 'reassigned_step_indexes', 'choices')
@dataclasses.dataclass(frozen=True)
class TurretSlotQuestion:
    """Which turret slot some steps of a protocol mean: what to ask the person.

    Returned by ``ScopeSession.turret_slot_questions``, one per objective
    whose steps cannot say which slot they mean: the objective is in two
    or more slots and the steps recorded none (a protocol from before steps
    recorded their slot), or the slot a step recorded now holds another
    objective. The answer goes back through
    ``ScopeSession.point_steps_at_turret_slot``; until then a run and going
    to one of these steps are refused.

    Attributes:
        objective_id: The objective the steps name.
        step_indexes: The indexes of the steps the answer points at, ascending.
        reassigned_step_indexes: Those of ``step_indexes`` whose recorded slot now holds
            another objective; the others recorded no slot.
        choices: The slots that hold ``objective_id`` now, ascending.
    """

    objective_id: str
    step_indexes: tuple[int, ...]
    reassigned_step_indexes: tuple[int, ...]
    choices: tuple[int, ...]

    @api
    @property
    def message(self) -> str:
        """The question as a person reads it: which steps, why it is asked, then the question.

        The steps are numbered from 1, as a person counts them, where
        ``step_indexes`` counts from 0. The sentence says the protocol records
        no slot for them, or, when any of them is in
        ``reassigned_step_indexes``, that the slot they were made at now holds
        another objective; it ends asking which slot they use. One step is
        spoken of as one (``Step 2 uses``), as is one slot. Read, never
        stored; it crosses the wire as a field of its own, so every window, a
        REST client's too, asks in the same words.

        Raises:
            Nothing.
        """
        which = ', '.join(str(index + 1) for index in self.step_indexes)
        *rest, last = (str(slot) for slot in self.choices)
        slots = f'slots {", ".join(rest)} and {last}' if rest else f'slot {last}'
        if len(self.step_indexes) == 1:
            steps, use, they_were, these = f'Step {which}', 'uses', 'it was', 'does this step'
        else:
            steps, use = f'Steps {which}', 'use'
            they_were, these = 'some of them were', 'do these steps'
        if self.reassigned_step_indexes:
            first = (
                f'{steps} {use} {self.objective_id}. The turret slot {they_were} made at now '
                f'holds another objective; {self.objective_id} is in {slots}.'
            )
        else:
            first = (
                f'{steps} {use} {self.objective_id}, which is in turret {slots}, and this '
                'protocol does not record which.'
            )
        return f'{first}\nWhich slot {these} use?'


def _plate_location_axes(position: PlateLocation, argument: str) -> dict[str, float | None]:
    """A plate location's X, Y and Z by axis, refusing a NaN on any.

    None is no position on that axis; NaN is no number at all, and a step
    stores it as no position, so a caller's NaN is refused before it is
    taken as one.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, naming the field under
            ``argument``.
    """
    axes = {'X': position.x_mm, 'Y': position.y_mm, 'Z': position.z_um}
    for field, value in zip(('x_mm', 'y_mm', 'z_um'), axes.values(), strict=True):
        if value is not None:
            refuse_unless_finite_number(value, f'{argument}.{field}')
    return axes


class ProtocolsAPI:
    """Protocol-construction sub-API on a Lumascope.

    Hosts the in-process protocol builders (`load_protocol`,
    `create_protocol`) the session's ``new_protocol`` and ``load_protocol``
    call, and the installation data root both resolve against.

    Every editor of a protocol the caller hands in is a guarded write: while
    a control session is held, an edit that is not its holder's is refused
    before it changes the protocol (``ControlSessionRefusedError``,
    ``'control_session_held'``), as the session's own editors are.
    """

    def __init__(self, scope: Lumascope) -> None:
        self._scope = scope

    def tiling_grids(self) -> TilingGrids:
        """The installation's tiling grids: the scope's one copy, read at bring-up.

        Every protocol is built against it, here and in the post-run builds,
        so the grids a protocol accepts and lays out are the grids
        ``tiling_config`` offers. An engine seam, not part of the L2 API
        surface: a caller chooses a grid by its label.
        """
        return self._scope._tiling_grids

    @property
    def tiling_config(self) -> TilingConfig:
        """The tiling grids this installation offers: the scope's copy, read at bring-up.

        What a caller needs to choose a grid: ``available`` lists the
        labels ``create_protocol`` and ``Protocol.apply_tiling`` accept,
        and ``default`` is the one to preselect; ``Protocol.tiling``
        names the grid a protocol's steps already carry, or says they carry
        more than one. Read once with the
        installation's other catalogs, so a tiling.json edited while the
        program runs is seen at the next start; a file no reader can use
        refuses the bring-up (``InstallationFileError``, naming it). The
        record is frozen: a caller cannot change the grids a session offers.

        Raises:
            Nothing.
        """
        return self._scope._tiling_grids.config

    def load_protocol(self, file_path: str | pathlib.Path) -> Protocol:
        """Load a Protocol from disk.

        Wraps ``Protocol.from_file(...)`` against the scope's tiling grids.
        The file's channel names are read as this scope's keys for them, so
        a file saved in an earlier release's names lights the LEDs it was
        made with.

        Args:
            file_path: Path to the protocol file.

        Returns:
            Protocol: The loaded Protocol instance.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``file_path``; ``'not_a_file'``, a folder is.
            ProtocolNotLoadedError: The file is there and cannot be read.
            ProtocolFormatError: On format issues (same surface as
                Protocol.from_file), or when the file names a plate this
                installation's labware catalog does not have. Refused
                here, by name, before any object exists: a protocol whose
                plate the scope cannot be on must never be adopted.
            ProtocolRunRefusedError: The file names glass this scope
                cannot put in the light path, or has a step on a channel this
                scope does not have, with the reason a run would give for
                the same file. Refused for the same reason the plate is: a
                caller must not be handed a protocol it can edit, navigate
                and save but never perform. ``'validation_failed'``, a step
                names an objective this installation's catalog lacks (a
                2.3 file's bare "20x"), asked before the turret's reasons as
                a run asks it. ``'channel_unknown'``, a step
                names a channel no release has (``refuse_absent_channels``).
                ``'values_out_of_range'``, its Layer Settings block holds a
                value no channel setting takes, each named: applying them
                would be refused. A file with no block (v5) has its rows
                inferred from its steps, whose values are told, not refused.
        """
        from _lumascope.modules.protocol import Protocol

        started = time.monotonic()
        protocol = Protocol.from_file(
            file_path=path_utils.existing_file(file_path),
            tiling_grids=self.tiling_grids(),
            unit=self._scope.channel_identity,
            wellplate_loader=self._scope.wellplate_loader,
        )
        read = time.monotonic()
        # After the parse, so a file that is not a protocol at all is
        # answered as that rather than as a turret problem, and before the
        # return, so no caller ever holds an inadmissible protocol. Whether
        # each objective is real glass first, then whether this scope can put
        # it in the light path: the run's order.
        steps = protocol.steps()
        self.refuse_uncataloged_objectives(
            zip(range(len(steps)), steps['Name'], steps['Objective'], strict=True)
        )
        self.refuse_unaddressable_objectives(steps['Objective'].to_list())
        self.refuse_absent_channels(protocol)
        # The file's own block alone: rows inferred from its steps are the
        # steps' values, lenient here and told below.
        if protocol.has_saved_channel_settings():
            self.refuse_channel_settings_out_of_range(protocol)
        self._fill_turret_slots(protocol)
        # Unsolicited, as the loader's duplicate-filename notice is: a load
        # may be the startup adoption, which nobody asked for.
        self._report_invalid_steps(protocol, solicited=False)
        # The load runs on the caller's thread (the GUI's, at a Load and at
        # startup), so a large protocol holds that thread for its whole
        # length; the split says whether the read or the checks cost it.
        checked = time.monotonic()
        logger.info(
            f'[Protocol] Loaded "{pathlib.Path(file_path).name}": '
            f'{protocol.num_steps} steps, read in {read - started:.2f} s, '
            f'checked in {checked - read:.2f} s'
        )
        return protocol

    def _report_invalid_steps(self, protocol: Protocol, *, solicited: bool) -> None:
        """Tell the caller once when the protocol holds a step the run will refuse.

        A loaded file may carry a field the run gate rejects, and an edit
        composed from live settings may too; neither is refused here, so
        the step can be fixed in the app, and the run start is where the
        refusal lives. A notice, like the duplicate-filename one the loader
        reports: reported, never raised.
        """
        from _lumascope.modules.notification_center import notifications

        errors = protocol.validate_steps(self._scope.objectives)
        if errors:
            notifications.report_outcome(
                ProtocolStepsInvalidNotice(errors=errors), solicited=solicited, category='Protocol'
            )

    def create_protocol(
        self,
        *,
        input_config: dict | None = None,
        empty_config: dict | None = None,
    ) -> Protocol:
        """Construct a Protocol in-memory: the in-process builder the
        session's ``new_protocol`` and ``create_empty_protocol`` and the
        runner's internal starters call. A caller of the API builds through
        those.

        Two sources (pass exactly one):
          - input_config={...}: positions, channel_configs, the z-stack, the
            tiling, the schedule and the frame; built flat by
            Protocol.from_config, then tiled and stacked.
          - empty_config={...}: labware_id, period, duration,
            frame_dimensions and binning for an empty-steps protocol, which needs no
            objective; routed through Protocol.create_empty.
        The protocol is built against the scope's tiling grids. The
        configuration is judged whole before anything is built: every key
        the build reads, present and of its kind, and no key it does not.

        Args:
            input_config: A protocol's configuration, or None.
            empty_config: An empty protocol's configuration, or None.

        Returns:
            Protocol: Newly constructed Protocol instance.

        Raises:
            ArgumentRefusedError: ``'protocol_source_ambiguous'``, not
                exactly one source was given; ``'missing_key'``,
                ``'wrong_kind'``, ``'not_a_number'``,
                ``'not_offered'`` (the z-stack's reference or a channel's acquire
                mode), ``'channel_unknown'`` or ``'not_read'`` (a key the
                build does not read, ``takes`` the keys its level is read
                for), a key of the configuration, named by its path in
                ``argument``.
            CatalogNameRefusedError: the configuration names a plate or an
                objective the installation's catalogs do not hold.
            ProtocolRunRefusedError: the configuration cannot be built --
                ``objective_not_given``, ``focus_not_given`` -- or the grid
                it asks for cannot be, as ``apply_tiling`` refuses it
                (``tiling_unknown``, ``overlap_out_of_range``,
                ``positions_unreachable``, ``tiles_outside_travel``), or the
                stack, as ``apply_zstacking`` refuses it
                (``zstack_not_configured``, ``positions_unreachable``,
                ``zslices_outside_travel``); reported once.
            ConfigError: no session has bound the scope, so it has no stage
                offset to lay the grid out at.

        A configuration is built flat, one step per acquiring channel per
        position, then tiled by ``Protocol.apply_tiling`` and stacked by
        ``Protocol.apply_zstacking``, the one grid build and the one z-stack
        build, so a New protocol's tiles and stacks are ordered, grouped,
        focused and refused as Apply's and Add's are.
        """
        from _lumascope.modules.protocol import Protocol, refuse_unless_buildable_config

        sources = {'input_config': input_config, 'empty_config': empty_config}
        given = [name for name, value in sources.items() if value is not None]
        if len(given) != 1:
            raise ArgumentRefusedError(
                'protocol_source_ambiguous',
                argument='input_config',
                value=len(given),
                offered=tuple(sources),
            )
        refuse_unless_buildable_config(
            input_config if input_config is not None else empty_config,
            given[0],
            empty=empty_config is not None,
        )
        grids = self.tiling_grids()
        if input_config is not None:
            protocol = Protocol.from_config(
                input_config=input_config,
                tiling_grids=grids,
                capabilities=self._scope.capabilities,
                objective_helper=self._scope.objective_helper,
                wellplate_loader=self._scope.wellplate_loader,
            )
            protocol.apply_tiling(
                tiling=input_config['tiling'],
                frame_dimensions=input_config['frame_dimensions'],
                binning_size=input_config['binning'],
                axis_limits=self._travel_limits(),
                labware=self._scope.wellplate_loader.get_plate(labware_id=protocol.labware_id),
                stage_offset=self._scope.runtime_state.stage_offset,
                overlap_percent=input_config.get('tiling_overlap_pct', 0.0),
                capabilities=self._scope.capabilities,
                objective_helper=self._scope.objective_helper,
            )
            if input_config['use_zstacking']:
                protocol.apply_zstacking(input_config['zstack_params'], self._travel_limits())
            self._stamp_turret_slots(protocol)
        else:
            protocol = Protocol.create_empty(
                config=empty_config,
                tiling_grids=grids,
                capabilities=self._scope.capabilities,
                objective_helper=self._scope.objective_helper,
                wellplate_loader=self._scope.wellplate_loader,
            )
        # Built whole: what it is now is what its builder asked for, so it
        # has no unsaved change until someone edits it.
        protocol.record_saved(protocol.fingerprint(), None)
        return protocol

    @_guarded_write
    def add_step(
        self,
        protocol: Protocol,
        *,
        channel_configs: dict,
        plate_position: PlateLocation,
        channel_order: list[str] | None = None,
        before_step_index: int | None = None,
        after_step_index: int | None = None,
        zstack_params: dict | None = None,
    ) -> list[int]:
        """Add one step per acquiring channel to ``protocol`` at ``plate_position``.

        The GUI's Add Step and a script's add are this one call. A channel
        whose ``acquire`` is None contributes no step, and when no channel
        acquires the add is refused rather than silently doing nothing:
        the click used to return bare, so the user saw nothing happen and
        nothing said why. The step records the active objective, read
        where the add is judged; when no one can say which objective is in
        the light path the add is refused, or the step would record glass
        the scope cannot say it has.

        ``channel_order`` names the channels whose steps come first, in that
        order; channels it does not name follow in the order given. Each
        channel's step is placed after the previous channel's, so the protocol
        reads in that order. The steps of one add share one channel group
        id, and that, not their order, is what makes them one composite:
        two adds at one position are two composites.

        ``before_step_index`` or ``after_step_index`` places the steps; with neither
        they follow the last step, which is what a script building a
        protocol one add at a time means by "add".

        ``zstack_params`` (``range_um``, ``step_size_um``, ``z_reference``) makes
        each added step a z-stack around the live Z, built as
        ``apply_zstacking`` builds one; the protocol's other steps are left as
        they are, where they are. The stack is judged before anything is
        added, so a stack that cannot be built adds nothing.

        Returns the inserted steps' indexes, in protocol order: each
        stack's slices when stacked. The inserted steps sit together, so a
        caller reads them without recomputing where the add put them.

        Raises:
            ProtocolRunRefusedError: an axis does not know its position, or
                no channel acquires; ``'step_position_missing'``,
                ``plate_position`` is None on an axis this scope moves;
                ``'positions_outside_travel'``,
                ``plate_position`` lies outside the stage's travel. With
                ``zstack_params``, also what ``apply_zstacking`` refuses.
            ObjectiveUnknownError: the active objective is unknown, for the
                reason ``runtime_state.resolve_current_objective`` gives (on a
                turret scope, ``'slot_unassigned'`` for a slot with no
                objective). Asked after the position.
            ArgumentRefusedError: ``'not_a_number'``, an axis of
                ``plate_position`` is NaN (named under ``at``, the session's
                argument it comes from); with ``zstack_params``, as
                ``apply_zstacking``.
            ProtocolError: an impossible ``before_step_index`` / ``after_step_index``,
                or both given (raised by the protocol).
        """
        from _lumascope.modules.protocol import Protocol

        objective_id = self._recordable_objective(verb='add')
        self.refuse_no_acquiring_channel(channel_configs)
        axes = _plate_location_axes(plate_position, 'at')
        # A step with no position on an axis this scope moves would be taken
        # wherever the last move left the stage; a run refuses it only once
        # it starts, in words about a scope without that axis.
        lacking = [axis for axis in self._driven_axes() if axes[axis] is None]
        if lacking:
            named = ', '.join(lacking)
            self._refuse(
                reason='step_position_missing',
                message=(
                    f'The new step has no {named} position, and this scope moves {named}.\n\n'
                    f'Please give it a {named} position, or add it at the live position.'
                ),
            )
        # Judged before the z-stack, so a base Z outside travel is one refusal.
        outside = self._outside_travel([('the new step', axes)], protocol.labware_id)
        if outside:
            self._refuse(
                reason='positions_outside_travel',
                message=(
                    f"The new step falls outside the stage's travel on {outside[0][1]}.\n\n"
                    "Please add it at a position inside the stage's travel."
                ),
            )

        ordered = [channel for channel in (channel_order or []) if channel in channel_configs]
        ordered += [channel for channel in channel_configs if channel not in ordered]
        if before_step_index is None and after_step_index is None:
            after_step_index = protocol.num_steps - 1
        acquiring = [
            channel for channel in ordered if Protocol.channel_acquires(channel_configs[channel])
        ]
        if zstack_params is not None:
            Protocol.refuse_unbuildable_zstack(
                zstack_params,
                self._travel_limits(),
                [(f'the new {channel} step', plate_position.z_um) for channel in acquiring],
            )
        first_added = before_step_index if before_step_index is not None else after_step_index + 1

        added = 0
        channel_group_id = protocol.new_channel_group_id()
        turret_slot = self._live_turret_slot()
        for channel in acquiring:
            channel_config = channel_configs[channel]
            protocol.insert_step(
                step_name=None,
                channel=channel,
                channel_config=channel_config,
                plate_position=plate_position,
                objective_id=objective_id,
                channel_group_id=channel_group_id,
                turret_slot=turret_slot,
                before_step_index=before_step_index,
                after_step_index=after_step_index,
            )
            added += 1
            # The next channel goes after this one. Handing every channel the
            # same index puts each new step AT that index, which reads the
            # channels back in reverse. The index is arithmetic, not a
            # name lookup: a loaded file may carry duplicate names.
            inserted_at = (
                before_step_index if before_step_index is not None else after_step_index + 1
            )
            before_step_index, after_step_index = None, inserted_at
        if zstack_params is not None:
            steps_before = protocol.num_steps
            protocol.apply_zstacking(
                zstack_params,
                self._travel_limits(),
                only=range(first_added, first_added + added),
            )
            added += protocol.num_steps - steps_before
        self._report_invalid_steps(protocol, solicited=True)
        return list(range(first_added, first_added + added))

    def _refuse_channel_already_in_add(
        self, protocol: Protocol, step_index: int, channel: str
    ) -> None:
        """Refuse giving step ``step_index`` a channel another step of its add takes.

        An add's steps are one composite with one image per channel, so a
        second step of one channel would leave the composite two images for
        one plane, refused only after the run has captured both. A step
        recorded before adds were (group -1) has no add to check. An edit
        that keeps the step's channel writes no second step of it: the
        slices of a stacked channel share their add and their channel, and
        are not one another's duplicates.
        """
        step = protocol.step_row(step_index=step_index)
        if step['Channel Group ID'] == -1 or channel == step['channel']:
            return
        group = step['Channel Group ID']
        steps = protocol.steps().reset_index(drop=True)
        same_add = steps[(steps['Channel Group ID'] == group) & (steps.index != step_index)]
        if channel in set(same_add['channel']):
            self._refuse(
                reason='channel_already_in_add',
                message=(
                    'A composite has one image per channel, and this one already has '
                    f'{channel}. Please add {channel} as a new step.'
                ),
            )

    @_guarded_write
    def update_step(
        self,
        protocol: Protocol,
        step_index: int,
        *,
        channel: str,
        channel_configs: dict,
        plate_position: PlateLocation,
        label: str | None = None,
    ) -> str:
        """Rewrite step ``step_index`` of ``protocol`` from ``channel`` at ``plate_position``.

        The GUI's Update Step and a script's update are this one call, and
        it is refused for the same reasons an add is: a step is a saved
        position and the objective it was taken with, whichever button
        saved it.

        ``channel`` is the channel the step takes after the update. ``label`` renames the step; None keeps its label.

        On an axis this scope has no motor for, the step keeps the position
        it has: the scope measured nothing there, so a loaded step's X/Y
        survive an update on a scope without a stage.

        Returns the step's name after the update.

        Raises:
            ProtocolRunRefusedError: an axis does not know its position
                (``'position_unknown'``), or the channel the step takes is
                not set to acquire (``'no_acquiring_channel'``, as an add), or
                ``channel`` is already taken by another step made by the same
                ``add_step`` call, since steps added together are one composite,
                one image per channel (``'channel_already_in_add'``). The step
                is unchanged.
            StepEditRefusedError: ``'step_value_refused'``, the step is a
                slice of a z-stack and ``channel`` is not its channel (raised
                by the protocol). The step is unchanged.
            ObjectiveUnknownError: the active objective is unknown, as an
                add refuses it; the step is unchanged.
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol`` (raised by the protocol), judged before
                anything else: an empty protocol has no step to update,
                whatever the channel.
        """
        from _lumascope.modules.protocol import Protocol

        step = protocol.step_row(step_index=step_index)
        objective_id = self._recordable_objective(verb='update')

        if not Protocol.channel_acquires(channel_configs[channel]):
            self._refuse(
                reason='no_acquiring_channel',
                message=(
                    f'{channel} is not set to acquire, so there is no step to make. '
                    f'Please set {channel} to Image or Video first.'
                ),
            )

        self._refuse_channel_already_in_add(protocol, step_index, channel)

        axes = self._scope.capabilities.axes
        has_xy = 'X' in axes and 'Y' in axes
        plate_position = PlateLocation(
            x_mm=plate_position.x_mm if has_xy else step['X'],
            y_mm=plate_position.y_mm if has_xy else step['Y'],
            z_um=plate_position.z_um if 'Z' in axes else step['Z'],
        )

        protocol.modify_step(
            step_index=step_index,
            label=label,
            channel=channel,
            channel_config=channel_configs[channel],
            plate_position=plate_position,
            objective_id=objective_id,
            turret_slot=self._live_turret_slot(),
        )
        self._report_invalid_steps(protocol, solicited=True)
        return protocol.step_row(step_index=step_index)['Name']

    def focus_z_um(self, *, then: str) -> float:
        """The live Z, as a focus to save into a channel or a step.

        Rounded to the precision every kept Z is stored at, so a focus and a
        bookmark saved at one Z store one number.

        Args:
            then: What the user does once Z knows its position, ending the
                refusal (e.g. ``'save the focus'``).

        Each refusal is raised, not reported: the caller's boundary
        reports it.

        Raises:
            ProtocolRunRefusedError: ``'positions_unreachable'`` -- this
                scope has no Z axis, so there is no focus to save.
            HardwareCommandRefusedError: ``'scope_disconnected'`` or
                ``'not_connected'``, Z's motor controller is out of reach
                (as ``MotionAPI.positions_to_keep``).
            AxisStateUnknownError: ``'position_unknown'``, Z is homing or
                lost its reference, so the number it answers is the last
                one it reported.
            AxisMovingError: ``'axis_moving'``, Z is moving, so its number
                is a place it is passing through.
        """
        self._refuse_no_focus_axis(then)
        z = self._scope.motion.positions_to_keep(('Z',), then=then)['Z']
        return round(z, common_utils.max_decimal_precision('z'))

    def check_focus_z(self, z_um: float, *, then: str) -> float:
        """A given Z, as a focus to save into a channel: one this scope's Z can reach.

        A channel's focus is where every new step of the channel is born, so a
        number no move could reach would be refused at every step made from
        it. This says only that the number is such a Z; where it came from is
        the caller's.

        Args:
            z_um: The Z, in micrometers.
            then: What the user does once the scope has a Z, ending the
                refusal (e.g. ``'save the focus'``).

        Returns:
            ``z_um`` as a float.

        Raises:
            ProtocolRunRefusedError: ``positions_unreachable`` -- this scope
                has no Z axis.
            ArgumentRefusedError: ``'not_a_number'``, ``z_um`` is not a
                finite number.
            PositionOutOfRangeError: ``z_um`` lies outside Z's travel.
        """
        self._refuse_no_focus_axis(then)
        refuse_unless_finite_number(z_um, 'z_um')
        z = float(z_um)
        limits = self._scope.motion.axis_limits('Z')
        low, high = (-math.inf, math.inf) if limits is None else (limits.min_um, limits.max_um)
        if not low <= z <= high:
            raise PositionOutOfRangeError('Z', z, low, high)
        return z

    def _refuse_no_focus_axis(self, then: str) -> None:
        """Refuse ``positions_unreachable`` on a scope with no Z axis."""
        if not self._scope.capabilities.has_focus:
            self._refuse(
                reason='positions_unreachable',
                message=f'This scope has no motor for Z, so it cannot {then}.',
            )

    @_guarded_write
    def apply_focus_to_channel_steps(self, protocol: Protocol, channel: str, z: float) -> int:
        """Write ``z`` as the Z of every step of ``channel``; returns how many.

        A slice of a z-stack takes ``z`` plus its offset from its channel's
        reference slice, so each stack is placed with its reference at ``z``
        and keeps its spacing.

        Raises:
            ProtocolError: ``z`` is not a number (raised by the protocol).
        """
        return protocol.apply_focus_all_channel_steps(channel=channel, z=z)

    @_guarded_write
    def delete_step(self, protocol: Protocol, step_index: int) -> None:
        """Remove step ``step_index`` from ``protocol``; the steps after it move up one.

        Raises:
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol`` (raised by the protocol). Nothing is
                removed.
        """
        protocol.delete_step(step_index=step_index)
        self._report_invalid_steps(protocol, solicited=True)

    @_guarded_write
    def rename_step(self, protocol: Protocol, step_index: int, label: str) -> str:
        """Give step ``step_index`` the label ``label``, kept through later channel changes.

        Characters a filename cannot carry are removed from ``label``.
        Returns the step's name after the rename. A rename to the label the
        step already holds as its own changes nothing, so it gives no
        invalid-step notice: a name field sends the name it shows when Enter
        is pressed on it.

        Raises:
            StepNotFoundError: ``'no_such_step'``, ``step_index`` is not a
                step of ``protocol`` (raised by the protocol).
            StepEditRefusedError: ``'step_value_refused'``, ``label`` has no
                letter, digit, dash or underscore. The step keeps its name.
        """
        before = protocol.step_row(step_index=step_index)[['Label', 'Auto_Named']].tolist()
        protocol.modify_name(step_index=step_index, step_name=label)
        after = protocol.step_row(step_index=step_index)
        if after[['Label', 'Auto_Named']].tolist() != before:
            self._report_invalid_steps(protocol, solicited=True)
        return after['Name']

    @_guarded_write
    def set_labware(self, protocol: Protocol, labware_id: str) -> str:
        """Put ``protocol`` on the plate ``labware_id``; returns the key it took.

        Every position a step holds is stated against the protocol's plate.
        On a scope with no XY stage there is no plate to move over, so the
        protocol takes Center Plate whatever was asked, and a different plate
        asked for is logged as replaced.

        Raises:
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has. The protocol keeps its
                plate.
        """
        from _lumascope.modules.labware_loader import CENTER_PLATE

        key = self._scope.wellplate_loader.resolve_plate_key(labware_id)
        if not self._scope.capabilities.has_xy_stage and key != CENTER_PLATE:
            _api_log.info(
                f'[API] protocol plate {key!r} replaced by {CENTER_PLATE!r}: '
                'this scope has no XY stage'
            )
            key = CENTER_PLATE
        protocol.modify_labware(labware_id=key)
        return key

    @_guarded_write
    def apply_tiling(
        self,
        protocol: Protocol,
        tiling: str,
        *,
        frame_dimensions: dict,
        binning_size: int,
        overlap_percent: float,
    ) -> None:
        """Expand each step of ``protocol`` not yet tiled into the tile grid ``tiling``.

        Steps already tiled keep their tiles. The tiles are laid out on the
        protocol's own plate, at the scope's stage offset, and ordered as a
        run visits them.

        Raises:
            ProtocolRunRefusedError: ``tiling`` is not a grid this
                installation offers, every step of the protocol is already
                tiled, a step's
                objective is not in the catalog, the scope has no X/Y
                motor, a step has no position on an axis this scope moves
                (``'step_position_missing'``), or a tile falls outside the
                stage's travel. Nothing changes.
            CatalogNameRefusedError: the protocol's plate is not in the
                catalog (``'labware_unknown'``). Nothing changes.
            ConfigError: no session has bound the scope, so it has no stage
                offset. Nothing changes.
        """
        self.refuse_missing_positions(protocol.steps(), then='tile them')
        protocol.apply_tiling(
            tiling=tiling,
            frame_dimensions=frame_dimensions,
            binning_size=binning_size,
            axis_limits=self._travel_limits(),
            labware=self._scope.wellplate_loader.get_plate(labware_id=protocol.labware_id),
            stage_offset=self._scope.runtime_state.stage_offset,
            overlap_percent=overlap_percent,
            capabilities=self._scope.capabilities,
            objective_helper=self._scope.objective_helper,
        )
        self._report_invalid_steps(protocol, solicited=True)

    @_guarded_write
    def apply_zstacking(
        self,
        protocol: Protocol,
        *,
        range_um: float,
        step_size_um: float,
        z_reference: ZStackReference,
    ) -> None:
        """Expand every step of ``protocol`` not already in a stack into a z-stack.

        ``z_reference`` says where each step's Z sits in its stack. The
        slices are ordered as a run visits them.

        Raises:
            ProtocolRunRefusedError: ``range_um`` or ``step_size_um`` is not
                greater than zero, the scope has no Z motor, a step has no
                position on an axis this scope moves
                (``'step_position_missing'``), or a slice falls outside the Z
                travel. Nothing changes.
            ArgumentRefusedError: ``'not_a_number'``, ``range_um`` or
                ``step_size_um`` is not a finite number. Nothing changes.
            ArgumentRefusedError: ``'not_offered'``, ``z_reference`` is not a
                ``ZStackReference``. Nothing changes.
        """
        self.refuse_missing_positions(protocol.steps(), then='stack them')
        protocol.apply_zstacking(
            zstack_params={
                'range_um': range_um,
                'step_size_um': step_size_um,
                'z_reference': z_reference,
            },
            axis_limits=self._travel_limits(),
        )
        self._report_invalid_steps(protocol, solicited=True)

    def stage_targets(
        self,
        protocol: Protocol,
        px: float | None,
        py: float | None,
        z: float | None,
        *,
        stage_offset: StageOffset | None = None,
    ) -> tuple[float | None, float | None, float | None]:
        """A plate position and Z of ``protocol`` as the stage targets this scope drives.

        The one conversion every step move takes its targets from -- a run's
        steps, its return between scans and after a z-stack, a person's Go
        To Step -- so none drives an axis the scope lacks: an axis with no
        motor is None, and so are X and Y when ``px`` or ``py`` is. X and Y
        are converted on the plate the PROTOCOL stores, not the one the
        session has selected: a step is driven in the frame it was written
        in, whatever plate the operator has since picked. ``stage_offset``
        is the live one unless a caller supplies the one it took (a run
        keeps the offset it started with).

        Returns:
            ``(x, y, z)`` in stage micrometers, each None where nothing is
            driven.

        Raises:
            CatalogNameRefusedError: the protocol's plate is not in the
                catalog (``'labware_unknown'``).
        """
        axes = self._scope.capabilities.axes
        x = y = None
        if 'X' in axes and 'Y' in axes and px is not None and py is not None:
            stage = self._scope.runtime_state.plate_to_stage(
                px, py, labware_id=protocol.labware_id, stage_offset=stage_offset
            )
            x, y = stage.x_um, stage.y_um
        return x, y, (z if 'Z' in axes else None)

    def step_targets(
        self, protocol: Protocol, step_index: int, *, stage_offset: StageOffset | None = None
    ) -> StepTargets:
        """The motor targets of step ``step_index``: the one conversion a run and a person's navigation share.

        The turret slot is the one the step recorded, so navigating to a
        step and running it look through the same glass, and two steps
        naming one objective in two slots each go to their own. A step that
        recorded no slot means the only slot holding its objective. X, Y and
        Z are ``stage_targets``'s: None for an axis the scope lacks.

        Raises:
            StepNotFoundError: ``step_index`` is not a step of ``protocol``.
            ProtocolRunRefusedError: ``'step_position_missing'``, the step has
                no position on an axis this scope moves
                (``refuse_missing_positions``). ``'validation_failed'``, the
                step names an objective this installation's catalog lacks
                (``refuse_uncataloged_objectives``), asked first. Or this
                scope cannot put the step's objective in the light path
                (``refuse_unaddressable_objectives``):
                ``'turret_objectives_unassigned'``, no turret slot carries it;
                ``'objective_not_mounted'``, without a turret, it is not the
                mounted objective. Asked here, so a step whose slot was cleared
                after its protocol loaded is refused, never moved to through
                the wrong glass. ``'objective_in_several_slots'`` or
                ``'turret_slot_reassigned'``, the step cannot say which slot
                it means (``turret_slot_questions``).
            CatalogNameRefusedError: as ``stage_targets``.
        """
        return self.targets_of_step(
            protocol,
            step_index,
            protocol.step_row(step_index=step_index),
            stage_offset=stage_offset,
        )

    def targets_of_step(
        self,
        protocol: Protocol,
        step_index: int,
        step: pd.Series,
        *,
        stage_offset: StageOffset | None = None,
    ) -> StepTargets:
        """The motor targets of ``step``, step ``step_index`` of ``protocol`` as its caller read it.

        ``step_targets``'s conversion, for a caller that holds its read of
        the step (``ScopeSession.start_go_to_step``), so the targets are of
        the row it read whatever the list holds by now.

        Raises:
            As ``step_targets``, but for ``StepNotFoundError``.
        """
        # This step's own fields, not the protocol's frame: a run asks it at every step.
        lacking = [axis for axis in self._driven_axes() if step[axis] is None]
        if lacking:
            self._refuse_missing_positions([step['Name']], lacking, then='go to it')
        self.refuse_uncataloged_objectives([(step_index, step['Name'], step['Objective'])])
        self.refuse_unaddressable_objectives([step['Objective']])
        turret_slot = None
        if self._scope.capabilities.has_turret:
            turret_slot = self._slot_meant(
                step['Objective'],
                step['Turret Slot'],
                self._scope.runtime_state.turret_config(),
            )
            if turret_slot is None:
                self.refuse_unchosen_turret_slots(protocol, step_indexes=[step_index])
                # The rule above found the objective in a slot; none now
                # means one was cleared in between, and a step without its
                # slot would be imaged through other glass.
                self._refuse_unassigned({step['Objective']})
        x, y, z = self.stage_targets(
            protocol, step['X'], step['Y'], step['Z'], stage_offset=stage_offset
        )
        return StepTargets(turret_slot=turret_slot, x_um=x, y_um=y, z_um=z)

    def _travel_limits(self) -> dict[str, AxisLimits]:
        """The travel limits of each axis this scope has a motor for, by axis.

        The one read the run gate and the tile and z-stack builds judge
        positions against. Only the axes in ``capabilities.axes``: an axis the
        scope lacks has no travel, and ``axis_limits`` refuses it. An
        axis without software-enforced bounds (the turret's T) answers None
        and is left out.
        """
        return {
            axis: limits
            for axis in self._scope.capabilities.axes
            if (limits := self._scope.motion.axis_limits(axis)) is not None
        }

    def _recordable_objective(self, *, verb: str) -> str:
        """The active objective a step records, once the scope can vouch for the step.

        The one rule behind adding and updating a step, so the two cannot
        drift apart: a step records where the scope is and which objective
        it is looking through, and either can be unknown.

        Raises:
            ProtocolRunRefusedError: ``'position_unknown'``.
            ObjectiveUnknownError: the active objective is unknown, as
                ``runtime_state.resolve_current_objective`` says why.
        """
        # First, because a step is a saved position and ``plate_position``
        # is only as good as the axes it was read from: an axis that lost
        # its reference keeps answering the last number it reported, so the
        # step would save a real-looking place the scope no longer vouches
        # for. Every axis, Z and T included, even when the step's Z comes
        # from the channel's saved focus -- a step is where the scope will be
        # sent. And ahead of the objective, whose advice (set the slot's
        # objective) is wrong when the slot itself is what is unknown.
        unknown_axes = self._scope.motion.axes_without_position
        if unknown_axes:
            self._refuse(
                reason='position_unknown',
                message=(
                    f'Cannot {verb} the step. '
                    + unknown_positions_sentence(unknown_axes, then=f'{verb} the step')
                ),
                axes_without_position=unknown_axes,
            )
        objective_id, _ = self._scope.runtime_state.resolve_current_objective()
        return objective_id

    def refuse_no_acquiring_channel(self, channel_configs: dict) -> None:
        """Refuse a step add or a protocol build when no channel is set to acquire.

        A channel whose ``acquire`` is neither image nor video contributes no
        step, so with none acquiring an add adds nothing and a build gives
        an empty protocol; each used to do so silently, the click looking
        dead. The GUI's Add and New and a script's call share this one
        refusal.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this refusal through ``ScopeSession.new_protocol`` and ``add_step``.

        Raises:
            ProtocolRunRefusedError: reason ``no_acquiring_channel``.
        """
        from _lumascope.modules.protocol import Protocol

        if not any(Protocol.channel_acquires(cfg) for cfg in channel_configs.values()):
            self._refuse(
                reason='no_acquiring_channel',
                message=(
                    'No channel is set to acquire, so there is no step to make. '
                    'Please set a channel to Image or Video first.'
                ),
            )

    def refuse_channel_settings_out_of_range(self, protocol: Protocol) -> None:
        """Refuse a protocol whose Layer Settings hold a value no channel setting takes.

        Judged by the settings' channel ranges, for the rows a session applies:
        those of the channels this scope has, the others being dropped when
        applied. Asked where a protocol's Layer Settings arrive: a loaded
        file's own block, and ``ScopeSession.apply_channel_settings`` before
        it stores anything, for a protocol built in memory or one whose rows
        are inferred from its steps. A value past the hardware's limit is not
        refused: the channel write clamps it.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this refusal through ``ScopeSession.load_protocol`` and
        ``apply_channel_settings``.

        Raises:
            ProtocolRunRefusedError: ``'values_out_of_range'``, naming each
                value by channel, column and bound.
        """
        from _lumascope.modules.protocol import (
            channel_settings_values_refused,
            refuse_values_out_of_range,
        )

        present = {record.key_name for record in self._scope.channel_identity.channels}
        rows = {name: row for name, row in protocol.channel_settings.items() if name in present}
        refuse_values_out_of_range(
            channel_settings_values_refused(rows),
            "The protocol's Layer Settings",
        )

    def refuse_absent_channels(self, protocol: Protocol) -> None:
        """Refuse a protocol with a step on a channel this scope does not have.

        Asked where steps arrive that this scope's settings did not build: a
        loaded file, and a run about to start. A step this session builds
        (New, Add, Update, a composite) comes from channels set to acquire,
        and a channel this scope lacks is never set to acquire. A scope whose
        channels could not be resolved has none, and the words say so rather
        than naming a channel it lacks.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this refusal through ``ScopeSession.load_protocol`` and a run's start.

        A step naming a channel no release has is refused as that first: it
        is a typo or a hand edit, and no scope has its channel.

        Raises:
            ProtocolRunRefusedError: reason ``channel_unknown``, naming the
                channels and the steps; else ``not_on_this_scope``, naming
                the absent channels and the steps, ``missing`` the first's
                part, as the identity's rule refuses a command for one
                (``ChannelIdentity.refuse_unless_on_scope``).
            ConfigurationDefectError: ``'channels_unresolved'``, this
                scope's channels could not be resolved, so no step can run.
        """
        identity = self._scope.channel_identity
        present = {record.key_name for record in identity.channels}
        steps = protocol.steps()
        unknown = steps.loc[~steps['channel'].isin(common_utils.get_channels())]
        if not unknown.empty:
            self._refuse(
                reason='channel_unknown',
                message=(
                    f'{len(unknown)} step(s) name a channel LumaViewPro does not know '
                    f'({", ".join(sorted(set(unknown["channel"])))}), so they cannot be run: '
                    f'{common_utils.first_few(list(unknown["Name"]), separator=", ")}. '
                    f'Please delete those steps, or correct the file.'
                ),
            )
        absent = steps.loc[~steps['channel'].isin(present)]
        if absent.empty:
            return
        names = common_utils.first_few(list(absent['Name']), separator=', ')
        identity.refuse_unless_resolved(f'{len(absent)} step(s) cannot be run: {names}')
        missing = sorted(set(absent['channel']))
        channels = ', '.join(missing) + (' channels' if len(missing) > 1 else ' channel')
        self._refuse(
            reason='not_on_this_scope',
            message=(
                f'This scope ({identity.model}) has no {channels}, so {len(absent)} step(s) '
                f'cannot be run: {names}. Please delete those steps, or open the protocol on a '
                'scope that has the channel.'
            ),
            missing=MissingPart(Part.CHANNEL, channel=missing[0]),
        )

    def refuse_controls_not_offered(self, protocol: Protocol) -> None:
        """Refuse a protocol with a step that turns on a control its channel does not offer.

        Auto-gain on luminescence, a Sum above 1 or False Color on
        transmitted light: what a channel offers is what its block carries.
        A protocol loaded through ``ScopeSession.load_protocol`` has each
        one turned off and told; one read here (``load_protocol``) or built
        in memory meets it only at the run's start, which asks this after
        ``refuse_absent_channels``, so every channel named is this scope's.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this refusal at a run's start.

        Raises:
            ProtocolRunRefusedError: reason ``controls_not_offered``, naming the
                steps, their channels and the controls.
        """
        channels = set(protocol.steps()['channel'])
        offered = {channel: self._scope.read_setting(channel).keys() for channel in channels}
        refused = protocol.steps_with_controls_not_offered(offered)
        if not refused:
            return
        listed = common_utils.first_few(
            [f'{name} ({channel} {column.replace("_", " ")})' for name, channel, column in refused],
            separator=', ',
        )
        self._refuse(
            reason='controls_not_offered',
            message=(
                f'{len(refused)} step control(s) are on where their channel does not offer '
                f'them, so the protocol cannot be run: {listed}. Please turn each off (a Sum of '
                '1), or open the protocol in LumaViewPro, which turns them off.'
            ),
        )

    def refuse_uncataloged_objectives(self, steps: Iterable[tuple[int, object, object]]) -> None:
        """Refuse a step naming an objective this installation's catalog lacks.

        Validation's objective question (``uncataloged_objective_error``),
        asked by the load and a go-to-step before the turret's, in the order
        a run asks them, and answered with the run's reason and words, so
        one file is refused alike at all three.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        it by loading a protocol or going to one of its steps.

        Args:
            steps: ``(index, name, objective id)`` of each step to judge, its
                index the step's position in its protocol.

        Raises:
            ProtocolRunRefusedError: ``'validation_failed'``, naming each step
                and its objective.
        """
        from _lumascope.modules.protocol import (
            invalid_steps_message,
            step_label,
            uncataloged_objective_error,
        )

        objectives = self._scope.objectives
        errors = [
            error
            for index, name, objective_id in steps
            if (
                error := uncataloged_objective_error(
                    step_label(index, name), objective_id, objectives
                )
            )
            is not None
        ]
        if errors:
            self._refuse(reason='validation_failed', message=invalid_steps_message(errors))

    def refuse_unaddressable_objectives(self, objective_ids: Iterable[str]) -> None:
        """Refuse unless this scope can put every objective named here in the light path.

        The one rule behind every moment that admits a protocol: starting
        a run, loading a file, and navigating to a single step. A new
        protocol needs no ask: it names only the objective in the light
        path, and its build is refused while that one is unknown. Each of
        those carried its own version of the rule and the versions
        disagreed, so a protocol the run refused could still be loaded,
        displayed and navigated -- and the step pointer moved before
        anything had been asked at all.

        With a turret, an objective is addressable when a slot is assigned
        to it. An unassigned turret therefore addresses NOTHING and
        refuses everything. That is deliberate and it is the part that
        changed: the exemption this replaces existed to keep a fresh
        install runnable, but the startup objective question already does
        that -- it assigns the current position before any protocol loads,
        behind a popup that cannot be dismissed. A scope arriving here
        with every slot empty is one whose slots were CLEARED.

        Without a turret, the objective in the light path is the one
        mounted, which is the one selected, and nothing can change it, so a
        protocol may name only that one. With none selected nothing vouches
        for the glass, so every objective named is refused.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this rule by loading a protocol or starting a run, both of which
        ask it here and deliver the same refusal. A separate public
        "may I?" would be a second way to ask one question, and its answer
        could go stale between the asking and the doing.

        Args:
            objective_ids: The objective ids that have to be addressable
                -- every step's when admitting a whole protocol, one
                step's when navigating to it. Order and duplicates are
                irrelevant; naming nothing is admitted, because a protocol
                with no steps is the empty-protocol refusal's to answer
                and not this one's. Compared as given: whether an id names
                real glass is validation's question, and it is asked
                first.

        Raises:
            ProtocolRunRefusedError: This scope cannot address them. Raised,
                not reported: the caller's boundary reports it.
        """
        named = set(objective_ids)

        if self._scope.capabilities.has_turret:
            if not named.issubset(self._turret_carries()):
                self._refuse_unassigned(named)
        elif len(named) > 1:
            self._refuse(
                reason='objectives_require_turret',
                message=(
                    'This protocol changes objective between steps, and this scope has '
                    'no way to change it: the objective in the light path is the one '
                    f'that is mounted.\n\nIt names: {self._render(named)}\n\n'
                    'Please use a protocol that names a single objective.'
                ),
            )
        else:
            # The glass is the selected objective, and a protocol for any
            # other would still run: its images would carry the mounted
            # objective's scale while autofocus and every post-processed
            # output took the protocol's.
            selected = self._scope.runtime_state.get_current_objective_id()
            if named and named != {selected}:
                mounted = (
                    f'this scope has {selected} mounted'
                    if selected is not None
                    else 'no objective is selected on this scope'
                )
                self._refuse(
                    reason='objective_not_mounted',
                    message=(
                        f'This protocol was made for {self._render(named)}, and {mounted}.'
                        '\n\nPlease select the mounted objective, or use a protocol made for it.'
                    ),
                )

    def refuse_unreachable_positions(self, steps: pd.DataFrame) -> None:
        """Refuse a protocol whose steps need motion this scope has no motor for.

        A run drives only the axes the scope has (``stage_targets``), so a
        run whose steps sit at different places on a missing axis would image
        one place and save each image under its step's name and coordinates.
        A manual scope (no motor board) lacks every axis; a Z-only scope
        lacks X and Y. Steps that all sit at one place on a missing axis ask
        for no motion there and are admitted: a single-location time lapse on
        a manual scope is the case this keeps. Autofocus moves Z, so it needs
        a Z axis. Permanent, so it is asked before whether the scope knows
        its position.

        A step with no position on a missing axis asks for no motion there.
        Without X/Y a step's well and tile name a place too: steps with no X/Y
        that name different wells or tiles would image one field under each
        name, so they ask for motion as positions do.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this rule by starting a run, which asks it here.

        Args:
            steps: The protocol's steps table (``Protocol.steps()``): each
                position a finite number, or NaN where the step has none.

        Raises:
            ProtocolRunRefusedError: ``positions_unreachable``.
        """
        present = set(self._scope.capabilities.axes)
        needed = []
        if not {'X', 'Y'} <= present:
            stated = len(steps[['X', 'Y']].dropna().round(3).drop_duplicates())
            unplaced = steps[steps['X'].isna()]
            named = unplaced[(unplaced['Well'] != '') | (unplaced['Tile'] != '')]
            named = len(named[['Well', 'Tile']].drop_duplicates())
            if stated > 1:
                needed.append('the steps are at different X/Y positions')
            elif stated + named > 1:
                needed.append('the steps name different wells or tiles')
        if 'Z' not in present:
            if steps['Z'].round(3).nunique() > 1:
                needed.append('the steps are at different Z positions')
            if steps['Auto_Focus'].astype(bool).any():
                needed.append('autofocus moves Z')
        if needed:
            missing = ', '.join(axis for axis in StageAxis if axis not in present)
            self._refuse(
                reason='positions_unreachable',
                message=(
                    f'This protocol needs the scope to move, and this scope has no motor for '
                    f'{missing}: {"; ".join(needed)}.\n\nPlease use a protocol whose steps are all '
                    'at one position on those axes, without autofocus if there is no Z motor.'
                ),
            )

    def refuse_missing_positions(self, steps: pd.DataFrame, *, then: str = 'run it') -> None:
        """Refuse steps that have no position on an axis this scope drives.

        A step recorded on a scope without an axis has no position on it, and
        on a scope that has the axis it says nothing about where to go there:
        driven, it would image wherever the last move left the stage under
        the step's name. One rule for the run, Go To Step and the tile and
        z-stack builds, each asking it before it reads a position.

        A consult seam, not part of the L2 API surface.

        Args:
            steps: The steps judged (``Protocol.steps()`` or a selection of it).
            then: What the person was doing, ending the refusal's words.

        Raises:
            ProtocolRunRefusedError: ``step_position_missing``, naming the
                steps and the axes.
        """
        lacking = [axis for axis in self._driven_axes() if steps[axis].isna().any()]
        if not lacking:
            return
        missing = steps[steps[lacking].isna().any(axis=1)]
        self._refuse_missing_positions(list(missing['Name']), lacking, then=then)

    def _driven_axes(self) -> list[str]:
        """The position axes this scope has a motor for, in X, Y, Z order."""
        return [axis for axis in StageAxis if axis in self._scope.capabilities.axes]

    def _refuse_missing_positions(self, names: list[str], lacking: list[str], *, then: str) -> None:
        """Refuse ``step_position_missing`` for the steps ``names``, which have no ``lacking`` position."""
        axes = ', '.join(lacking)
        self._refuse(
            reason='step_position_missing',
            message=(
                f'{len(names)} step(s) have no {axes} position, and this scope moves '
                f'{axes}: {common_utils.first_few(names, separator=", ")}. They were '
                'recorded on a scope without that axis.\n\n'
                f'Please update those steps here, or delete them, to {then}.'
            ),
        )

    def _outside_travel(
        self, positions: list[tuple[str, Mapping[str, float | None]]], labware_key: str
    ) -> list[tuple[str, str]]:
        """Each labeled position outside this scope's stage travel, with its axes in words, in order.

        The one loop the run gate, a scan's return position and an add judge
        positions with: on the axes the scope has, at the scope's stage
        offset -- the one the run converts plate positions with -- on the
        protocol's own plate. An axis with no position (None) is not judged.

        Raises:
            ConfigError: No session has bound the scope, so it has no
                stage offset to judge X/Y with.
        """
        from _lumascope.modules.protocol import axes_outside_travel

        axis_limits = self._travel_limits()
        plate = {}
        if {'X', 'Y'} & set(axis_limits):
            plate = {
                'labware': self._scope.wellplate_loader.get_plate(labware_id=labware_key),
                'stage_offset': self._scope.runtime_state.stage_offset,
            }
        outside = []
        for label, position in positions:
            axes = axes_outside_travel(
                {axis: value for axis, value in position.items() if value is not None},
                axis_limits,
                **plate,
            )
            if axes:
                outside.append((label, ', '.join(axes)))
        return outside

    def refuse_positions_outside_travel(self, steps: pd.DataFrame, labware_key: str) -> None:
        """Refuse a protocol whose steps lie outside this scope's stage travel.

        A step outside an axis's limits would drive the stage to the end of
        travel and stop the run there. Judged on the axes the scope has, at
        the scope's stage offset -- the one the run converts plate positions
        with -- on the protocol's own plate. Asked once the scope knows its
        position: an unhomed scope is told to home, not that its steps are
        outside travel.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this rule by starting a run, which asks it here.

        Args:
            steps: The protocol's steps table (``Protocol.steps()``), its
                positions already validated as numbers.
            labware_key: The plate the protocol's X/Y are measured on
                (``Protocol.labware_id``), already validated as known.

        Raises:
            ProtocolRunRefusedError: ``positions_outside_travel``.
            ConfigError: No session has bound the scope, so it has no
                stage offset to judge X/Y with.
        """
        from _lumascope.modules.protocol import rows_by_column

        outside = [
            f'{label}: {axes}'
            for label, axes in self._outside_travel(
                [
                    (f'step {idx + 1} ({step["Name"]})', {axis: step[axis] for axis in StageAxis})
                    for idx, step in zip(steps.index, rows_by_column(steps), strict=True)
                ],
                labware_key,
            )
        ]
        if outside:
            self._refuse(
                reason='positions_outside_travel',
                message=(
                    f"{len(outside)} of the {len(steps)} steps fall outside the stage's travel "
                    f'({common_utils.first_few(outside, separator="; ")}).\n\nPlease move those '
                    "steps inside the stage's travel."
                ),
            )

    def refuse_return_outside_travel(self, position: PlateLocation, labware_key: str) -> None:
        """Refuse a scan whose return position lies outside this scope's stage travel.

        Judged with the steps, before the run starts: the return is the
        run's cleanup's move, so one outside travel was found only after
        the scan, as a cleanup error on a run that otherwise finished. A
        consult seam, as ``refuse_positions_outside_travel`` is.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, an axis of ``position``
                is NaN.
            ProtocolRunRefusedError: ``positions_outside_travel``.
            ConfigError: No session has bound the scope, so it has no
                stage offset to judge X/Y with.
        """
        axes = _plate_location_axes(position, 'return_to_position')
        outside = self._outside_travel([('the return position', axes)], labware_key)
        if outside:
            self._refuse(
                reason='positions_outside_travel',
                message=(
                    f"The scan's return position falls outside the stage's travel on "
                    f"{outside[0][1]}.\n\nPlease return to a position inside the stage's travel."
                ),
            )

    def hold_run_copy_to_hardware(self, protocol: Protocol) -> list[tuple[str, str, float, float]]:
        """Set each step of a run's copy past this scope's limits at the limit; say which.

        A step stores a gain, an exposure, a current and a sum, and the run
        hands them to the hardware at every capture. One past a limit -- saved
        on a camera or LED board that could reach it, or above the 100 frames
        a capture may sum -- runs at the limit, as a value written to a
        channel does. ``protocol`` is the run's own copy
        (``Protocol.copy_for_run``): the run, its images' records and
        its folder's protocol file hold the values used, and the person's
        protocol keeps what it says, since the same value may be right on the
        next, larger camera.

        The camera's range is the one it holds now (``camera.setting_limits``),
        the LED board's maximum is ``capabilities.max_led_ma``; an end the
        hardware does not declare narrows nothing.

        A consult seam, not part of the L2 API surface: an L2 caller meets
        this rule by starting a run, which asks it here and reports the list
        once the run has started.

        Returns:
            ``(where, setting, asked, applied)`` for each value set at a
            limit, as the ``'value_clamped'`` notice lists them.

        Raises:
            ProtocolRunRefusedError: ``'camera_range_unread'``, the camera's
                range could not be read after its last readout change, so no
                step's value can be held to it.
        """
        try:
            limits = self._scope.camera.setting_limits
        except CameraReadFailedError as failed:
            self._refuse(
                reason='camera_range_unread',
                message=f'{failed} The run was not started.',
            )
        return protocol.hold_steps_to(
            {
                'gain_db': (
                    limits.min_gain_db if limits else None,
                    limits.max_gain_db if limits else None,
                ),
                'exposure_ms': (
                    limits.min_exposure_ms if limits else None,
                    limits.max_exposure_ms if limits else None,
                ),
                'illumination_ma': (None, self._scope.capabilities.max_led_ma),
                'frames_summed': (None, SUM_COUNT_RANGE[1]),
            }
        )

    def _live_turret_slot(self) -> int:
        """The slot in the light path, which a step made now records; -1 without a turret.

        Asked after ``_refuse_unrecordable_step``, which refuses a step
        while the slot is unknown.
        """
        if not self._scope.capabilities.has_turret:
            return -1
        return self._scope.motion.turret_status.slot

    @classmethod
    def _slot_meant(cls, objective_id: object, slot: int, turret_config: dict) -> int | None:
        """The slot a step means, or None when the step cannot say.

        A recorded slot is meant while it holds the step's objective. A
        step that recorded none means the only slot holding its objective:
        that is no guess. With two or more, it cannot say, and choosing one
        -- the current slot, the lowest -- would image through glass the
        step may not have meant.
        """
        if slot != -1:
            return slot if turret_config.get(slot) == objective_id else None
        holding = slots_holding(objective_id, turret_config)
        return holding[0] if len(holding) == 1 else None

    def _fill_turret_slots(self, protocol: Protocol) -> None:
        """Record the slot of each step that recorded none, where only one slot can be meant.

        A protocol from before steps recorded their slot; the steps whose
        objective is in two or more slots are left for the person
        (``turret_slot_questions``).
        """
        if not self._scope.capabilities.has_turret:
            return
        turret_config = self._scope.runtime_state.turret_config()
        steps = protocol.steps()
        by_slot: dict[int, list[int]] = {}
        for idx, (objective_id, slot) in enumerate(
            zip(steps['Objective'], steps['Turret Slot'], strict=True)
        ):
            if slot != -1:
                continue
            meant = self._slot_meant(objective_id, slot, turret_config)
            if meant is not None:
                by_slot.setdefault(meant, []).append(idx)
        for slot, indices in by_slot.items():
            protocol.set_turret_slot(indices, slot)
            _api_log.info(
                f'[Protocol ] {len(indices)} step(s) recorded no turret slot; slot {slot} is the '
                'only one holding their objective, and they now record it'
            )

    def _stamp_turret_slots(self, protocol: Protocol) -> None:
        """Record the slot of each step of a protocol just built.

        The slot in the light path where it holds the step's objective --
        the slot the person stands at -- and otherwise the only slot holding
        it. A caller naming an objective two other slots hold leaves its
        steps to ``turret_slot_questions``.
        """
        if not self._scope.capabilities.has_turret:
            return
        live = self._scope.motion.turret_status.slot
        turret_config = self._scope.runtime_state.turret_config()
        by_slot: dict[int, list[int]] = {}
        for idx, objective_id in enumerate(protocol.steps()['Objective']):
            if live is not None and turret_config.get(live) == objective_id:
                meant = live
            else:
                meant = self._slot_meant(objective_id, -1, turret_config)
            if meant is not None:
                by_slot.setdefault(meant, []).append(idx)
        for slot, indices in by_slot.items():
            protocol.set_turret_slot(indices, slot)

    def turret_slot_questions(self, protocol: Protocol) -> list[TurretSlotQuestion]:
        """What to ask about ``protocol``'s turret slots: one question per objective, or none.

        A step that cannot say which slot it means is one whose objective is
        in two or more slots and that recorded none, or whose recorded slot
        now holds another objective. Each is refused by a run and by going
        to it until ``point_steps_at_turret_slot`` answers its question.
        LumaViewPro asks when a protocol is opened. Empty on a scope with no
        turret, and for steps whose objective no slot holds, which a load
        and a run refuse as ``turret_objectives_unassigned``.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope, so it has no slot assignments to read.
        """
        if not self._scope.capabilities.has_turret:
            return []
        turret_config = self._scope.runtime_state.turret_config()
        steps = protocol.steps()
        asked: dict[object, tuple[list[int], list[int]]] = {}
        for idx, (objective_id, slot) in enumerate(
            zip(steps['Objective'], steps['Turret Slot'], strict=True)
        ):
            if self._slot_meant(objective_id, slot, turret_config) is not None:
                continue
            if not slots_holding(objective_id, turret_config):
                continue
            unchosen, reassigned = asked.setdefault(objective_id, ([], []))
            unchosen.append(idx)
            if slot != -1:
                reassigned.append(idx)
        return [
            TurretSlotQuestion(
                objective_id=objective_id,
                step_indexes=tuple(unchosen),
                reassigned_step_indexes=tuple(reassigned),
                choices=slots_holding(objective_id, turret_config),
            )
            for objective_id, (unchosen, reassigned) in asked.items()
        ]

    @_guarded_write
    def point_steps_at_turret_slot(
        self, protocol: Protocol, objective_id: str, slot: int
    ) -> tuple[int, ...]:
        """Answer ``objective_id``'s turret slot question: its steps now record ``slot``.

        Points exactly the steps ``turret_slot_questions`` names for
        ``objective_id``; every other step keeps its slot. Returns the
        indexes of the steps pointed, which are empty when no question names it.

        Raises:
            ArgumentRefusedError: ``'slot_not_holding_objective'``, ``slot``
                does not hold ``objective_id`` now (``offered``: the slots
                that do). Nothing is changed.
        """
        holding = slots_holding(objective_id, self._scope.runtime_state.turret_config())
        if slot not in holding:
            raise ArgumentRefusedError(
                'slot_not_holding_objective', argument='slot', value=slot, offered=holding
            )
        asked = [q for q in self.turret_slot_questions(protocol) if q.objective_id == objective_id]
        if not asked:
            return ()
        protocol.set_turret_slot(list(asked[0].step_indexes), slot)
        return asked[0].step_indexes

    def refuse_unchosen_turret_slots(
        self, protocol: Protocol, *, step_indexes: Iterable[int] | None = None
    ) -> None:
        """Refuse when a step (of ``step_indexes``, or any) cannot say which turret slot it means.

        Asked by a run's ``prepare()`` and by going to a step, after the
        objective rule; a load admits the protocol and asks instead
        (``turret_slot_questions``), so the protocol can be answered and
        opened.

        Raises:
            ProtocolRunRefusedError: ``'turret_slot_reassigned'``, a step's
                recorded slot now holds another objective;
                ``'objective_in_several_slots'``, a step recorded no slot and its
                objective is in two or more. Raised, not reported: the
                caller's boundary reports it.
        """
        wanted = None if step_indexes is None else set(step_indexes)
        for question in self.turret_slot_questions(protocol):
            named = [idx for idx in question.step_indexes if wanted is None or idx in wanted]
            if not named:
                continue
            which = ', '.join(str(idx + 1) for idx in named)
            several = len(named) > 1
            steps = f'Steps {which} use' if several else f'Step {which} uses'
            slots = ' and '.join(str(slot) for slot in question.choices)
            reassigned = [idx for idx in named if idx in question.reassigned_step_indexes]
            if reassigned:
                self._refuse(
                    reason='turret_slot_reassigned',
                    message=(
                        f'{steps} {question.objective_id}, and the turret slot recorded for {"them" if several else "it"} '
                        f'now holds another objective. {question.objective_id} is in slot '
                        f'{slots}. Please choose the slot.'
                    ),
                )
            self._refuse(
                reason='objective_in_several_slots',
                message=(
                    f'{steps} {question.objective_id}, which is in slots {slots}, and which of '
                    'them is meant is not recorded. Please choose the slot.'
                ),
            )

    def _turret_carries(self) -> set[str]:
        """The objectives a turret slot is assigned, read from the turret configuration."""
        return {
            objective
            for objective in self._scope.runtime_state.turret_config().values()
            if objective is not None
        }

    def _refuse_unassigned(self, named: set[object]) -> typing.NoReturn:
        """Refuse objectives no turret slot carries, naming what the turret does carry."""
        self._refuse(
            reason='turret_objectives_unassigned',
            message=(
                'This protocol uses objectives that are not assigned to turret '
                f'positions.\n\nIt needs: {self._render(named)}\n'
                f'The turret carries: {self._render(self._turret_carries()) or "None"}\n\n'
                'Please assign the missing objectives in Objective Control > Turret.'
            ),
        )

    @staticmethod
    def _render(objective_ids: set[object]) -> str:
        """Objective ids as a stable, readable list for a refusal message.

        Sorted AS STRINGS on purpose. Objective validation does not run on
        the load path, so a hand-edited file can put a blank cell or a
        float NaN in this set, and sorting those against real ids raises
        TypeError -- which would leave the API boundary as a crash in
        place of the refusal the caller is owed.
        """
        return ', '.join(sorted(map(str, objective_ids)))

    def _refuse(
        self,
        reason: str,
        message: str,
        *,
        axes_without_position: dict[Axis, AxisState] | None = None,
        missing: MissingPart | None = None,
    ) -> typing.NoReturn:
        """Raise the typed refusal.

        The single funnel this surface's refusals route through, so one
        refusal is always one typed exception. Raised, not reported: the
        boundary the caller sits behind reports it, so a REST caller is
        answered and not also shown it. Each caller passes its reason
        as a LITERAL rather than through a variable: the refusal vocabulary
        is censused by reading that argument out of the source, and a name
        in its place makes the refusal invisible to the census, which is how
        a reason ships with no coverage.
        """
        raise ProtocolRunRefusedError(
            reason=reason,
            message=message,
            axes_without_position=axes_without_position,
            missing=missing,
        )
