# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""RuntimeState -- the configuration the scope acts on, split from ScopeCapabilities.

The scope answers for itself on TWO surfaces:

- `scope.capabilities`: IMMUTABLE per Lumascope instance. Reconnect =
  new Lumascope = new capabilities.
- `scope.runtime_state`: answers for the configuration the scope acts
  on, which changes while the scope is up: labware, objective, turret
  config, stage offset, and the coordinate transformer that operates on
  those values. It holds none of them: the session's settings are their
  one store, read through the scope's ``read_setting`` on every answer. The objective catalog is
  the scope's own (`scope.objective_helper`), read at each use.

The answers for labware / objective / turret / stage live here because
they are user configuration that callers adjust during a session;
capabilities is hardware-identity state that doesn't change without a
reconnect.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.coord_transformations as coord_transformations
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.exceptions import (
    AxisStateUnknownError,
    HardwareCommandRefusedError,
    ObjectiveUnknownError,
    PixelSizeUnknownError,
)
from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.finite_number import refuse_outside
from _lumascope.modules.objectives_loader import OBJECTIVE_CONFIRMED_ON_A_TURRET
from _lumascope.modules.scope_capabilities import FieldOfView, StageDistance
from _lumascope.modules.sequential_io_executor import IOTask

if TYPE_CHECKING:
    from _lumascope.modules.labware import Labware
    from _lumascope.modules.lumascope_api._lumascope import Lumascope
    from _lumascope.modules.objectives_loader import Objective


def refuse_unless_frame_point(x_fraction: object, y_fraction: object) -> None:
    """Refuse a point of the frame unless each fraction is a number from 0 to 1.

    Raises:
        ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
            naming the fraction.
    """
    refuse_outside(x_fraction, 'x_fraction', (0.0, 1.0))
    refuse_outside(y_fraction, 'y_fraction', (0.0, 1.0))


def _distance_to(extent: FieldOfView, x_fraction: float, y_fraction: float) -> StageDistance:
    # From the frame's centre to the point: half the frame each way. Row 0 is
    # the top of the picture and up the picture is stage +Y, so a point above
    # the centre, a fraction under one half, is a positive distance.
    return StageDistance(
        dx_um=(x_fraction - 0.5) * extent.width_um,
        dy_um=(0.5 - y_fraction) * extent.height_um,
    )


@api_fields('objective', 'field_of_view')
@dataclasses.dataclass(frozen=True)
class OpticsStatus:
    """The objective in the light path and the area the camera's frame covers, each its value or why it is unknown.

    The state a display shows, read with no catch: an unknown is answered as
    the refusal that says why, its reason and sentence, never raised and
    never a bare None. One field per value, so a value and a refusal cannot
    both be held.

    Attributes:
        objective: The active objective's id, or ``ObjectiveUnknownError``:
            ``'slot_unknown'``, ``'slot_unassigned'``, ``'slot_objective_not_in_catalog'``
            or ``'objective_not_confirmed'``.
        field_of_view: The frame's extent on the sample, or the first reason
            it is unknown, in this order: the objective's
            ``ObjectiveUnknownError``; ``HardwareCommandRefusedError``,
            ``'not_connected'`` naming the camera, or ``'scope_disconnected'``
            after the scope's shutdown; ``PixelSizeUnknownError``,
            ``'optics_undeclared'``, ``'binning_unread'`` or
            ``'frame_size_unread'``.
    """

    objective: str | ObjectiveUnknownError
    field_of_view: (
        FieldOfView | ObjectiveUnknownError | HardwareCommandRefusedError | PixelSizeUnknownError
    )


@api_fields('status')
@dataclasses.dataclass(frozen=True)
class OpticsChanged:
    """An optics event: the objective and the frame's extent as ``optics_status`` answers them after a change.

    Attributes:
        status: The ``OpticsStatus`` after the change.
    """

    status: OpticsStatus


def _as_told(status: OpticsStatus) -> tuple[object, ...]:
    """``status`` as a client is told it, to compare two answers by.

    A value is itself; a refusal is its type and what a wire client is sent
    of it (``outcome_fields``), since a refusal compares by identity and
    two reads of one unknown are two refusals.
    """
    from _lumascope.modules.wire_encoding import outcome_fields

    return tuple(
        (type(field), outcome_fields(field, lambda value: value))
        if isinstance(field, BaseException)
        else field
        for field in (status.objective, status.field_of_view)
    )


@api_fields('location')
@dataclasses.dataclass(frozen=True)
class FramePointPlate:
    """The plate position of a point of the camera's frame, or why it is unknown (``RuntimeState.frame_point_plate``).

    The state a display shows, read with no catch, as ``OpticsStatus`` is:
    an unknown is answered as the refusal that says why, its reason and
    sentence, never raised and never a bare None.

    Attributes:
        location: The ``PlateLocation``, in mm, ``z_um`` None; or the first
            reason it is unknown, in this order: ``HardwareCommandRefusedError``,
            ``'scope_disconnected'``, ``'not_connected'`` or
            ``'axis_absent'``, the scope has no motor controller or no X or
            Y; ``AxisStateUnknownError``, X or Y does not know its position,
            homing or lost; then the field of view's refusal
            (``OpticsStatus.field_of_view``).
    """

    location: (
        coord_transformations.PlateLocation
        | HardwareCommandRefusedError
        | AxisStateUnknownError
        | ObjectiveUnknownError
        | PixelSizeUnknownError
    )


class NoWellReason(enum.StrEnum):
    """Why no well is under where the stage is going (``NoWell.reason``).

    ``NO_STAGE``: no motor controller answers for X and Y: the scope has
    no X or Y, its motor board did not come up, or the scope has shut down.
    ``TARGET_UNKNOWN``: X or Y does not know its position, homing or lost,
    so it has no target. ``NO_WELLS``: the plate has no wells (the Blank
    plate). ``OFF_PLATE``: the target is more than half a pitch beyond the
    plate's outer well centers.
    """

    NO_STAGE = 'no_stage'
    TARGET_UNKNOWN = 'target_unknown'
    NO_WELLS = 'no_wells'
    OFF_PLATE = 'off_plate'


@api_fields('column', 'row', 'label')
@dataclasses.dataclass(frozen=True)
class PlateWell:
    """One well of a plate.

    Attributes:
        column: The well's column, from 0 at the plate's left, as
            ``Labware.well_index`` counts it.
        row: The well's row, from 0 at the plate's top.
        label: The well's name, as a saved file records it, such as
            ``'A1'``.
    """

    column: int
    row: int
    label: str


@api_fields('reason')
@dataclasses.dataclass(frozen=True)
class NoWell:
    """No well under where the stage is going, and why.

    Attributes:
        reason: The first ``NoWellReason`` there is none, in this order:
            ``NO_STAGE``, ``TARGET_UNKNOWN``, ``NO_WELLS``, ``OFF_PLATE``.
    """

    reason: NoWellReason


@api_fields('well')
@dataclasses.dataclass(frozen=True)
class TargetWell:
    """The well under where the stage is going, or why there is none (``RuntimeState.target_well``).

    The state a display shows, read with no catch, as ``FramePointPlate``
    is: no well is answered as the reason, never a bare None. One field,
    so a well and a reason cannot both be held.

    Attributes:
        well: The ``PlateWell``, or ``NoWell`` with the reason there is
            none.
    """

    well: PlateWell | NoWell


def slots_holding(objective_id: object, turret_config: dict) -> tuple[int, ...]:
    """The turret slots ``turret_config`` assigns ``objective_id``, ascending."""
    return tuple(sorted(slot for slot, held in turret_config.items() if held == objective_id))


class RuntimeState:
    """The answers for the user configuration a Lumascope acts on
    (labware / objective / turret / stage), read from the session's settings.
    """

    def __init__(self, scope: Lumascope) -> None:
        self._scope = scope
        # The objective whose optics were last recorded, so the record is
        # written once per change of the active objective, not per read.
        self._logged_objective_id: str | None = None
        self._optics_lock = threading.Lock()
        self._optics_listeners: list[Callable[[OpticsChanged], None]] = []
        self._optics_listeners_lock = threading.Lock()
        # Listeners added and not yet greeted, under _optics_listeners_lock:
        # a change told before a listener's greeting runs is left to the
        # greeting, so no listener is told one answer twice.
        self._optics_ungreeted: list[Callable[[OpticsChanged], None]] = []
        # The optics event last told, kept to tell a change and to greet a
        # listener: written as bring-up ends, then on the camera lane's
        # worker alone, so it needs no lock.
        self._optics_told: OpticsChanged | None = None

        self._coordinate_transformer = coord_transformations.CoordinateTransformer()

    def get_labware(self) -> Labware:
        """The selected labware (well plate).

        Built from the catalog for the plate the settings name, on every
        call, so it is always the plate selected now
        (``ScopeSession.select_labware`` changes it).

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        return self._scope.wellplate_loader.get_plate(
            labware_id=self._scope.read_setting('protocol.labware')
        )

    def resolve_current_objective(self) -> tuple[str, Objective]:
        """The active objective's id and record, or why it is unknown.

        A seam for the API's own members; a caller reads the active objective
        through ``ScopeSession.objective_id``, which raises the same refusal.

        On a turreted scope (``capabilities.has_turret``), the objective
        assigned to the slot in the light path (``motion.turret_status``),
        read fresh every time; with no turret, the selected one, once a
        person has confirmed it (``objective_confirmed``).

        Returns:
            tuple[str, Objective]: The objective id and its catalog record.

        Raises:
            ObjectiveUnknownError: On a turreted scope, the slot is unknown
                (``'slot_unknown'``), it has no assignment
                (``'slot_unassigned'``), or its assignment is not in the
                catalog (``'slot_objective_not_in_catalog'``); with no turret, no person
                has confirmed the selected objective (``'objective_not_confirmed'``).
        """
        objective_id, objective, unknown = self._derive_current_objective()
        if unknown is not None:
            raise unknown
        return objective_id, objective

    def _derive_current_objective(
        self,
    ) -> tuple[str | None, Objective | None, ObjectiveUnknownError | None]:
        """The one derivation: (id, objective, None), or (None, None, why).

        Records the optics whenever the answer is a different objective
        from the last one recorded -- after a turret move, an assignment
        or a selection -- so the scale every later capture used is in the
        log however the objective changed.
        """
        objective_id, objective, unknown = self._derive()
        if unknown is None:
            self._record_optics_on_change(objective_id, objective)
        return objective_id, objective, unknown

    def _record_optics_on_change(self, objective_id: str, objective: Objective) -> None:
        # The record explains the scale of the images this scope takes; with
        # no camera it takes none, and the camera's absence is reported at
        # bring-up, so there is no scale to explain.
        if not self._scope.camera.active:
            return
        import _lumascope.modules.config_helpers as config_helpers

        # Written under the lock that marks it: a reader on another thread
        # (the camera lane reads after each task) that finds the change
        # marked returns only once its line is in the log. The write takes
        # only the camera cache's lock, and no log handler reads the scope.
        with self._optics_lock:
            if objective_id == self._logged_objective_id:
                return
            self._logged_objective_id = objective_id
            # The binning the camera last reported, not a fresh read: an
            # objective read asks the camera nothing, and an unknown binning
            # is recorded as the scale it leaves unknown.
            config_helpers.log_resolved_optics(
                objective_id,
                objective.focal_length_mm,
                self._scope.camera.binning,
                capabilities=self._scope.capabilities,
            )

    def _derive(self) -> tuple[str | None, Objective | None, ObjectiveUnknownError | None]:
        if not self._scope.capabilities.has_turret:
            # The selected objective, from the settings, once a person has
            # confirmed it: the template's id, or one put in place of a
            # stored id the catalogue does not hold, is no person's word for
            # what is mounted. Bring-up replaced such an id, and the one
            # writer (ScopeSession.select_objective) refuses one too.
            if not self.objective_confirmed():
                return None, None, ObjectiveUnknownError('objective_not_confirmed')
            objective_id = self._scope.read_setting('objective_id')
            objective = self._scope.objective_helper.get_objective_info(objective_id=objective_id)
            return objective_id, objective, None
        slot = self._scope.motion.turret_status.slot
        if slot is None:
            return None, None, ObjectiveUnknownError('slot_unknown')
        objective_id = self.turret_config().get(slot)
        if objective_id is None:
            return None, None, ObjectiveUnknownError('slot_unassigned', slot)
        if objective_id not in self._scope.objectives:
            return None, None, ObjectiveUnknownError('slot_objective_not_in_catalog', slot)
        return objective_id, self._scope.objectives[objective_id], None

    def objective_confirmed(self) -> bool:
        """Whether a person has confirmed the objective for this light path.

        With a turret, a confirmation given on a turret scope: each slot's
        assignment names its own glass. With none, a confirmation naming
        the stored ``objective_id``, so a stored id nobody picked (the
        template's, or one put in place of a stored id the catalog does
        not hold) is not confirmed. The two settings are read one after the
        other, so a read racing ``ScopeSession.select_objective`` can answer
        False for that instant, never True for an id nobody confirmed.
        """
        confirmed = self._scope.read_setting('objective_confirmed')
        if self._scope.capabilities.has_turret:
            return confirmed == OBJECTIVE_CONFIRMED_ON_A_TURRET
        return (
            isinstance(confirmed, str)
            and confirmed != OBJECTIVE_CONFIRMED_ON_A_TURRET
            and confirmed == self._scope.read_setting('objective_id')
        )

    def get_current_objective_id(self) -> str | None:
        """Get the ID of the currently active objective.

        Returns:
            str | None: e.g. '20x Oly', or None when it is not known
                (``resolve_current_objective`` says why).
        """
        return self._derive_current_objective()[0]

    def get_current_objective(self) -> Objective | None:
        """The active objective's record.

        Returns:
            Objective | None: The active objective, or None when it is not
                known (``resolve_current_objective`` says why).
        """
        return self._derive_current_objective()[1]

    @api
    @property
    def pixel_size_um(self) -> float:
        """The effective pixel size: micrometers per pixel at the current
        objective and the camera's binning, the scale a saved image carries.

        A display reads it as a state through ``optics_status``.

        Raises:
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, no objective is
                known, as ``ScopeSession.objective_id``.
            HardwareCommandRefusedError: ``'not_connected'``, no camera is
                connected; ``'scope_disconnected'``, after the scope's shutdown.
            PixelSizeUnknownError: ``'optics_undeclared'``, the scope cannot
                report its optics; ``'binning_unread'``, the camera has not
                reported its binning.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        scale = self._scale('pixel_size_um', self._derive_current_objective())
        if not isinstance(scale, tuple):
            raise scale
        objective, binning = scale
        return common_utils.get_pixel_size(
            objective.focal_length_mm, binning, capabilities=self._scope.capabilities
        )

    def field_of_view(self) -> FieldOfView:
        """The area the camera's frame covers on the sample, at the current
        objective and the camera's binning.

        A display reads it as a state through ``optics_status``.

        Returns:
            FieldOfView: Width and height in micrometers.

        Raises:
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``pixel_size_um``.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'scope_disconnected'``, as ``pixel_size_um``.
            PixelSizeUnknownError: ``'optics_undeclared'`` or
                ``'binning_unread'``, as ``pixel_size_um``;
                ``'frame_size_unread'``, the camera has not reported its frame.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        return self.resolve_field_of_view('field_of_view')

    @api
    @property
    def optics_status(self) -> OpticsStatus:
        """The objective in the light path and the frame's extent on the sample, each its value or why it is unknown.

        The read for a display: it answers an unknown as the refusal that
        says why. Both fields come from one reading of the
        objective. No serial I/O: the turret slot and the camera's binning
        and frame are the ones last reported.

        Returns:
            OpticsStatus: Each value, or its refusal.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        derived = self._derive_current_objective()
        objective_id, _, unknown = derived
        return OpticsStatus(
            objective=objective_id if unknown is None else unknown,
            field_of_view=self._field_of_view('optics_status', derived),
        )

    @api(in_process=True, event=OpticsChanged)
    def add_optics_listener(self, listener: Callable[[OpticsChanged], None]) -> None:
        """Register a callback for each change of ``optics_status``, whatever changed it.

        The listener is called with an ``OpticsChanged`` holding the
        ``OpticsStatus`` that ``optics_status`` answers after the change:
        a turret move, an objective assigned to a slot or selected on a
        scope with no turret, a binning or frame-size change. Told once per
        change of the answer, never for a cause that left it as it was, and
        read between camera commands, never inside one. A listener added is
        told the answer now, once, on the same worker as every change, so
        the answer it is greeted with is never newer than the next change it
        is told; a subscriber needs no read of its own. Nothing is told
        before the scope's bring-up ends. A camera or motor board lost is
        not told; its loss is reported as itself.

        It fires on the camera lane's worker, so a listener hands any UI
        work to its own UI thread, never waits, and never calls a camera
        member.

        Args:
            listener: ``callable(changed: OpticsChanged)``

        Raises:
            Nothing.
        """
        with self._optics_listeners_lock:
            self._optics_listeners.append(listener)
            self._optics_ungreeted.append(listener)
        self._on_the_camera_lane(functools.partial(self._greet_with_the_optics, listener))

    @api(in_process=True)
    def remove_optics_listener(self, listener: Callable[[OpticsChanged], None]) -> None:
        """Unregister an optics listener.

        Args:
            listener: A callable previously passed to
                ``add_optics_listener``. Silently ignores listeners that
                are not currently registered.

        Raises:
            Nothing.
        """
        with self._optics_listeners_lock:
            for held in (self._optics_listeners, self._optics_ungreeted):
                with contextlib.suppress(ValueError):
                    held.remove(listener)

    def start_telling_optics(self) -> None:
        """Tell each change of ``optics_status`` from here on.

        Composition wiring for the scope's bring-up end, not part of the L2
        API surface. The answer now is recorded as the last told: nobody can
        subscribe before bring-up ends, and bring-up's own camera writes run
        off the camera lane. From then on the camera lane asks again after
        each task it runs, and a turret change queues an ask there
        (``ask_optics_again``), so every ask is made between camera
        commands, whichever thread caused it.
        """
        self._optics_told = OpticsChanged(self.optics_status)
        self._scope.camera_lane().after_each_task(self._optics_may_have_changed, category='Optics')
        self._scope.motion.add_turret_listener(lambda _changed: self.ask_optics_again())

    def ask_optics_again(self) -> None:
        """Queue an ask of ``optics_status`` on the camera lane, after whatever runs there now.

        A seam for the scope's session, which calls it after each stored
        batch of settings, not part of the L2 API surface. Queued whatever
        holds the scope, and never run inline, so an ask caused inside a
        camera command runs after it. A closed lane drops it: the scope has
        disconnected, and nothing is left to tell.
        """
        self._on_the_camera_lane(self._optics_may_have_changed)

    def _on_the_camera_lane(self, action: Callable[[], None]) -> None:
        """Queue ``action`` on the camera lane, after whatever runs there now, its raise reported.

        Queued whatever holds the scope, so a run holding the lane delays it
        and blocks nothing. A closed lane drops it: the scope has
        disconnected, and nothing is left to tell.
        """
        try:
            self._scope.camera_lane().submit(
                IOTask(action=functools.partial(notifications.reported, action, category='Optics')),
                'optics_status',
                override=self._scope._camera_override_key,
            )
        except HardwareCommandRefusedError as refusal:
            if refusal.reason != 'scope_disconnected':
                raise

    def _optics_may_have_changed(self) -> None:
        """Tell the greeted listeners ``optics_status`` when it differs from the answer last told.

        Run on the camera lane's worker alone, between commands.
        """
        status = self.optics_status
        told = self._optics_told
        if told is not None and _as_told(status) == _as_told(told.status):
            return
        changed = OpticsChanged(status)
        self._optics_told = changed
        with self._optics_listeners_lock:
            listeners = [
                listener
                for listener in self._optics_listeners
                if listener not in self._optics_ungreeted
            ]
        notifications.tell_listeners(listeners, changed, category='Optics')

    def _greet_with_the_optics(self, listener: Callable[[OpticsChanged], None]) -> None:
        """Tell ``listener``, added and not removed since, the answer now.

        Run on the camera lane's worker alone. A change not yet told is told
        to the greeted listeners first, so the greeting is the answer now and
        no one is told it twice; before bring-up ends nothing is told.
        """
        if self._optics_told is not None:
            self._optics_may_have_changed()
        with self._optics_listeners_lock:
            if listener not in self._optics_ungreeted:
                return
            self._optics_ungreeted.remove(listener)
        told = self._optics_told
        if told is not None:
            notifications.tell_listeners([listener], told, category='Optics')

    def resolve_field_of_view(self, member: str) -> FieldOfView:
        """``field_of_view`` for a member that acts on the extent.

        A seam for the API's own members, not part of the L2 API surface:
        the camera's refusal names ``member``, the one asking.

        Args:
            member: The member asking, named by a refusal for want of a camera.

        Raises:
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``field_of_view``.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'scope_disconnected'``, as ``field_of_view``.
            PixelSizeUnknownError: ``'optics_undeclared'``,
                ``'binning_unread'`` or ``'frame_size_unread'``, as
                ``field_of_view``.
        """
        extent = self._field_of_view(member, self._derive_current_objective())
        if not isinstance(extent, FieldOfView):
            raise extent
        return extent

    def _scale(
        self,
        member: str,
        derived: tuple[str | None, Objective | None, ObjectiveUnknownError | None],
    ) -> (
        tuple[Objective, int]
        | ObjectiveUnknownError
        | HardwareCommandRefusedError
        | PixelSizeUnknownError
    ):
        """The objective and binning a distance on the sample is measured at, or the first reason either is unknown.

        Asked in this order: the objective (``derived``, the objective
        derivation's answer), the camera (its refusal names ``member``), the
        scope's optics, the camera's binning.
        """
        _, objective, unknown = derived
        if unknown is not None:
            return unknown
        no_camera = self._scope.camera.camera_not_connected_refusal(member)
        if no_camera is not None:
            return no_camera
        capabilities = self._scope.capabilities
        if capabilities.lens_focal_length_mm is None or capabilities.sensor_pitch_um is None:
            return PixelSizeUnknownError('optics_undeclared')
        binning = self._scope.camera.binning
        if binning is None:
            return PixelSizeUnknownError('binning_unread')
        return objective, binning

    def _field_of_view(
        self,
        member: str,
        derived: tuple[str | None, Objective | None, ObjectiveUnknownError | None],
    ) -> FieldOfView | ObjectiveUnknownError | HardwareCommandRefusedError | PixelSizeUnknownError:
        """The one derivation of the frame's extent: the extent, or the first reason it is unknown.

        The scale's causes (``_scale``), then the camera's frame.
        """
        scale = self._scale(member, derived)
        if not isinstance(scale, tuple):
            return scale
        objective, binning = scale
        capabilities = self._scope.capabilities
        frame = self._scope.camera.frame_size
        if frame is None:
            return PixelSizeUnknownError('frame_size_unread')
        extent = common_utils.get_field_of_view(
            focal_length=objective.focal_length_mm,
            frame_size={'width': frame.width, 'height': frame.height},
            binning_size=binning,
            capabilities=capabilities,
        )
        return FieldOfView(width_um=extent['width'], height_um=extent['height'])

    @api(reads=True)
    def frame_point_distance(self, x_fraction: float, y_fraction: float) -> StageDistance:
        """The stage distance from the center of the camera's frame to a point of it.

        The point is ``x_fraction`` of the frame's width from its column 0
        and ``y_fraction`` of its height from its row 0, in the frame as the
        API returns it (``capture_still().image``): row 0 is the top of the
        picture, as in the live view and a saved file. A fraction is the same
        place on the sample at every binning and frame size. The distance is
        at the current objective and binning; moving the stage by it from
        where the frame was taken, a stage at rest, brings the point to the
        center. ``MotionAPI.start_center_on`` adds it to X's and Y's
        positions as the board reports them, mid-move too. A move by a
        distance asked during a move adds to that move's target, not to
        where the frame was taken.

        Args:
            x_fraction: How far across the frame's width, from 0 to 1.
            y_fraction: How far down the frame's height, from 0 at the top
                to 1.

        Returns:
            StageDistance: Positive ``dx_um`` for a point right of center,
                positive ``dy_um`` for one above it; (0.5, 0.5) is the center.

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                a fraction that is not a number from 0 to 1.
            ObjectiveUnknownError: ``'slot_unknown'``, ``'slot_unassigned'``,
                ``'slot_objective_not_in_catalog'`` or ``'objective_not_confirmed'``, as
                ``OpticsStatus.field_of_view`` holds them.
            HardwareCommandRefusedError: ``'not_connected'`` or
                ``'scope_disconnected'``, as ``OpticsStatus.field_of_view``
                holds them.
            PixelSizeUnknownError: ``'optics_undeclared'``,
                ``'binning_unread'`` or ``'frame_size_unread'``, as
                ``OpticsStatus.field_of_view`` holds them.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        refuse_unless_frame_point(x_fraction, y_fraction)
        return self.resolve_frame_point_distance('frame_point_distance', x_fraction, y_fraction)

    def resolve_frame_point_distance(
        self, member: str, x_fraction: float, y_fraction: float
    ) -> StageDistance:
        """``frame_point_distance`` for fractions already refused, or why it is unknown.

        A seam for the API's own members, not part of the L2 API surface.

        Args:
            member: The member asking, named by a refusal for want of a camera.
            x_fraction: As ``frame_point_distance``, already checked
                (``refuse_unless_frame_point``).
            y_fraction: As ``frame_point_distance``, already checked.

        Raises:
            ObjectiveUnknownError: As ``resolve_field_of_view``.
            HardwareCommandRefusedError: As ``resolve_field_of_view``.
            PixelSizeUnknownError: As ``resolve_field_of_view``.
        """
        return _distance_to(self.resolve_field_of_view(member), x_fraction, y_fraction)

    @api(reads=True)
    def frame_point_plate(self, x_fraction: float, y_fraction: float) -> FramePointPlate:
        """The plate position of a point of the camera's frame, or why it is unknown.

        Where the point is on the selected plate now: the stage's X and Y
        plus the point's distance from the frame's center
        (``frame_point_distance``), as ``stage_to_plate`` states it. The read
        for a display, such as the plate position under a cursor: an
        unknown is answered as the refusal that says why, never raised.
        Judged on X and Y alone; Z's position does not move the point.
        It answers mid-move, where the frame is that instant.

        Args:
            x_fraction: How far across the frame's width, from 0 to 1.
            y_fraction: How far down the frame's height, from 0 at the top
                to 1.

        Returns:
            The point's plate position, or the first reason it is unknown
            (``FramePointPlate.location``).

        Raises:
            ArgumentRefusedError: ``'not_a_number'`` or ``'out_of_range'``,
                a fraction that is not a number from 0 to 1.
            CatalogNameRefusedError: ``'labware_unknown'``, the selected
                labware is not in the catalog.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        refuse_unless_frame_point(x_fraction, y_fraction)
        return FramePointPlate(self._frame_point_location(x_fraction, y_fraction))

    def _frame_point_location(
        self, x_fraction: float, y_fraction: float
    ) -> (
        coord_transformations.PlateLocation
        | HardwareCommandRefusedError
        | AxisStateUnknownError
        | ObjectiveUnknownError
        | PixelSizeUnknownError
    ):
        """``FramePointPlate.location`` for fractions already refused."""
        motion = self._scope.motion
        for axis in ('X', 'Y'):
            absent = motion.absent_refusal('frame_point_plate', axis)
            if absent is not None:
                return absent
        stage = motion.axis_positions
        unplaced = {
            axis: stage[axis].state for axis in ('X', 'Y') if stage[axis].position_um is None
        }
        if unplaced:
            return AxisStateUnknownError(unplaced, then='read the plate position of the point')
        extent = self._field_of_view('frame_point_plate', self._derive_current_objective())
        if not isinstance(extent, FieldOfView):
            return extent
        distance = _distance_to(extent, x_fraction, y_fraction)
        return self.stage_to_plate(
            stage['X'].position_um + distance.dx_um, stage['Y'].position_um + distance.dy_um
        )

    def turret_config(self) -> dict[int, str | None]:
        """The turret's objective assignments, from the settings.

        The map ``ScopeSession.turret_objective`` reads one slot of: on a
        scope with no turret (``capabilities.has_turret``) it is empty, as
        that read refuses every slot there.

        Returns:
            Turret position (1-4) to objective ID, None for an
                unassigned slot; empty on a scope with no turret. A copy:
                changing it changes no assignment
                (``ScopeSession.assign_turret_objective`` does).

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        # Read before the scope fact is asked, so a scope no session has
        # bound refuses this read as it does every other.
        assignments = self._scope.read_setting('turret_objectives')
        if not self._scope.capabilities.has_turret:
            # The stored slots are a turret's assignments only on a scope
            # that has one; elsewhere they are kept for a change of model.
            return {}
        return assignments

    @api
    @property
    def stage_offset(self) -> coord_transformations.StageOffset:
        """The stage offset for coordinate transformations, from the settings.

        The stored setting ``stage_offset``, as a ``StageOffset``.

        Returns:
            Where the plate is mounted on the stage, in um.

        Raises:
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope.
        """
        stored = self._scope.read_setting('stage_offset')
        return coord_transformations.StageOffset(x_um=float(stored['x']), y_um=float(stored['y']))

    def _frame(
        self,
        labware_id: str | None,
        stage_offset: coord_transformations.StageOffset | None,
    ) -> tuple[Labware, coord_transformations.StageOffset]:
        """The plate and offset a conversion is stated in: the ones given, else the selected plate and the live offset."""
        labware = (
            self.get_labware()
            if labware_id is None
            else self._scope.wellplate_loader.get_plate(labware_id=labware_id)
        )
        return labware, self.stage_offset if stage_offset is None else stage_offset

    @api(reads=True)
    def stage_to_plate(
        self,
        x_um: float,
        y_um: float,
        *,
        labware_id: str | None = None,
        stage_offset: coord_transformations.StageOffset | None = None,
    ) -> coord_transformations.PlateLocation:
        """Convert a stage position (um) to a plate position (mm).

        ``plate_to_stage`` inverts it. Answered with ``z_um`` None, so the
        answer is a ``PlateLocation`` that ``MotionAPI.move_to_plate`` takes
        as it is, moving X and Y and leaving Z where it is.

        Args:
            x_um: The stage X, in um.
            y_um: The stage Y, in um.
            labware_id: The plate the position is stated on; None for the
                selected plate. A protocol's positions are on the plate it
                stores.
            stage_offset: Where the plate is mounted on the stage, in um;
                None for the live offset. A run keeps the offset it started
                with.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, a coordinate or an
                offset axis is not a finite number.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope, and ``labware_id`` or ``stage_offset`` was left to the
                settings.
        """
        labware, offset = self._frame(labware_id, stage_offset)
        return self._coordinate_transformer.stage_to_plate(
            labware=labware, stage_offset=offset, x_um=x_um, y_um=y_um
        )

    @api(reads=True)
    def plate_to_stage(
        self,
        x_mm: float,
        y_mm: float,
        *,
        labware_id: str | None = None,
        stage_offset: coord_transformations.StageOffset | None = None,
    ) -> coord_transformations.StagePosition:
        """Convert a plate position (mm) to a stage position (um), as ``stage_to_plate`` inverted.

        Not bounded: a position off the stage's travel converts, and the
        move to it is refused.

        Args:
            x_mm: The plate X, in mm.
            y_mm: The plate Y, in mm.
            labware_id: The plate the position is stated on; None for the
                selected plate. A protocol's positions are on the plate it
                stores.
            stage_offset: Where the plate is mounted on the stage, in um;
                None for the live offset. A run keeps the offset it started
                with.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, a coordinate or an
                offset axis is not a finite number.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope, and ``labware_id`` or ``stage_offset`` was left to the
                settings.
        """
        labware, offset = self._frame(labware_id, stage_offset)
        return self._coordinate_transformer.plate_to_stage(
            labware=labware, stage_offset=offset, x_mm=x_mm, y_mm=y_mm
        )

    def plate_transform(
        self,
        *,
        labware_id: str | None = None,
        stage_offset: coord_transformations.StageOffset | None = None,
    ) -> Callable[[float, float], coord_transformations.PlateLocation]:
        """``stage_to_plate`` bound to one plate and offset, taken when this is called.

        ``stage_to_plate`` reads the selected plate and live offset on every
        call, so a caller converting many positions over time -- a recording
        writing one per frame, a run, a redraw -- would state its later ones
        against a plate or offset changed mid-way. The function returned is
        bound to the plate and offset of this call, so every position it
        converts is stated in one frame of reference and a later change moves
        none of them.

        Args:
            labware_id: The plate the positions are stated on; None for the
                plate selected when this is called.
            stage_offset: Where the plate is mounted on the stage, in um;
                None for the offset live when this is called.

        Returns:
            A function of ``(x_um, y_um)`` answering their ``PlateLocation``;
            it raises only as the transform refuses a non-finite coordinate.

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, an offset axis is not a
                finite number; asked here, so the function does not.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``
                is not a plate the catalog has.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope, and ``labware_id`` or ``stage_offset`` was left to the
                settings.
        """
        labware, offset = self._frame(labware_id, stage_offset)
        transformer = self._coordinate_transformer
        coord_transformations.offset_axes(offset)

        def to_plate(x_um: float, y_um: float) -> coord_transformations.PlateLocation:
            return transformer.stage_to_plate(
                labware=labware, stage_offset=offset, x_um=x_um, y_um=y_um
            )

        return to_plate

    @api(reads=True)
    def target_well(
        self,
        *,
        labware_id: str | None = None,
        stage_offset: coord_transformations.StageOffset | None = None,
    ) -> TargetWell:
        """The well under where the stage is going on a plate, or why there is none.

        Where X and Y are going (``MotionAPI.target_positions``), stated on
        the plate as ``stage_to_plate`` states it, and the well whose center
        is within half a pitch of it. The read for a display, such as the
        ring a plate map draws: no well is answered as its reason, never
        raised. A display drawing one plate and offset passes them, so the
        well is on the plate it draws even when the selection changes
        between its reads.

        Args:
            labware_id: The plate; None for the selected plate.
            stage_offset: Where the plate is mounted on the stage, in um;
                None for the live offset.

        Returns:
            The well, or the first reason there is none
            (``TargetWell.well``).

        Raises:
            ArgumentRefusedError: ``'not_a_number'``, an offset axis is not a
                finite number.
            CatalogNameRefusedError: ``'labware_unknown'``, ``labware_id``,
                or the selected plate, is not a plate the catalog has.
            ConfigurationDefectError: ``'scope_not_composed'``, no session has bound
                this scope, and ``labware_id`` or ``stage_offset`` was left to the
                settings.
        """
        labware, offset = self._frame(labware_id, stage_offset)
        coord_transformations.offset_axes(offset)
        # One read: it leaves out an axis with no hardware behind it and
        # answers None for one whose position is not known, from the same
        # snapshot as the numbers, so a home starting between two reads
        # cannot pass.
        targets = self._scope.motion.target_positions
        if 'X' not in targets or 'Y' not in targets:
            return TargetWell(NoWell(NoWellReason.NO_STAGE))
        x_um, y_um = targets['X'], targets['Y']
        if x_um is None or y_um is None:
            return TargetWell(NoWell(NoWellReason.TARGET_UNKNOWN))
        if labware.rows * labware.columns == 0:
            return TargetWell(NoWell(NoWellReason.NO_WELLS))
        target = self._coordinate_transformer.stage_to_plate(
            labware=labware, stage_offset=offset, x_um=x_um, y_um=y_um
        )
        index = labware.well_index(x_mm=target.x_mm, y_mm=target.y_mm)
        if index is None:
            return TargetWell(NoWell(NoWellReason.OFF_PLATE))
        column, row = index
        return TargetWell(
            PlateWell(
                column=column,
                row=row,
                label=labware.get_well_label(x=target.x_mm, y=target.y_mm),
            )
        )
