# Copyright Etaluma, Inc.
import logging
from functools import partial

import numpy as np

from kivy.clock import Clock
from kivy.graphics import Color, Line, Rectangle, Ellipse, Fbo
from kivy.uix.widget import Widget

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules import gui_logger
from ui.step_navigation import go_to_step
from _lumascope.modules.coord_transformations import PlateLocation, PlateReach
from _lumascope.modules.gui_request import run_unasked
from _lumascope.modules.lumascope_api.runtime_state import PlateWell
from _lumascope.modules.scope_parts import Board
from ui.ui_helpers import move_to_plate_nearest, xy_gestures_offered

logger = logging.getLogger('LVP.ui.stage')


def _plate_to_pixel(labware, x_mm, y_mm, scale_x: float, scale_y: float):
    """A plate position (mm) as a pixel on the stage map: the plate's Y runs down the plate, the map's up.

    ``x_mm`` and ``y_mm`` are one position's numbers, or numpy arrays of many.
    """
    return x_mm * scale_x, (labware.height_mm - y_mm) * scale_y


class Stage(Widget):
    def _triggered_full_redraw(self, *args):
        """Triggered version of full_redraw to debounce rapid events."""
        self.full_redraw()

    def full_redraw(self, *args):
        # Invalidate FBO caches on size/position change
        self._labware_fbos.clear()
        self._step_locations_fbo = None
        self.draw_labware(full_redraw=True)

    def remove_parent(self):
        ctx = _app_ctx.ctx
        if self.parent is not None:
            self.parent.remove_widget(ctx.stage)

    def get_id(self):
        return id(self)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        logger.debug('[LVP Main  ] Stage.__init__()')
        self.ROI_min = [0, 0]
        self.ROI_max = [0, 0]
        self.ROIs = []

        # Track labware state for smart redraws
        self._cached_labware_name = None
        self._labware_fbos = {}
        # The step markers drawn, reused until a change that makes them
        # stale clears it: new steps (set_protocol_steps) or a new size or
        # place (full_redraw).
        self._step_locations_fbo = None

        # Stage Coordinates (defaults; overridden by motorconfig at draw time)
        self.STAGE_W = 120
        self.STAGE_H = 80

        # Use a trigger to debounce redraw calls and prevent memory leaks from excessive events
        self._redraw_trigger = Clock.create_trigger(self._triggered_full_redraw, 0.1)
        self.full_redraw()
        self.bind(pos=self._redraw_trigger, size=self._redraw_trigger)
        self._protocol_step_locations: tuple[tuple[float, float], ...] | None = None
        self._protocol_step_labware = None
        self._protocol_step_redraw = False
        self._protocol_step_locations_show = False

        self._prev_x_target = None
        self._prev_y_target = None
        self._prev_x_current = None
        self._prev_y_current = None

        # Persistent canvas objects for crosshairs and selected well
        # These are created once and properties are updated to avoid memory accumulation
        self._selected_well_color = None
        self._selected_well_line = None
        self._crosshair_color = None
        self._crosshair_h_line = None
        self._crosshair_v_line = None
        self._create_persistent_canvas_objects()

    def _xy_stage_present(self) -> bool:
        """Whether the live scope has an XY stage.

        Asked of the driver on every read rather than copied in at
        construction. A copy would describe whichever scope the widget
        was built against and survive a reconnect onto different
        hardware -- and the scope model is user-editable while the app
        runs, so nothing would correct it.

        Deliberately NOT the run lock: gating on that would make the
        crosshair vanish whenever a protocol runs on a scope that does
        have a stage.
        """
        ctx = _app_ctx.ctx
        return (
            ctx is not None
            and getattr(ctx, 'scope', None) is not None
            and ctx.scope.capabilities.has_xy_stage
        )

    def _stage_reach_mm(self) -> tuple[PlateReach, PlateReach] | None:
        """The bands of the plate the stage reaches on X and Y, in mm; None when an axis has no travel limits.

        With no XY stage, or its controller not up, the API has no reach
        to answer, and the outline drawn is the default travel's from the
        plate's origin.
        """
        scope = _app_ctx.ctx.scope
        if not self._xy_stage_present() or Board.MOTOR in scope.unconnected_parts:
            from _lumascope.modules.common_utils import DEFAULT_STAGE_TRAVEL_UM

            one = scope.runtime_state.stage_to_plate(0.0, 0.0)
            other = scope.runtime_state.stage_to_plate(
                DEFAULT_STAGE_TRAVEL_UM['x'], DEFAULT_STAGE_TRAVEL_UM['y']
            )
            return (
                PlateReach(*sorted((one.x_mm, other.x_mm))),
                PlateReach(*sorted((one.y_mm, other.y_mm))),
            )
        x_reach, y_reach = scope.motion.plate_reach('X'), scope.motion.plate_reach('Y')
        if x_reach is None or y_reach is None:
            return None
        return x_reach, y_reach

    def _create_persistent_canvas_objects(self):
        """Create persistent canvas objects for crosshairs and selected well.
        These objects are updated in place rather than being removed and recreated.
        Using canvas.after ensures they're always drawn on top of everything else."""
        with self.canvas.after:
            # Selected well (green ellipse)
            self._selected_well_color = Color(0.0, 1.0, 0.0, 1.0)
            self._selected_well_line = Line(ellipse=(0, 0, 0, 0), group='selected_well')

            # Crosshairs (red lines) - drawn last so they're on top
            self._crosshair_color = Color(1.0, 0.0, 0.0, 1.0)
            self._crosshair_h_line = Line(points=[0, 0, 0, 0], width=1, group='crosshairs')
            self._crosshair_v_line = Line(points=[0, 0, 0, 0], width=1, group='crosshairs')

    def show_protocol_steps(self, enable: bool):
        self._protocol_step_locations_show = enable
        self._protocol_step_redraw = True

    def set_protocol_steps(self, protocol):
        # The positions are stated against the protocol's plate, so the plate
        # travels with them. Each place once; a step with no X or Y has no
        # place on the map.
        placed = (
            (step.x_mm, step.y_mm)
            for step in protocol.step_records
            if step.x_mm is not None and step.y_mm is not None
        )
        self._protocol_step_locations = tuple(dict.fromkeys(placed))
        self._protocol_step_labware = protocol.labware_id
        self._protocol_step_redraw = True
        # Invalidate step locations FBO cache
        self._step_locations_fbo = None

    def append_ROI(self, x_min, y_min, x_max, y_max):
        self.ROI_min = [x_min, y_min]
        self.ROI_max = [x_max, y_max]
        self.ROIs.append([self.ROI_min, self.ROI_max])

    def on_touch_down(self, touch):
        logger.debug('[LVP Main  ] Stage.on_touch_down()')

        if not xy_gestures_offered():
            return

        if self.collide_point(*touch.pos) and (touch.button == 'left' or touch.button == 'right'):
            # Get mouse position in pixels
            (mouse_x, mouse_y) = touch.pos

            # Convert to relative mouse position in pixels
            mouse_x = mouse_x - self.x
            mouse_y = mouse_y - self.y

            # Create current labware instance
            labware = _app_ctx.ctx.scope.labware(_app_ctx.ctx.session.labware_id)

            # Scale from pixels to mm (from the bottom left)
            scale_x = labware.width_mm / self.width
            scale_y = labware.height_mm / self.height

            # Convert to plate position in mm (from the top left)
            plate_x = mouse_x * scale_x
            plate_y = labware.height_mm - mouse_y * scale_y

            ctx = _app_ctx.ctx

            if touch.button == 'left':
                gui_logger.button(
                    'STAGE_CLICK',
                    f'left plate=({plate_x:.2f},{plate_y:.2f})',
                )
                # The click is already a plate coordinate; the API converts
                # it, and moves as near it as the stage reaches, logging the
                # point used. Recording the stage equivalent here would mean
                # keeping a frame conversion in the widget to feed the log line.
                move_to_plate_nearest(
                    'STAGE_CLICK', PlateLocation(x_mm=plate_x, y_mm=plate_y, z_um=None)
                )

            elif touch.button == 'right':
                logger.info(f'[Stage   ] Finding nearest step to {plate_x}, {plate_y}')
                protocol = ctx.motion_settings.ids['protocol_settings_id']._protocol
                step_index = protocol.nearest_step_index(x_mm=plate_x, y_mm=plate_y)
                if step_index is None:
                    gui_logger.button(
                        'STAGE_CLICK',
                        f'right plate=({plate_x:.2f},{plate_y:.2f}) step=none',
                    )
                    return

                gui_logger.button(
                    'STAGE_CLICK',
                    f'right plate=({plate_x:.2f},{plate_y:.2f}) step={step_index}',
                )
                go_to_step(protocol=protocol, step_index=step_index)

    def draw_labware(self, *args, full_redraw: bool = False):
        if self.parent is None:
            return

        ctx = _app_ctx.ctx

        if not hasattr(ctx, 'lumaview') or ctx.lumaview is None:
            return

        if not hasattr(ctx, 'settings') or ctx.settings is None:
            return

        # Position reads are all from the push-based cache (zero serial I/O),
        # so we can run calculations directly on the main thread instead of
        # queuing onto the IO executor (which can be busy with protocol moves).
        # This ensures the crosshair updates immediately when positions change.
        self.draw_labware_io_calculations(full_redraw)

    def create_labware_fbo(self):
        """
        Create FBO for static labware rendering (wells, outlines, stage area).
        This significantly optimizes performance by pre-rendering static elements.
        """
        labware = _app_ctx.ctx.scope.labware(_app_ctx.ctx.session.labware_id)
        labware_name = labware.id

        if labware_name in self._labware_fbos:
            logger.debug(f'[Stage     ] Using cached labware FBO for {labware_name}')
            return self._labware_fbos[labware_name]

        logger.debug(
            f'[Stage     ] Creating new labware FBO for {labware_name}, size=({int(self.width)}, {int(self.height)})'
        )

        # Labware FBO is not cached - create new one
        fbo_width = int(self.width)
        fbo_height = int(self.height)
        fbo = Fbo(size=(fbo_width, fbo_height), with_stencilbuffer=False)

        # Bind and clear FBO
        fbo.bind()

        # Clear to transparent
        from kivy.graphics.opengl import glClearColor, glClear, GL_COLOR_BUFFER_BIT

        glClearColor(0, 0, 0, 0)
        glClear(GL_COLOR_BUFFER_BIT)

        fbo.release()

        runtime_state = _app_ctx.ctx.scope.runtime_state
        # One frame of reference for every point drawn: the plate drawn and
        # the offset read once.
        to_plate = partial(
            runtime_state.stage_to_plate,
            labware_id=labware.id,
            stage_offset=runtime_state.stage_offset,
        )

        # Now draw to the FBO
        with fbo:
            # Get dimensions for drawing - use exact FBO size
            w = float(fbo_width)
            h = float(fbo_height)
            x = 0  # FBO coordinates are relative to FBO, not screen
            y = 0

            # mm to pixels scale
            scale_x = w / labware.width_mm
            scale_y = h / labware.height_mm

            # The plate the stage reaches
            reach = self._stage_reach_mm()
            if reach is not None:
                x_reach, y_reach = reach
                left, bottom = _plate_to_pixel(
                    labware, x_reach.min_mm, y_reach.max_mm, scale_x, scale_y
                )
                Color(0.2, 0.2, 0.2, 0.5)
                Rectangle(
                    pos=(x + left, y + bottom),
                    size=(
                        (x_reach.max_mm - x_reach.min_mm) * scale_x,
                        (y_reach.max_mm - y_reach.min_mm) * scale_y,
                    ),
                )

            # Draw plate outline from above
            # Add 0.5 pixel offset to prevent edge clipping (lines are centered on coords)
            Color(50 / 255, 164 / 255, 206 / 255, 1.0)  # kivy aqua
            Line(points=(x + 0.5, y + 0.5, x + 0.5, y + h - 15), width=1)  # Left
            Line(points=(x + w - 0.5, y + 0.5, x + w - 0.5, y + h - 0.5), width=1)  # Right
            Line(points=(x + 0.5, y + 0.5, x + w - 0.5, y + 0.5), width=1)  # Bottom
            Line(points=(x + 15, y + h - 0.5, x + w - 0.5, y + h - 0.5), width=1)  # Top
            Line(points=(x + 0.5, y + h - 15, x + 15, y + h - 0.5), width=1)  # Diagonal

            # Draw ROI rectangle if set
            if self.ROI_max[0] > self.ROI_min[0]:
                roi_min = to_plate(self.ROI_min[0], self.ROI_min[1])
                roi_min_x, roi_min_y = _plate_to_pixel(
                    labware, roi_min.x_mm, roi_min.y_mm, scale_x, scale_y
                )
                roi_max = to_plate(self.ROI_max[0], self.ROI_max[1])
                roi_max_x, roi_max_y = _plate_to_pixel(
                    labware, roi_max.x_mm, roi_max.y_mm, scale_x, scale_y
                )

                Color(50 / 255, 164 / 255, 206 / 255, 1.0)
                Line(
                    rectangle=(
                        x + roi_min_x,
                        y + roi_min_y,
                        roi_max_x - roi_min_x,
                        roi_max_y - roi_min_y,
                    ),
                    width=1,
                )

            # Draw all wells
            cols = labware.columns
            rows = labware.rows

            well_width_mm, well_height_mm = labware.well_size_mm
            well_radius_pixel_x = well_width_mm / 2 * scale_x
            well_radius_pixel_y = well_height_mm / 2 * scale_y

            Color(0.4, 0.4, 0.4, 0.5)
            for i in range(cols):
                for j in range(rows):
                    well_plate_x, well_plate_y = labware.well_position(i, j)
                    well_pixel_x, well_pixel_y = _plate_to_pixel(
                        labware, well_plate_x, well_plate_y, scale_x, scale_y
                    )
                    # Use float for precise positioning to avoid rounding errors
                    x_center = x + well_pixel_x
                    y_center = y + well_pixel_y

                    # Draw ellipse
                    Ellipse(
                        pos=(x_center - well_radius_pixel_x, y_center - well_radius_pixel_y),
                        size=(well_radius_pixel_x * 2, well_radius_pixel_y * 2),
                    )

        # Force FBO to render
        fbo.draw()

        # Cache the FBO for this labware
        self._labware_fbos[labware_name] = fbo
        return fbo

    def create_step_locations_fbo(self):
        """
        Create FBO for protocol step locations rendering.
        This optimizes performance by pre-rendering step markers.
        """
        labware = _app_ctx.ctx.scope.labware(_app_ctx.ctx.session.labware_id)
        labware_name = labware.id

        # Check if we need to regenerate the FBO
        if self._protocol_step_locations is None or not self._protocol_step_locations_show:
            return None
        # The map draws the scope's plate; a protocol on another plate (an API
        # caller can put it there) has positions in that plate's frame, which
        # would land in the wrong wells here.
        if self._protocol_step_labware != labware_name:
            return None

        # Drawn for these steps on this plate: set_protocol_steps, the one
        # writer of the steps and their plate, clears it, and it is drawn
        # only on the steps' own plate.
        if self._step_locations_fbo is not None:
            return self._step_locations_fbo

        # Create new FBO for step locations
        fbo_width = int(self.width)
        fbo_height = int(self.height)
        fbo = Fbo(size=(fbo_width, fbo_height), with_stencilbuffer=False)

        # Bind and clear FBO
        fbo.bind()

        # Clear to transparent
        from kivy.graphics.opengl import glClearColor, glClear, GL_COLOR_BUFFER_BIT

        glClearColor(0, 0, 0, 0)
        glClear(GL_COLOR_BUFFER_BIT)

        fbo.release()

        # Now draw to the FBO
        with fbo:
            # Get dimensions for drawing - use exact FBO size
            w = float(fbo_width)
            h = float(fbo_height)
            x = 0  # FBO coordinates are relative to FBO, not screen
            y = 0

            # mm to pixels scale
            scale_x = w / labware.width_mm
            scale_y = h / labware.height_mm

            # Draw protocol step markers
            half_size = 2
            Color(1.0, 1.0, 0.0, 1.0)  # Yellow color for step markers

            # Every marker's place at once.
            plate_x, plate_y = np.array(self._protocol_step_locations, dtype=float).reshape(-1, 2).T
            pixels_x, pixels_y = _plate_to_pixel(labware, plate_x, plate_y, scale_x, scale_y)
            for pixel_x, pixel_y in zip(pixels_x.tolist(), pixels_y.tolist(), strict=True):
                x_center = x + pixel_x
                y_center = y + pixel_y

                # Draw crosshair for step location
                Line(
                    points=(x_center - half_size, y_center, x_center + half_size, y_center), width=1
                )  # horizontal
                Line(
                    points=(x_center, y_center - half_size, x_center, y_center + half_size), width=1
                )  # vertical

        # Force FBO to render
        fbo.draw()

        # Cache the FBO
        self._step_locations_fbo = fbo

        return fbo

    def draw_labware_io_calculations(self, full_redraw: bool = False):
        ctx = _app_ctx.ctx
        scope = ctx.scope

        # The crosshair and the selected well show where the stage is in X
        # and Y, so they are drawn only while X and Y both know their
        # position; Z's state does not hide them. A scope with no XY stage
        # has no position to show at all. Gated on the stage capability, NOT
        # the transient run lock -- the crosshair stays visible during a run.
        position_available = False
        x_target = None
        y_target = None
        x_current = None
        y_current = None

        if self._xy_stage_present():
            # An axis whose position is not known (UNKNOWN or HOMING, or every
            # axis once the close installs the null board) answers None in
            # both reads, so the None check is the whole gate. Each read
            # answers for itself: the close can land between the two.
            positions = scope.motion.axis_positions
            targets = scope.motion.target_positions
            x_target = targets.get('X')
            y_target = targets.get('Y')
            x_current = positions['X'].position_um
            y_current = positions['Y'].position_um
            position_available = None not in (x_target, y_target, x_current, y_current)
        gui_logger.display('STAGE_POSITION_SHOWN', position_available)

        if not position_available:
            # This draw hides the crosshair, so what was last drawn is no
            # longer on screen: the next known position must be drawn even
            # when it is the same one, as it is when a Home ends where the
            # crosshair was.
            self._prev_x_target = self._prev_y_target = None
            self._prev_x_current = self._prev_y_current = None

        if not full_redraw and not self._protocol_step_redraw and position_available:  # noqa: SIM102
            if (
                x_target == self._prev_x_target
                and y_target == self._prev_y_target
                and x_current == self._prev_x_current
                and y_current == self._prev_y_current
            ):
                return

        # Create current labware instance
        labware = scope.labware(ctx.session.labware_id)
        labware_name = labware.id

        # Check if labware changed - trigger full redraw
        if labware_name != self._cached_labware_name:
            full_redraw = True
            self._cached_labware_name = labware_name

        # Clear canvas based on redraw type
        if full_redraw:
            # Use Clock.schedule_once with single combined callback to reduce lambda creation
            def clear_and_recreate(_):
                self.canvas.clear()
                self.canvas.after.clear()
                self._create_persistent_canvas_objects()

            Clock.schedule_once(clear_and_recreate, 0)

        if self._protocol_step_redraw:
            Clock.schedule_once(lambda dt: self.canvas.remove_group('steps_fbo'), 0)

        w = self.width
        h = self.height
        x = self.x
        y = self.y

        # mm to pixels scale
        scale_x = w / labware.width_mm
        scale_y = h / labware.height_mm

        well_width_mm, well_height_mm = labware.well_size_mm
        well_radius_pixel_x = well_width_mm / 2 * scale_x
        well_radius_pixel_y = well_height_mm / 2 * scale_y

        # Draw static labware elements using FBO (only on full redraw)
        if full_redraw:
            # Schedule FBO creation and drawing on main thread
            # Use partial to avoid lambda closure memory accumulation
            Clock.schedule_once(partial(self._draw_labware_fbo_scheduled, x, y, w, h), 0)

        # Draw protocol steps using FBO (if needed)
        if full_redraw or self._protocol_step_redraw:
            self._protocol_step_redraw = False

            # Remove old step locations if they exist
            Clock.schedule_once(lambda dt: self.canvas.remove_group('steps_fbo'), 0)

            # Schedule FBO creation and drawing on main thread
            # Use partial to avoid lambda closure memory accumulation
            Clock.schedule_once(partial(self._draw_steps_fbo_scheduled, x, y, w, h), 0)

        # Only draw crosshairs and selected well if position is available (after homing)
        if position_available:
            # Read once, so the target and the crosshair are drawn in one
            # frame of reference: the plate drawn and the offset read once.
            stage_offset = scope.runtime_state.stage_offset
            to_plate = partial(
                scope.runtime_state.stage_to_plate,
                labware_id=labware.id,
                stage_offset=stage_offset,
            )
            target_well = scope.runtime_state.target_well(
                labware_id=labware.id, stage_offset=stage_offset
            ).well
            gui_logger.display(
                'TARGET_WELL', target_well.label if isinstance(target_well, PlateWell) else None
            )
            if isinstance(target_well, PlateWell):
                # Draw selected well (updates when target changes)
                target_well_plate_x, target_well_plate_y = labware.well_position(
                    target_well.column, target_well.row
                )
                target_well_pixel_x, target_well_pixel_y = _plate_to_pixel(
                    labware, target_well_plate_x, target_well_plate_y, scale_x, scale_y
                )
                target_well_center_x = int(x + target_well_pixel_x)  # on screen center
                target_well_center_y = int(y + target_well_pixel_y)  # on screen center

                # Update selected well ellipse properties (instead of recreating)
                ellipse_params = (
                    target_well_center_x - well_radius_pixel_x,
                    target_well_center_y - well_radius_pixel_y,
                    well_radius_pixel_x * 2,
                    well_radius_pixel_y * 2,
                )
                Clock.schedule_once(
                    lambda dt, ep=ellipse_params: setattr(self._selected_well_line, 'ellipse', ep),
                    0,
                )
            else:
                # No well under the target (a zero-well plate, or a target
                # off the plate's wells); collapse the ring so the previous
                # one does not linger on screen.
                Clock.schedule_once(self._hide_selected_well, 0)

            # Draw crosshairs (updates every frame - but only 2 lines!).
            current = to_plate(x_current, y_current)
            pixel_x, pixel_y = _plate_to_pixel(
                labware, current.x_mm, current.y_mm, scale_x, scale_y
            )

            x_center = x + pixel_x
            y_center = y + pixel_y

            # Update crosshairs properties (instead of recreating)
            h_line_points = [x_center - 10, y_center, x_center + 10, y_center]
            v_line_points = [x_center, y_center - 10, x_center, y_center + 10]
            Clock.schedule_once(
                lambda dt, pts=h_line_points: setattr(self._crosshair_h_line, 'points', pts), 0
            )
            Clock.schedule_once(
                lambda dt, pts=v_line_points: setattr(self._crosshair_v_line, 'points', pts), 0
            )

            self._prev_x_target = x_target
            self._prev_y_target = y_target
            self._prev_x_current = x_current
            self._prev_y_current = y_current
        else:
            # Hide crosshairs and selected well by setting them to zero size/empty points
            Clock.schedule_once(self._hide_selected_well, 0)
            Clock.schedule_once(
                lambda dt: setattr(self._crosshair_h_line, 'points', [0, 0, 0, 0]), 0
            )
            Clock.schedule_once(
                lambda dt: setattr(self._crosshair_v_line, 'points', [0, 0, 0, 0]), 0
            )

    def _hide_selected_well(self, _dt: float = 0) -> None:
        """Clear the selected-well ring.

        Cleared, not set to a zero-size ellipse: Kivy's Line ignores an
        ellipse with no width or height and keeps drawing the last one it
        built, so the ring stayed on the previous well.
        """
        self._selected_well_line.points = []

    def _draw_labware_fbo_scheduled(self, x, y, w, h, *args):
        """Scheduled callback for drawing labware FBO."""

        def draw():
            labware_fbo = self.create_labware_fbo()
            if labware_fbo and labware_fbo.texture:
                self.draw_fbo_texture(
                    texture=labware_fbo.texture, pos=(x, y), size=(w, h), group='labware_fbo'
                )

        run_unasked(draw, 'STAGE_LABWARE_DRAW')

    def _draw_steps_fbo_scheduled(self, x, y, w, h, *args):
        """Scheduled callback for drawing steps FBO."""

        def draw():
            steps_fbo = self.create_step_locations_fbo()
            if steps_fbo and steps_fbo.texture:
                self.draw_fbo_texture(
                    texture=steps_fbo.texture, pos=(x, y), size=(w, h), group='steps_fbo'
                )

        run_unasked(draw, 'STAGE_STEPS_DRAW')

    def draw_fbo_texture(self, texture, pos, size, group=None):
        """Draw an FBO texture on the canvas - safe to call from schedule_to_draw_on_canvas"""
        with self.canvas:
            Color(1, 1, 1, 1)  # White color with full opacity to render texture as-is
            # Draw the FBO texture directly - Kivy handles FBO texture coordinates automatically
            Rectangle(texture=texture, pos=pos, size=size, group=group)
