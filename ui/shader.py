# Copyright Etaluma, Inc.
import logging
import time

from kivy.clock import Clock
from kivy.core.window import Window
from kivy.factory import Factory
from kivy.graphics import RenderContext
from kivy.properties import ObjectProperty, StringProperty
from kivy.uix.scatter import Scatter

import _lumascope.modules.app_context as _app_ctx
from _lumascope.modules import gui_logger, live_work
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.exceptions import Refusal
from _lumascope.modules.channel_record import GRAY, Color, format_display_color
from ui.ui_helpers import schedule_ui_interval, work_item_text
from ui.wheel import wheel_direction

logger = logging.getLogger('LVP.ui.shader')


# -----------------------------------------------------------------------------
# Shader code
# Based on code from the kivy example Live Shader Editor found at:
# kivy.org/doc/stable/examples/gen__demo__shadereditor__main__py.html
# -----------------------------------------------------------------------------
fs_header = """
#ifdef GL_ES
precision highp float;
#endif

/* Outputs from the vertex shader */
varying vec4 frag_color;
varying vec2 tex_coord0;

/* uniform texture samplers */
uniform sampler2D texture0;

/* fragment attributes
attribute float red_gain;
attribute float green_gain;
attribute float blue_gain; */

/* custom one */
uniform vec2 resolution;
uniform float time;
uniform vec4 black_point;
uniform vec4 white_point;
"""

vs_header = """
#ifdef GL_ES
precision highp float;
#endif

/* Outputs to the fragment shader */
varying vec4 frag_color;
varying vec2 tex_coord0;

/* vertex attributes */
attribute vec2     vPosition;
attribute vec2     vTexCoords0;

/* uniform variables */
uniform mat4       modelview_mat;
uniform mat4       projection_mat;
uniform vec4       color;
"""


# The readouts are on the status line, never the window title: the operating
# system draws the title in its own font, whose digits differ in width on
# macOS, so a changing number slides the title sideways. The status line's
# Roboto draws every digit at one width, so a number needs no padding.
def frame_rate_title(
    camera_fps: float, display_fps: float, *, bytes_per_s: float | None = None
) -> str:
    """The status line's frame-rate part, which opens the line.

    Each rate to a tenth, unpadded; ``bytes_per_s``, the camera's data rate
    (engineering mode), is said in the camera's part when given, in decimal
    megabytes, the unit links are rated in.
    """
    camera = f'{camera_fps:.1f} fps'
    if bytes_per_s is not None:
        camera += f', {bytes_per_s / 1_000_000:.1f} MB/s'
    return f'Camera: {camera} | Display: {display_fps:.1f} fps'


def work_title(work: tuple[live_work.WorkItem, ...], *, hold: tuple[str, float] | None) -> str:
    """The status line's part saying what the session is doing: empty when nothing.

    ``hold`` is the display's named hold (``ScopeDisplayThread.named_hold``),
    said after the work with its seconds counting down; None for none.
    """
    pieces = [work_item_text(item) for item in work]
    if hold is not None:
        label, left_s = hold
        pieces.append(f'Showing {label} ({left_s:.1f}s)')
    doing = ' | '.join(pieces)
    return f' | {doing}' if doing else ''


def work_stage(
    work: tuple[live_work.WorkItem, ...], *, hold: tuple[str, float] | None
) -> str | None:
    """What ``work_title`` says without its figures, so its record names each change once."""
    names = [item.name for item in work]
    if hold is not None:
        names.append(f'Showing {hold[0]}')
    return ' | '.join(names) or None


def cursor_title(pixel: tuple[int, int] | None, plate: PlateLocation | Refusal | None) -> str:
    """The status line's cursor part: empty off the image.

    ``pixel`` is the sensor pixel under the cursor, None off the image;
    ``plate`` the API's answer for its plate position, in mm
    (``FramePointPlate.location``): the refusal that says why it is
    not known, or None off the image, shows the pixel alone. Unpadded; the
    plate position to a hundredth of a mm, with no sign on a value that
    rounds to zero.
    """
    if pixel is None:
        return ''
    px, py = pixel
    text = f' | Pixel: ({px:.0f}, {py:.0f})'
    if isinstance(plate, PlateLocation):
        # Rounded first, and +0.0 turns the -0.0 a small negative rounds to
        # into 0.0, so the readout never says "-0.00".
        sx, sy = (round(v, 2) + 0.0 for v in (plate.x_mm, plate.y_mm))
        text += f' | Plate: ({sx:.2f}, {sy:.2f}) mm'
    return text


# ============================================================================
# ShaderViewer -- GPU Shader-Based Image Display with Pan/Zoom
# ============================================================================


class ShaderViewer(Scatter):
    black = ObjectProperty(0.0)
    white = ObjectProperty(1.0)
    # The live readouts, shown by the status line below the view.
    status_text = StringProperty('')

    fs = StringProperty("""
void main (void) {
	gl_FragColor =
    white_point *
    frag_color *
    texture2D(texture0, tex_coord0)
    - black_point;
    //gl_FragColor = pow(glFragColor.rgb, 1/gamma)
}
""")
    vs = StringProperty("""
void main (void) {
  frag_color = color;
  tex_coord0 = vTexCoords0;
  gl_Position =
  projection_mat *
  modelview_mat *
  vec4(vPosition.xy, 0.0, 1.0);
}
""")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        logger.debug('[LVP Main  ] ShaderViewer.__init__()')
        # The window's projection, read at every draw: a copy taken once went
        # stale on the next resize and drew the view at the old window's size.
        self.canvas = RenderContext(use_parent_projection=True)
        self.canvas.shader.fs = fs_header + self.fs
        self.canvas.shader.vs = vs_header + self.vs
        self.white = 1.0
        self.black = 0.0

        # Status bar update interval. Drives the FPS readout, the cursor
        # XY/Plate readouts and what the session is doing on the status
        # line; 1 Hz was too sluggish for stage-position feedback during
        # motion, and 10 Hz keeps the cursor readout responsive.
        self._status_bar_tick = schedule_ui_interval(self._update_status_bar, 0.1, 'STATUS_BAR')
        self._mouse_pixel_x = -1
        self._mouse_pixel_y = -1
        # The cursor as fractions of the shown frame, in the API's frame
        # convention (row 0 at the top), for the plate readout.
        self._mouse_fraction = (0.5, 0.5)
        self._mouse_over_image = False
        Window.bind(mouse_pos=self._on_mouse_pos)
        # The window sends no mouse position once the pointer has left it, so
        # without this the readout would freeze on the last pixel it saw.
        Window.bind(on_cursor_leave=self._on_cursor_leave)

        # Scroll-to-focus: accumulate scroll ticks and debounce into single move
        # The last tick's (signed speed factor, coarse), or None: the step
        # itself is asked for when the debounced move fires.
        self._scroll_z_pending = None
        self._scroll_z_trigger = Clock.create_trigger(self._flush_scroll_z, 0.05)
        self._scroll_last_time = 0.0  # monotonic time of last scroll event
        self._scroll_inertia_window = 0.15  # seconds -- scrolls faster than this get multiplied

    def on_touch_down(self, touch, *args):
        logger.debug('[LVP Main  ] ShaderViewer.on_touch_down()')
        ctx = _app_ctx.ctx

        ZOOM_BLOCKERS = [ctx.image_settings, ctx.motion_settings]
        x, y = touch.pos

        # Override Scatter's `on_touch_down` behavior for mouse scroll
        if touch.is_mouse_scrolling:
            for w in ZOOM_BLOCKERS:
                lx, ly = w.to_widget(x, y)
                if w.collide_point(lx, ly):
                    return

            # Query the window's live modifier state (the single owner) rather
            # than a private mirror that can desync when a ctrl/shift transition
            # happens while this widget is not receiving key events (focus lost
            # or regained with the key held, a popup consuming the event). The
            # window rebuilds this from the OS modifier state on every key
            # event, so there is nothing to go stale.
            if 'ctrl' in Window.modifiers:
                # Focus control -- accumulate scroll ticks, debounce into single
                # move. Not offered on a scope with no Z motor.
                if not ctx.scope.capabilities.has_focus:
                    return

                # The tick records only the gesture: its direction, how fast
                # it came, and whether shift made it coarse. The step scales
                # with the objective, so it is asked for once, when the
                # debounced move fires -- where an unknown objective refuses,
                # visibly, exactly as the jog buttons do.
                coarse = 'shift' in Window.modifiers

                # Inertial scaling: faster scrolling = larger steps
                now = time.monotonic()
                dt = now - self._scroll_last_time
                self._scroll_last_time = now

                if dt < self._scroll_inertia_window and dt > 0:
                    # Scale up when scrolling fast (up to 2x -- was 5x; at low mag
                    # z_fine is already 25-50 um and 5x drove 125-250 um per tick
                    # past the user's intent, esp at 4x/10x. 2x keeps the
                    # "fast scroll = bigger step" feel without overshoot.
                    speed_factor = min(2.0, self._scroll_inertia_window / dt)
                else:
                    speed_factor = 1.0

                # Replace, don't accumulate. Only the LAST tick's intent commits
                # when the user stops -- fast scrolling still produces a bigger
                # move per tick (via speed_factor) but no leftover motion after
                # the user stops, and sign flips become immediate.
                direction = wheel_direction(touch)
                if direction is not None:
                    self._scroll_z_pending = (direction * speed_factor, coarse)

                # Reset the debounce trigger -- fires 50ms after last scroll event
                self._scroll_z_trigger()

            else:
                # Digital zoom control
                direction = wheel_direction(touch)
                if direction == 1 and self.scale < 100:
                    self.scale = self.scale * 1.1
                elif direction == -1 and self.scale > 1:
                    self.scale = max(1, self.scale * 0.8)
        # If some other kind of "touch": Fall back on Scatter's behavior
        else:
            # A touch on a side panel is not ours: decline it and let the
            # normal walk deliver it. Dispatching into the panel from here
            # delivered it a SECOND time -- the tree reaches those panels
            # before it reaches this widget, so the panel had already had
            # the touch, and every handler beneath it ran twice for one
            # click. On the stage map that meant two identical absolute
            # moves, the second issued while the first was still settling,
            # so any position read in that window was taken in flight.
            for w in ZOOM_BLOCKERS:
                lx, ly = w.to_widget(x, y)
                if w.collide_point(lx, ly):
                    return
            super().on_touch_down(touch)

    def _flush_scroll_z(self, dt):
        """Debounced scroll-to-focus: send the last tick's Z move."""
        from ui.ui_helpers import jog

        pending = self._scroll_z_pending
        self._scroll_z_pending = None
        if pending is None:
            return
        factor, coarse = pending
        jog('Z', factor, coarse)

    def _on_cursor_leave(self, window):
        """The pointer left the window, so it is over no image."""
        self._mouse_over_image = False

    def _on_mouse_pos(self, window, pos):
        """Convert window mouse position to image pixel coordinates."""
        scope_display = self.ids.get('scope_display_id')
        if scope_display is None or scope_display.texture is None:
            self._mouse_over_image = False
            return

        # Convert window coords to ShaderViewer (Scatter) local coords
        local_x, local_y = self.to_local(*pos)

        # Get the ScopeDisplay's rendered image bounds within the widget
        norm_w, norm_h = scope_display.norm_image_size
        # The cursor as fractions of the shown image, and the hit test on
        # those same numbers, so a point the test passes is one the API's
        # conversion takes (fractions from 0 to 1). Kivy's y is bottom-up and
        # the frame's row 0 is its top, so y is turned here, once.
        x_fraction = (local_x - (scope_display.center_x - norm_w / 2)) / norm_w
        y_fraction = 1.0 - (local_y - (scope_display.center_y - norm_h / 2)) / norm_h

        if 0.0 <= x_fraction <= 1.0 and 0.0 <= y_fraction <= 1.0:
            # Full-resolution sensor frame, not the downscaled preview texture,
            # so the reported pixel coordinate is in sensor pixels.
            frame_w, frame_h = scope_display.full_resolution_frame_size()
            self._mouse_pixel_x = int(x_fraction * frame_w)
            self._mouse_pixel_y = int(y_fraction * frame_h)
            self._mouse_pixel_x = max(0, min(self._mouse_pixel_x, frame_w - 1))
            self._mouse_pixel_y = max(0, min(self._mouse_pixel_y, frame_h - 1))
            self._mouse_fraction = (x_fraction, y_fraction)
            self._mouse_over_image = True
        else:
            self._mouse_over_image = False

    def _update_status_bar(self, dt):
        """Periodic status update (10 Hz): the status line, the one writer of ``status_text``.

        It composes 'Camera: X fps[, Z MB/s] | Display: Y fps
        [ | Pixel: (px, py) [ | Plate: (sx, sy) mm ] ]', then what the session
        is doing (``ScopeSession.live_work``), each piece as ``work_item_text``
        words it, then the held image the display names. The window's title
        is the product name and version, set once at startup, and nothing
        here writes it.
        """
        ctx = _app_ctx.ctx
        if ctx is None:
            return

        scope_display = self.ids.get('scope_display_id')
        if scope_display:
            delivered = ctx.scope.imaging.delivered_rate
            status = frame_rate_title(
                delivered.frame_rate_fps,
                scope_display.display_fps(),
                bytes_per_s=delivered.bytes_per_s if ctx.session.engineering_mode else None,
            )

            # Cursor XY readouts -- pixel + plate coords when mouse
            # hovers the live view. Restored after d423d3c's
            # single-owner pattern dropped them. (#638)
            pixel = plate = None
            if self._mouse_over_image:
                pixel = (self._mouse_pixel_x, self._mouse_pixel_y)
                # Anything that fails beyond the refusals the read answers
                # is a fault, and is not hidden here.
                plate = ctx.lumaview.scope.runtime_state.frame_point_plate(
                    *self._mouse_fraction
                ).location
            work = ctx.session.live_work.work
            hold = ctx.scope_display_thread.named_hold
            doing = work_title(work, hold=hold)
            self.status_text = status + cursor_title(pixel, plate) + doing
            # Named once per change of what is being done, not per tick of
            # its figures.
            gui_logger.display(
                'STATUS_WORK',
                doing.removeprefix(' | ') or None,
                stage=work_stage(work, hold=hold),
            )

    # The colour a live mono frame is shown in, the colour of what is drawn
    # now (None: a live mono frame, so the live colour) and the colour the
    # canvas was last given.
    _live_color: Color = GRAY
    _drawn_color: Color | None = None
    _shown_color: Color | None = None

    def set_live_color(self, color: Color):
        """Show live mono frames in ``color``: at once while one is on
        screen; a held frame or an RGB image keeps its own until the next
        live frame is drawn."""
        self._live_color = color
        self._show_what_is_drawn()

    def show_drawn(self, colorfmt: str, held_channel: str | None = None):
        """Show the view in the color of what was just drawn into the display.

        A texture whose pixels carry their color (``'rgb'``, ``'bgr'``: the
        bullseye, a derived image, a composite) is shown untinted; a held
        mono frame in its own channel's shown color, so a run's frame is
        not drawn in the step that followed it; a live mono frame in the
        live color.

        Args:
            colorfmt: The drawn texture's format.
            held_channel: The channel a held mono frame was taken for; None
                for a live frame.
        """
        if colorfmt in ('rgb', 'bgr'):
            self._drawn_color = GRAY
        elif held_channel is not None:
            self._drawn_color = _app_ctx.ctx.image_settings.channel_control_lookup(
                channel=held_channel
            ).shown_color()
        else:
            self._drawn_color = None
        self._show_what_is_drawn()

    def _show_what_is_drawn(self):
        color = self._live_color if self._drawn_color is None else self._drawn_color
        if color != self._shown_color:
            self._shown_color = color
            self._show_in(color)

    def _show_in(self, color: Color):
        """Show the view in ``color``: each plane's white point is the view's
        white times the color's weight on that plane (``GRAY`` shows mono)."""
        c = self.canvas
        c['time'] = Clock.get_boottime()
        c['resolution'] = list(map(float, self.size))
        c['black_point'] = (self.black,) * 4
        c['gamma'] = 2.2
        c['white_point'] = (*(self.white * weight for weight in color), 1.0)
        # Every writer of the view's colour comes through here.
        gui_logger.display('VIEW_FALSE_COLOR', format_display_color(color))

    def on_fs(self, instance, value):
        self.canvas.shader.fs = value

    def on_vs(self, instance, value):
        self.canvas.shader.vs = value


Factory.register('ShaderViewer', cls=ShaderViewer)
