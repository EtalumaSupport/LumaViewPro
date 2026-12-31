# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window: the bring-up view, then the live image with its tool docks and status line.

The window owns layout only. Bring-up, the startup motion and the close are
the host's (``qt.host``); the window asks the host to close when a person
closes it, and is fitted over the session once bring-up hands it over.

The status line is the Kivy viewer's, read at 10 Hz: the camera's delivered
rate, the display's drawn rate, the cursor's sensor pixel and plate
position, then what the session is doing. What it says of a still is said over
the image too (``qt.capture_caption``). The control banner lies over the
image's top center while a client holds the scope (``qt.control_banner``).
The window has no menu bar, as Kivy's has none: the support report, the logs
zip and Advanced Settings are the Settings panel's buttons. On macOS the
Settings panel puts Settings... and About into the application menu.
"""

from __future__ import annotations

import ctypes
import importlib
import logging
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QIcon, QPaintEvent, QPixmap, QResizeEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lib.build_files import build_file
from _lumascope.modules import gui_logger, live_work
from _lumascope.modules.coord_transformations import PlateLocation
from _lumascope.modules.scope_parts import Board

from qt.calibration_steps import CalibrationSteps
from qt.capture_caption import CaptureCaption
from qt.control_banner import ControlBanner
from qt.control_names import name_control
from qt.homing_banner import HomingBanner
from qt.dialog_records import DialogRecords
from qt.dispatch import QtScheduler
from qt import modality
from qt.live_view import LiveView
from qt.notice_strip import NoticeStrip
from qt.logged_sections import LoggedSections
from qt.objective_question import ObjectiveAsker
from qt.panels import Panel, PanelContext, Place, Section
from qt.panels.motion_stage_map import StageMap
from qt.panels.registry import PANELS
from qt.plugin_panels import PluginPanels
from qt.style import KIVY_LAYOUT_PX, kivy_padded
from qt.tooltips import TooltipGate
from qt.window_records import WindowRecords

if TYPE_CHECKING:
    from _lumascope.modules.live_work import WorkItem
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside
    from qt.panels.protocol import ProtocolPanel

logger = logging.getLogger('LVP.qt.main_window')

STATUS_TICK_S = 0.1
# Each side panel's width, its fold tab included: Kivy's ``settings_width``
# (dp(300)). The tab is four fifths of Kivy's ``tab_width`` (dp(30) by
# dp(120)), its arrow drawn at the same share; the 6 px it gives back are the
# page's, room a scroll bar that stands beside it takes.
SIDE_PANEL_WIDTH = 300
FOLD_TAB_SIZE = QSize(24, 96)
CAMERA_FOLLOW_TICK_S = 1.0


def work_title(work: tuple[WorkItem, ...], hold: tuple[str, float] | None) -> str:
    """What the session is doing, then the named hold with its seconds counting down; empty for nothing."""
    pieces = [item.text for item in work]
    if hold is not None:
        pieces.append(_hold_words(hold))
    return ' | '.join(pieces)


def _hold_words(hold: tuple[str, float]) -> str:
    """A named hold as the window says it, with its seconds left."""
    label, left_s = hold
    return f'Showing {label} ({left_s:.1f}s)'


def capture_caption(
    work: tuple[WorkItem, ...], hold: tuple[str, float] | None
) -> tuple[str, tuple[int, int] | None] | None:
    """The caption's one line, in the status line's words, and its bar (a sum's frames taken, of how many); None for no caption.

    A sum being taken comes first: an earlier still may be held meanwhile. A
    hold comes before a still that is only being saved, because its picture
    is on the screen while the still's marked copy is written.
    """
    still = next((item for item in work if item.kind == live_work.WorkKind.STILL), None)
    if still is not None and still.total_count is not None:
        return still.text, (still.total_count - (still.left or 0), still.total_count)
    if hold is not None:
        return _hold_words(hold), None
    return None if still is None else (still.text, None)


def work_stage(work: tuple[WorkItem, ...], hold: tuple[str, float] | None) -> str | None:
    """What ``work_title`` says without its figures, so its record names each change once."""
    names = [item.name for item in work]
    if hold is not None:
        names.append(f'Showing {hold[0]}')
    return ' | '.join(names) or None


# SetWindowPos's two places, and its flags for a window neither moved, sized nor activated.
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_IN_PLACE = 0x1 | 0x2 | 0x10

# Bring-up's panel in the middle of the window, Kivy's: the splash, the bar and the step.
BRING_UP_PANEL_WIDTH = 540
BRING_UP_LOGO_HEIGHT = 135
BRING_UP_BAR_HEIGHT = 8
BRING_UP_STEP_HEIGHT = 32
BRING_UP_SPACING = 12


class BringUpView(QWidget):
    """What the window shows while the scope comes up: the splash over a progress bar and the step, as Kivy's."""

    def __init__(self) -> None:
        super().__init__()
        panel = QWidget()
        panel.setFixedWidth(BRING_UP_PANEL_WIDTH)
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(BRING_UP_SPACING)
        splash = QLabel()
        splash.setAlignment(Qt.AlignmentFlag.AlignCenter)
        splash.setFixedHeight(BRING_UP_LOGO_HEIGHT)
        # Scaled at the screen's pixel ratio, so the logo is sharp on a high-density display.
        ratio = self.devicePixelRatioF()
        logo = QPixmap(build_file('data/icons/etaluma_splash.png')).scaled(
            round(BRING_UP_PANEL_WIDTH * ratio),
            round(BRING_UP_LOGO_HEIGHT * ratio),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        logo.setDevicePixelRatio(ratio)
        splash.setPixmap(logo)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(BRING_UP_BAR_HEIGHT)
        # Shown as written: its words come from outside the window and may hold < or &.
        self._step = QLabel('Starting LumaViewPro')
        self._step.setTextFormat(Qt.TextFormat.PlainText)
        self._step.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._step.setFixedHeight(BRING_UP_STEP_HEIGHT)
        column.addWidget(splash)
        column.addWidget(self._bar)
        column.addWidget(self._step)
        layout = QVBoxLayout(self)
        layout.addStretch(1)
        layout.addWidget(panel, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)

    @property
    def step(self) -> str:
        return self._step.text()

    def show_step(self, percent: float, step: str | None) -> None:
        self._bar.setValue(int(percent))
        if step:
            self._step.setText(step)


def _scrolled(widget: QWidget) -> QScrollArea:
    """``widget`` in a frameless scroll area, so a section taller than its room scrolls, as Kivy's do."""
    scroller = QScrollArea()
    scroller.setWidgetResizable(True)
    scroller.setFrameShape(QFrame.Shape.NoFrame)
    scroller.setWidget(widget)
    return scroller


def _section_page(section: Section) -> QWidget:
    """A left section's page: its widget padded and scrolled, and its footer, if any, in view under it.

    Every left section is padded here, once, as each Kivy left section
    states ``padding: '5dp'``; a section never pads itself, so none can go without it.
    """
    padded = QWidget()
    kivy_padded(QVBoxLayout(padded)).addWidget(section.widget)
    if section.footer is None:
        return _scrolled(padded)
    page = QWidget()
    column = QVBoxLayout(page)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(0)
    column.addWidget(_scrolled(padded), 1)
    column.addWidget(section.footer)
    return page


class SidePanel(QWidget):
    """A panel over one side of the image with its fold tab, as Kivy's ``MotionSettings`` and ``ImageSettings``.

    Open at start. A press of the tab folds the panel off the image's edge,
    leaving only the tab, or brings it back, recorded under the Kivy
    panel's own name; the canvas places it (``place``).
    """

    def __init__(self, side: Place, body: QWidget, log_name: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.side = side
        self._log_name = log_name
        self.is_open = True
        # Kivy's arrows: the one pointing the way a press moves the panel.
        if side == Place.LEFT:
            self._icons = {True: 'left_arrow_right_arc.png', False: 'right_arrow_right_arc.png'}
        else:
            self._icons = {True: 'right_arrow_left_arc.png', False: 'left_arrow_left_arc.png'}
        name_control(self, log_name)
        self.tab = name_control(QToolButton(), f'{log_name}_TAB')
        self.tab.setFixedSize(FOLD_TAB_SIZE)
        self.tab.setIconSize(QSize(FOLD_TAB_SIZE.width(), FOLD_TAB_SIZE.height() // 2))
        self.tab.setAutoRaise(True)
        self.tab.clicked.connect(self._tab_pressed)
        tab_column = QVBoxLayout()
        tab_column.setContentsMargins(0, 0, 0, 0)
        tab_column.addStretch(1)
        tab_column.addWidget(self.tab)
        tab_column.addStretch(1)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        if side == Place.LEFT:
            row.addWidget(body, 1)
            row.addLayout(tab_column)
        else:
            row.addLayout(tab_column)
            row.addWidget(body, 1)
        self._draw_tab()

    def _tab_pressed(self) -> None:
        self.is_open = not self.is_open
        gui_logger.toggle(self._log_name, self.is_open)
        self._draw_tab()
        self.parentWidget().place_overlays()

    def open(self) -> None:
        """Unfold, as the app opens it: unrecorded, and nothing when it is open already."""
        if self.is_open:
            return
        self.is_open = True
        self._draw_tab()
        self.parentWidget().place_overlays()

    def _draw_tab(self) -> None:
        self.tab.setIcon(QIcon(build_file(f'data/icons/{self._icons[self.is_open]}')))

    def place(self, width: int, height: int) -> None:
        """Over the canvas's ``side`` edge, its full height; folded, only its tab in view."""
        hidden = 0 if self.is_open else SIDE_PANEL_WIDTH - FOLD_TAB_SIZE.width()
        if self.side == Place.LEFT:
            x = -hidden
        else:
            x = width - SIDE_PANEL_WIDTH + hidden
        self.setGeometry(x, 0, SIDE_PANEL_WIDTH, height)


# What moves the bottom edge of a banner or the calibration steps, which the notice strip starts under.
_BANNER_PLACED = frozenset(
    {QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.Resize, QEvent.Type.Move}
)


class Canvas(QWidget):
    """The window's client area: the image filling it, and what Kivy draws over the image.

    The side panels over its edges, the camera row over its bottom center,
    the notice strip across its top between the panels (``qt.notice_strip``),
    the capture caption above the camera row (``qt.capture_caption``), the
    LS720's calibration steps across the top between the panels
    (``qt.calibration_steps``) and the banners (control, homing), in that
    order, each drawn over the ones before it; over them all, the layer the
    boxes that hold the window are drawn in (``qt.box_layer``). The strip
    starts under the calibration steps and a banner over the image's top
    edge, so none of them hides it.
    """

    def __init__(self, stack: QStackedWidget) -> None:
        super().__init__()
        self._stack = stack
        stack.setParent(self)
        self.side_panels: list[SidePanel] = []
        self.camera_row: QWidget | None = None
        self.capture_caption = CaptureCaption(self)
        self.banners: list[QWidget] = []
        self.notice_strip = NoticeStrip(self)
        self.calibration_steps: CalibrationSteps | None = None
        self.box_layer = modality.box_layer(self)

    def add_banners(self, *banners: QWidget) -> None:
        """Put ``banners`` over the image, in the overlays' order, the strip kept under the one over its top."""
        for banner in banners:
            self.banners.append(banner)
            banner.installEventFilter(self)
        self.order_overlays()

    def add_calibration_steps(self, steps: CalibrationSteps) -> None:
        """Put ``steps`` across the image's top between the side panels, the strip kept under them."""
        self.calibration_steps = steps
        steps.installEventFilter(self)
        self.order_overlays()

    def order_overlays(self) -> None:
        """Stack the overlays in their one order, the box layer last; the one routine that orders them."""
        overlays = (
            *self.side_panels,
            self.camera_row,
            self.notice_strip,
            self.capture_caption,
            self.calibration_steps,
            *self.banners,
            self.box_layer,
        )
        for overlay in overlays:
            if overlay is not None:
                overlay.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        # A banner or the calibration steps shown, hidden or resized moves the strip's top.
        if event.type() in _BANNER_PLACED and (
            watched in self.banners or watched is self.calibration_steps
        ):
            self._place_across_the_top()
        return False

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.place_overlays()

    def place_overlays(self) -> None:
        width, height = self.width(), self.height()
        self._stack.setGeometry(0, 0, width, height)
        for panel in self.side_panels:
            panel.place(width, height)
        if self.camera_row is not None:
            hint = self.camera_row.sizeHint()
            row_width = min(hint.width(), width)
            self.camera_row.setGeometry(
                (width - row_width) // 2, height - hint.height(), row_width, hint.height()
            )
            # Above the row's place whether its buttons show or not, so it never moves.
            caption = self.capture_caption
            caption.move(
                (width - caption.width()) // 2,
                height - hint.height() - caption.height() - KIVY_LAYOUT_PX,
            )
        self._place_across_the_top()

    def _place_across_the_top(self) -> None:
        """The calibration steps, then the notice strip under them and any banner, between the side panels as they stand."""
        left = max((p.x() + p.width() for p in self.side_panels if p.side == Place.LEFT), default=0)
        right = min(
            (p.x() for p in self.side_panels if p.side == Place.RIGHT), default=self.width()
        )
        x, width = left + KIVY_LAYOUT_PX, right - left - 2 * KIVY_LAYOUT_PX
        above = [b for b in self.banners if b.y() == 0]
        if self.calibration_steps is not None:
            self.calibration_steps.place(x, KIVY_LAYOUT_PX, width)
            above.append(self.calibration_steps)
        top = max((w.y() + w.height() for w in above if w.isVisible()), default=0)
        self.notice_strip.place(x, top + KIVY_LAYOUT_PX, width)


class LeftSections(LoggedSections):
    """The left panel's accordion: Kivy's sections in Kivy's order, recorded as ``SETTINGS_SECTION``.

    The window's one plate map goes into the open section's holder, and off
    screen when it has none, as Kivy's ``accordion_collapse`` moves its one
    stage widget.
    """

    def __init__(self, sections: list[Section], stage_map: StageMap) -> None:
        self._stage_map = stage_map
        super().__init__('SETTINGS_SECTION', sections, page=_section_page)
        self._place_map()

    def opened(self, index: int) -> None:
        self._place_map()

    def _place_map(self) -> None:
        index = self.currentIndex()
        holder = self._sections[index].map_holder if index >= 0 else None
        if holder is None:
            self._stage_map.hide()
            self._stage_map.setParent(self)
            return
        holder.layout().addWidget(self._stage_map)
        self._stage_map.show()


def _over_every_program(window: QWidget) -> None:
    """Put ``window`` in front of every other program's on Windows, once, and ask for the keyboard.

    A start takes seconds, and Windows opens a window behind the program a
    person clicked meanwhile, refusing a raise from a program that is not
    the active one. It lets any program make its window topmost, so the
    window is made that and then not, which leaves it in front and free to
    be covered. The keyboard is Windows' to give: refused, the window's
    taskbar button flashes.
    """
    set_window_pos = ctypes.WinDLL('user32').SetWindowPos
    set_window_pos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *[ctypes.c_int] * 4, ctypes.c_uint]
    for place in (_HWND_TOPMOST, _HWND_NOTOPMOST):
        set_window_pos(int(window.winId()), place, 0, 0, 0, 0, _SWP_IN_PLACE)
    window.activateWindow()


class MainWindow(QMainWindow):
    """The one window. ``fit`` builds the control surface over the session, ``show_tools`` shows it; ``closeEvent`` asks the host."""

    def __init__(self, title: str, request_close: Callable[[], None]) -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.setMinimumSize(1024, 600)
        self._request_close = request_close
        self._closing_allowed = False
        # Opened, and nothing drawn in it yet (``open``).
        self._unseen = False
        # Every dialog over the window is recorded as it opens, from here on.
        DialogRecords(self)
        self._window_records = WindowRecords(self)
        self.bring_up_view = BringUpView()
        self._stack = QStackedWidget()
        self._stack.addWidget(self.bring_up_view)
        self._canvas = Canvas(self._stack)
        self.setCentralWidget(self._canvas)
        self._left: LeftSections | None = None
        self.scheduler = QtScheduler()
        self.live_view: LiveView | None = None
        self.panels: list[Panel] = []
        self.objective: ObjectiveAsker | None = None
        self.control_banner: ControlBanner | None = None
        self.homing_banner: HomingBanner | None = None
        self.calibration_steps: CalibrationSteps | None = None
        self.plugin_panels: PluginPanels | None = None
        self._tooltips: TooltipGate | None = None
        self._session: ScopeSession | None = None
        self._ticks: list[object] = []
        self._pixel: tuple[int, int] | None = None
        # Shown as written: its words come from outside the window and may hold < or &.
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self.statusBar().addWidget(self._status, 1)
        # Never shown. Qt chooses a window's surface by the widgets it holds
        # when the window is made: without an OpenGL widget here, the live
        # view's arrival makes Qt close the system's window and open another,
        # blank white on Windows until the panels are built.
        QOpenGLWidget(self).hide()

    # ---- opening ----

    def open(self) -> None:
        """Show the window maximized, as Kivy's opens, in front, unseen until its first picture is drawn.

        Windows shows a new window blank white until the program draws in it.
        The first picture is drawn when the system has put the window on the
        screen, which may be several turns of the event loop from here, and
        a repaint asked for before then draws nothing.
        """
        self.setWindowOpacity(0.0)
        self._unseen = True
        self.showMaximized()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._unseen:
            self._unseen = False
            # In a turn of its own: this picture reaches the screen after this returns.
            QTimer.singleShot(0, self._drawn_then_seen)

    def _drawn_then_seen(self) -> None:
        self.repaint()
        if sys.platform == 'win32':
            _over_every_program(self)
        self.setWindowOpacity(1.0)

    # ---- fitting over the session ----

    def fit(self, session: ScopeSession, rest: ServedBeside) -> Iterator[None]:
        """Build the live view and every registered panel over ``session``, a piece at each ``next``; on the UI thread, once.

        The host asks for each piece in a turn of the event loop of its own,
        so the window draws and answers between them. Nothing built here is
        on the screen until ``show_tools``: a panel reaches others through
        its context, so none may be pressed before all are built. Each piece
        is the window's as soon as it is made, so ``release`` lets go of a
        window built part-way.

        ``rest`` is the host's REST server beside the window, for the panels.
        """
        self._session = session
        self._tooltips = TooltipGate(session)
        live_view = LiveView(session)
        self.live_view = live_view
        self._stack.addWidget(live_view)
        live_view.cursorPixelChanged.connect(self._cursor_moved)
        live_view.start()
        yield

        self.objective = ObjectiveAsker(session, self)
        if session.scope.capabilities.has_xy_calibration:
            self.calibration_steps = CalibrationSteps(session, live_view, self._canvas)
            self._canvas.add_calibration_steps(self.calibration_steps)
        # The map's step markers are the open protocol's, handed over by its panel.
        stage_map = StageMap(session)
        context = PanelContext(
            session=session,
            live_view=live_view,
            scheduler=self.scheduler,
            objective=self.objective,
            calibration_steps=self.calibration_steps,
            stage_map=stage_map,
            open_channel_panel=self._open_channel_panel,
            protocol_editor=self._protocol_editor,
            rest=rest,
        )
        for line in PANELS:
            module_name, _, class_name = line.partition(':')
            panel_class = getattr(importlib.import_module(module_name), class_name)
            self.panels.append(panel_class(context))
            yield
        # A stable sort, so ties keep the registry's order.
        self.panels.sort(key=lambda panel: panel.order)
        # Each registered plugin panel, a left section after the built-in ones.
        self.plugin_panels = PluginPanels(session, self)
        yield
        yield from self._lay_out(stage_map)
        # Over the image's top center, drawn over the panels, as Kivy's banner is.
        self.control_banner = ControlBanner(session, self._canvas)
        # Over the middle of the window while a home holds the scope, as Kivy's.
        self.homing_banner = HomingBanner(session, self._canvas)
        self._canvas.add_banners(self.control_banner, self.homing_banner)

        self._ticks.append(self.scheduler.schedule_interval(self._draw_status, STATUS_TICK_S))
        self._ticks.append(
            self.scheduler.schedule_interval(live_view.follow_camera, CAMERA_FOLLOW_TICK_S)
        )
        logger.info(f'[LVP Qt    ] window fitted with {len(self.panels)} panel(s)')

    def _lay_out(self, stage_map: StageMap) -> Iterator[None]:
        """Kivy's layout, a piece at each ``next``: the image the whole client area, the panels over it, hidden.

        The left panel is an accordion of every left panel's sections in
        ``order`` (Kivy's ``MotionSettings``), then each plugin's panel, as
        Kivy appends a plugin's item to the accordion; the right panel is the one
        right panel (Kivy's ``ImageSettings``); both open, each with its fold
        tab. The camera row lies over the image's bottom center.
        """
        canvas = self._canvas
        self._left = LeftSections([], stage_map)
        canvas.side_panels.append(
            SidePanel(Place.LEFT, self._left, 'MOTION_SETTINGS_PANEL', canvas)
        )
        sections = [
            section
            for panel in self.panels
            if panel.place == Place.LEFT
            for section in panel.sections()
        ]
        for section in (*sections, *self.plugin_panels.sections):
            self._left.add(section)
            yield
        for panel in self.panels:
            if panel.place == Place.RIGHT:
                canvas.side_panels.append(
                    SidePanel(Place.RIGHT, _scrolled(panel), 'IMAGE_SETTINGS_PANEL', canvas)
                )
                yield
            elif panel.place == Place.CAMERA_ROW:
                panel.setParent(canvas)
                canvas.camera_row = panel
        canvas.place_overlays()

    def show_tools(self) -> Iterator[None]:
        """Show what ``fit`` built, a piece at each ``next``: the image, each side panel, the camera row.

        The first showing of each is the slow part of its drawing, so each
        has a turn of its own.
        """
        self._stack.setCurrentWidget(self.live_view)
        self._window_records.follow(self.live_view)
        yield
        for panel in self._canvas.side_panels:
            panel.show()
            yield
        if self._canvas.camera_row is not None:
            self._canvas.camera_row.show()

    def _protocol_editor(self) -> ProtocolPanel:
        """The panels' ``protocol_editor``: the window's one protocol panel."""
        from qt.panels.protocol import ProtocolPanel

        return next(panel for panel in self.panels if isinstance(panel, ProtocolPanel))

    def _open_channel_panel(self) -> None:
        """The panels' ``open_channel_panel``: unfold the right panel, the channel drawers."""
        for panel in self._canvas.side_panels:
            if panel.side == Place.RIGHT:
                panel.open()

    def select_panel(self, title: str) -> bool:
        """Open the left section titled ``title``, or say a right or camera-row panel of that title is shown; False when none is."""
        if self._left is not None and self._left.choose(title):
            return True
        return any(panel.title == title and panel.place != Place.LEFT for panel in self.panels)

    def panels_started(self) -> None:
        """Tell every panel the startup motion has ended."""
        for panel in self.panels:
            panel.started()

    def start_questions_settled(self) -> None:
        """Tell every panel the start's questions (the settings file, the objective) are settled; once."""
        for panel in self.panels:
            panel.start_questions_settled()

    def release(self) -> None:
        """Stop every panel, tick and listener there is, of a window built part-way too; before the session's shutdown, on the UI thread."""
        for handle in self._ticks:
            self.scheduler.unschedule(handle)
        self._ticks.clear()
        if self._tooltips is not None:
            self._tooltips.release()
        if self.control_banner is not None:
            self.control_banner.release()
        if self.homing_banner is not None:
            self.homing_banner.release()
        if self.calibration_steps is not None:
            self.calibration_steps.release()
        if self.objective is not None:
            self.objective.release()
        if self.plugin_panels is not None:
            self.plugin_panels.release()
        for panel in self.panels:
            panel.close_panel()
        if self.live_view is not None:
            self.live_view.stop()

    # ---- the status line ----

    def _cursor_moved(self, x: int, y: int) -> None:
        self._pixel = None if x < 0 else (x, y)

    def _draw_status(self) -> None:
        session = self._session
        live_view = self.live_view
        delivered = session.scope.imaging.delivered_rate
        stats = live_view.stats()
        camera = f'{delivered.frame_rate_fps:.1f} fps'
        if session.engineering_mode:
            # In decimal megabytes, the unit links are rated in.
            camera += f', {delivered.bytes_per_s / 1_000_000:.1f} MB/s'
        text = f'Camera: {camera}'
        if stats.arrival_to_swap_ms is not None:
            text += f' | Latency: {stats.arrival_to_swap_ms[0]:.1f} ms'
        if Board.CAMERA in session.scope.unconnected_parts:
            text += ' | No camera'
        fraction = live_view.cursor_fraction
        if self._pixel is not None and fraction is not None:
            text += f' | Pixel: ({self._pixel[0]}, {self._pixel[1]})'
            plate = session.scope.runtime_state.frame_point_plate(*fraction).location
            if isinstance(plate, PlateLocation):
                sx, sy = (round(v, 2) + 0.0 for v in (plate.x_mm, plate.y_mm))
                text += f' | Plate: ({sx:.2f}, {sy:.2f}) mm'
        work = session.live_work.listed
        hold = live_view.named_hold
        doing = work_title(work, hold)
        if doing:
            text += f' | {doing}'
        self._status.setText(text)
        # Recorded once per change of what is being done, not per tick of its figures.
        gui_logger.display('STATUS_WORK', doing or None, stage=work_stage(work, hold))
        self._canvas.capture_caption.show_line(capture_caption(work, hold))

    # ---- closing ----

    def allow_close(self) -> None:
        """Let the next close event close the window: the host's close has finished."""
        self._closing_allowed = True

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._closing_allowed:
            gui_logger.window_event('close')
            event.accept()
            return
        event.ignore()
        self._request_close()
