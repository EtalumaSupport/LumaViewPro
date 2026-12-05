# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Qt window: the bring-up view, then the live image with its tool docks and status line.

The window owns layout only. Bring-up, the startup motion and the close are
the host's (``qt.host``); the window asks the host to close when a person
closes it, and is fitted over the session once bring-up hands it over.

The status line is the Kivy viewer's, read at 10 Hz: the camera's delivered
rate, the display's drawn rate, the cursor's sensor pixel and plate
position, then what the session is doing. The control banner lies over the
image's top centre while a client holds the scope (``qt.control_banner``).
The window has no menu bar, as Kivy's has none: the support report, the logs
zip and Advanced Settings are the Settings panel's buttons.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QDockWidget,
    QGridLayout,
    QPushButton,
    QFrame,
    QLabel,
    QMainWindow,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger
from _lumascope.modules.coord_transformations import PlateLocation

from qt.control_banner import ControlBanner
from qt.dispatch import QtScheduler
from qt.live_view import LiveView
from qt.objective_question import ObjectiveAsker
from qt.panels import Dock, Panel, PanelContext
from qt.panels.registry import PANELS

if TYPE_CHECKING:
    from _lumascope.modules.live_work import WorkItem
    from _lumascope.modules.scope_session import ScopeSession

logger = logging.getLogger('LVP.qt.main_window')

STATUS_TICK_S = 0.1
# The window opens at this share of the screen it opens on, centred: on a
# 14-inch laptop that is nearly the whole screen, on a 27-inch display a
# window large enough for the live image without filling the desk.
OPENING_SHARE = 0.9
# The size below which the window does not shrink on opening, and the size
# it never grows past on a very large display.
OPENING_MIN = (1024, 640)
OPENING_MAX = (2400, 1500)
RIGHT_DOCK_WIDTH = 480
# The tool tabs' titles are buttons in rows of this many, so every title is
# shown whole, as the Kivy window's accordion shows every section's title.
TOOL_TABS_PER_ROW = 4
# The tab in front is marked in the system's highlight colour, as a tab is.
TOOL_TAB_STYLE = (
    'QPushButton { padding: 4px 6px; border: 1px solid palette(mid); border-radius: 4px;'
    ' background: palette(button); }'
    'QPushButton:checked { background: palette(highlight); color: palette(highlighted-text);'
    ' border-color: palette(highlight); }'
)
RIGHT_DOCK_MIN_WIDTH = 360
CAMERA_FOLLOW_TICK_S = 1.0


def work_item_text(item: WorkItem) -> str:
    """One piece of the session's live work as the status line says it, figures unpadded."""
    if item.elapsed_s is not None:
        elapsed = f'{item.elapsed_s:.1f}'
        if item.total_s is not None:
            return f'{item.name} ({elapsed}s of {item.total_s:.0f}s)'
        return f'{item.name} ({elapsed}s)'
    if item.progress_pct is not None:
        return f'{item.name} ({item.progress_pct:.0f}%)'
    if item.left is not None:
        return f'{item.name} ({item.left} left)'
    return item.name


class BringUpView(QWidget):
    """What the window shows while the scope comes up: the step bring-up is on, and its share done."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addStretch(1)
        heading = QLabel('LumaViewPro')
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = heading.font()
        font.setPointSize(font.pointSize() * 2)
        heading.setFont(font)
        self._step = QLabel('Starting')
        self._step.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setMaximumWidth(480)
        layout.addWidget(heading)
        layout.addWidget(self._step)
        layout.addWidget(self._bar, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)

    @property
    def step(self) -> str:
        return self._step.text()

    def show_step(self, percent: float, step: str | None) -> None:
        self._bar.setValue(int(percent))
        if step:
            self._step.setText(step)


class MainWindow(QMainWindow):
    """The one window. ``fit`` puts the control surface over the session; ``closeEvent`` asks the host."""

    def __init__(self, title: str, request_close: Callable[[], None]) -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.setMinimumSize(1024, 600)
        self._place_on_screen()
        self._request_close = request_close
        self._closing_allowed = False
        self.bring_up_view = BringUpView()
        self._stack = QStackedWidget()
        self._stack.addWidget(self.bring_up_view)
        self.setCentralWidget(self._stack)
        self.scheduler = QtScheduler()
        self.live_view: LiveView | None = None
        self.panels: list[Panel] = []
        self.objective: ObjectiveAsker | None = None
        self.control_banner: ControlBanner | None = None
        self._session: ScopeSession | None = None
        self._ticks: list[object] = []
        self._pixel: tuple[int, int] | None = None
        self._status = QLabel()
        self.statusBar().addWidget(self._status, 1)
        self._last_work: str | None = None
        self._tabs: dict[Dock, QTabWidget] = {}

    def _place_on_screen(self) -> None:
        """Open at ``OPENING_SHARE`` of the screen's free area, within the bounds, centred on it."""
        available = QGuiApplication.primaryScreen().availableGeometry()
        width = min(
            available.width(),
            max(OPENING_MIN[0], min(OPENING_MAX[0], int(available.width() * OPENING_SHARE))),
        )
        height = min(
            available.height(),
            max(OPENING_MIN[1], min(OPENING_MAX[1], int(available.height() * OPENING_SHARE))),
        )
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + (available.height() - height) // 2,
        )

    # ---- fitting over the session ----

    def fit(self, session: ScopeSession) -> None:
        """Build the live view and every registered panel over ``session``; on the UI thread, once."""
        self._session = session
        live_view = LiveView(session)
        self.live_view = live_view
        self._stack.addWidget(live_view)
        self._stack.setCurrentWidget(live_view)
        live_view.cursorPixelChanged.connect(self._cursor_moved)
        live_view.start()

        # Over the image's top centre, as Kivy's banner is.
        self.control_banner = ControlBanner(session, self._stack)
        self.objective = ObjectiveAsker(session, self)
        context = PanelContext(
            session=session,
            live_view=live_view,
            scheduler=self.scheduler,
            objective=self.objective,
        )
        built = []
        for index, line in enumerate(PANELS):
            module_name, _, class_name = line.partition(':')
            panel_class = getattr(importlib.import_module(module_name), class_name)
            built.append((panel_class.dock, panel_class.order, index, panel_class(context)))
        built.sort(key=lambda entry: (entry[1], entry[2]))
        self.panels = [panel for _dock, _order, _index, panel in built]
        self._dock_panels([(dock, panel) for dock, _order, _index, panel in built])

        self._ticks.append(self.scheduler.schedule_interval(self._draw_status, STATUS_TICK_S))
        self._ticks.append(
            self.scheduler.schedule_interval(live_view.follow_camera, CAMERA_FOLLOW_TICK_S)
        )
        logger.info(f'[LVP Qt    ] window fitted with {len(self.panels)} panel(s)')

    def _dock_panels(self, panels: list[tuple[Dock, Panel]]) -> None:
        # The Kivy layout: the live image in the centre, the tool tabs down
        # the right, the camera row under the image. The tool tabs' titles
        # are rows of buttons (``_with_title_rows``), every title in view; a
        # dock of one panel shows no titles; the row under the image has no
        # title bar, and both docks open at their own size, the image taking
        # the rest. The tool tabs run the window's full height, and the row
        # under the image is as wide as the image: on a laptop's screen the
        # tool tabs need the height more than the camera row needs the width.
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.setCorner(Qt.Corner.TopRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        tabs = {Dock.RIGHT: QTabWidget(), Dock.BOTTOM: QTabWidget()}
        self._tabs = tabs
        for tab_widget in tabs.values():
            tab_widget.setUsesScrollButtons(True)
            tab_widget.setElideMode(Qt.TextElideMode.ElideNone)
            tab_widget.setTabBarAutoHide(True)
            tab_widget.setDocumentMode(True)
        bottom_height = 0
        for dock, panel in panels:
            scroller = QScrollArea()
            scroller.setWidgetResizable(True)
            scroller.setFrameShape(QFrame.Shape.NoFrame)
            scroller.setWidget(panel)
            tabs[dock].addTab(scroller, panel.title)
            if dock == Dock.BOTTOM:
                bottom_height = max(bottom_height, panel.sizeHint().height())
        for dock, area, name in (
            (Dock.RIGHT, Qt.DockWidgetArea.RightDockWidgetArea, 'Tools'),
            (Dock.BOTTOM, Qt.DockWidgetArea.BottomDockWidgetArea, 'Panels'),
        ):
            if tabs[dock].count() == 0:
                continue
            holder = QDockWidget(name, self)
            holder.setObjectName(f'dock_{dock.value}')
            holder.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
            titled = dock == Dock.RIGHT and tabs[dock].count() > 1
            holder.setWidget(self._with_title_rows(tabs[dock]) if titled else tabs[dock])
            tabs[dock].currentChanged.connect(
                lambda i, t=tabs[dock], n=name: gui_logger.select(f'TAB_{n.upper()}', t.tabText(i))
            )
            self.addDockWidget(area, holder)
            if dock == Dock.RIGHT:
                holder.setMinimumWidth(RIGHT_DOCK_MIN_WIDTH)
                self.resizeDocks([holder], [RIGHT_DOCK_WIDTH], Qt.Orientation.Horizontal)
            else:
                holder.setTitleBarWidget(QWidget())
                if tabs[dock].count() > 1:
                    bottom_height += tabs[dock].tabBar().sizeHint().height()
                self.resizeDocks([holder], [bottom_height], Qt.Orientation.Vertical)

    @staticmethod
    def _with_title_rows(tab_widget: QTabWidget) -> QWidget:
        """``tab_widget`` under rows of title buttons in place of its tab bar, so no title scrolls out of sight.

        The buttons only choose the tab; the tab widget stays the one record
        of which panel is in front, and its ``currentChanged`` checks the
        button.
        """
        tab_widget.tabBar().hide()
        titles = QWidget()
        titles.setStyleSheet(TOOL_TAB_STYLE)
        grid = QGridLayout(titles)
        grid.setContentsMargins(4, 4, 4, 2)
        grid.setSpacing(2)
        group = QButtonGroup(titles)
        group.setExclusive(True)
        for index in range(tab_widget.count()):
            button = QPushButton(tab_widget.tabText(index))
            button.setCheckable(True)
            group.addButton(button, index)
            grid.addWidget(button, index // TOOL_TABS_PER_ROW, index % TOOL_TABS_PER_ROW)
        group.idClicked.connect(tab_widget.setCurrentIndex)
        tab_widget.currentChanged.connect(lambda index: group.button(index).setChecked(True))
        group.button(tab_widget.currentIndex()).setChecked(True)
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(titles)
        column.addWidget(tab_widget, 1)
        return holder

    def select_panel(self, title: str) -> bool:
        """Bring the tab titled ``title`` to the front of its dock; False when no panel has that title."""
        for tabs in self._tabs.values():
            for index in range(tabs.count()):
                if tabs.tabText(index) == title:
                    tabs.setCurrentIndex(index)
                    return True
        return False

    def panels_started(self) -> None:
        """Tell every panel the startup motion has ended."""
        for panel in self.panels:
            panel.started()

    def start_questions_settled(self) -> None:
        """Tell every panel the start's questions (the settings file, the objective) are settled; once."""
        for panel in self.panels:
            panel.start_questions_settled()

    def release(self) -> None:
        """Stop every panel, tick and listener; before the session's shutdown, on the UI thread."""
        for handle in self._ticks:
            self.scheduler.unschedule(handle)
        self._ticks.clear()
        if self.control_banner is not None:
            self.control_banner.release()
        if self.objective is not None:
            self.objective.release()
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
        text = f'Camera: {delivered.frame_rate_fps:.1f} fps | Display: {stats.display_fps:.1f} fps'
        if stats.arrival_to_swap_ms is not None:
            text += f' | Latency: {stats.arrival_to_swap_ms[0]:.1f} ms'
        if not live_view.listening:
            text += ' | No camera'
        fraction = live_view.cursor_fraction
        if self._pixel is not None and fraction is not None:
            text += f' | Pixel: ({self._pixel[0]}, {self._pixel[1]})'
            plate = session.scope.runtime_state.frame_point_plate(*fraction)
            if isinstance(plate, PlateLocation):
                sx, sy = (round(v, 2) + 0.0 for v in (plate.x_mm, plate.y_mm))
                text += f' | Plate: ({sx:.2f}, {sy:.2f}) mm'
        work = ' | '.join(work_item_text(item) for item in session.live_work.work)
        if work:
            text += f' | {work}'
        self._status.setText(text)
        if work != self._last_work:
            self._last_work = work
            gui_logger.display('STATUS_WORK', work or None)

    # ---- closing ----

    def allow_close(self) -> None:
        """Let the next close event close the window: the host's close has finished."""
        self._closing_allowed = True

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._closing_allowed:
            event.accept()
            return
        event.ignore()
        gui_logger.window_event('close-requested', 'window')
        self._request_close()
