# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Object Plotting: graph one column of a cell-count results file against another.

The Kivy window's ``GraphingControls``, opened by Object Analysis's Plot in
a popup over the window: the controls on the left (a results file, the
graph's title, each axis's label and column, the trendline, Save Graph as
PNG), the graph filling the right.

Grayed while a run holds the scope, as Kivy's. The panel holds only the form: the file, the columns, the trendline and
the three labels. The session says which columns and trendlines the form
can take (``graph_options``), draws the figure shown (``draw_graph``) and
saves the PNG (``graph``), so a refusal is the API's, reported by the
request boundary.

A refused trendline leaves none chosen, as Kivy's: the graph is drawn
without it, and a later axis change does not ask for the refused fit again.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger
from _lumascope.modules.graph_analysis import Trendline
from _lumascope.modules.gui_request import run_reported, submit_reported
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.commit_box import CommitBox

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

# The axis pickers' words while no column is chosen, and the labels' first words, as Kivy's.
_NO_X_AXIS = 'X-Axis'
_NO_Y_AXIS = 'Y-Axis'
# The trendline picker's choice of none, as Kivy's.
_NO_TRENDLINE = 'None'


def _bold(widget: QWidget) -> QWidget:
    """``widget`` in bold, as Kivy's ``[b]`` words."""
    font = widget.font()
    font.setBold(True)
    widget.setFont(font)
    return widget


def _rows(*rows: tuple[str, QWidget]) -> list[QWidget]:
    """Kivy's rows: each one's bold words, then its field taking the rest.

    Kivy gives every row's words one width, so the fields line up; here the
    width is the widest words', so none is cut.
    """
    labels = [_bold(QLabel(words)) for words, _field in rows]
    width = max(label.sizeHint().width() for label in labels)
    made = []
    for label, (_words, field) in zip(labels, rows, strict=True):
        label.setFixedWidth(width)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(label, 0)
        layout.addWidget(field, 1)
        made.append(row)
    return made


class _FigureView(QWidget):
    """Shows a matplotlib figure as Kivy's image of it does: scaled down to fit, never up, centered.

    The figure's pixels are the screen's, as Kivy's texture's are: on a
    high-density screen it is drawn at its own pixels, not stretched.
    """

    def __init__(self) -> None:
        super().__init__()
        self._image: QImage | None = None

    @property
    def image(self) -> QImage | None:
        """The figure last shown, drawn at its own size."""
        return self._image

    def show_figure(self, figure: Figure) -> None:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        width, height = canvas.get_width_height()
        # Copied: the image must not outlive the canvas's buffer.
        self._image = QImage(
            bytes(canvas.buffer_rgba()), width, height, QImage.Format.Format_RGBA8888
        ).copy()
        self._image.setDevicePixelRatio(self.devicePixelRatioF())
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._image is None:
            return
        size = self._image.deviceIndependentSize()
        scale = min(1.0, self.width() / size.width(), self.height() / size.height())
        width, height = size.width() * scale, size.height() * scale
        target = QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._image)


class GraphingPanel(QWidget):
    """Kivy's ``GraphingControls``: the graph's form on the left, the session's figure of it on the right."""

    def __init__(self, session: ScopeSession) -> None:
        super().__init__()
        self._session = session
        # The form the session draws and saves from.
        self._results: pathlib.Path | None = None
        self._x_axes: list[str] = []
        self._y_axes: list[str] = []
        self._trendline_kinds: tuple[Trendline, ...] = ()
        self._x: str | None = None
        self._y: str | None = None
        self._trendline: Trendline | None = None
        # What the trendline picker lists, in its order.
        self._trendline_choices: list[Trendline | None] = [None]
        self._x_label = _NO_X_AXIS
        self._y_label = _NO_Y_AXIS
        self._title = ''
        # The session's figure of the form, None until it is drawn again.
        self._figure: Figure | None = None

        load = _bold(QPushButton('Load Object-Analysis Data'))
        load.clicked.connect(lambda checked=False: self._load_pressed())

        self._title_box = CommitBox()
        self._title_box.textEdited.connect(self._title_typed)
        self._title_box.committed.connect(lambda text: gui_logger.text_input('GRAPH_TITLE', text))

        self._x_label_box = CommitBox()
        self._x_label_box.textEdited.connect(self._x_label_typed)
        self._x_label_box.committed.connect(
            lambda text: gui_logger.text_input('GRAPH_X_AXIS_LABEL', text)
        )
        self._x_picker = QComboBox()
        self._x_picker.setPlaceholderText(_NO_X_AXIS)
        self._x_picker.activated.connect(self._x_picked)

        self._y_label_box = CommitBox()
        self._y_label_box.textEdited.connect(self._y_label_typed)
        self._y_label_box.committed.connect(
            lambda text: gui_logger.text_input('GRAPH_Y_AXIS_LABEL', text)
        )
        self._y_picker = QComboBox()
        self._y_picker.setPlaceholderText(_NO_Y_AXIS)
        self._y_picker.activated.connect(self._y_picked)

        self._trendline_picker = QComboBox()
        self._trendline_picker.activated.connect(self._trendline_picked)

        save = _bold(QPushButton('Save Graph as PNG'))
        save.clicked.connect(lambda checked=False: self._save_pressed())

        column = QVBoxLayout()
        column.addWidget(load)
        for row in _rows(
            ('Graph Title', self._title_box),
            ('X-Axis Label', self._x_label_box),
            ('X-Axis Data', self._x_picker),
            ('Y-Axis Label', self._y_label_box),
            ('Y-Axis Data', self._y_picker),
            ('Trendline', self._trendline_picker),
        ):
            column.addWidget(row)
        column.addWidget(save)
        column.addStretch(1)
        self._controls = QWidget()
        self._controls.setLayout(column)

        self.view = _FigureView()
        session.add_status_listener(self._status_edge)
        self._show_lock()
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Kivy's split: the controls 0.35 of the width, the graph the rest.
        outer.addWidget(self._controls, 35)
        outer.addWidget(self.view, 65)

    # -- what a person does ------------------------------------------------

    def show_graph(self) -> None:
        """Draw the graph as the form stands: the empty frame until a file and axes are chosen."""
        run_reported(self._draw, self.redraw, 'OPEN_GRAPHING')

    def _load_pressed(self) -> None:
        gui_logger.button('FILE_CHOOSE_OPEN', 'context=load_graphing_data')
        chosen, _filter = QFileDialog.getOpenFileName(
            self,
            'Load Object-Analysis Data',
            str(self._session.setting('live_folder')),
            'CSV (*.csv)',
        )
        if not chosen:
            gui_logger.select('FILE_CHOOSE', 'context=load_graphing_data canceled')
            return
        gui_logger.select('FILE_CHOOSE', f'context=load_graphing_data path={chosen}')
        self.load_source(pathlib.Path(chosen))

    def load_source(self, results: pathlib.Path) -> None:
        """Take ``results`` as the graph's data; the axis choices and trendline start over."""
        run_reported(lambda: self._load(results), self.redraw, 'LOAD_GRAPHING_DATA')

    # Each picker records the person's pick, as Kivy's, and acts only when
    # the pick changes what is chosen.

    def _x_picked(self, index: int) -> None:
        axis = self._x_picker.itemText(index)
        gui_logger.select('GRAPHING_X_AXIS', axis)
        if axis == self._x:
            return
        # The label takes the column's name, as Kivy's.
        self._x = self._x_label = axis
        run_reported(self._take_axes, self.redraw, 'GRAPHING_X_AXIS')

    def _y_picked(self, index: int) -> None:
        axis = self._y_picker.itemText(index)
        gui_logger.select('GRAPHING_Y_AXIS', axis)
        if axis == self._y:
            return
        self._y = self._y_label = axis
        run_reported(self._take_axes, self.redraw, 'GRAPHING_Y_AXIS')

    def _trendline_picked(self, index: int) -> None:
        gui_logger.select('TRENDLINE', self._trendline_picker.itemText(index))
        kind = self._trendline_choices[index]
        if kind == self._trendline:
            return
        self._trendline = kind
        run_reported(self._draw, self.redraw, 'TRENDLINE')

    # The label boxes redraw the graph at each keystroke, as Kivy's; each
    # records its words once, as the person commits them.

    def _title_typed(self, text: str) -> None:
        self._title = text
        run_reported(self._draw, self.redraw, 'GRAPH_TITLE')

    def _x_label_typed(self, text: str) -> None:
        self._x_label = text
        run_reported(self._draw, self.redraw, 'GRAPH_X_AXIS_LABEL')

    def _y_label_typed(self, text: str) -> None:
        self._y_label = text
        run_reported(self._draw, self.redraw, 'GRAPH_Y_AXIS_LABEL')

    def _save_pressed(self) -> None:
        gui_logger.button('FILE_SAVE_OPEN', 'context=save_graph')
        chosen, _filter = QFileDialog.getSaveFileName(
            self, 'Save Graph as PNG', str(self._session.setting('live_folder')), 'PNG (*.png)'
        )
        if not chosen:
            gui_logger.select('FILE_SAVE', 'context=save_graph canceled')
            return
        gui_logger.select('FILE_SAVE', f'context=save_graph path={chosen}')
        self.save_graph(pathlib.Path(chosen))

    def save_graph(self, path: pathlib.Path) -> None:
        """Have the session save the graph the form describes to ``path``, on the post-processing lane."""
        post = self._session.post_processing
        results, x, y, trendline = self._results, self._x, self._y, self._trendline
        labels = {'x_label': self._x_label, 'y_label': self._y_label, 'title': self._title}
        submit_reported(
            lambda: post.graph(results, path, x=x, y=y, trendline=trendline, **labels),
            None,
            'SAVE_GRAPH',
            lane=post.lane,
        )

    # -- the session's answers ---------------------------------------------

    def _load(self, results: pathlib.Path) -> None:
        """Take ``results``'s columns; choices made against another file are not carried onto it."""
        options = self._session.post_processing.graph_options(results)
        self._results = results
        self._x_axes, self._y_axes = list(options.x_axes), list(options.y_axes)
        self._trendline_kinds = options.trendlines
        self._x = self._y = None
        self._trendline = None
        self._figure = None

    def _take_axes(self) -> None:
        """Ask the session which trendlines the chosen axes take, then draw them."""
        self._trendline_kinds = self._session.post_processing.graph_options(
            self._results, x=self._x, y=self._y
        ).trendlines
        self._draw()

    def _draw(self) -> None:
        """Have the session draw the chosen trendline; the redraw draws the rest.

        The trendline is none while its fit is asked, so a refusal leaves it
        none and the redraw draws the graph without it.
        """
        self._figure = None
        if self._trendline is None or self._x is None or self._y is None:
            return
        kind, self._trendline = self._trendline, None
        self._figure = self._drawn(kind)
        self._trendline = kind

    def _drawn(self, kind: Trendline | None) -> Figure:
        """The session's figure of the form, with the ``kind`` of trendline."""
        return self._session.post_processing.draw_graph(
            self._results,
            x=self._x,
            y=self._y,
            trendline=kind,
            x_label=self._x_label,
            y_label=self._y_label,
            title=self._title,
        )

    # -- what the panel shows ---------------------------------------------

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'status'), lambda dt: self._show_lock())

    def _show_lock(self) -> None:
        # Grayed while a run holds the scope, as Kivy's.
        self._controls.setEnabled(not self._session.controls_lock.run_lockout)

    def close_panel(self) -> None:
        self._session.remove_status_listener(self._status_edge)

    def redraw(self) -> None:
        """Show what is chosen: the pickers' choices and the session's figure of them."""
        self._title_box.show_text(self._title)
        self._x_label_box.show_text(self._x_label)
        self._y_label_box.show_text(self._y_label)
        for picker, axes, chosen in (
            (self._x_picker, self._x_axes, self._x),
            (self._y_picker, self._y_axes, self._y),
        ):
            picker.clear()
            picker.addItems(axes)
            picker.setCurrentIndex(-1 if chosen is None else axes.index(chosen))
        # None, then the kinds the axes take; a chosen kind the axes chosen
        # since no longer take is still shown, as Kivy's, until the draw
        # that asks for it is refused.
        choices = [None, *self._trendline_kinds]
        if self._trendline not in choices:
            choices.append(self._trendline)
        self._trendline_choices = choices
        self._trendline_picker.clear()
        self._trendline_picker.addItems(
            [_NO_TRENDLINE if kind is None else kind.label for kind in choices]
        )
        self._trendline_picker.setCurrentIndex(choices.index(self._trendline))
        if self._figure is None:
            self._figure = self._drawn(self._trendline)
        self.view.show_figure(self._figure)
