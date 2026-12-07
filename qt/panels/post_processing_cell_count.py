# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Object Analysis panel: count the cells in a folder's images by a method.

The Kivy window's Object Analysis popup, in part: the method a count keeps
(load it from a file, save it to one, set its fluorescent mode and its
threshold), the channel to count, and the count of a folder asked for at
the press, which writes ``results.csv`` and the method beside it. The count runs on the
post-processing lane under the builds' progress popup (``run_build``).

The method is the panel's form: a ``CellCountMethod`` replaced whole at each
change, which refuses what a count cannot use, and handed to
``count_cells`` and ``save_cell_count_method`` as it stands.

Each filter is a range slider, as Kivy's: area and perimeter on the
session's size scale for the method (``cell_count_size_scale``), an end at
its stop no bound; sphericity in hundredths; the intensities in percent.
The threshold and the bounded filters span what a method takes
(``cell_count_limits``).
A filter is taken as the person lets go.

Not here, for want of an API member: the preview of one image with its
kept regions outlined, and the typed pixels-per-um override (both read
through module functions below the API in the Kivy window).
"""

from __future__ import annotations

import dataclasses
import pathlib

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.cell_count_method import CellCountMethod, FilterBounds
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.armed_slider import ArmedSlider
from qt.panels.rows import narrow
from qt.range_slider import RangeSlider
from qt.panels import Panel, PanelContext
from qt.panels.post_processing_work import ask_folder, button, run_build

# The channel choice that counts every channel: no channel asked.
ALL_CHANNELS = 'All channels'

_AREA_UNIT = '\u03bcm\u00b2'
_PERIMETER_UNIT = '\u03bcm'


@dataclasses.dataclass(frozen=True)
class _FilterRow:
    """One filter's row, as Kivy's: its words, tooltip, record and how its slider reads it."""

    name: str  # the filter on ``CellCountFilters``
    words: str
    tooltip: str
    record: str  # the slider's record, as Kivy's
    kind: str  # 'size' (the session's scale), 'fraction' (in hundredths) or 'percent'
    unit: str = ''


# Kivy's filter rows, in its order.
_FILTER_ROWS = (
    _FilterRow(
        'area_um2', 'Area', 'Area limits for objects', 'CELL_COUNT_AREA_RANGE', 'size', _AREA_UNIT
    ),
    _FilterRow(
        'perimeter_um',
        'Perimeter',
        'Perimeter limits for objects',
        'CELL_COUNT_PERIMETER_RANGE',
        'size',
        _PERIMETER_UNIT,
    ),
    _FilterRow(
        'sphericity',
        'Sphericity',
        'Roundness limits for objects',
        'CELL_COUNT_SPHERICITY_RANGE',
        'fraction',
    ),
    _FilterRow(
        'min_intensity_pct',
        'Min Intensity',
        'Minimum intensity for objects',
        'CELL_COUNT_MIN_INTENSITY_RANGE',
        'percent',
    ),
    _FilterRow(
        'mean_intensity_pct',
        'Mean Intensity',
        'Mean intensity for objects',
        'CELL_COUNT_MEAN_INTENSITY_RANGE',
        'percent',
    ),
    _FilterRow(
        'max_intensity_pct',
        'Max Intensity',
        'Maximum intensity for objects',
        'CELL_COUNT_MAX_INTENSITY_RANGE',
        'percent',
    ),
)


def _range_text(low, high, unit: str) -> str:
    """A size filter's bounds as a person reads them, as Kivy's; None is no bound."""
    if low is None and high is None:
        text = 'any'
    elif low is None:
        text = f'\u2264 {int(high)}'
    elif high is None:
        text = f'\u2265 {int(low)}'
    else:
        text = f'{int(low)}-{int(high)}'
    return f'{text} {unit}'.strip()


def _label(words: str, tooltip: str, width: int) -> QLabel:
    """A row's label, as Kivy's: ``width`` wide, or as wide as its words when 0."""
    label = QLabel(words)
    label.setToolTip(tooltip)
    if width:
        label.setFixedWidth(width)
    return label


def _row(*widgets: QWidget, stretch: int) -> QWidget:
    """Kivy's horizontal row: ``widgets`` left to right, the one at ``stretch`` taking the rest."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for index, widget in enumerate(widgets):
        layout.addWidget(widget, 1 if index == stretch else 0)
    return row


class CellCountPanel(Panel):
    title = 'Object Analysis'
    log_item = 'OBJECT_ANALYSIS'
    order = 61

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        post = self.session.post_processing
        self._method: CellCountMethod = post.default_cell_count_method

        column = QVBoxLayout()
        column.setSpacing(5)

        # The scale the count measures at: the method's, else each image's own.
        # Shown, not typed: typing it waits on an API member (the pixel ratio).
        self._scale = QLabel()
        scale_tip = "Pixels per micron.\nBlank uses each image's own scale"
        self._scale.setToolTip(scale_tip)
        column.addWidget(
            _row(
                _label('Pixel Ratio', scale_tip, 100),
                self._scale,
                _label('pixels/um', 'Camera pixels per micron of sample', 70),
                stretch=1,
            )
        )

        self._fluorescent = QCheckBox()
        fluorescent_tip = (
            'Is the image fluorescence or transmitted\nbright objects or bright background'
        )
        self._fluorescent.setToolTip(fluorescent_tip)
        self._fluorescent.clicked.connect(self._fluorescent_set)
        column.addWidget(
            _row(self._fluorescent, _label('Fluorescent Image', fluorescent_tip, 0), stretch=1)
        )

        threshold_tip = 'Object threshold against background'
        self._threshold = ArmedSlider(Qt.Orientation.Horizontal)
        threshold = post.cell_count_limits.threshold_pct
        self._threshold.setRange(round(threshold.min), round(threshold.max))
        self._threshold.setToolTip(threshold_tip)
        # The words follow the drag; the method changes once, as the person lets go.
        self._threshold.valueChanged.connect(
            lambda value: self._threshold_words.setText(f'{value} %')
        )
        self._threshold.set_by_hand.connect(lambda: self._threshold_set(self._threshold.value()))
        self._threshold_words = QLabel()
        self._threshold_words.setFixedWidth(110)
        column.addWidget(
            _row(
                _label('Threshold', threshold_tip, 100),
                self._threshold,
                self._threshold_words,
                stretch=1,
            )
        )

        # What the size sliders stand for: the session's answer for the method.
        self._size_scale = post.cell_count_size_scale(self._method)
        self._sliders: dict[str, RangeSlider] = {}
        self._slider_words: dict[str, QLabel] = {}
        for row in _FILTER_ROWS:
            slider = RangeSlider()
            slider.setToolTip(row.tooltip)
            slider.moved.connect(lambda low, high, row=row: self._filter_dragged(row, low, high))
            slider.released.connect(lambda low, high, row=row: self._filter_set(row, low, high))
            words = QLabel()
            words.setFixedWidth(110)
            column.addWidget(_row(_label(row.words, row.tooltip, 100), slider, words, stretch=1))
            self._sliders[row.name] = slider
            self._slider_words[row.name] = words
            if row.kind != 'size':
                # Each spans what a method takes; the size sliders are sized just below.
                slider.setRange(*self._positions_of(row, getattr(post.cell_count_limits, row.name)))
        self._take_size_scale()

        column.addWidget(
            narrow(
                button(
                    'Save Method As...',
                    'Store analysis settings in a Method file',
                    self._save_method,
                )
            )
        )
        column.addWidget(
            narrow(button('Load Method', 'Retrieve a saved analysis Method', self._load_method))
        )
        self._channel = QComboBox()
        self._channel.setToolTip('Count the images of every channel, or of one')
        self._channel.addItem(ALL_CHANNELS, None)
        for channel in self.session.channel_colors:
            self._channel.addItem(channel, channel)
        self._channel.activated.connect(
            lambda index: gui_logger.select('CELL_COUNT_CHANNEL', self._channel.currentText())
        )
        column.addWidget(narrow(self._channel))
        column.addWidget(
            narrow(
                button(
                    'Apply Method to Folder',
                    'Analyze all images in a folder according to the current Method',
                    self.count_folder,
                )
            )
        )
        column.addStretch(1)

        self._controls = QWidget()
        self._controls.setLayout(column)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._controls)
        # Kivy's preview of one image fills the right: empty until the API
        # offers the read of an image to count.
        preview = QLabel()
        preview.setStyleSheet('background: black;')
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Kivy's split: the controls 0.45 of the width, the preview the rest.
        outer.addWidget(scroll, 45)
        outer.addWidget(preview, 55)

        self.session.add_status_listener(self._status_edge)
        self.redraw()

    @property
    def method(self) -> CellCountMethod:
        """The method the panel counts by."""
        return self._method

    # -- what a person does ------------------------------------------------

    def _fluorescent_set(self, checked: bool) -> None:
        gui_logger.toggle('CELL_COUNT_FLUORESCENT_MODE', checked)
        self._method = dataclasses.replace(self._method, fluorescent_mode=checked)
        self.redraw()

    def _threshold_set(self, value: int) -> None:
        # The redraw showing the method's own threshold is no change.
        if value == round(self._method.threshold_pct):
            return
        gui_logger.slider('CELL_COUNT_THRESHOLD', value)
        self._method = dataclasses.replace(self._method, threshold_pct=value)
        self.redraw()

    # -- the filters ---------------------------------------------------------

    def _size_stops(self, row: _FilterRow):
        return getattr(self._size_scale, 'area' if row.name == 'area_um2' else 'perimeter')

    def _bounds_of(self, row: _FilterRow, low: int, high: int) -> tuple:
        """The filter's bounds a slider's positions stand for; a size end at its stop is no bound."""
        slider = self._sliders[row.name]
        if row.kind == 'size':
            low_size, high_size = self._size_stops(row).size_at((low, high))
            return (
                None if low <= slider.minimum() else low_size,
                None if high >= slider.maximum() else high_size,
            )
        if row.kind == 'fraction':
            return low / 100, high / 100
        return low, high

    def _positions_of(self, row: _FilterRow, bounds: FilterBounds) -> tuple[int, int]:
        """Where a filter's bounds put its slider's handles; no bound is the slider's end."""
        slider = self._sliders[row.name]
        if row.kind == 'size':
            stops = self._size_stops(row)
            low = slider.minimum() if bounds.min is None else stops.positions_of((bounds.min, 0))[0]
            high = (
                slider.maximum() if bounds.max is None else stops.positions_of((0, bounds.max))[1]
            )
            return round(low), round(high)
        scale = 100 if row.kind == 'fraction' else 1
        low = slider.minimum() if bounds.min is None else round(bounds.min * scale)
        high = slider.maximum() if bounds.max is None else round(bounds.max * scale)
        return low, high

    def _filter_text(self, row: _FilterRow, low, high) -> str:
        """A filter's label, as Kivy's."""
        if row.kind == 'size':
            return _range_text(low, high, row.unit)
        if row.kind == 'fraction':
            return f'{round(low, 2)}-{round(high, 2)}'
        return f'{int(low)}-{int(high)} %'

    def _filter_dragged(self, row: _FilterRow, low: int, high: int) -> None:
        # The label follows a drag; the bound is taken on release.
        self._slider_words[row.name].setText(
            self._filter_text(row, *self._bounds_of(row, low, high))
        )

    def _filter_set(self, row: _FilterRow, low: int, high: int) -> None:
        bounds = self._bounds_of(row, low, high)
        if row.kind == 'size':
            gui_logger.slider(row.record, _range_text(*bounds, ''))
        else:
            gui_logger.slider(row.record, f'{bounds[0]}-{bounds[1]}')
        filters = dataclasses.replace(
            self._method.filters, **{row.name: FilterBounds(min=bounds[0], max=bounds[1])}
        )
        self._method = dataclasses.replace(self._method, filters=filters)
        self.redraw()

    def _take_size_scale(self) -> None:
        """Ask what the size sliders stand for at the method, and size them, as Kivy's."""
        self._size_scale = self.session.post_processing.cell_count_size_scale(self._method)
        for row in _FILTER_ROWS:
            if row.kind == 'size':
                stops = self._size_stops(row)
                self._sliders[row.name].setRange(0, int(stops.positions_of((0, stops.reach))[1]))

    def _load_method(self) -> None:
        gui_logger.button('FILE_CHOOSE_OPEN', 'context=load_cell_count_method')
        chosen, _filter = QFileDialog.getOpenFileName(
            self,
            'Load a cell-count method',
            str(self.session.setting('live_folder')),
            'Method (*.json)',
        )
        if not chosen:
            gui_logger.select('FILE_CHOOSE', 'context=load_cell_count_method canceled')
            return
        gui_logger.select('FILE_CHOOSE', f'context=load_cell_count_method path={chosen}')
        self.load_method(pathlib.Path(chosen))

    def load_method(self, path: pathlib.Path) -> None:
        """Take the method saved at ``path``; a file the API refuses leaves the method as it was."""
        loaded: dict[str, CellCountMethod] = {}

        def call() -> None:
            loaded['method'] = self.session.post_processing.load_cell_count_method(path)

        def ended() -> None:
            if 'method' in loaded:
                self._method = loaded['method']
                # The loaded method may carry its own scale.
                self._take_size_scale()
            self.redraw()

        gui_request.submit_reported(
            call, ended, 'LOAD_CELL_COUNT_METHOD', lane=self.session.executor_bundle.worker_pool
        )

    def _save_method(self) -> None:
        gui_logger.button('FILE_SAVE_OPEN', 'context=saveas_cell_count_method')
        chosen, _filter = QFileDialog.getSaveFileName(
            self,
            'Save the cell-count method',
            str(self.session.setting('live_folder')),
            'Method (*.json)',
        )
        if not chosen:
            gui_logger.select('FILE_SAVE', 'context=saveas_cell_count_method canceled')
            return
        gui_logger.select('FILE_SAVE', f'context=saveas_cell_count_method path={chosen}')
        method = self._method
        gui_request.submit_reported(
            lambda: self.session.post_processing.save_cell_count_method(method, chosen),
            None,
            'SAVE_CELL_COUNT_METHOD',
            lane=self.session.executor_bundle.worker_pool,
        )

    def count_folder(self) -> None:
        """Ask for a folder, then count its images by the method, in the chosen channel."""
        folder = ask_folder(
            self,
            self.session,
            'apply_cell_count_method_to_folder',
            PostProcessingOperation.CELL_COUNT,
        )
        if folder is None:
            return
        method = self._method
        channel = self._channel.currentData()
        post = self.session.post_processing
        run_build(
            self,
            self.session,
            label='APPLY_CELL_COUNT_TO_FOLDER',
            title='Processing Cell Count Method',
            words=f'Applying method to folder: {folder}',
            target=folder,
            build=lambda path, progress: post.count_cells(
                path, method=method, channel=channel, on_progress=progress
            ),
        )

    # -- what the panel shows ---------------------------------------------

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'status'), lambda dt: self.redraw())

    def redraw(self) -> None:
        # Greyed while a run holds the scope; a recording alone leaves the
        # form live, as Kivy's.
        self._controls.setEnabled(not self.session.controls_lock.run_lockout)
        method = self._method
        self._fluorescent.setChecked(method.fluorescent_mode)
        self._threshold.setValue(round(method.threshold_pct))
        self._threshold_words.setText(f'{method.threshold_pct:g} %')
        self._scale.setText('' if method.pixels_per_um is None else f'{method.pixels_per_um:g}')
        for row in _FILTER_ROWS:
            slider = self._sliders[row.name]
            if slider.dragging():
                continue
            bounds = getattr(method.filters, row.name)
            slider.setValues(*self._positions_of(row, bounds))
            if row.kind == 'size':
                text = _range_text(bounds.min, bounds.max, row.unit)
            else:
                text = self._filter_text(row, *self._bounds_of(row, *slider.values()))
            self._slider_words[row.name].setText(text)

    def close_panel(self) -> None:
        self.session.remove_status_listener(self._status_edge)
