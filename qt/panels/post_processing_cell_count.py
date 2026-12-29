# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Object Analysis panel: count the cells in a folder's images by a method.

The Kivy window's Object Analysis popup: the method a count keeps (load it
from a file, save it to one, type its pixels per um, set its fluorescent
mode, its threshold and its filters), one image to preview the method on,
the channel to count, and the count of a folder asked for at the press,
which writes ``results.csv`` and the method beside it. The count runs on the
post-processing lane under the builds' progress popup, with its Stop
(``run_build``).

The preview is the session's: the image read once with its depth, channel
and scale (``read_cell_count_image``), shown as it is, then counted by the
method and shown outlined (``preview_cell_count``), as Kivy's. It is counted
again at Apply Method to Preview and at a loaded method, not at each
control, as Kivy's. Both members run on their caller's thread, so the panel
calls them on the session's worker for them
(``cell_count_preview_executor``), and the three buttons that ask for a
count are gray until the one asked for ends: a count cannot be stopped, so
a second would only wait behind it.

The method is the panel's form: a ``CellCountMethod`` replaced whole at each
change, which refuses what a count cannot use, and handed to
``start_count_cells`` and ``save_cell_count_method`` as it stands.

Each filter is a range slider, as Kivy's: area and perimeter on the
session's size scale for the method (``cell_count_size_scale``), an end at
its stop no bound; sphericity in hundredths; the intensities in percent.
The threshold and the bounded filters span what a method takes
(``cell_count_limits``).
A filter is taken as the person lets go.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Callable

import numpy as np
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

from _lumascope.modules import gui_logger, gui_request, image_utils
from _lumascope.modules.cell_count_method import CellCountMethod, FilterBounds
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.post_processing import CellCountImage
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
from qt.armed_slider import ArmedSlider
from qt.commit_box import CommitBox
from qt.control_names import name_control
from qt.fitted_image import FittedImage, qimage_of
from qt.panels.rows import centered, stacked
from qt.range_slider import RangeSlider
from qt.panels import Panel, PanelContext
from qt.panels.post_processing_work import ask_folder, ask_image, button, run_build
from qt.widths import WordsButton

# The channel choice that counts every channel: no channel asked.
ALL_CHANNELS = 'All channels'

# The Apply button's words, and while an image is being read or counted.
_APPLY = 'Apply Method to Preview'
_COUNTING = 'Counting...'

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


def _scale_text(pixels_per_um) -> str:
    """The scale box's text, as Kivy's: the method's override as the API holds it, or empty for the image's own."""
    return '' if pixels_per_um is None else str(pixels_per_um)


def _label(words: str, tooltip: str, width: int) -> QLabel:
    """A row's label, as Kivy's: ``width`` wide, or as wide as its words when 0."""
    label = QLabel(words)
    label.setToolTip(tooltip)
    if width:
        label.setFixedWidth(width)
    return label


def _row(*widgets: QWidget, stretch: int | None) -> QWidget:
    """Kivy's horizontal row: ``widgets`` left to right, the one at ``stretch`` taking the rest, or none and the rest at the end."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for index, widget in enumerate(widgets):
        layout.addWidget(widget, 1 if index == stretch else 0)
    if stretch is None:
        layout.addStretch(1)
    return row


class CellCountPanel(Panel):
    title = 'Object Analysis'

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        post = self.session.post_processing
        self._method: CellCountMethod = post.default_cell_count_method
        # The image the method is previewed on, as the session read it, or None.
        self._source: CellCountImage | None = None

        column = QVBoxLayout()
        self._load_image_button = button(
            'Load Image',
            'Select example image to configure analysis settings',
            'LOAD_CELL_COUNT_IMAGE',
            self._load_image,
        )
        column.addWidget(centered(self._load_image_button))

        # The scale the count measures at: the method's, else each image's own.
        self._scale = name_control(CommitBox(), 'CELL_COUNT_PIXELS_PER_UM')
        self._scale.holds_number('99.9999')
        self._scale.setPlaceholderText('image')
        scale_tip = "Image pixels per micron.\nBlank uses each image's own scale"
        self._scale.setToolTip(scale_tip)
        self._scale.committed.connect(self._scale_typed)
        column.addWidget(
            _row(
                _label('Pixel Ratio', scale_tip, 100),
                self._scale,
                _label(
                    'pixels/um',
                    "Image pixels per micron of sample.\nBinned: the sensor's figure / binning",
                    70,
                ),
                stretch=None,
            )
        )

        self._fluorescent = name_control(QCheckBox(), 'CELL_COUNT_FLUORESCENT_MODE')
        fluorescent_tip = (
            'Is the image fluorescence or transmitted\nbright objects or bright background'
        )
        self._fluorescent.setToolTip(fluorescent_tip)
        self._fluorescent.clicked.connect(self._fluorescent_set)
        column.addWidget(
            _row(self._fluorescent, _label('Fluorescent Image', fluorescent_tip, 0), stretch=1)
        )

        threshold_tip = 'Object threshold against background'
        self._threshold = name_control(
            ArmedSlider(Qt.Orientation.Horizontal), 'CELL_COUNT_THRESHOLD'
        )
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
            slider = name_control(RangeSlider(), row.record)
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

        self._apply_button = name_control(WordsButton(_APPLY, _COUNTING), 'APPLY_METHOD_TO_PREVIEW')
        self._apply_button.setToolTip('Re-analyze image with new settings')
        self._apply_button.clicked.connect(lambda checked=False: self.apply_method_to_preview())
        self._load_method_button = button(
            'Load Method',
            'Retrieve a saved analysis Method',
            'LOAD_CELL_COUNT_METHOD',
            self._load_method,
        )
        column.addWidget(
            stacked(
                self._apply_button,
                button(
                    'Save Method As...',
                    'Store analysis settings in a Method file',
                    'SAVE_CELL_COUNT_METHOD_AS',
                    self._save_method,
                ),
                self._load_method_button,
            )
        )
        self._channel = name_control(QComboBox(), 'CELL_COUNT_CHANNEL')
        self._channel.setToolTip('Count the images of every channel, or of one')
        self._channel.addItem(ALL_CHANNELS, None)
        for channel in self.session.channel_colors:
            self._channel.addItem(channel, channel)
        self._channel.activated.connect(
            lambda index: gui_logger.select('CELL_COUNT_CHANNEL', self._channel.currentText())
        )
        column.addWidget(centered(self._channel))
        column.addWidget(
            centered(
                button(
                    'Apply Method to Folder',
                    'Analyze all images in a folder according to the current Method',
                    'APPLY_METHOD_TO_FOLDER',
                    self.count_folder,
                )
            )
        )
        column.addStretch(1)

        self._controls = name_control(QWidget(), 'CELL_COUNT_CONTROLS')
        self._controls.setLayout(column)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._controls)
        # Kivy's preview of one image fills the right, drawn whole: empty until an image is loaded.
        self.preview = FittedImage(grows=True)
        self.preview.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.preview.setStyleSheet('background: black;')
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # Kivy's split: the controls 0.45 of the width, the preview the rest.
        outer.addWidget(scroll, 45)
        outer.addWidget(self.preview, 55)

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

    def _scale_typed(self, typed: str) -> None:
        """Hand a typed pixels per um to the method's owner; a refused one is reported, the box put back."""
        gui_logger.text_input('CELL_COUNT_PIXELS_PER_UM', typed)

        def call() -> None:
            self._method = self.session.post_processing.with_pixels_per_um(self._method, typed)

        gui_request.run_reported(call, self._show_scale, 'CELL_COUNT_PIXELS_PER_UM')

    def _show_scale(self) -> None:
        held = _scale_text(self._method.pixels_per_um)
        if self._scale.text() != held:
            # The record pair says what was typed and what the method kept instead, as Kivy's.
            gui_logger.text_input('CELL_COUNT_PIXELS_PER_UM_APPLIED', held)
            self._scale.put_back(held)
        self._take_size_scale()
        self.redraw()

    # -- the preview -------------------------------------------------------

    def _load_image(self) -> None:
        chosen = ask_image(
            self,
            self.session,
            'Select example image to configure analysis settings',
            'load_cell_count_input_image',
            PostProcessingOperation.CELL_COUNT,
        )
        if chosen is not None:
            self.load_image(chosen)

    def load_image(self, path: pathlib.Path) -> None:
        """Preview the method on the image at ``path``: shown as it is, then outlined by the method.

        A file the session refuses leaves the preview as it was; a method
        it cannot count the image by leaves the image shown, not outlined.
        """
        post = self.session.post_processing
        label = 'LOAD_CELL_COUNT_INPUT_IMAGE'

        def read() -> tuple[CellCountImage, np.ndarray]:
            source = post.read_cell_count_image(path)
            # Shown at the image's own depth, as Kivy's, until the outlined image replaces it.
            return source, image_utils.convert_to_8bit(source.pixels, source.significant_bits)

        def take(answer: tuple[CellCountImage, np.ndarray]) -> None:
            self._source, shown = answer
            self.preview.show_image(qimage_of(shown))
            self._take_size_scale()
            self.redraw()
            self._count_preview(label)

        self._ask(read, take, label, lane=self.session.executor_bundle.cell_count_preview_executor)

    def apply_method_to_preview(self) -> None:
        """Count the preview image again by the method as it stands."""
        gui_logger.button('APPLY_METHOD_TO_PREVIEW')
        self._count_preview('APPLY_METHOD_TO_PREVIEW')

    def _count_preview(self, label: str) -> None:
        """Count the preview image, when there is one, by the method as it stands now, and show it outlined."""
        source, method = self._source, self._method
        if source is None:
            return
        self._ask(
            lambda: self.session.post_processing.preview_cell_count(source, method),
            lambda counted: self.preview.show_image(qimage_of(counted.image)),
            label,
            lane=self.session.executor_bundle.cell_count_preview_executor,
        )

    def _ask(
        self,
        call: Callable[[], object],
        take: Callable[[object], None],
        label: str,
        *,
        lane: SequentialIOExecutor,
    ) -> None:
        """Run ``call`` on ``lane`` and hand its answer to ``take`` on the window's thread, the three buttons gray until then.

        A call that raises is told by the boundary and ``take`` is not
        called; the buttons come back either way. ``take`` may ask again.
        """
        answer: list[object] = []

        def ended() -> None:
            self._show_asking(False)
            if answer:
                take(answer[0])

        self._show_asking(True)
        gui_request.submit_reported(lambda: answer.append(call()), ended, label, lane=lane)

    def _show_asking(self, asking: bool) -> None:
        for asks in (self._load_image_button, self._apply_button, self._load_method_button):
            asks.setEnabled(not asking)
        self._apply_button.setText(_COUNTING if asking else _APPLY)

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
        """Ask what the size sliders stand for at the preview image and the method, and size them, as Kivy's."""
        source = self._source
        self._size_scale = self.session.post_processing.cell_count_size_scale(
            self._method,
            shape=None if source is None else source.pixels.shape,
            pixel_size_um=None if source is None else source.pixel_size_um,
        )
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
        label = 'LOAD_CELL_COUNT_METHOD'

        def take(method: CellCountMethod) -> None:
            self._method = method
            # The loaded method may carry its own scale.
            self._take_size_scale()
            self.redraw()
            # The preview is counted by the loaded method, as Kivy's.
            self._count_preview(label)

        self._ask(
            lambda: self.session.post_processing.load_cell_count_method(path),
            take,
            label,
            lane=self.session.executor_bundle.worker_pool,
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
            start=lambda path, progress: post.start_count_cells(
                path, method=method, channel=channel, on_progress=progress
            ),
        )

    # -- what the panel shows ---------------------------------------------

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), lambda: self.redraw())

    def redraw(self) -> None:
        # Grayed while a run holds the scope; a recording alone leaves the
        # form live, as Kivy's.
        self._controls.setEnabled(not self.session.controls_lock.run_lockout)
        method = self._method
        self._fluorescent.setChecked(method.fluorescent_mode)
        # A handle the person holds is left to them: a redraw comes when a read ends too.
        if not self._threshold.isSliderDown():
            self._threshold.setValue(round(method.threshold_pct))
            self._threshold_words.setText(f'{method.threshold_pct:g} %')
        self._scale.show_text(_scale_text(method.pixels_per_um))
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
