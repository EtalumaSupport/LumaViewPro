# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Image Settings panel: the shown channel, its light, its camera settings and its protocol settings.

Kivy's channel drawers (``<ChannelDrawer>``, ``ui/image_settings.py``): a
vertical accordion with a title bar per channel the unit has
(``scope.channel_identity``), in the release's order, each its channel's
title beside a swatch of its colour. The shown channel's drawer is the open
one, its controls under its bar and the other bars stacked below. A press on
a closed bar asks the Session to show that channel (``show_channel``),
recorded as Kivy's drawer records it (``CHANNEL``, the channel); a press on
the open one is nothing, as in Kivy. The drawers draw the Session's shown
channel, so a refused show, a run's step or a REST client's show moves the
open drawer back or on. The controls are one body, moved under the open bar,
since only the shown channel's are ever drawn.

The open drawer's controls, in Kivy's sections and order
(``<ChannelControl>``), each heading and its rule in the channel's colour
lightened, as Kivy's drawer chrome:

- Illumination: Enable LED (``light_shown_channel``), lit in the channel's
  colour while on, and the LED's current.
- Camera: Auto Gain/Exp, gain, exposure, the sum (luminescence).
- Focus: save the channel's focus, go to it, and set every step of the
  channel in the open protocol to it (To All Steps).
- Protocol Settings: autofocus.
- Video Settings: a video step's length.
- Acquire Settings: what the channel acquires, and the composite
  brightness threshold.
- The histogram of the newest frame, then Display Properties: false
  colour and the histogram's log scale.

Every value goes to ``ScopeSession.set_channel_settings``: the Session
judges it, clamps it to the hardware and tells (``ValueClampedNotice``), or
refuses it and tells; the window's outcome listener shows either. The panel
draws what the Session stored, read again at each redraw, and redraws on
every settings write, every move or lighting of the shown channel, every LED
change and every status edge.

Which controls a channel offers (the sum on luminescence alone, no Auto
Gain/Exp there, no false colour or threshold on transmitted light) is the
Kivy window's presentation, ported as it stands there
(``ui/image_settings.py`` ``show_drawers``); the API offers no read of it.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from _lumascope.lib.build_files import build_file
from _lumascope.modules import channel_record, gui_logger, gui_request, image_mode
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.finite_number import SUM_COUNT_RANGE
from _lumascope.modules.settings_paths import COMPOSITE_THRESHOLD_RANGE
from _lumascope.modules.ui_queue import schedule_ui_latest
from qt.panels import Panel, PanelContext, Place
from qt.panels.illumination_histogram import Histogram
from qt.panels.illumination_rows import Gesture, ValueRow, signals_blocked

if TYPE_CHECKING:
    from _lumascope.modules.channel_record import ChannelRecord
    from _lumascope.modules.protocol import ChannelSettings
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

# How often the shown channel's histogram is drawn, as the Kivy window draws it.
HISTOGRAM_INTERVAL_S = 0.5

# The slider ends shown while the API has none to give (no camera, its range
# unread, no LED board): the Kivy window's placeholders. A display hint only;
# the controls they sit on are disabled or hidden then.
_PLACEHOLDER_ILLUMINATION_MA = (0.0, 500.0)
_PLACEHOLDER_GAIN_DB = (0.0, 48.0)
_PLACEHOLDER_EXPOSURE_MS = (0.01, 1000.0)
# A drawer's swatch, as Kivy draws it beside the title.
_SWATCH_SIZE = (28, 16)
# Kivy's Enable LED switch and histogram box.
_LED_SWITCH_SIZE = (45, 30)
_HISTOGRAM_HEIGHT = 128
# How far a heading's colour moves from its channel's toward white, as Kivy's
# drawer chrome: pure blue becomes (0.4, 0.4, 1.0), readable on the panel.
_CHROME_LIGHTENING = 0.4
# A video step's slider: the Kivy window's span.
_VIDEO_DURATION_SLIDER_S = (1.0, 60.0)


@dataclasses.dataclass(frozen=True)
class _Shown:
    """What one redraw reads from the API, once, for every control."""

    channel: str
    lit: bool
    record: ChannelRecord | None
    settings: ChannelSettings
    camera_connected: bool
    auto_gain_applied: bool
    camera_has_auto_gain: bool
    led_board: bool
    has_focus: bool
    colour: tuple[float, float, float]


def _read_shown(session: ScopeSession) -> _Shown:
    shown = session.shown_channel
    scope = session.scope
    settings = session.channel_settings(shown.channel)
    capabilities = scope.capabilities
    return _Shown(
        channel=shown.channel,
        lit=shown.lit,
        record=scope.channel_identity.find(shown.channel),
        settings=settings,
        camera_connected=scope.camera_connected,
        auto_gain_applied=scope.camera.applied_auto_gain_for(bool(settings.auto_gain)).applied,
        camera_has_auto_gain=capabilities.camera_supports_auto_gain,
        led_board=capabilities.led_addresses is not None,
        has_focus=capabilities.has_focus,
        colour=session.channel_colors[shown.channel],
    )


def _modality(shown: _Shown) -> channel_record.Modality | None:
    return None if shown.record is None else shown.record.modality


@dataclasses.dataclass(frozen=True)
class _RowSpec:
    """One number of the shown channel: its row, its write and its record names.

    Attributes:
        field: The ``set_channel_settings`` field and ``ChannelSettings``
            attribute.
        label: The row's words.
        drag_record: The ``gui_logger`` name stem of a slider gesture,
            ``<stem>_<channel>``.
        typed_record: The name stem of a typed entry.
        lane: Which of the session's lanes the write runs on: ``'camera'``
            for what the shown channel's camera takes, ``'io'`` for its LED,
            None for a value only stored.
        camera: The row is disabled with no camera connected, or while the
            channel's auto-gain runs.
        offered: Whether the shown channel shows the row.
        span: The slider's ends for the shown channel.
        row: The row's widget's construction arguments.
        tooltip: Kivy's tooltip on the row's label.
    """

    field: str
    label: str
    drag_record: str
    typed_record: str
    lane: str | None
    camera: bool
    offered: Callable[[_Shown], bool]
    span: Callable[[ScopeSession, _Shown], tuple[float, float]]
    row: dict
    tooltip: str = ''


def _illumination_span(session: ScopeSession, shown: _Shown) -> tuple[float, float]:
    maximum = session.channel_slider_maxima(shown.channel).slider_max_illumination_ma
    return (0.0, float(maximum)) if maximum is not None else _PLACEHOLDER_ILLUMINATION_MA


def _gain_span(session: ScopeSession, shown: _Shown) -> tuple[float, float]:
    # From 0, as Kivy's slider; its floor is the API-gaps row's (I34, I37).
    maximum = session.channel_slider_maxima(shown.channel).slider_max_gain_db
    return (0.0, maximum) if maximum is not None else _PLACEHOLDER_GAIN_DB


def _exposure_span(session: ScopeSession, shown: _Shown) -> tuple[float, float]:
    limits = session.scope.camera.known_setting_limits
    maximum = session.channel_slider_maxima(shown.channel).slider_max_exposure_ms
    low = limits.exposure_min_ms if limits is not None and limits.exposure_min_ms else None
    if maximum is None or low is None:
        return _PLACEHOLDER_EXPOSURE_MS
    return (low, maximum)


def _lit_by_an_led(shown: _Shown) -> bool:
    return shown.led_board and shown.record is not None and bool(shown.record.led_addresses)


def _coloured(shown: _Shown) -> bool:
    return _modality(shown) not in (None, channel_record.Modality.TRANSMITTED)


# The shown channel's numbers, in the order the panel shows them.
_LIGHT_ROWS = (
    _RowSpec(
        'illumination_ma',
        'LED (mA)',
        'ILLUMINATION',
        'ILL',
        'io',
        False,
        _lit_by_an_led,
        _illumination_span,
        {'step': 1.0, 'decimals': 0, 'live': True},
        'Adjust LED brightness',
    ),
)
_CAMERA_ROWS = (
    _RowSpec(
        'gain_db',
        'Gain (dB)',
        'GAIN',
        'GAIN',
        'camera',
        True,
        lambda shown: True,
        _gain_span,
        {'step': 0.1, 'decimals': 1, 'live': True},
        'Adjust camera gain setting',
    ),
    _RowSpec(
        'exposure_ms',
        'Exp (ms)',
        'EXPOSURE',
        'EXP',
        'camera',
        True,
        lambda shown: True,
        _exposure_span,
        {'step': 0.01, 'decimals': 2, 'live': True},
        'Adjust camera exposure setting',
    ),
    _RowSpec(
        'frames_summed',
        'Sum',
        'SUM',
        'SUM',
        None,
        False,
        lambda shown: _modality(shown) == channel_record.Modality.LUMINESCENCE,
        lambda session, shown: (float(SUM_COUNT_RANGE[0]), float(SUM_COUNT_RANGE[1])),
        {'step': 1.0, 'decimals': 0, 'integer': True},
    ),
)
_VIDEO_ROWS = (
    _RowSpec(
        'video_duration_s',
        'Duration (s)',
        'VIDEO_DURATION',
        'VIDEO_DURATION',
        None,
        False,
        lambda shown: True,
        lambda session, shown: _VIDEO_DURATION_SLIDER_S,
        {'step': 1.0, 'decimals': 0, 'integer': True},
        'Recording time for Protocol videos',
    ),
)
_ACQUIRE_ROWS = (
    _RowSpec(
        'composite_brightness_threshold_pct',
        'CBT (%)',
        'COMPOSITE_THRESHOLD',
        'COMPOSITE_THRESHOLD',
        None,
        False,
        lambda shown: (
            _coloured(shown) and shown.settings.composite_brightness_threshold_pct is not None
        ),
        lambda session, shown: (
            float(COMPOSITE_THRESHOLD_RANGE[0]),
            float(COMPOSITE_THRESHOLD_RANGE[1]),
        ),
        {'step': 1.0, 'decimals': 1},
        'Minimum Composite Brightness Threshold for Composite acquisition',
    ),
)

# A channel's acquire choices, in the order shown: the mode, its words, Kivy's tooltip.
_ACQUIRE_CHOICES: tuple[tuple[AcquireMode | None, str, str], ...] = (
    (None, 'None', 'Channel not used in Protocol or Manual Composite Acquisition'),
    (AcquireMode.IMAGE, 'Image', 'Acquire image in Protocol'),
    (AcquireMode.VIDEO, 'Video', 'Acquire video in Protocol'),
)


def _drawer_title(record: ChannelRecord) -> str:
    """A drawer's title, as Kivy's: a fluorescence channel's label is a bare wavelength
    (``'488 nm'``), so its drawer says what that wavelength is; any other channel's
    label is already its name. The label itself is what files record, so only the
    title says more."""
    if record.modality == channel_record.Modality.FLUORESCENCE:
        return f'{record.label} Excitation'
    return record.label


def _swatch(colour: tuple[float, float, float]) -> QIcon:
    pixmap = QPixmap(*_SWATCH_SIZE)
    pixmap.fill(QColor.fromRgbF(*colour))
    return QIcon(pixmap)


def _lightened(colour: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(weight + (1.0 - weight) * _CHROME_LIGHTENING for weight in colour)


def _css(colour: tuple[float, float, float]) -> str:
    red, green, blue = (round(weight * 255) for weight in colour)
    return f'rgb({red}, {green}, {blue})'


class _Heading(QLabel):
    """A section's heading, as Kivy's: its words over a rule, both in the channel's chrome colour."""

    def __init__(self, title: str, tooltip: str) -> None:
        super().__init__(title)
        self.setToolTip(tooltip)
        self.tint((0.5, 0.5, 0.5))

    def tint(self, colour: tuple[float, float, float]) -> None:
        css = _css(colour)
        self.setStyleSheet(
            f'QLabel {{ color: {css}; font-weight: bold; border-bottom: 1px solid {css};'
            ' padding-top: 6px; }'
        )


def _led_switch_icon(tint: tuple[float, float, float]) -> QIcon:
    """Kivy's Enable LED switch: ToggleL off, the white ToggleRW lit in ``tint`` on."""
    off = QPixmap(build_file('data/icons/ToggleL.png'))
    on = QPixmap(build_file('data/icons/ToggleRW.png'))
    painter = QPainter(on)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
    painter.fillRect(on.rect(), QColor.fromRgbF(*tint))
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
    painter.drawPixmap(0, 0, QPixmap(build_file('data/icons/ToggleRW.png')))
    painter.end()
    icon = QIcon()
    icon.addPixmap(off, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(on, QIcon.Mode.Normal, QIcon.State.On)
    return icon


class IlluminationPanel(Panel):
    """The shown channel's light, camera and protocol settings, and the buttons that choose it."""

    title = 'Image Settings'
    place = Place.RIGHT

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        session = self.session
        # The channels the drawers show, in drawer order: the unit's, as its
        # identity names them when the panel is built.
        self._channel_keys: list[str] = []
        self._channel_buttons = QButtonGroup(self)
        self._channel_buttons.setExclusive(True)
        self._channel_buttons.idClicked.connect(self._channel_clicked)

        # The open drawer's controls, one section under another, as Kivy's.
        body = QWidget()
        self._body_layout = QVBoxLayout(body)

        self._rows: dict[str, tuple[_RowSpec, ValueRow]] = {}
        self._headings: list[_Heading] = []

        # Illumination: Enable LED, then its current.
        self._led = QToolButton()
        self._led.setCheckable(True)
        self._led.setFixedSize(*_LED_SWITCH_SIZE)
        self._led.setIconSize(QSize(*_LED_SWITCH_SIZE))
        self._led.setStyleSheet('QToolButton { border: none; background: transparent; }')
        self._led.setToolTip('Turn on channel LED')
        self._led.clicked.connect(self._led_pressed)
        self._led_tint: tuple[float, float, float] | None = None
        led_label = QLabel('Enable LED')
        led_label.setToolTip('Turn on channel LED')
        led_row = QHBoxLayout()
        led_row.addWidget(led_label, 1)
        led_row.addWidget(self._led)
        self._light_box = self._section('Illumination', '', led_row, *_LIGHT_ROWS)

        # Camera.
        self._auto_gain = QCheckBox('Auto Gain/Exp')
        self._auto_gain.setToolTip(
            'Turn on autogain/exposure for this channel\n'
            'illumination should be between 10-30 for transmitted channels\n'
            'and 50-400 for fluorescence channels\n'
            'exposure will be minimized with gain compensation'
        )
        self._auto_gain.clicked.connect(self._auto_gain_pressed)
        self._sum_hint = QLabel(
            '8-bit mode saves at 8-bit -- the added range from summing/binning is not kept. '
            'Switch to a full-depth mode to preserve it.'
        )
        self._sum_hint.setWordWrap(True)
        self._sum_hint.setStyleSheet('color: #e0a040;')
        self._section('Camera', '', self._auto_gain, *_CAMERA_ROWS, self._sum_hint)

        # Focus.
        self._save_focus = QPushButton('Save Focus')
        self._save_focus.setToolTip(
            'Save the current focus for this channel; no protocol step changes'
        )
        self._save_focus.clicked.connect(self._save_focus_pressed)
        self._go_to_focus = QPushButton('Go to Focus')
        self._go_to_focus.setToolTip('Go to the previously saved focus')
        self._go_to_focus.clicked.connect(self._go_to_focus_pressed)
        self._to_all_steps = QPushButton('To All Steps')
        self._to_all_steps.setToolTip(
            'Set every protocol step in this channel to the current focus'
        )
        self._to_all_steps.clicked.connect(self._to_all_steps_pressed)
        focus_row = QHBoxLayout()
        focus_row.addWidget(self._save_focus)
        focus_row.addWidget(self._go_to_focus)
        focus_row.addWidget(self._to_all_steps)
        self._focus_box = self._section('Focus', '', focus_row)

        # Protocol Settings.
        self._autofocus = QCheckBox('Auto Focus')
        self._autofocus.setToolTip(
            'Enable image contrast-based autofocus in Protocol for this channel '
            'and manual Composite acquisition'
        )
        self._autofocus.clicked.connect(self._autofocus_pressed)
        self._protocol_box = self._section('Protocol Settings', '', self._autofocus)

        # Video Settings.
        self._section(
            'Video Settings', 'Define length of Protocol video at each Interval', *_VIDEO_ROWS
        )

        # Acquire Settings: the three choices, then the composite threshold.
        acquire_row = QHBoxLayout()
        self._acquire = QButtonGroup(self)
        for index, (_mode, words, tip) in enumerate(_ACQUIRE_CHOICES):
            choice = QRadioButton(words)
            choice.setToolTip(tip)
            self._acquire.addButton(choice, index)
            acquire_row.addWidget(choice)
        self._acquire.idClicked.connect(self._acquire_pressed)
        self._section(
            'Acquire Settings', 'Choose channel activity for Protocol', acquire_row, *_ACQUIRE_ROWS
        )

        # The newest frame's histogram, then Display Properties.
        self._histogram = Histogram(session)
        self._histogram.setFixedHeight(_HISTOGRAM_HEIGHT)
        self._false_color = QCheckBox('False Color')
        self._false_color.setToolTip('Apply false emission color to image')
        self._false_color.clicked.connect(self._false_color_pressed)
        self._log_histogram = QCheckBox('Log')
        self._log_histogram.setToolTip("Show the histogram's counts on a log scale")
        self._log_histogram.clicked.connect(self._log_histogram_pressed)
        display_row = QHBoxLayout()
        display_row.addWidget(self._false_color)
        display_row.addWidget(self._log_histogram)
        display_row.addStretch(1)
        self._body_layout.addWidget(self._histogram)
        self._section(
            'Display Properties',
            'Histogram log display and false color channel images',
            display_row,
        )
        self._body_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._open_body = scroll

        # The drawers: a title bar per channel, the open one's body under it.
        self._drawers = QVBoxLayout(self)
        self._drawers.setContentsMargins(4, 4, 4, 4)
        self._drawers.setSpacing(2)
        self._draw_channel_bars()
        self._drawers.insertWidget(1, scroll, 1)
        self._record_camera_controls()
        session.add_shown_channel_listener(self._shown_channel_moved)
        session.add_settings_listener(self._settings_changed)
        session.scope.illumination.add_led_listener(self._led_changed)
        session.add_status_listener(self._status_edge)
        self._histogram_tick = context.scheduler.schedule_interval(
            self._draw_histogram, HISTOGRAM_INTERVAL_S
        )
        self.redraw()

    def _section(self, title: str, tooltip: str, *items) -> QWidget:
        """A heading and ``items`` (widgets, layouts or row specs) under it, added to the body."""
        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = _Heading(title, tooltip)
        self._headings.append(heading)
        layout.addWidget(heading)
        for item in items:
            if isinstance(item, _RowSpec):
                layout.addWidget(self._make_row(item))
            elif isinstance(item, QWidget):
                layout.addWidget(item)
            else:
                layout.addLayout(item)
        self._body_layout.addWidget(section)
        return section

    def _make_row(self, spec: _RowSpec) -> ValueRow:
        row = ValueRow(spec.label, **spec.row)
        row.set_tooltip(spec.tooltip)
        row.committed.connect(functools.partial(self._row_committed, spec))
        row.typed_unread.connect(functools.partial(self._row_typed_unread, spec))
        row.released.connect(self.redraw)
        self._rows[spec.field] = (spec, row)
        return row

    # -- the API's events, on whatever thread changed the state --------------

    def _shown_channel_moved(self, channel: str, lit: bool) -> None:
        schedule_ui_latest((self, 'settings'), lambda dt: self._draw_settings())

    def _settings_changed(self, paths: tuple[str, ...]) -> None:
        schedule_ui_latest((self, 'settings'), lambda dt: self._draw_settings())

    def _draw_settings(self) -> None:
        """The shown channel's stored settings drawn again, recorded as Kivy's drawer records it."""
        gui_logger.display(f'CHANNEL_PANEL_{self.session.shown_channel.channel}', 'settings')
        self.redraw()

    def _led_changed(self, address, channel, state, illumination_ma) -> None:
        schedule_ui_latest((self, 'shown'), lambda dt: self.redraw())

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'shown'), lambda dt: self.redraw())

    # -- drawing --------------------------------------------------------------

    def _draw_channel_bars(self) -> None:
        """A drawer's title bar per channel the unit has: its title beside a swatch of its colour."""
        colours = self.session.channel_colors
        for index, record in enumerate(self.session.scope.channel_identity.channels):
            bar = QPushButton(_swatch(colours[record.key_name]), _drawer_title(record))
            bar.setIconSize(QSize(*_SWATCH_SIZE))
            bar.setCheckable(True)
            bar.setStyleSheet('text-align: left; padding: 4px 8px;')
            bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._channel_buttons.addButton(bar, index)
            self._drawers.addWidget(bar)
            self._channel_keys.append(record.key_name)

    def _record_camera_controls(self) -> None:
        """What the scope's camera and LED board offer the drawers, recorded as Kivy's capability sync records it."""
        scope = self.session.scope
        capabilities = scope.capabilities
        limits = scope.camera.known_setting_limits
        gui_logger.display(
            'CAMERA_CONTROLS',
            f'camera={scope.camera_connected} '
            f'led_board={capabilities.led_addresses is not None} '
            f'autogain={capabilities.camera_supports_auto_gain} '
            f'gain_max={None if limits is None else limits.gain_max_db} '
            f'exposure_max={None if limits is None else limits.exposure_max_ms}',
        )

    def _open_drawer(self, channel: str) -> None:
        """Move the controls under ``channel``'s bar, the bars after it below them."""
        if channel not in self._channel_keys:
            return
        gui_logger.display('OPEN_CHANNEL', channel)
        index = self._channel_keys.index(channel)
        self._channel_buttons.button(index).setChecked(True)
        if self._drawers.indexOf(self._open_body) != index + 1:
            self._drawers.removeWidget(self._open_body)
            self._drawers.insertWidget(index + 1, self._open_body, 1)

    def redraw(self) -> None:
        """Draw every control from the API's state now.

        The whole panel, the channel buttons included, is greyed while the
        controls are locked (a run holding the scope, or a recording), as
        Kivy greys its whole channel panel.
        """
        session = self.session
        shown = _read_shown(session)
        settings = shown.settings
        self.setEnabled(not session.controls_lock.controls_locked)

        self._open_drawer(shown.channel)

        # Light.
        chrome = _lightened(shown.colour)
        for heading in self._headings:
            heading.tint(chrome)
        for _spec, row in self._rows.values():
            row.set_track(chrome)
        self._light_box.setVisible(_lit_by_an_led(shown))
        if self._led_tint != chrome:
            self._led_tint = chrome
            self._led.setIcon(_led_switch_icon(chrome))
        with signals_blocked(self._led):
            self._led.setChecked(shown.lit)

        # Camera.
        self._auto_gain.setVisible(
            shown.camera_has_auto_gain and _modality(shown) != channel_record.Modality.LUMINESCENCE
        )
        with signals_blocked(self._auto_gain):
            self._auto_gain.setChecked(shown.auto_gain_applied)
        self._auto_gain.setEnabled(shown.camera_connected)
        for spec, row in self._rows.values():
            offered = spec.offered(shown)
            row.setVisible(offered)
            if not offered:
                continue
            row.set_range(*spec.span(session, shown))
            row.show_value(getattr(settings, spec.field))
            row.setEnabled(
                not spec.camera or (shown.camera_connected and not shown.auto_gain_applied)
            )
        hint = self._rows['frames_summed'][1].isVisibleTo(
            self
        ) and image_mode.depth_truncation_warning_active(
            settings.frames_summed, session.scope.camera.image_mode
        )
        self._sum_hint.setVisible(hint)
        gui_logger.display(f'SUM_DEPTH_HINT_{shown.channel}', hint)
        self._false_color.setVisible(_coloured(shown))
        with signals_blocked(self._false_color):
            self._false_color.setChecked(bool(settings.false_color))

        # Protocol.
        self._protocol_box.setVisible(shown.has_focus)
        with signals_blocked(self._autofocus):
            self._autofocus.setChecked(bool(settings.autofocus))
        acquired = [mode for mode, _words, _tip in _ACQUIRE_CHOICES]
        if settings.acquire in acquired:
            self._acquire.button(acquired.index(settings.acquire)).setChecked(True)

        # Focus.
        self._focus_box.setVisible(shown.has_focus)

    def _draw_histogram(self) -> None:
        shown = self.session.shown_channel.channel
        self._histogram.refresh(self.session.channel_colors[shown])

    # -- the person's gestures -------------------------------------------------

    def _lane(self, name: str | None) -> SequentialIOExecutor | None:
        if name == 'camera':
            return self.session.camera_executor
        if name == 'io':
            return self.session.io_executor
        return None

    def _write(self, channel: str, label: str, lane: str | None = None, **fields: object) -> None:
        """Ask the Session to store ``fields`` for ``channel``; the panel redraws from its answer.

        A setting the Session puts on the hardware runs on that hardware's
        lane; every other is stored here, on the UI thread, as Kivy does, so
        a refused value is known in the input that typed it.
        """
        session = self.session
        executor = self._lane(lane)
        if executor is None:
            gui_request.run_reported(
                lambda: session.set_channel_settings(channel, **fields), self.redraw, label
            )
            return
        gui_request.submit_reported(
            lambda: session.set_channel_settings(channel, **fields),
            self.redraw,
            label,
            lane=executor,
        )

    def _channel_clicked(self, index: int) -> None:
        channel = self._channel_keys[index]
        session = self.session
        if channel == session.shown_channel.channel:
            # The open drawer's bar: nothing, as Kivy's open drawer takes no press.
            return
        gui_logger.select('CHANNEL', channel)
        gui_request.submit_reported(
            lambda: session.show_channel(channel),
            self.redraw,
            f'SHOW_CHANNEL_{channel}',
            lane=session.executor_bundle.worker_pool,
        )

    def _led_pressed(self, checked: bool) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.toggle(f'LED_{channel}', checked)
        session = self.session
        gui_request.submit_reported(
            lambda: session.light_shown_channel(checked),
            self.redraw,
            f'LED_{channel}',
            lane=session.executor_bundle.worker_pool,
        )

    def _row_committed(self, spec: _RowSpec, value: float, gesture: str) -> None:
        channel = self.session.shown_channel.channel
        integer = spec.row.get('integer', False)
        written = int(value) if integer else value
        stored = getattr(self.session.channel_settings(channel), spec.field)
        if gesture == Gesture.TEXT and written == stored:
            # A typed entry equal to the stored value changes nothing, and is
            # not recorded, as Kivy's; the box shows the stored value.
            self._rows[spec.field][1].put_back(stored)
            return
        if gesture == Gesture.TEXT:
            record = f'{spec.typed_record}_{channel}'
            gui_logger.text_input(record, self._rows[spec.field][1].typed_text)
        else:
            record = f'{spec.drag_record}_{channel}'
            gui_logger.slider(record, written)
        self._write(channel, record, spec.lane, **{spec.field: written})

    def _row_typed_unread(self, spec: _RowSpec, text: str) -> None:
        """Enter on, or a box left holding, no number: nothing is asked, and the box is put back at once.

        Both halves are recorded, as Kivy's: what was typed, and what the box
        was put back to, the pair saying the entry was refused.
        """
        channel = self.session.shown_channel.channel
        record = f'{spec.typed_record}_{channel}'
        stored = getattr(self.session.channel_settings(channel), spec.field)
        gui_logger.text_input(record, text)
        self._rows[spec.field][1].put_back(stored)
        gui_logger.text_input(f'{record}_APPLIED', stored)

    def _auto_gain_pressed(self, checked: bool) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.toggle(f'AUTO_GAIN_{channel}', checked)
        self._write(channel, f'AUTO_GAIN_{channel}', 'camera', auto_gain=checked)

    def _false_color_pressed(self, checked: bool) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.toggle(f'FALSE_COLOR_{channel}', checked)
        self._write(channel, f'FALSE_COLOR_{channel}', false_color=checked)

    def _log_histogram_pressed(self, checked: bool) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.toggle(f'LOG_HISTOGRAM_{channel}', checked)
        self._histogram.logarithmic = checked
        self._draw_histogram()

    def _autofocus_pressed(self, checked: bool) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.toggle(f'AUTOFOCUS_ENABLED_{channel}', checked)
        self._write(channel, f'AUTOFOCUS_ENABLED_{channel}', autofocus=checked)

    def _acquire_pressed(self, index: int) -> None:
        channel = self.session.shown_channel.channel
        mode = _ACQUIRE_CHOICES[index][0]
        gui_logger.select(f'ACQUIRE_{channel}', 'none' if mode is None else mode)
        self._write(channel, f'ACQUIRE_{channel}', acquire=mode)

    def _save_focus_pressed(self) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.button(f'SAVE_FOCUS_{channel}')
        session = self.session
        gui_request.submit_reported(
            lambda: session.save_focus(channel),
            self.redraw,
            f'SAVE_FOCUS_{channel}',
            lane=session.executor_bundle.worker_pool,
        )

    def _go_to_focus_pressed(self) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.button(f'GOTO_FOCUS_{channel}')
        session = self.session
        gui_request.submit_reported(
            lambda: session.start_go_to_channel_focus(channel),
            None,
            f'GOTO_FOCUS_{channel}',
            lane=session.motion_executor,
        )

    def _to_all_steps_pressed(self) -> None:
        """The live Z as the channel's focus and as every step of it in the open protocol, as Kivy's."""
        channel = self.session.shown_channel.channel
        gui_logger.button(f'APPLY_FOCUS_TO_STEPS_{channel}')
        session = self.session
        # The protocol open at the press: the editor replaces it on New and Load.
        editor = self.context.protocol_editor()
        protocol = editor.protocol
        gui_request.run_reported(
            lambda: session.apply_focus_to_channel_steps(protocol, channel),
            editor.steps_changed,
            f'APPLY_FOCUS_TO_STEPS_{channel}',
        )

    # -- close ----------------------------------------------------------------

    def close_panel(self) -> None:
        session = self.session
        session.remove_shown_channel_listener(self._shown_channel_moved)
        session.remove_settings_listener(self._settings_changed)
        session.scope.illumination.remove_led_listener(self._led_changed)
        session.remove_status_listener(self._status_edge)
        self.context.scheduler.unschedule(self._histogram_tick)
