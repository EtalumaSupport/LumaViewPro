# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Image Settings panel: the shown channel, its light, its camera settings and its protocol settings.

Kivy's channel drawers (``<ChannelDrawer>``, ``ui/image_settings.py``): a
vertical accordion with a title bar per channel the unit has
(``scope.channel_identity``), in the release's order, each its channel's
title beside a swatch of its color. The shown channel's drawer is the open
one, its controls under its bar and the other bars stacked below. A press on
a closed bar asks the Session to show that channel (``show_channel``),
recorded as Kivy's drawer records it (``CHANNEL``, the channel); a press on
the open one is nothing, as in Kivy. The drawers draw the Session's shown
channel, so a refused show, a run's step or a REST client's show moves the
open drawer back or on. The controls are one body, moved under the open bar,
since only the shown channel's are ever drawn.

The open drawer's controls, in Kivy's sections and order
(``<ChannelControl>``), each heading and its rule in the channel's color
lightened, as Kivy's drawer chrome:

- Illumination: Enable LED (``light_shown_channel``), lit in the channel's
  color while on, and the LED's current.
- Camera: Auto Gain/Exp, gain, exposure, the sum.
- Focus: save the channel's focus, go to it, and set every step of the
  channel in the open protocol to it (To All Steps).
- Protocol Settings: autofocus.
- Video Settings: a video step's length.
- Acquire Settings: what the channel acquires, and the composite
  brightness threshold.
- The histogram of the newest frame, in engineering mode the frame's
  numbers under it, then Display Properties: false color, the histogram's
  log scale and, in engineering mode, whether the focus score is shown.

Every value goes to ``ScopeSession.set_channel_settings``: the Session
judges it, clamps it to the hardware and tells (``ValueClampedNotice``), or
refuses it and tells; the window's outcome listener shows either. The panel
draws what the Session stored, read again at each redraw, and redraws on
every settings write, every move or lighting of the shown channel, every LED
change and every status edge.

False color, the composite brightness threshold, the sum and Auto Gain/Exp
are shown where the API offers them: ``ScopeSession.channel_settings`` reads
None for one it does not.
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
from _lumascope.modules import channel_record, gui_logger, gui_request
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.scope_parts import Board
from qt import gestures
from qt.control_names import name_control
from qt.panels import Panel, PanelContext, Place
from qt.panels.illumination_histogram import Histogram
from qt.panels.illumination_rows import Gesture, ValueRow
from qt.panels.rows import DEPTH_TRUNCATION_HINT, advisory, signals_blocked
from qt.style import CHANNEL_BAR_NAME, SECTION_HEADERS, crowded

if TYPE_CHECKING:
    from lumascope import LedReading, SettingsChanged, ShownChannel
    from _lumascope.modules.operation import Operation
    from _lumascope.modules.protocol import ChannelSettings
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

# How often the shown channel's histogram is drawn, as the Kivy window draws it.
HISTOGRAM_INTERVAL_S = 0.5

# A drawer's swatch, as Kivy draws it beside the title: a rounded rectangle
# with the buttons' corner radius.
_SWATCH_SIZE = (28, 16)
_SWATCH_RADIUS = 6
# The pixel ratios a swatch is painted at, so its corners are drawn at the
# screen's own resolution, not scaled from one picture.
_SWATCH_PIXEL_RATIOS = (1, 2)
# Kivy's Enable LED switch and histogram box.
_LED_SWITCH_SIZE = (45, 30)
_HISTOGRAM_HEIGHT = 128
# How far a heading's color moves from its channel's toward white, as Kivy's
# drawer chrome: pure blue becomes (0.4, 0.4, 1.0), readable on the panel.
_CHROME_LIGHTENING = 0.4


@dataclasses.dataclass(frozen=True)
class _Shown:
    """What one redraw reads from the API, once, for every control."""

    channel: str
    lit: bool
    # Whether the channel lights an LED on this scope's model (the scope's capabilities).
    lights_an_led: bool
    settings: ChannelSettings
    camera_connected: bool
    auto_gain_applied: bool
    camera_has_auto_gain: bool
    led_board: bool
    has_focus: bool
    color: tuple[float, float, float]


def _read_shown(session: ScopeSession) -> _Shown:
    shown = session.shown_channel
    scope = session.scope
    settings = session.channel_settings(shown.channel)
    capabilities = scope.capabilities
    return _Shown(
        channel=shown.channel,
        lit=shown.lit,
        lights_an_led=shown.channel in capabilities.led_channels,
        settings=settings,
        camera_connected=Board.CAMERA not in scope.unconnected_parts,
        auto_gain_applied=scope.camera.applied_auto_gain_for(bool(settings.auto_gain)).applied,
        camera_has_auto_gain=capabilities.camera_supports_auto_gain,
        led_board=capabilities.led_addresses is not None,
        has_focus=capabilities.has_focus,
        color=session.channel_colors[shown.channel],
    )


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
        span: The slider's ends, step and per-press nudge for the shown
            channel; an end is None while it is not known, and the slider is
            then disabled.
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
    span: Callable[[ScopeSession, _Shown], channel_record.SliderSpan]
    row: dict
    tooltip: str = ''


def _published(field: str) -> Callable[[ScopeSession, _Shown], channel_record.SliderSpan]:
    """The span the session publishes for ``field``'s slider; an end is None while it is not known."""

    def span(session: ScopeSession, shown: _Shown) -> channel_record.SliderSpan:
        return getattr(session.channel_sliders(shown.channel), field)

    return span


def _lit_by_an_led(shown: _Shown) -> bool:
    return shown.led_board and shown.lights_an_led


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
        _published('illumination_ma'),
        {'decimals': 0, 'live': True},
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
        _published('gain_db'),
        {'decimals': 1, 'live': True},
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
        _published('exposure_ms'),
        {'decimals': 2, 'live': True},
        'Adjust camera exposure setting',
    ),
    _RowSpec(
        'frames_summed',
        'Sum',
        'SUM',
        'SUM',
        None,
        False,
        # A channel the API does not sum has no sum to set (a write is refused not_offered).
        lambda shown: shown.settings.frames_summed is not None,
        _published('frames_summed'),
        {'decimals': 0, 'integer': True},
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
        _published('video_duration_s'),
        {'decimals': 1},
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
        # A channel the API gives no threshold has none to set (a write is refused not_offered).
        lambda shown: shown.settings.composite_brightness_threshold_pct is not None,
        _published('composite_brightness_threshold_pct'),
        {'decimals': 1},
        'Minimum Composite Brightness Threshold for Composite acquisition',
    ),
)

# A channel's acquire choices, in the order shown: the mode, its words, Kivy's tooltip.
_ACQUIRE_CHOICES: tuple[tuple[AcquireMode | None, str, str], ...] = (
    (None, 'None', 'Channel not used in Protocol or Manual Composite Acquisition'),
    (AcquireMode.IMAGE, 'Image', 'Acquire image in Protocol'),
    (AcquireMode.VIDEO, 'Video', 'Acquire video in Protocol'),
)


def _swatch(color: tuple[float, float, float]) -> QIcon:
    icon = QIcon()
    width, height = _SWATCH_SIZE
    for ratio in _SWATCH_PIXEL_RATIOS:
        pixmap = QPixmap(width * ratio, height * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor.fromRgbF(*color))
        painter.drawRoundedRect(0, 0, width, height, _SWATCH_RADIUS, _SWATCH_RADIUS)
        painter.end()
        icon.addPixmap(pixmap)
    return icon


def _lightened(color: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(weight + (1.0 - weight) * _CHROME_LIGHTENING for weight in color)


def _css(color: tuple[float, float, float]) -> str:
    red, green, blue = (round(weight * 255) for weight in color)
    return f'rgb({red}, {green}, {blue})'


class _Heading(QLabel):
    """A section's heading, as Kivy's: its words over a rule, both in the channel's chrome color."""

    def __init__(self, title: str, tooltip: str) -> None:
        super().__init__(title)
        self.setToolTip(tooltip)
        self._tint: tuple[float, float, float] | None = None
        self.tint((0.5, 0.5, 0.5))

    def tint(self, color: tuple[float, float, float]) -> None:
        # Every redraw tints every heading; a style sheet set again re-polishes.
        if color == self._tint:
            return
        self._tint = color
        css = _css(color)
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
        # Each row's last write on a lane, by channel and field: until it has
        # answered, the store holds the value before it, and drawing that
        # would pull the handle back (``redraw``).
        self._row_writes: dict[tuple[str, str], Operation] = {}
        self._headings: list[_Heading] = []

        # Illumination: Enable LED, then its current.
        self._led = name_control(QToolButton(), 'LED')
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
        self._auto_gain = name_control(QCheckBox('Auto Gain/Exp'), 'AUTO_GAIN')
        self._auto_gain.setToolTip(
            'Turn on autogain/exposure for this channel\n'
            'illumination should be between 10-30 for transmitted channels\n'
            'and 50-400 for fluorescence channels\n'
            'exposure will be minimized with gain compensation'
        )
        self._auto_gain.clicked.connect(self._auto_gain_pressed)
        self._sum_hint = advisory(DEPTH_TRUNCATION_HINT)
        self._section('Camera', '', self._auto_gain, *_CAMERA_ROWS, self._sum_hint)

        # Focus.
        self._save_focus = name_control(QPushButton('Save Focus'), 'SAVE_FOCUS')
        self._save_focus.setToolTip(
            'Save the current focus for this channel; no protocol step changes'
        )
        self._save_focus.clicked.connect(self._save_focus_pressed)
        self._go_to_focus = name_control(QPushButton('Go to Focus'), 'GOTO_FOCUS')
        self._go_to_focus.setToolTip('Go to the previously saved focus')
        self._go_to_focus.clicked.connect(self._go_to_focus_pressed)
        self._to_all_steps = name_control(QPushButton('To All Steps'), 'APPLY_FOCUS_TO_STEPS')
        self._to_all_steps.setToolTip(
            'Set every protocol step in this channel to the current focus'
        )
        self._to_all_steps.clicked.connect(self._to_all_steps_pressed)
        crowded(self._save_focus, self._go_to_focus, self._to_all_steps)
        focus_row = QHBoxLayout()
        focus_row.addWidget(self._save_focus)
        focus_row.addWidget(self._go_to_focus)
        focus_row.addWidget(self._to_all_steps)
        self._focus_box = self._section('Focus', '', focus_row)

        # Protocol Settings.
        self._autofocus = name_control(QCheckBox('Auto Focus'), 'AUTOFOCUS_ENABLED')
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
        for index, (mode, words, tip) in enumerate(_ACQUIRE_CHOICES):
            choice = name_control(QRadioButton(words), f'ACQUIRE_{(mode or "none").upper()}')
            choice.setToolTip(tip)
            self._acquire.addButton(choice, index)
            acquire_row.addWidget(choice)
        self._acquire.idClicked.connect(self._acquire_pressed)
        self._section(
            'Acquire Settings', 'Choose channel activity for Protocol', acquire_row, *_ACQUIRE_ROWS
        )

        # The newest frame's histogram, then Display Properties.
        self._histogram = Histogram(session, context.live_view)
        self._histogram.setFixedHeight(_HISTOGRAM_HEIGHT)
        self._false_color = name_control(QCheckBox('False Color'), 'FALSE_COLOR')
        self._false_color.setToolTip('Apply false emission color to image')
        self._false_color.clicked.connect(self._false_color_pressed)
        self._log_histogram = name_control(QCheckBox('Log'), 'LOG_HISTOGRAM')
        self._log_histogram.setToolTip("Show the histogram's counts on a log scale")
        self._log_histogram.clicked.connect(self._log_histogram_pressed)
        display_row = QHBoxLayout()
        display_row.addWidget(self._false_color)
        display_row.addWidget(self._log_histogram)
        self._focus_score = name_control(QCheckBox('AF Score'), 'FOCUS_SCORE')
        self._focus_score.setToolTip('Show the focus score autofocus would give the live image')
        self._focus_score.clicked.connect(self._focus_score_pressed)
        display_row.addWidget(self._focus_score)
        display_row.addStretch(1)
        self._body_layout.addWidget(self._histogram)
        self._body_layout.addWidget(self._histogram.numbers)
        self._section(
            'Display Properties',
            'Histogram log display and false color channel images',
            display_row,
        )
        self._body_layout.addStretch(1)

        scroll = name_control(QScrollArea(), 'CHANNEL_PANEL')
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._open_body = scroll

        # The drawers: a title bar per channel, the open one's body under it.
        self._drawers = QVBoxLayout(self)
        self._drawers.setContentsMargins(4, 4, 4, 4)
        self._drawers.setSpacing(SECTION_HEADERS.gap_px)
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
        one_record = spec.drag_record == spec.typed_record
        row.name_parts(
            box=spec.typed_record,
            slider=f'{spec.drag_record}_SLIDER' if one_record else spec.drag_record,
        )
        row.committed.connect(functools.partial(self._row_committed, spec))
        row.typed_unread.connect(functools.partial(self._row_typed_unread, spec))
        row.released.connect(self.redraw)
        self._rows[spec.field] = (spec, row)
        return row

    # -- the API's events, on whatever thread changed the state --------------

    def _shown_channel_moved(self, shown: ShownChannel) -> None:
        ScopeSession.post_state_to_ui((self, 'settings'), lambda: self._draw_settings())

    def _settings_changed(self, changed: SettingsChanged) -> None:
        ScopeSession.post_state_to_ui((self, 'settings'), lambda: self._draw_settings())

    def _draw_settings(self) -> None:
        """The shown channel's stored settings drawn again, recorded as Kivy's drawer records it."""
        gui_logger.display(f'CHANNEL_PANEL_{self.session.shown_channel.channel}', 'settings')
        self.redraw()

    def _led_changed(self, reading: LedReading) -> None:
        ScopeSession.post_state_to_ui((self, 'shown'), lambda: self.redraw())

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'shown'), lambda: self.redraw())

    # -- drawing --------------------------------------------------------------

    def _draw_channel_bars(self) -> None:
        """A drawer's title bar per channel the unit has: its title beside a swatch of its color."""
        colors = self.session.channel_colors
        for index, record in enumerate(self.session.scope.channel_identity.channels):
            title = channel_record.channel_title(record)
            bar = QPushButton(_swatch(colors[record.key_name]), title)
            name_control(bar, f'CHANNEL_{record.key_name}')
            bar.setIconSize(QSize(*_SWATCH_SIZE))
            bar.setCheckable(True)
            # A section bar, as the left panel's: the swatch stands where its triangle stands.
            bar.setObjectName(CHANNEL_BAR_NAME)
            SECTION_HEADERS.dress(bar)
            bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            bar.setFixedHeight(SECTION_HEADERS.bar_px)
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
            f'camera={Board.CAMERA not in scope.unconnected_parts} '
            f'led_board={capabilities.led_addresses is not None} '
            f'autogain={capabilities.camera_supports_auto_gain} '
            f'gain_max={None if limits is None else limits.max_gain_db} '
            f'exposure_max={None if limits is None else limits.max_exposure_ms}',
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

        The whole panel, the channel buttons included, is grayed while the
        controls are locked (a run holding the scope, or a recording), as
        Kivy grays its whole channel panel.
        """
        session = self.session
        shown = _read_shown(session)
        settings = shown.settings
        self.setEnabled(not session.controls_lock.controls_locked)

        self._open_drawer(shown.channel)

        # Light.
        chrome = _lightened(shown.color)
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
        self._auto_gain.setVisible(shown.camera_has_auto_gain and settings.auto_gain is not None)
        with signals_blocked(self._auto_gain):
            self._auto_gain.setChecked(shown.auto_gain_applied)
        self._auto_gain.setEnabled(shown.camera_connected)
        for spec, row in self._rows.values():
            offered = spec.offered(shown)
            row.setVisible(offered)
            if not offered:
                continue
            row.set_range(spec.span(session, shown))
            # Drawn once the row's last write has answered: a release or
            # another change redraws before a lane's write is stored, and the
            # write's own redraw, after it is, draws what the store kept.
            last = self._row_writes.get((shown.channel, spec.field))
            if last is None or last.done():
                row.show_value(getattr(settings, spec.field))
            row.setEnabled(
                not spec.camera or (shown.camera_connected and not shown.auto_gain_applied)
            )
        hint = (
            self._rows['frames_summed'][1].isVisibleTo(self)
            and session.depth_advisories(shown.channel).summing
        )
        self._sum_hint.setVisible(hint)
        gui_logger.display(f'SUM_DEPTH_HINT_{shown.channel}', hint)
        self._false_color.setVisible(settings.false_color is not None)
        with signals_blocked(self._false_color):
            self._false_color.setChecked(bool(settings.false_color))
        self._histogram.numbers.setVisible(session.engineering_mode)
        self._focus_score.setVisible(session.engineering_mode)
        with signals_blocked(self._focus_score):
            self._focus_score.setChecked(session.setting('focus_score_enabled'))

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

    def _write(
        self, channel: str, label: str, lane: str | None = None, **fields: object
    ) -> Operation | None:
        """Ask the Session to store ``fields`` for ``channel``; the panel redraws from its answer.

        A setting the Session puts on the hardware runs on that hardware's
        lane, and its request is returned; every other is stored here, on
        the UI thread, as Kivy does, so a refused value is known in the input
        that typed it, and None is returned.
        """
        session = self.session
        executor = self._lane(lane)
        if executor is None:
            gui_request.run_reported(
                lambda: session.set_channel_settings(channel, **fields), self.redraw, label
            )
            return None
        return gui_request.submit_reported(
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
        request = self._write(channel, record, spec.lane, **{spec.field: written})
        if request is not None:
            self._row_writes[(channel, spec.field)] = request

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

    def _focus_score_pressed(self, checked: bool) -> None:
        gui_logger.toggle('FOCUS_SCORE', checked)
        session = self.session
        gui_request.run_reported(
            lambda: session.set_setting('focus_score_enabled', checked),
            self.redraw,
            'FOCUS_SCORE',
        )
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
            lambda: session.save_channel_focus(channel),
            self.redraw,
            f'SAVE_FOCUS_{channel}',
            lane=session.executor_bundle.worker_pool,
        )

    def _go_to_focus_pressed(self) -> None:
        channel = self.session.shown_channel.channel
        gui_logger.button(f'GOTO_FOCUS_{channel}')
        session = self.session
        gestures.submit_move(
            session, f'GOTO_FOCUS_{channel}', lambda: session.start_go_to_channel_focus(channel)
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
