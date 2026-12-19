# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The settings the Qt panels show as a check box or a picker, one row each, and the one way they are drawn and written.

A row names a setting's dotted path, the record a person's change writes
(``gui_logger``), and for a picker how a value is labeled; the values a
picker offers are the session's (``ScopeSession.setting_range``). ``SettingRows`` makes each row's widget, shows the stored value
on it at each redraw, and hands a person's change to
``ScopeSession.set_setting`` through ``gui_request.run_reported``, on the
UI thread as Kivy's: the store judges the value, a refusal is reported as the
person's answer, and the redraw
shows what is stored. A widget never keeps a value of its own.

The rows are the Kivy panels' (``ui/setting_controls.py``), which this
package may not import; a label is display only, so the two toolkits may
word a choice differently with no migration.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.image_mode import (
    ImageMode,
    OutputFormat,
    RecordingFormat,
)

if typing.TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession


@dataclasses.dataclass(frozen=True)
class Toggle:
    """A setting shown on and off by one check box; a change is recorded as ``TOGGLE <record>``."""

    path: str
    record: str
    text: str
    tip: str = ''


@dataclasses.dataclass(frozen=True)
class Picker:
    """A setting chosen from the choices the session offers for it, each shown as ``label(value)``; a pick is recorded as ``SELECT <record>``.

    The choices are ``ScopeSession.setting_range(path).choices``, in their
    order. ``label`` takes any value the store may hold, a choice or not, so
    a value another client stored off the choices is shown as itself.
    """

    path: str
    record: str
    text: str
    label: Callable[[object], str]
    tip: str = ''


SettingRow = Toggle | Picker


# The output-format pickers' labels.
OUTPUT_FORMAT_LABELS = {
    OutputFormat.TIFF: 'TIFF',
    OutputFormat.OME_TIFF: 'OME-TIFF',
    OutputFormat.HYPERSTACK: 'Hyperstack',
    OutputFormat.JPG: 'JPG',
}

# The recording format picker's labels.
RECORDING_FORMAT_LABELS = {
    RecordingFormat.MP4: 'MP4',
    RecordingFormat.FRAMES: 'Frames',
    RecordingFormat.HYPERSTACK: 'Hyperstack',
}


def _named_depth(full_depth_bits: int | None) -> str | None:
    """``'12-bit'`` where a full-depth mode keeps more than 8 bits, else None.

    On an 8-bit camera "Scientific (8-bit)" beside "8-bit" would read as the
    same choice; what a full-depth mode adds there is a sum's or a binned
    frame's range, which the tip says.
    """
    if full_depth_bits is None or full_depth_bits <= 8:
        return None
    return f'{full_depth_bits}-bit'


def image_mode_labels(full_depth_bits: int | None) -> dict[ImageMode, str]:
    """The image mode picker's labels, for a camera whose full-depth modes keep ``full_depth_bits``.

    ``full_depth_bits`` is ``ScopeCapabilities.camera_full_depth_bits``. The
    mode is set through the camera's member, not as a row, so these are
    read by the panel itself.
    """
    depth = _named_depth(full_depth_bits) or 'full depth'
    return {
        ImageMode.EIGHT_BIT: '8-bit',
        ImageMode.SCIENTIFIC: f'Scientific ({depth})',
        ImageMode.SCALED: f'Scaled ({depth})',
        ImageMode.FALSE_COLOR_RGB: f'RGB ({depth})',
    }


def image_mode_tip(full_depth_bits: int | None) -> str:
    """The image mode picker's tip, naming the depth a full-depth mode keeps as its labels do."""
    depth = _named_depth(full_depth_bits)
    kept = f"the camera's {depth} pixels" if depth else 'the pixel depth the camera delivers'
    return (
        'How images are saved: 8-bit; or at full depth, keeping\n'
        f'{kept} (more for a sum or a binned frame):\n'
        'scientific (right-aligned, dark in Windows), scaled\n'
        '(bright everywhere) or RGB (false color).'
    )


def _label_of(labels: dict) -> Callable[[object], str]:
    """A label from ``labels``, or the stored value itself when it is not one of them."""
    return lambda value: labels.get(value, str(value))


def _percent(value: object) -> str:
    """``10%`` for 10 or 10.0, ``12.5%`` for 12.5: a stored value shown as itself."""
    return f'{float(value):g}%'


LIVE_IMAGE_FORMAT = Picker(
    'image_output_format.live',
    'LIVE_IMAGE_OUTPUT_FORMAT',
    'Live image format',
    _label_of(OUTPUT_FORMAT_LABELS),
    'TIFF / OME-TIFF (scientific, full depth) or JPG (8-bit, lossy,\n'
    'displayed color baked in) for a live capture',
)
SEQUENCED_IMAGE_FORMAT = Picker(
    'image_output_format.run',
    'SEQUENCED_IMAGE_OUTPUT_FORMAT',
    'Sequenced image format',
    _label_of(OUTPUT_FORMAT_LABELS),
    "TIFF, OME-TIFF, Hyperstack or JPG for a protocol's captures.\n"
    'Hyperstack saves each well as one OME-TIFF stack after the run.\n'
    'JPG is 8-bit lossy with no embedded metadata and cannot be used\n'
    'for composite or stitch.',
)
VIDEO_RECORDING_FORMAT = Picker(
    'video_recording_format',
    'VIDEO_RECORDING_FORMAT',
    'Video recording format',
    _label_of(RECORDING_FORMAT_LABELS),
)
SHOW_TOOLTIPS = Toggle(
    'show_tooltips', 'SHOW_TOOLTIPS', 'Show tooltips', 'Show a hint while hovering over a control'
)

# The Advanced Settings rows, by the section they are shown in.
GENERAL_ROWS: tuple[SettingRow, ...] = (
    Toggle(
        'motion.restore_after_home',
        'RESTORE_AFTER_HOME',
        'Restore focus and objective after home',
        'After a home, turn the turret back to its objective and return the\n'
        'focus to where it was. Off: the focus stays at the bottom and the\n'
        'turret on position 1.',
    ),
)
STIMULATION_ROW = Toggle(
    'stimulation_enabled',
    'STIMULATION_ENABLED',
    'Stimulation settings',
    'Enable stimulation features globally',
)
VIDEO_TIMESTAMP_ROW = Toggle(
    'video.timestamp_overlay',
    'VIDEO_TIMESTAMP_OVERLAY',
    'Video timestamp overlay',
    'Burn the capture timestamp into each video frame.\n'
    'Applies to manual recordings and protocol video steps.',
)
PROTOCOL_ROWS: tuple[SettingRow, ...] = (
    Toggle(
        'protocol_led_on',
        'PROTOCOL_LED_ON',
        'Preview LED when stepping',
        "Keep the step's LED on while manually navigating through protocol\n"
        'steps. Does not affect the LED during a protocol scan.',
    ),
    Toggle(
        'keep_led_between_steps',
        'KEEP_LED_BETWEEN_STEPS',
        'Keep LED on across moves',
        'During a protocol scan, keep the LED on while the stage moves between\n'
        'steps instead of switching it off and back on.',
    ),
)
# The stage map's marks: shown while a run holds the scope, as Kivy's row,
# the one Advanced Settings row its run lock leaves live.
SHOW_STEP_LOCATIONS = Toggle(
    'show_step_locations',
    'SHOW_STEP_LOCATIONS',
    'Show step locations',
    'Show a yellow cross at each step',
)
# Shown only on a scope with an XY stage.
STAGE_ROWS: tuple[SettingRow, ...] = (
    Picker(
        'tiling_overlap_pct',
        'TILING_OVERLAP',
        'Tiling overlap',
        _percent,
        'Tile overlap percentage for acquisition tiling',
    ),
    SHOW_STEP_LOCATIONS,
)
# Last in the Protocol section, after the stage rows, as in Kivy's.
SEPARATE_FOLDERS_ROW = Toggle(
    'separate_folder_per_channel',
    'SEPARATE_FOLDERS',
    'Save channels in separate folders',
    "Save each channel's images in a folder of its own",
)


def slider_ends(session: ScopeSession, path: str) -> tuple[int, int]:
    """A whole-number slider's travel for the setting at ``path``: its range's ends, for display."""
    limits = session.setting_range(path).limits
    return int(limits.min), int(limits.max)


def show_row(field: QWidget, shown: bool) -> None:
    """Show or hide the form row ``field`` is in, label and spacing with it."""
    form = field.parentWidget().layout()
    if isinstance(form, QFormLayout):
        form.setRowVisible(field, shown)
    else:
        field.setVisible(shown)


class SettingRows:
    """The widgets of a set of rows over one session: made once, shown at each redraw, written on a person's change.

    ``redraw`` is the owning panel's: it runs on the UI thread after each
    write, whatever its outcome, and is expected to call ``show``.
    """

    def __init__(self, session: ScopeSession, redraw: Callable[[], None]) -> None:
        self._session = session
        self._redraw = redraw
        # Row -> its widget, and for a picker the value each item stands for.
        self._widgets: dict[SettingRow, QWidget] = {}
        self._items: dict[Picker, list[object]] = {}

    def widget(self, row: SettingRow) -> QWidget:
        """The row's widget, made on first ask: a check box for a toggle, a combo box for a picker."""
        made = self._widgets.get(row)
        if made is not None:
            return made
        if isinstance(row, Toggle):
            box = QCheckBox()
            # clicked fires for a person's click only, never for setChecked.
            box.clicked.connect(lambda checked, r=row: self._toggled(r, checked))
            made = box
        else:
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            # activated fires for a person's pick only, never for setCurrentIndex.
            combo.activated.connect(lambda index, r=row: self._picked(r, index))
            made = combo
        self._widgets[row] = made
        return made

    def show(self) -> None:
        """Show each row's stored value."""
        for row, widget in self._widgets.items():
            stored = self._session.setting(row.path)
            if isinstance(row, Toggle):
                typing.cast(QCheckBox, widget).setChecked(bool(stored))
                continue
            combo = typing.cast(QComboBox, widget)
            # A stored value off the choices is shown as itself, as an item
            # of its own, so the picker never names a value not stored.
            values = list(self._session.setting_range(row.path).choices)
            if stored not in values:
                values.append(stored)
            if values != self._items.get(row):
                self._items[row] = values
                combo.clear()
                combo.addItems([row.label(value) for value in values])
            combo.setCurrentIndex(values.index(stored))

    def _toggled(self, row: Toggle, checked: bool) -> None:
        gui_logger.toggle(row.record, checked)
        self._write(row, checked)

    def _picked(self, row: Picker, index: int) -> None:
        value = self._items[row][index]
        gui_logger.select(row.record, row.label(value))
        self._write(row, value)

    def _write(self, row: SettingRow, value: object) -> None:
        session = self._session
        gui_request.run_reported(
            lambda: session.set_setting(row.path, value), self._redraw, row.record
        )
