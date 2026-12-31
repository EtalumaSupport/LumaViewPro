# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Post Processing section: builds over a folder of captures, Quick Enhance and Object Analysis.

Kivy's ``PostProcessingAccordion``'s six tools in Kivy's order, each a
framed box, every one open, as the Engineering section draws a plugin's
tabs: Create Video,
Stitch (quality and fast preview), Composite Generation, Z-Projection,
Quick Enhance of an image or a folder, each one call to
``session.post_processing``, and Object Analysis, whose Analyze opens
``qt.panels.post_processing_cell_count`` and whose Plot opens
``qt.panels.post_processing_graphing``, each in a popup over the window,
as Kivy's. Opening the last save folder is
the camera row's, as it is the Kivy window's.

After them, a box for each post-processor a plugin describes
(``session.post_processing.processors``): its title, its controls and a
button that asks for a folder and starts it there with the values as they
stand (``start_processor``), which checks them.

The builds and the plugins' boxes are grayed while the session locks the controls; Object Analysis
draws its own lock, as Kivy's stays live through a recording.

Every build is started through its ``start_`` member, which queues it on
the post-processing lane and returns its ``Operation`` at once, so a build
that takes minutes holds neither the worker pool nor a device lane. The
boundary reports a refusal, a failure or a stop; a progress popup, holding
the window as Kivy's, shows the build's progress while it runs, a Stop that
ends it after the unit it is on, and, when it answers, the build's own
words for what it made.

Each build asks for its folder at the press, as Kivy's folder buttons do,
and a cancel starts nothing.

The panel holds only what a person has entered and not yet sent: the
projection method, the playback rate, the overlay switch, a plugin's
values. The
Quick Enhance switches are settings, read from the session at each redraw
and written through ``set_setting``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pathlib
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRegularExpression, QSize
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.post_processing_api import Stitch, Video, ZProject
from _lumascope.modules.stitch_mode import StitchMode
from _lumascope.modules.scope_session import ScopeSession
from qt import modality
from qt.commit_box import CommitBox
from qt.control_names import name_control
from qt.panels import Panel, PanelContext, close_row, held_frames, show_kept_dialog
from qt.panels.described_controls import add_control, controls_form
from qt.panels.post_processing_cell_count import CellCountPanel
from qt.panels.post_processing_graphing import GraphingPanel
from qt.panels.post_processing_work import ask_folder, ask_image, run_build
from qt.panels.rows import centered, push_button, section_box, stacked, wrap_long_rows

if TYPE_CHECKING:
    from lumascope import DescribedProcessor, SettingsChanged

_ANALYSIS_TITLE = 'Post Processing - Object Analysis'
_PLOTTING_TITLE = 'Post Processing - Object Plotting'


# The Quick Enhance switches, in the Kivy panel's order, each with its
# label and the words its tooltip gives. The recipe's numbers are the
# recipe's alone (``QuickEnhanceSettings``), so no tooltip states one.
_ENHANCE_SWITCHES: tuple[tuple[str, str, str], ...] = (
    (
        'auto_levels_enabled',
        'Auto-levels',
        'Stretch the brightness: the dimmest pixels black, the brightest white.',
    ),
    ('gamma_enabled', 'Gamma', 'Brighten the midtones a little.'),
    (
        'illumination_correction_enabled',
        'Even illumination',
        'Even out light brighter in one part of the field than another.',
    ),
    ('denoise_enabled', 'Denoise', 'Smooth pixel noise with a small median filter.'),
    ('sharpen_enabled', 'Sharpen', 'Sharpen fine detail where the image has signal.'),
)

# A stitch mode's words on its button and in the progress line.
_STITCH_WORDS = {
    StitchMode.QUALITY: 'Quality Stitch',
    StitchMode.FAST_PREVIEW: 'Fast Preview Stitch',
}

_STITCH_TIPS = {
    StitchMode.QUALITY: (
        'Quality uses bounded local registration only when stage data shows real overlap. '
        'At 0% overlap, both modes fall back to stage placement. '
        'Source pixels and colors are preserved either way.'
    ),
    StitchMode.FAST_PREVIEW: (
        'Fast Preview uses bounded FFT registration for rapid visual review. '
        'At 0% overlap, both modes fall back to stage placement. '
        'Source pixels and colors are preserved either way.'
    ),
}


def _page(title: str, *rows) -> QGroupBox:
    """A tool's framed box, titled ``title``: ``rows`` (widgets or layouts) one under another."""
    page = section_box(title)
    layout = QVBoxLayout(page)
    for row in rows:
        if isinstance(row, QWidget):
            layout.addWidget(row)
        else:
            layout.addLayout(row)
    return page


def _labeled(words: str, widget: QWidget, tooltip: str) -> QWidget:
    """Kivy's labeled row: ``words`` in a 120-wide label, then ``widget``."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(words)
    label.setToolTip(tooltip)
    label.setFixedWidth(120)
    layout.addWidget(label)
    layout.addWidget(widget)
    layout.addStretch(1)
    return row


def _column(*rows: QWidget) -> QWidget:
    """``rows`` one under another, each as wide as the widest, so what they hold lines up."""
    column = QWidget()
    layout = QVBoxLayout(column)
    layout.setContentsMargins(0, 0, 0, 0)
    for row in rows:
        layout.addWidget(row)
    return column


def _switch_row(words: str, switch: QCheckBox, tooltip: str) -> QWidget:
    """A Quick Enhance row, as Kivy's: the switch's words left, its box right."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(words)
    label.setToolTip(tooltip)
    layout.addWidget(label, 1)
    layout.addWidget(switch)
    return row


def _switch_name(step: str) -> str:
    """What the Quick Enhance switch for ``step`` is recorded and named as."""
    return f'QUICK_ENHANCE_{step.upper()}'


class PostProcessingPanel(Panel):
    title = 'Post Processing'
    log_item = 'POST_PROCESSING'
    order = 60

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        post = self.session.post_processing

        self._method = name_control(QComboBox(), 'ZPROJECTION_METHOD')
        self._method.setToolTip('Select projection type')
        for method in post.projection_methods():
            self._method.addItem(method.label, method)
        self._method.setCurrentIndex(self._method.findData(ZProject.method))
        self._method.activated.connect(
            lambda index: gui_logger.select('ZPROJECTION_METHOD', self._method.currentData())
        )
        zproject_page = _page(
            'Z-Projection',
            centered(
                push_button(
                    'Z-Project Folder...',
                    'Creates single image from Z-stacks',
                    'RUN_ZPROJECTION',
                    self._zproject,
                )
            ),
            _labeled('Method', self._method, 'Select projection type'),
        )

        stitch_page = _page(
            'Stitch',
            stacked(
                *(
                    push_button(
                        _STITCH_WORDS.get(mode, str(mode)),
                        _STITCH_TIPS.get(mode, ''),
                        f'RUN_STITCHER_{mode.upper()}',
                        lambda m=mode: self._stitch(m),
                    )
                    for mode in post.stitch_modes()
                )
            ),
        )

        composite_page = _page(
            'Composite Generation',
            centered(
                push_button(
                    'Create Composites...',
                    'Combine fluorescence images and one transmitted image in Protocol data folder',
                    'RUN_COMPOSITE_GEN',
                    self._composite,
                )
            ),
        )

        # Kivy's integer filter: digits only; blank is the recording's own timing.
        self._fps = name_control(CommitBox(), 'VIDEO_GEN_FPS')
        self._fps.holds_number('999')
        self._fps.setValidator(QRegularExpressionValidator(QRegularExpression('[0-9]*'), self))
        self._fps.setPlaceholderText('auto')
        fps_tip = (
            'Playback FPS for video creation\n(blank = as recorded: each frame at its own time)'
        )
        self._fps.setToolTip(fps_tip)
        self._fps.committed.connect(lambda text: gui_logger.text_input('VIDEO_GEN_FPS', text))
        overlay_tip = 'Add real time values to lower left corner of video'
        self._overlay = name_control(QCheckBox(), 'VIDEO_TIMESTAMP_OVERLAY_BTN')
        self._overlay.setToolTip(overlay_tip)
        self._overlay.setChecked(Video.timestamp_overlay)
        self._overlay.clicked.connect(
            lambda checked: gui_logger.toggle('VIDEO_TIMESTAMP_OVERLAY_BTN', checked)
        )
        video_page = _page(
            'Create Video',
            centered(
                push_button(
                    'Create Video...',
                    'Combines sequential images into a video file',
                    'RUN_VIDEO_GEN',
                    self._video,
                )
            ),
            _labeled('Frames/Second', self._fps, fps_tip),
            _labeled('Overlay Timestamp', self._overlay, overlay_tip),
        )

        # Kivy's two buttons, then a row per switch: its words left, its box right.
        switch_rows = []
        self._switches: dict[str, QCheckBox] = {}
        for step, words, tip in _ENHANCE_SWITCHES:
            switch = name_control(QCheckBox(), _switch_name(step))
            switch.setToolTip(tip)
            switch.clicked.connect(lambda checked, s=step: self._switch(s, checked))
            self._switches[step] = switch
            switch_rows.append(_switch_row(words, switch, tip))
        enhance_page = _page(
            'Quick Enhance',
            stacked(
                push_button('Enhance image...', '', 'QUICK_ENHANCE_IMAGE', self._enhance_image),
                push_button('Enhance folder...', '', 'QUICK_ENHANCE_FOLDER', self._enhance_folder),
            ),
            centered(_column(*switch_rows)),
        )
        self._enhance_page = name_control(enhance_page, 'QUICK_ENHANCE')
        # True from a Quick Enhance's send to its answer: Kivy grays the section meanwhile.
        self._enhancing = False

        # Object Analysis's two popups over the window, as Kivy's: Analyze
        # counts, Plot graphs a count's results.
        self.object_analysis = CellCountPanel(context)
        self.object_plotting = GraphingPanel(self.session)
        # Each popup, by its title, made at its first open.
        self._popups: dict[str, QDialog] = {}
        analysis_page = _page(
            'Object Analysis',
            stacked(
                push_button(
                    'Analyze',
                    'Count and measure objects in images',
                    'OPEN_CELL_COUNT',
                    self.open_cell_count,
                ),
                push_button('Plot', '', 'OPEN_GRAPHING', self.open_graphing),
            ),
        )
        # Each tool's box by its title, in Kivy's order.
        self.boxes: dict[str, QGroupBox] = {
            box.title(): box
            for box in (
                video_page,
                stitch_page,
                composite_page,
                zproject_page,
                enhance_page,
                analysis_page,
            )
        }
        # Each plugin's box by its plugin, never by its title, which another box may have too.
        self.plugin_boxes: dict[str, QGroupBox] = {
            processor.plugin_name: self._plugin_box(processor) for processor in post.processors
        }
        # What a person works, grayed together while the session locks it.
        self._locked = (
            video_page,
            stitch_page,
            composite_page,
            zproject_page,
            *self.plugin_boxes.values(),
        )

        # The boxes one under another at the section's own padding, each as
        # tall as its controls, the rest of the section empty below them.
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for box in (*self.boxes.values(), *self.plugin_boxes.values()):
            layout.addWidget(box)
        layout.addStretch(1)

        self.session.add_status_listener(self._status_edge)
        self.session.add_settings_listener(self._settings_stored)
        self.redraw()

    # -- what a person does ------------------------------------------------

    def open_cell_count(self) -> QDialog:
        """Open Object Analysis over the window, as Kivy's popup."""
        gui_logger.button('OPEN_CELL_COUNT')
        return self._popup(_ANALYSIS_TITLE, 'CELL_COUNT', self.object_analysis)

    def open_graphing(self) -> QDialog:
        """Open Object Plotting over the window, as Kivy's popup; its graph is first drawn before its first open."""
        gui_logger.button('OPEN_GRAPHING')
        if _PLOTTING_TITLE not in self._popups:
            self.object_plotting.show_graph()
        return self._popup(_PLOTTING_TITLE, 'GRAPHING', self.object_plotting)

    def _popup(self, title: str, name: str, content: QWidget) -> QDialog:
        """Show the popup ``name``, titled ``title``, over the window, 85% of it, as Kivy's; made, holding ``content``, at its first open."""
        dialog = self._popups.get(title)
        if dialog is None:
            dialog = name_control(QDialog(self.window()), name)
            dialog.setWindowTitle(title)
            modality.hold(dialog)
            layout = QVBoxLayout(dialog)
            layout.addWidget(content)
            # Held in the window, the popup has no title bar and a click
            # outside it is kept from the window: its Close is the way out.
            layout.addWidget(close_row(dialog, f'CLOSE_{name}'))
            dialog.finished.connect(lambda _result: gui_logger.dialog_closed(title))
            self._popups[title] = dialog
        window = self.window()
        show_kept_dialog(dialog, QSize(round(window.width() * 0.85), round(window.height() * 0.85)))
        return dialog

    def _ask(self, context: str, operation: PostProcessingOperation) -> pathlib.Path | None:
        return ask_folder(self, self.session, context, operation)

    def _zproject(self) -> None:
        folder = self._ask('apply_zprojection_to_folder', PostProcessingOperation.Z_PROJECTION)
        if folder is None:
            return
        method = self._method.currentData()
        post = self.session.post_processing
        gui_logger.button('RUN_ZPROJECTION', f'path={folder}')
        run_build(
            self,
            self.session,
            label='RUN_ZPROJECTION',
            title='Z-Projection',
            words='Generating Z-Projection images...',
            target=folder,
            start=lambda path, progress: post.start_build(
                path, zproject=ZProject(method=method), on_progress=progress
            ),
        )

    def _stitch(self, mode: StitchMode) -> None:
        folder = self._ask('apply_stitching_to_folder', PostProcessingOperation.STITCH)
        if folder is None:
            return
        post = self.session.post_processing
        title = _STITCH_WORDS.get(mode, str(mode))
        gui_logger.button('RUN_STITCHER', f'path={folder} mode={mode}')
        run_build(
            self,
            self.session,
            label='RUN_STITCHER',
            title=title,
            words=(
                f'Running {title}.\n'
                'Estimating remaining time after the first tile group.\n'
                'Source pixels and channel colors are preserved.'
            ),
            target=folder,
            start=lambda path, progress: post.start_build(
                path, stitch=Stitch(mode=mode), on_progress=progress
            ),
        )

    def _composite(self) -> None:
        folder = self._ask('apply_composite_gen_to_folder', PostProcessingOperation.COMPOSITE)
        if folder is None:
            return
        post = self.session.post_processing
        gui_logger.button('RUN_COMPOSITE_GEN', f'path={folder}')
        run_build(
            self,
            self.session,
            label='RUN_COMPOSITE_GEN',
            title='Composite Image Generation',
            words='Generating composite images...',
            target=folder,
            start=lambda path, progress: post.start_build(
                path, composite=True, on_progress=progress
            ),
        )

    def _video(self) -> None:
        folder = self._ask('apply_video_gen_to_folder', PostProcessingOperation.VIDEO)
        if folder is None:
            return
        # The box's text as typed: the build reads a blank as the recording's
        # own timing and judges any other text as the playback rate.
        fps = self._fps.text()
        overlay = self._overlay.isChecked()
        post = self.session.post_processing
        gui_logger.button('RUN_VIDEO_GEN', f'path={folder}')
        run_build(
            self,
            self.session,
            label='RUN_VIDEO_GEN',
            title='Video Builder',
            words='Generating video(s)...',
            target=folder,
            start=lambda path, progress: post.start_build(
                path,
                video=Video(frame_rate_fps=fps, timestamp_overlay=overlay),
                on_progress=progress,
            ),
        )

    def _plugin_box(self, processor: DescribedProcessor) -> QGroupBox:
        """A plugin's post-processor, framed as the tools are: its controls, then the button that starts it."""
        readers: dict[str, Callable[[], object]] = {}
        start = centered(
            push_button(
                processor.button,
                '',
                f'{processor.plugin_name}.RUN_PROCESSOR',
                lambda: self._run_processor(processor, readers),
            )
        )
        if not processor.controls:
            return _page(processor.title, start)
        holder = QWidget()
        form = controls_form(holder)
        for control in processor.controls:
            add_control(
                control,
                form,
                readers,
                processor.plugin_name,
                named_in=f'{processor.plugin_name}.PROCESSOR',
            )
        wrap_long_rows(form)
        return _page(processor.title, holder, start)

    def _run_processor(
        self, processor: DescribedProcessor, readers: dict[str, Callable[[], object]]
    ) -> None:
        plugin = processor.plugin_name
        folder = self._ask(f'run_{plugin}_on_folder', PostProcessingOperation.PLUGIN_PROCESSING)
        if folder is None:
            return
        values = {key: read() for key, read in readers.items()}
        post = self.session.post_processing
        gui_logger.button(f'{plugin}.RUN_PROCESSOR', f'path={folder}')
        run_build(
            self,
            self.session,
            label=f'PLUGIN_PROCESSOR:{plugin}',
            title=processor.title,
            words=f'Running {processor.title}...',
            target=folder,
            start=lambda path, progress: post.start_processor(
                plugin, path, values=values, on_progress=progress
            ),
        )

    def _enhance_image(self) -> None:
        chosen = ask_image(
            self,
            self.session,
            'Select an image to enhance',
            'load_quick_enhance_input_image',
            PostProcessingOperation.QUICK_ENHANCE,
        )
        if chosen is not None:
            self.enhance(chosen)

    def _enhance_folder(self) -> None:
        folder = self._ask('apply_quick_enhance_to_folder', PostProcessingOperation.QUICK_ENHANCE)
        if folder is not None:
            self.enhance(folder)

    def enhance(self, target: pathlib.Path) -> None:
        """Quick Enhance ``target``, an image or a folder; each image is shown briefly as it is saved."""
        post = self.session.post_processing
        self._enhancing = True
        gui_logger.display('QUICK_ENHANCE', 'busy')
        self.redraw()

        def done(_result: object) -> None:
            self._enhancing = False
            gui_logger.display('QUICK_ENHANCE', 'idle')
            self.redraw()

        run_build(
            self,
            self.session,
            label='ENHANCE',
            title='Enhance',
            words='',
            target=target,
            start=lambda path, progress: post.start_enhance(
                path, on_progress=progress, on_derived_image=self._derived
            ),
            on_done=done,
        )

    def _derived(self, image: np.ndarray, significant_bits: int) -> None:
        # Called on the lane as each enhanced image is saved, held as a run's
        # frame is, the newest only; the copy is the view's, since the build
        # may reuse its buffer.
        held_frames.hold(
            self.context.live_view,
            image.copy(),
            significant_bits,
            held_frames.BRIEF_HOLD_S,
            None,
            label=None,
            reported_as=None,
        )

    def _switch(self, step: str, enabled: bool) -> None:
        gui_logger.toggle(_switch_name(step), enabled)
        path = f'quick_enhance.{step}'
        gui_request.run_reported(
            lambda: self.session.set_setting(path, enabled),
            self.redraw,
            _switch_name(step),
        )

    def _status_edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'status'), lambda: self.redraw())

    def _settings_stored(self, changed: SettingsChanged) -> None:
        if any(path.startswith('quick_enhance') for path in changed.paths):
            ScopeSession.post_state_to_ui((self, 'settings'), lambda: self.redraw())

    def redraw(self) -> None:
        session = self.session
        locked = session.controls_lock.controls_locked
        for widget in self._locked:
            widget.setEnabled(not locked)
        self._enhance_page.setEnabled(not locked and not self._enhancing)
        for step, switch in self._switches.items():
            switch.setChecked(bool(session.setting(f'quick_enhance.{step}')))

    def close_panel(self) -> None:
        for dialog in self._popups.values():
            dialog.close()
        self.object_analysis.close_panel()
        self.object_plotting.close_panel()
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_stored)
