# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Post Processing section: builds over a folder of captures, Quick Enhance and Object Analysis.

Kivy's ``PostProcessingAccordion``: a nested accordion of six sections in
Kivy's order, Create Video open at start, a person's open of each recorded
as Kivy's (``POST_PROCESSING_TOOL``, the section's item): Create Video,
Stitch (quality and fast preview), Composite Generation, Z-Projection,
Quick Enhance of an image or a folder, each one call to
``session.post_processing``, and Object Analysis, whose Analyze opens
``qt.panels.post_processing_cell_count`` and whose Plot opens
``qt.panels.post_processing_graphing``, each in a popup over the window,
as Kivy's. Opening the last save folder is
the camera row's, as it is the Kivy window's.

The builds are greyed while the session locks the controls; Object Analysis
draws its own lock, as Kivy's stays live through a recording.

Every build runs on the post-processing lane, where its member runs inline,
as the Kivy window runs it, so a build that takes minutes holds neither the
worker pool a Stop goes through nor a device lane. The boundary reports a
refusal or a failure; a progress popup, modal over the window as Kivy's,
shows the build's progress while it runs and, when it answers, the build's
own words for what it made.

Each build asks for its folder at the press, as Kivy's folder buttons do,
and a cancel starts nothing.

The panel holds only what a person has entered and not yet sent: the
projection method, the playback rate, the overlay switch. The
Quick Enhance switches are settings, read from the session at each redraw
and written through ``update_settings``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pathlib

import numpy as np
from PySide6.QtCore import QRegularExpression, Qt
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.image_utils import IMAGE_SUFFIXES
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.post_processing_api import ZProject
from _lumascope.modules.stitch_mode import StitchMode
from _lumascope.modules.ui_queue import schedule_ui, schedule_ui_latest
from qt.commit_box import CommitBox
from qt.logged_sections import LoggedSections
from qt.panels import Panel, PanelContext, Section
from qt.panels.post_processing_cell_count import CellCountPanel
from qt.panels.post_processing_graphing import GraphingPanel
from qt.panels.post_processing_work import ask_folder, button, run_build
from qt.panels.rows import narrow

if TYPE_CHECKING:
    from lumascope import SettingsChanged

# The image dialog's filter: every image the project reads, as Kivy's.
_IMAGES = f'Images ({" ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))})'

_ANALYSIS_TITLE = 'Post Processing - Object Analysis'
_PLOTTING_TITLE = 'Post Processing - Object Plotting'

# How long an enhanced image stays in the live view as it is saved.
_HELD_S = 1.0

# The Quick Enhance switches, in the Kivy panel's order, each with its
# label and the words its tooltip gives.
_ENHANCE_SWITCHES: tuple[tuple[str, str, str], ...] = (
    (
        'auto_levels_enabled',
        'Auto-levels',
        'Stretch the brightness: the dimmest 1% black, the brightest 1% white.',
    ),
    ('gamma_enabled', 'Gamma', 'Brighten the midtones a little.'),
    (
        'illumination_correction_enabled',
        'Even illumination',
        'Even out light brighter in one part of the field than another.',
    ),
    ('denoise_enabled', 'Denoise', 'Smooth pixel noise with a 3-pixel median.'),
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


# Tall enough for the open section under the six titles.
TOOLS_MIN_HEIGHT = 420


def _page(*rows) -> QWidget:
    """A section's page: ``rows`` (widgets or layouts) one under another, the rest of its height empty."""
    page = QWidget()
    layout = QVBoxLayout(page)
    for row in rows:
        if isinstance(row, QWidget):
            layout.addWidget(row)
        else:
            layout.addLayout(row)
    layout.addStretch(1)
    return page


def _labelled(words: str, widget: QWidget, tooltip: str) -> QWidget:
    """Kivy's labelled row: ``words`` in a 120-wide label, then ``widget``."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    label = QLabel(words)
    label.setToolTip(tooltip)
    label.setFixedWidth(120)
    layout.addWidget(label)
    layout.addWidget(widget, 1)
    return row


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


class PostProcessingPanel(Panel):
    title = 'Post Processing'
    log_item = 'POST_PROCESSING'
    order = 60

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        post = self.session.post_processing

        self._method = QComboBox()
        self._method.setToolTip('Select projection type')
        for method in post.projection_methods():
            self._method.addItem(str(method), method)
        self._method.setCurrentIndex(self._method.findData(ZProject.method))
        self._method.activated.connect(
            lambda index: gui_logger.select('ZPROJECTION_METHOD', self._method.currentData())
        )
        zproject_page = _page(
            narrow(
                button('Z-Project Folder...', 'Creates single image from Z-stacks', self._zproject)
            ),
            _labelled('Method', self._method, 'Select projection type'),
        )

        stitch_page = _page(
            *(
                narrow(
                    button(
                        _STITCH_WORDS.get(mode, str(mode)),
                        _STITCH_TIPS.get(mode, ''),
                        lambda m=mode: self._stitch(m),
                    )
                )
                for mode in post.stitch_modes()
            )
        )

        composite_page = _page(
            narrow(
                button(
                    'Create Composites...',
                    'Combine fluorescence images and one transmitted image in Protocol data folder',
                    self._composite,
                )
            )
        )

        # Kivy's integer filter: digits only; blank is the recording's own timing.
        self._fps = CommitBox()
        self._fps.setValidator(QRegularExpressionValidator(QRegularExpression('[0-9]*'), self))
        self._fps.setPlaceholderText('auto')
        fps_tip = (
            'Playback FPS for video creation\n(blank = as recorded: each frame at its own time)'
        )
        self._fps.setToolTip(fps_tip)
        self._fps.committed.connect(lambda text: gui_logger.text_input('VIDEO_GEN_FPS', text))
        overlay_tip = 'Add real time values to lower left corner of video'
        self._overlay = QCheckBox()
        self._overlay.setToolTip(overlay_tip)
        self._overlay.setChecked(True)
        self._overlay.clicked.connect(
            lambda checked: gui_logger.toggle('VIDEO_TIMESTAMP_OVERLAY_BTN', checked)
        )
        video_page = _page(
            narrow(
                button(
                    'Create Video...', 'Combines sequential images into a video file', self._video
                )
            ),
            _labelled('Frames/Second', self._fps, fps_tip),
            _labelled('Overlay Timestamp', self._overlay, overlay_tip),
        )

        # Kivy's two buttons, then a row per switch: its words left, its box right.
        switch_rows = []
        self._switches: dict[str, QCheckBox] = {}
        for step, words, tip in _ENHANCE_SWITCHES:
            switch = QCheckBox()
            switch.setToolTip(tip)
            switch.clicked.connect(lambda checked, s=step: self._switch(s, checked))
            self._switches[step] = switch
            switch_rows.append(narrow(_switch_row(words, switch, tip)))
        enhance_page = _page(
            narrow(button('Enhance image...', '', self._enhance_image)),
            narrow(button('Enhance folder...', '', self._enhance_folder)),
            *switch_rows,
        )
        self._enhance_page = enhance_page
        # True from a Quick Enhance's send to its answer: Kivy greys the section meanwhile.
        self._enhancing = False

        # Object Analysis's two popups over the window, as Kivy's: Analyze
        # counts, Plot graphs a count's results.
        self.object_analysis = CellCountPanel(context)
        self.object_plotting = GraphingPanel(self.session)
        # Each popup, by its title, made at its first open.
        self._popups: dict[str, QDialog] = {}
        analysis_page = _page(
            narrow(button('Analyze', 'Count and measure objects in images', self.open_cell_count)),
            narrow(button('Plot', '', self.open_graphing)),
        )
        sections = [
            Section('Create Video', 'VIDEO', video_page),
            Section('Stitch', 'STITCH', stitch_page),
            Section('Composite Generation', 'COMPOSITE', composite_page),
            Section('Z-Projection', 'Z_PROJECTION', zproject_page),
            Section('Quick Enhance', 'QUICK_ENHANCE', enhance_page),
            Section('Object Analysis', 'OBJECT_ANALYSIS', analysis_page),
        ]
        if not self.session.scope.capabilities.has_xy_stage:
            # A stitch needs tiles, which need a stage: Kivy hides the section.
            sections = [section for section in sections if section.log_item != 'STITCH']
        self.tools = LoggedSections('POST_PROCESSING_TOOL', sections)
        self.tools.setMinimumHeight(TOOLS_MIN_HEIGHT)
        # What a person works, greyed together while the session locks it.
        self._locked = (
            video_page,
            stitch_page,
            composite_page,
            zproject_page,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tools, 1)

        self.session.add_status_listener(self._status_edge)
        self.session.add_settings_listener(self._settings_stored)
        self.redraw()

    # -- what a person does ------------------------------------------------

    def open_cell_count(self) -> QDialog:
        """Open Object Analysis over the window, as Kivy's popup."""
        gui_logger.button('OPEN_CELL_COUNT')
        return self._popup(_ANALYSIS_TITLE, self.object_analysis)

    def open_graphing(self) -> QDialog:
        """Open Object Plotting over the window, as Kivy's popup; its graph is first drawn before its first open."""
        gui_logger.button('OPEN_GRAPHING')
        if _PLOTTING_TITLE not in self._popups:
            self.object_plotting.show_graph()
        return self._popup(_PLOTTING_TITLE, self.object_plotting)

    def _popup(self, title: str, content: QWidget) -> QDialog:
        """Show the popup titled ``title`` over the window, 85% of it, as Kivy's; made, holding ``content``, at its first open."""
        dialog = self._popups.get(title)
        if dialog is None:
            dialog = QDialog(self.window())
            dialog.setWindowTitle(title)
            dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            layout = QVBoxLayout(dialog)
            layout.addWidget(content)
            dialog.finished.connect(lambda _result: gui_logger.dialog_closed(title))
            self._popups[title] = dialog
        window = self.window()
        dialog.resize(round(window.width() * 0.85), round(window.height() * 0.85))
        gui_logger.dialog(title, '')
        dialog.show()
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
            build=lambda path, progress: post.zproject(path, method=method, on_progress=progress),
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
            build=lambda path, progress: post.stitch(path, mode=mode, on_progress=progress),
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
            build=lambda path, progress: post.composite(path, on_progress=progress),
        )

    def _video(self) -> None:
        folder = self._ask('apply_video_gen_to_folder', PostProcessingOperation.VIDEO)
        if folder is None:
            return
        # Blank, or 'auto' as the hint reads, is the recording's own timing;
        # any other text is the person's playback rate, which the build judges.
        typed = self._fps.text().strip()
        fps = None if typed.lower() in ('', 'auto') else typed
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
            build=lambda path, progress: post.video(
                path, frame_rate_fps=fps, timestamp_overlay=overlay, on_progress=progress
            ),
        )

    def _enhance_image(self) -> None:
        gui_logger.button('FILE_CHOOSE_OPEN', 'context=load_quick_enhance_input_image')
        chosen, _filter = QFileDialog.getOpenFileName(
            self, 'Select an image to enhance', str(self.session.setting('live_folder')), _IMAGES
        )
        if not chosen:
            gui_logger.select('FILE_CHOOSE', 'context=load_quick_enhance_input_image canceled')
            return
        gui_logger.select('FILE_CHOOSE', f'context=load_quick_enhance_input_image path={chosen}')
        self.enhance(pathlib.Path(chosen))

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
            build=lambda path, progress: post.enhance(
                path, on_progress=progress, on_derived_image=self._derived
            ),
            on_done=done,
        )

    def _derived(self, image: np.ndarray, significant_bits: int) -> None:
        # Called on the lane as each enhanced image is saved; the copy is the
        # view's, since the build may reuse its buffer.
        shown = image.copy()
        live_view = self.context.live_view
        schedule_ui(
            lambda dt: live_view.show_held(shown, significant_bits, seconds=_HELD_S, channel=None)
        )

    def _switch(self, step: str, enabled: bool) -> None:
        gui_logger.toggle(f'QUICK_ENHANCE_{step.upper()}', enabled)
        path = f'quick_enhance.{step}'
        gui_request.run_reported(
            lambda: self.session.update_settings(path, enabled),
            self.redraw,
            f'QUICK_ENHANCE_{step.upper()}',
        )

    def _status_edge(self) -> None:
        schedule_ui_latest((self, 'status'), lambda dt: self.redraw())

    def _settings_stored(self, changed: SettingsChanged) -> None:
        if any(path.startswith('quick_enhance') for path in changed.paths):
            schedule_ui_latest((self, 'settings'), lambda dt: self.redraw())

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
