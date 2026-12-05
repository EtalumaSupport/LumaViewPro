# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Post Processing section: builds over a folder of captures, Quick Enhance and Object Analysis.

Kivy's ``PostProcessingAccordion``: a nested accordion of six sections in
Kivy's order, Create Video open at start, a person's open of each recorded
as Kivy's (``POST_PROCESSING_TOOL``, the section's item): Create Video,
Stitch (quality and fast preview), Composite Generation, Z-Projection,
Quick Enhance of an image or a folder, each one call to
``session.post_processing``, and Object Analysis
(``qt.panels.post_processing_cell_count``). Opening the last save folder is
the camera row's, as it is the Kivy window's.

The builds are greyed while the session locks the controls; Object Analysis
draws its own lock, as Kivy's stays live through a recording.

Every build runs on the post-processing lane, where its member runs inline,
as the Kivy window runs it, so a build that takes minutes holds neither the
worker pool a Stop goes through nor a device lane. The lane's executor
reports a refusal or a failure; the panel shows the build's progress while
it runs and, when it answers, the build's own words for what it made.

The panel holds only what a person has entered and not yet sent: the
folder, the projection method, the playback rate, the overlay switch. The
Quick Enhance switches are settings, read from the session at each redraw
and written through ``update_settings``.
"""

from __future__ import annotations

import pathlib

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.post_processing_api import ZProject
from _lumascope.modules.stitch_mode import StitchMode
from _lumascope.modules.ui_queue import schedule_ui, schedule_ui_latest
from qt.logged_sections import LoggedSections
from qt.panels import Panel, PanelContext, Section
from qt.panels.post_processing_cell_count import CellCountPanel
from qt.panels.post_processing_work import BuildWork, FolderField, button, dialog_start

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


class PostProcessingPanel(Panel):
    title = 'Post Processing'
    log_item = 'POST_PROCESSING'
    order = 60

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        post = self.session.post_processing
        self.folder = FolderField(
            self.session,
            title='Folder',
            log_name='POST_PROCESSING_FOLDER',
            tip='Choose the folder the builds read and write into',
        )
        self.work = BuildWork(self.session)

        self._method = QComboBox()
        self._method.setToolTip('Select projection type')
        for method in post.projection_methods():
            self._method.addItem(str(method), method)
        self._method.setCurrentIndex(self._method.findData(ZProject.method))
        self._method.activated.connect(
            lambda index: gui_logger.select('ZPROJECTION_METHOD', self._method.currentData())
        )
        zproject = button('Z-Project', 'Creates single image from Z-stacks', self._zproject)
        zproject_row = QHBoxLayout()
        zproject_row.addWidget(self._method, 1)
        zproject_row.addWidget(zproject)

        stitch_row = QHBoxLayout()
        for mode in post.stitch_modes():
            stitch_row.addWidget(
                button(
                    _STITCH_WORDS.get(mode, str(mode)),
                    _STITCH_TIPS.get(mode, ''),
                    lambda m=mode: self._stitch(m),
                )
            )

        composite = button(
            'Create Composites',
            'Combine fluorescence images and one transmitted image in Protocol data folder',
            self._composite,
        )

        self._fps = QLineEdit()
        self._fps.setPlaceholderText('auto')
        self._fps.setToolTip(
            'Playback FPS for video creation\n(blank = as recorded: each frame at its own time)'
        )
        self._fps.editingFinished.connect(
            lambda: gui_logger.text_input('VIDEO_GEN_FPS', self._fps.text())
        )
        self._overlay = QCheckBox('Overlay timestamp')
        self._overlay.setToolTip('Add real time values to lower left corner of video')
        self._overlay.setChecked(True)
        self._overlay.clicked.connect(
            lambda checked: gui_logger.toggle('VIDEO_TIMESTAMP_OVERLAY_BTN', checked)
        )
        video = button('Create Video', 'Combines sequential images into a video file', self._video)
        video_row = QHBoxLayout()
        video_row.addWidget(self._overlay, 1)
        video_row.addWidget(video)

        video_page = _page(QLabel('Frames/s'), self._fps, video_row)
        stitch_page = _page(stitch_row)
        composite_page = _page(composite)
        zproject_page = _page(zproject_row)

        enhance_page = QWidget()
        enhance = QVBoxLayout(enhance_page)
        self._switches: dict[str, QCheckBox] = {}
        for step, words, tip in _ENHANCE_SWITCHES:
            switch = QCheckBox(words)
            switch.setToolTip(tip)
            switch.clicked.connect(lambda checked, s=step: self._switch(s, checked))
            self._switches[step] = switch
            enhance.addWidget(switch)
        enhance_row = QHBoxLayout()
        enhance_row.addWidget(
            button('Enhance image...', 'Enhance one image, beside it', self._enhance_image)
        )
        enhance_row.addWidget(
            button(
                'Enhance folder',
                'Enhance every image in the folder, each beside its source',
                self._enhance_folder,
            )
        )
        enhance.addLayout(enhance_row)
        enhance.addStretch(1)

        self.object_analysis = CellCountPanel(context)
        self.tools = LoggedSections(
            'POST_PROCESSING_TOOL',
            [
                Section('Create Video', 'VIDEO', video_page),
                Section('Stitch', 'STITCH', stitch_page),
                Section('Composite Generation', 'COMPOSITE', composite_page),
                Section('Z-Projection', 'Z_PROJECTION', zproject_page),
                Section('Quick Enhance', 'QUICK_ENHANCE', enhance_page),
                Section('Object Analysis', 'OBJECT_ANALYSIS', self.object_analysis),
            ],
        )
        self.tools.setMinimumHeight(TOOLS_MIN_HEIGHT)
        # What a person works, greyed together while the session locks it.
        self._locked = (
            self.folder,
            video_page,
            stitch_page,
            composite_page,
            zproject_page,
            enhance_page,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.folder)
        layout.addWidget(self.tools, 1)
        layout.addWidget(self.work)

        self.session.add_status_listener(self._status_edge)
        self.session.add_settings_listener(self._settings_stored)
        self.redraw()

    # -- what a person does ------------------------------------------------

    def _zproject(self) -> None:
        method = self._method.currentData()
        post = self.session.post_processing
        self.work.run(
            'RUN_ZPROJECTION',
            f'Z-Projection ({method})',
            self.folder.folder(),
            lambda path, progress: post.zproject(path, method=method, on_progress=progress),
        )

    def _stitch(self, mode: StitchMode) -> None:
        post = self.session.post_processing
        self.work.run(
            'RUN_STITCHER',
            _STITCH_WORDS.get(mode, str(mode)),
            self.folder.folder(),
            lambda path, progress: post.stitch(path, mode=mode, on_progress=progress),
            detail=f'mode={mode}',
        )

    def _composite(self) -> None:
        post = self.session.post_processing
        self.work.run(
            'RUN_COMPOSITE_GEN',
            'Composite generation',
            self.folder.folder(),
            lambda path, progress: post.composite(path, on_progress=progress),
        )

    def _video(self) -> None:
        # Blank, or 'auto' as the hint reads, is the recording's own timing;
        # any other text is the person's playback rate, which the build judges.
        typed = self._fps.text().strip()
        fps = None if typed.lower() in ('', 'auto') else typed
        overlay = self._overlay.isChecked()
        post = self.session.post_processing
        self.work.run(
            'RUN_VIDEO_GEN',
            'Video',
            self.folder.folder(),
            lambda path, progress: post.video(
                path, frame_rate_fps=fps, timestamp_overlay=overlay, on_progress=progress
            ),
        )

    def _enhance_image(self) -> None:
        gui_logger.button('FILE_CHOOSE_OPEN', 'context=load_quick_enhance_input_image')
        chosen, _filter = QFileDialog.getOpenFileName(
            self, 'Select an image to enhance', dialog_start(self.session)
        )
        if not chosen:
            gui_logger.select('FILE_CHOOSE', 'context=load_quick_enhance_input_image canceled')
            return
        gui_logger.select('FILE_CHOOSE', f'context=load_quick_enhance_input_image path={chosen}')
        self.enhance(pathlib.Path(chosen))

    def _enhance_folder(self) -> None:
        self.enhance(self.folder.folder())

    def enhance(self, target: pathlib.Path) -> None:
        """Quick Enhance ``target``, an image or a folder; each image is shown briefly as it is saved."""
        post = self.session.post_processing
        self.work.run(
            'QUICK_ENHANCE',
            'Quick Enhance',
            target,
            lambda path, progress: post.enhance(
                path, on_progress=progress, on_derived_image=self._derived
            ),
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

    def _settings_stored(self, paths: tuple[str, ...]) -> None:
        if any(path.startswith('quick_enhance') for path in paths):
            schedule_ui_latest((self, 'settings'), lambda dt: self.redraw())

    def redraw(self) -> None:
        session = self.session
        locked = session.controls_lock.controls_locked
        for widget in self._locked:
            widget.setEnabled(not locked)
        for step, switch in self._switches.items():
            switch.setChecked(bool(session.setting(f'quick_enhance.{step}')))

        self.work.redraw()

    def close_panel(self) -> None:
        self.object_analysis.close_panel()
        self.session.remove_status_listener(self._status_edge)
        self.session.remove_settings_listener(self._settings_stored)
