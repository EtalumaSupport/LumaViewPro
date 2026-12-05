# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the post-processing panels share: the folder a build reads, and a build's run and progress.

``FolderField`` is the folder a person enters or chooses. ``BuildWork`` sends
one ``session.post_processing`` member to the post-processing lane, where
its member runs inline (as the Kivy window runs it), so a build that takes
minutes holds neither the worker pool a Stop goes through nor a device
lane; it shows the lane's work and the build's own progress words while it
runs, and the build's own words for what it made once it answers. The
lane's executor reports a refusal or a failure; nothing here catches one.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.post_processing_api import BuildResult
from _lumascope.modules.ui_queue import schedule_ui_latest

if TYPE_CHECKING:
    from _lumascope.modules.scope_session import ScopeSession

# A build: given the target path and the progress callback, it calls one
# ``session.post_processing`` member and answers its result, which carries
# its outcome in words as ``message``.
Build = Callable[[pathlib.Path, Callable[..., None]], object]


def button(text: str, tip: str, pressed: Callable[[], None]) -> QPushButton:
    """A push button that calls ``pressed`` with no arguments."""
    made = QPushButton(text)
    made.setToolTip(tip)
    made.clicked.connect(lambda checked=False: pressed())
    return made


def dialog_start(session: ScopeSession) -> str:
    """Where a file or folder dialog opens: the folder the last save landed in, else the live folder."""
    last = session.last_save_folder
    return str(last if last is not None else session.setting('live_folder'))


def _answer_words(words: str, result: object) -> str:
    """A build's answer as the panel shows it: which build, its own words, and where a folder build wrote.

    A stitch, z-projection, composite or video says only "Success." in its
    message; the files it made (``BuildResult.artifact_paths``) say what and
    where, counted by the subfolder they landed in.
    """
    lines = [f'{words}: {result.message}']
    if isinstance(result, BuildResult) and result.artifact_paths:
        folders: dict[str, int] = {}
        for path in result.artifact_paths:
            parent = path.parent
            where = (
                str(parent.relative_to(result.output_root))
                if parent.is_relative_to(result.output_root)
                else str(parent)
            )
            folders[where] = folders.get(where, 0) + 1
        made = len(result.artifact_paths)
        lines.append(f'Made {made} {"file" if made == 1 else "files"} in {result.output_root}:')
        lines.extend(f'  {folder}: {count}' for folder, count in folders.items())
    return '\n'.join(lines)


class FolderField(QGroupBox):
    """The folder a panel's builds read: typed, chosen, or the last save's."""

    def __init__(self, session: ScopeSession, *, title: str, log_name: str, tip: str) -> None:
        super().__init__(title)
        self._session = session
        self._log_name = log_name
        self._path = QLineEdit()
        self._path.setPlaceholderText('A folder of captures')
        self._path.editingFinished.connect(
            lambda: gui_logger.text_input(log_name, self._path.text())
        )
        row = QHBoxLayout(self)
        row.addWidget(self._path, 1)
        row.addWidget(button('Choose...', tip, self._choose))
        row.addWidget(
            button('Last saved', 'Take the folder the last save landed in', self._take_last_saved)
        )

    def folder(self) -> pathlib.Path:
        """The folder as entered."""
        return pathlib.Path(self._path.text().strip())

    def set_folder(self, path: str | pathlib.Path) -> None:
        """Enter ``path`` as the folder, as a person choosing it does."""
        self._path.setText(str(path))
        gui_logger.select(self._log_name, path)

    def _choose(self) -> None:
        gui_logger.button('FOLDER_CHOOSE_OPEN', f'context={self._log_name}')
        chosen = QFileDialog.getExistingDirectory(
            self, 'Select a folder of captures', dialog_start(self._session)
        )
        if not chosen:
            gui_logger.select('FOLDER_CHOOSE', f'context={self._log_name} canceled')
            return
        self.set_folder(chosen)

    def _take_last_saved(self) -> None:
        gui_logger.button(f'{self._log_name}_LAST_SAVED')
        last = self._session.last_save_folder
        if last is not None:
            self.set_folder(last)


class BuildWork(QGroupBox):
    """A panel's builds as they run: the lane's work, the progress, the last answer's words."""

    def __init__(self, session: ScopeSession) -> None:
        super().__init__('Work')
        self._session = session
        # The progress line's words as the running build last said them;
        # cleared when it answers.
        self._detail: str | None = None
        # The words of the last build's answer.
        self._outcome = ''
        self._doing = QLabel()
        self._doing.setWordWrap(True)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._said = QLabel()
        self._said.setWordWrap(True)
        self._said.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.addWidget(self._doing)
        layout.addWidget(self._progress)
        layout.addWidget(self._said)
        self.redraw()

    def said(self) -> str:
        """The last answer's words, empty while none has come since the last build was sent."""
        return self._outcome

    def run(
        self,
        label: str,
        words: str,
        target: pathlib.Path,
        build: Build,
        *,
        detail: str = '',
        answered: Callable[[], None] | None = None,
    ) -> None:
        """Log the gesture and send one build of ``target`` to the post-processing lane.

        Args:
            label: The gesture's name, as the Kivy window logs it.
            words: What the progress line calls the build while it runs.
            target: The folder, or the image, it reads.
            build: Calls the member, given the target and the progress callback.
            detail: More of the gesture for its log line.
            answered: Run on the UI thread once the build answered, refused or failed.
        """
        gui_logger.button(label, f'path={target} {detail}'.strip())
        returned: dict[str, object] = {}

        def progress(percent: float, text: str | None = None) -> None:
            schedule_ui_latest((self, 'progress'), lambda dt: self._show_progress(words, text))

        def call() -> None:
            returned['result'] = build(target, progress)

        def ended() -> None:
            result = returned.get('result')
            self._detail = None
            if result is not None:
                self._outcome = _answer_words(words, result)
            self.redraw()
            if answered is not None:
                answered()

        self._detail = f'{words}: waiting to start'
        self._outcome = ''
        gui_request.submit_reported(call, ended, label, lane=self._session.post_processing.lane)
        self.redraw()

    def _show_progress(self, words: str, text: str | None) -> None:
        if text is not None:
            self._detail = f'{words}: {text}'
        self.redraw()

    def redraw(self) -> None:
        work = self._session.post_processing.work()
        if work:
            running = work[0]
            self._doing.setText(
                '\n'.join([self._detail or running.name, *(item.name for item in work[1:])])
            )
            self._progress.setValue(int(running.progress_pct or 0))
            self._progress.setVisible(True)
        else:
            self._doing.setText(self._detail or 'Nothing is being built.')
            self._progress.setVisible(False)
        self._said.setText(self._outcome)
        self._said.setVisible(bool(self._outcome))
