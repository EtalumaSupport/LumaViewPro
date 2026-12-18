# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the post-processing panels share: asking for a build's folder or one image, and a build's run and progress.

``ask_folder`` asks the person for a build's folder at its press, as Kivy's
folder buttons do; ``ask_image`` for one image, as Kivy's image buttons do. ``run_build`` sends one ``session.post_processing``
member to the post-processing lane, where its member runs inline (as the
Kivy window runs it), so a build that takes minutes holds neither the
worker pool a Stop goes through nor a device lane; a progress popup shows
the build's progress words while it runs and its own words for what it
made once it answers, as Kivy's ``_run_build``. The boundary reports a
refusal or a failure; nothing here catches one.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

from PySide6.QtWidgets import QFileDialog, QPushButton, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.image_utils import IMAGE_SUFFIXES
from _lumascope.modules.post_processing_api import BuildResult, CellCountResult
from _lumascope.modules.scope_session import ScopeSession
from qt.progress_dialog import ProgressDialog


# A build: given the target path and the progress callback, it calls one
# ``session.post_processing`` member and answers its result, which carries
# its outcome in words as ``message``.
Build = Callable[[pathlib.Path, Callable[..., None]], object]

# The image dialog's filter: every image the project reads, as Kivy's.
_IMAGES = f'Images ({" ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))})'


def button(text: str, tip: str, pressed: Callable[[], None]) -> QPushButton:
    """A push button that calls ``pressed`` with no arguments."""
    made = QPushButton(text)
    made.setToolTip(tip)
    made.clicked.connect(lambda checked=False: pressed())
    return made


def ask_folder(
    parent: QWidget, session: ScopeSession, context: str, operation: PostProcessingOperation
) -> pathlib.Path | None:
    """Ask the person for the folder ``operation`` is to build from, as Kivy's folder button asks.

    The question opens where the session says that build's captures are
    (``folder_to_choose_from``), titled and logged under Kivy's ``context``
    for the button. Answers the folder chosen, or None when the person
    cancels, which starts nothing.
    """
    gui_logger.button('FOLDER_CHOOSE_OPEN', f'context={context}')
    chosen = QFileDialog.getExistingDirectory(
        parent,
        f'Select folder ({context})',
        str(session.post_processing.folder_to_choose_from(operation)),
    )
    if not chosen:
        gui_logger.select('FOLDER_CHOOSE', f'context={context} canceled')
        return None
    gui_logger.select('FOLDER_CHOOSE', f'context={context} path={chosen}')
    return pathlib.Path(chosen)


def ask_image(
    parent: QWidget, session: ScopeSession, title: str, context: str
) -> pathlib.Path | None:
    """Ask the person for one image, as Kivy's image button asks.

    The question opens in the live folder, as Kivy's file dialogs do, and is
    logged under Kivy's ``context`` for the button. Answers the image chosen,
    or None when the person cancels.
    """
    gui_logger.button('FILE_CHOOSE_OPEN', f'context={context}')
    chosen, _filter = QFileDialog.getOpenFileName(
        parent, title, str(session.setting('live_folder')), _IMAGES
    )
    if not chosen:
        gui_logger.select('FILE_CHOOSE', f'context={context} canceled')
        return None
    gui_logger.select('FILE_CHOOSE', f'context={context} path={chosen}')
    return pathlib.Path(chosen)


def run_build(
    parent: QWidget,
    session: ScopeSession,
    *,
    label: str,
    title: str,
    words: str,
    target: pathlib.Path,
    build: Build,
    on_done: Callable[[object], None] | None = None,
) -> None:
    """Run one build of ``target`` on the post-processing lane under a progress popup, as Kivy's ``_run_build``.

    The popup, modal over the window, shows the build's progress, then its
    own words for what it made, and goes 2 s later, or 5 s when the result
    names a fallback or files left out. A build that raised has been told
    by the boundary, so its popup goes at once.

    Args:
        parent: The widget the popup opens over.
        session: The session whose post-processing lane runs the build.
        label: The request's name, as Kivy's ``_run_build`` gives it.
        title: The popup's title, Kivy's for this build.
        words: The popup's words until the build says its own.
        target: The folder, or the image, it reads.
        build: Calls the member, given the target and the progress callback.
        on_done: Given the result, or None when the build raised, on the UI
            thread once it ended, for a panel that holds a state for its length.
    """
    popup = ProgressDialog(parent, title, words)
    produced: dict[str, object] = {}

    def progress(percent: float, text: str | None = None) -> None:
        # The bar and the words are each the newest posted, as Kivy's
        # proxy keeps one write per attribute: a step that says nothing new
        # leaves the last words up.
        ScopeSession.post_state_to_ui((popup, 'progress'), lambda: popup.progress(percent))
        if text is not None:
            ScopeSession.post_state_to_ui((popup, 'words'), lambda: popup.say(text))

    def call() -> None:
        produced['result'] = build(target, progress)

    def shown() -> None:
        result = produced.get('result')
        if on_done is not None:
            on_done(result)
        if result is None:
            popup.dismiss()
            return
        popup.show_outcome(result.message)
        # A result that names a fallback or files left out stays up long
        # enough to be read; the build says which, the panel only holds it.
        noted = (
            isinstance(result, BuildResult)
            and bool(result.degraded_outputs or result.excluded_inputs)
        ) or (isinstance(result, CellCountResult) and bool(result.left_out))
        popup.dismiss_after(5 if noted else 2)

    gui_request.submit_reported(call, shown, label, lane=session.post_processing.lane)
