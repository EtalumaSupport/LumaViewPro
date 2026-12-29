# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""What the post-processing panels share: asking for a build's folder or one image, and a build's run and progress.

``ask_folder`` asks the person for a build's folder at its press, as Kivy's
folder buttons do; ``ask_image`` for one image, as Kivy's image buttons do.
``run_build`` starts one build through a ``session.post_processing``
``start_`` member, which returns at once with the build's ``Operation``, so
the request holds the worker pool for no longer than the start; a progress
popup shows the build's progress words while it runs, a Stop that ends it
after the unit it is on, and its own words for what it made once it
answers, as Kivy's ``_run_build``. The boundary reports a refusal, a
failure and a stop; nothing here catches one.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable

from PySide6.QtWidgets import QFileDialog, QPushButton, QWidget

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.exceptions import PostProcessingOperation
from _lumascope.modules.image_utils import IMAGE_SUFFIXES
from _lumascope.modules.operation import Operation
from _lumascope.modules.post_processing_api import BuildResult, BuildsResult, CellCountResult
from _lumascope.modules.scope_session import ScopeSession
from qt.control_names import name_control
from qt.progress_dialog import ProgressDialog


# A build's start: given the target path and the progress callback, it calls
# one ``session.post_processing`` ``start_`` member and answers the build's
# ``Operation``, whose result carries its outcome in words as ``message``.
Start = Callable[[pathlib.Path, Callable[..., None]], Operation]

# The image dialog's filter: every image the project reads, as Kivy's.
_IMAGES = f'Images ({" ".join(f"*{suffix}" for suffix in sorted(IMAGE_SUFFIXES))})'


def button(text: str, tip: str, name: str, pressed: Callable[[], None]) -> QPushButton:
    """The push button ``name`` that calls ``pressed`` with no arguments."""
    made = name_control(QPushButton(text), name)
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
    parent: QWidget,
    session: ScopeSession,
    title: str,
    context: str,
    operation: PostProcessingOperation,
) -> pathlib.Path | None:
    """Ask the person for the one image ``operation`` is to build from, as Kivy's image button asks.

    The question opens where that build's folder question does
    (``folder_to_choose_from``), and is logged under Kivy's ``context`` for
    the button. Answers the image chosen, or None when the person cancels.
    """
    gui_logger.button('FILE_CHOOSE_OPEN', f'context={context}')
    chosen, _filter = QFileDialog.getOpenFileName(
        parent, title, str(session.post_processing.folder_to_choose_from(operation)), _IMAGES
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
    start: Start,
    on_done: Callable[[object], None] | None = None,
) -> None:
    """Start one build of ``target`` under a progress popup with a Stop, as Kivy's ``_run_build``.

    The popup, modal over the window, shows the build's progress, then its
    own words for what it made, and goes 2 s later, or 5 s when the result
    names a fallback or files left out. Its Stop reaches the build's
    ``Operation`` through the request's ``stop()``. A build that raised,
    a stopped one among them, or a start the API refused, has been told by
    the boundary, so its popup goes at once.

    Args:
        parent: The widget the popup opens over.
        session: The session whose worker pool sends the start.
        label: The request's name, as Kivy's ``_run_build`` gives it.
        title: The popup's title, Kivy's for this build.
        words: The popup's words until the build says its own.
        target: The folder, or the image, it reads.
        start: Calls the ``start_`` member, given the target and the
            progress callback, and answers its ``Operation``.
        on_done: Given the result, or None when the build or its start
            raised, on the UI thread once it ended, for a panel that holds a
            state for its length.
    """
    requested: list[Operation] = []

    def stop() -> None:
        # The person's Stop is a request of its own, reported under its own label.
        gui_request.run_reported(requested[0].stop, None, f'{label}_STOP')

    popup = ProgressDialog(parent, title, words, stop=stop)
    started: list[Operation] = []

    def progress(percent: float, text: str | None = None) -> None:
        # The bar and the words are each the newest posted, as Kivy's
        # proxy keeps one write per attribute: a step that says nothing new
        # leaves the last words up.
        ScopeSession.post_state_to_ui((popup, 'progress'), lambda: popup.progress(percent))
        if text is not None:
            ScopeSession.post_state_to_ui((popup, 'words'), lambda: popup.say(text))

    def ended(build: Operation) -> None:
        # On the UI thread, after every progress posted before the end.
        result = None if build.exception() is not None else build.result()
        if on_done is not None:
            on_done(result)
        if result is None:
            popup.dismiss()
            return
        # A call of one build answers as that build: its one step's result.
        shown = result.built[0].result if isinstance(result, BuildsResult) else result
        popup.show_outcome(shown.message)
        # A result that names a fallback or files left out stays up long
        # enough to be read; the build says which, the panel only holds it.
        noted = (
            isinstance(shown, BuildResult) and bool(shown.degraded_outputs or shown.excluded_inputs)
        ) or (isinstance(shown, CellCountResult) and bool(shown.left_out))
        popup.dismiss_after(5 if noted else 2)

    def call() -> Operation:
        build = start(target, progress)
        started.append(build)
        build.add_done_callback(
            lambda done: ScopeSession.post_state_to_ui((popup, 'end'), lambda: ended(done))
        )
        return build

    def answered() -> None:
        # The start returned or raised. With no build started, the boundary
        # has told why, and nothing will end: the popup goes now.
        if started:
            return
        if on_done is not None:
            on_done(None)
        popup.dismiss()

    requested.append(
        gui_request.submit_reported(call, answered, label, lane=session.executor_bundle.worker_pool)
    )
