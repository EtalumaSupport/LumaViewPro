# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's post-processor a person runs: its title and controls described as data, and what a run of it is handed.

A plugin describes it with a ``PostProcessor`` and registers it
(``PostProcessingRegistry.register``); whichever window LumaViewPro has
draws it as a box, and any client starts it on a folder
(``PostProcessingAPI.start_processor``). Its controls are the kinds a panel
uses that hold a value, checked by the panel's own routines. Nothing here
imports a toolkit.

The runs are the post-processing lane's, as every build is; how one ends is
decided by ``PluginRegistry``, in ``plugins/__init__.py``.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from _lumascope.modules.api_surface import api, api_fields
from _lumascope.modules.plugins.panel import (
    Check,
    Choice,
    NumberField,
    PanelValue,
    ProgressFigures,
    TextField,
    controls_refused,
)

if TYPE_CHECKING:
    from _lumascope.modules.api_surface import ProgressCallback
    from _lumascope.modules.plugins import ProcessorResult


@api_fields('input_folder', 'output_folder', 'manifest', 'values')
class ProcessorInputs:
    """What a post-processor is handed: its folders, its values, its progress and its stop.

    Attributes:
        input_folder: The folder to read: the one the person chose, or after a
            run ``start_protocol`` started, the run's.
        output_folder: The folder to write into, made before the call and this
            run's own. What the run made is read from it, whatever the
            answer lists; it is removed again when the run leaves nothing in
            it.
        manifest: After a run ``start_protocol`` started,
            ``{'protocol_name', 'run_dir', 'trigger_source'}``; empty
            otherwise.
        values: Each control by its key, with its checked value: a choice's
            option, a number box's ``int``, ``float`` or None for an empty
            box that has no default, a text box's text and a checkbox's
            bool.
    """

    input_folder: pathlib.Path
    output_folder: pathlib.Path
    manifest: dict[str, str]
    values: dict[str, PanelValue]

    def __init__(
        self,
        *,
        input_folder: pathlib.Path,
        output_folder: pathlib.Path,
        manifest: dict[str, str],
        values: dict[str, PanelValue],
        on_progress: ProgressCallback | None,
        stop_requested: Callable[[], bool],
        figures: ProgressFigures,
    ) -> None:
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.manifest = manifest
        self.values = values
        self._on_progress = on_progress
        self._stop_requested = stop_requested
        self._figures = figures
        self._percent = 0.0

    @api(in_process=True)
    def progress(self, progress_pct: float, status: str | None = None) -> None:
        """Say how far the run has got: a ``ProgressCallback``, to hand on as one.

        A figure that is not a finite number from 0 to 100 never ends the
        run, where other members refuse one: it is dropped, the last good
        figure stays with the words given, and the first in a run is
        reported as the plugin's failure (``'processor_progress'``) and kept
        in its health under ``post_processing``.

        Args:
            progress_pct: How far, 0 to 100.
            status: What it is doing, in words a person reads; None for no
                words.

        Raises:
            Nothing.
        """
        if self._figures.is_good(progress_pct):
            self._percent = progress_pct
        if self._on_progress is not None:
            self._on_progress(self._percent, status)

    @api(in_process=True)
    @property
    def is_stopping(self) -> bool:
        """Whether a person's or a client's stop has been asked: a run reads it between its images, and ends.

        LumaViewPro's close does not ask it: the close waits for the run, as
        for any build. After a run ``start_protocol`` started there is no
        stop to ask, and it stays False.

        Raises:
            Nothing.
        """
        return self._stop_requested()


@api_fields('title', 'process', 'controls', 'button')
@dataclass(frozen=True)
class PostProcessor:
    """A plugin's post-processor a person runs on a folder, described as data.

    Checked when it is registered: a key that is empty or used twice, a
    control that holds no value, a choice that lists an option twice or does
    not offer its default, and a number box whose default is not a number of
    its kind are refused then, never when it is drawn.

    Attributes:
        title: The words over its box, as the window names it.
        process: Called ``process(inputs)`` with a ``ProcessorInputs``;
            answers a ``ProcessorResult``. A plain blocking function
            LumaViewPro runs on its post-processing lane. It closes over the
            ``ScopeSession`` its plugin's ``register`` was handed, as every
            plugin callable does.
        controls: Its controls, in order; none for a post-processor that
            takes no values.
        button: The words of the button that asks for the folder and starts
            it.
    """

    title: str
    process: Callable[[ProcessorInputs], ProcessorResult]
    controls: tuple[Choice | NumberField | TextField | Check, ...] = ()
    button: str = 'Choose Folder...'

    def __post_init__(self) -> None:
        # Here because it resolves annotations over every class the API names.
        from _lumascope.modules.api_arguments import refuse_fields_of_another_type

        refuse_fields_of_another_type(self)


@api_fields('plugin_name', 'title', 'button', 'controls')
@dataclass(frozen=True)
class DescribedProcessor:
    """A plugin's post-processor as a client lists it, to draw it and start it.

    Attributes:
        plugin_name: The plugin it is of, as ``start_processor`` takes it.
        title: The words over its box.
        button: The words of the button that asks for the folder and starts
            it.
        controls: Its controls, in order, each saying its ``kind``.
    """

    plugin_name: str
    title: str
    button: str
    controls: tuple[Choice | NumberField | TextField | Check, ...]


# Letters, digits, _ and -, with dots or spaces allowed inside: a name
# every file system takes as one folder's, none of them reading it as a path.
_FOLDER_NAME = re.compile(r'[\w-](?:[\w .-]*[\w-])?')


def processor_refused(plugin_name: str, described: PostProcessor) -> tuple[str, str] | None:
    """Why ``described`` cannot be registered for the plugin, as ``(reason, words)``; None when it can."""
    if _FOLDER_NAME.fullmatch(plugin_name) is None:
        return 'name_not_a_folder', (
            f"{plugin_name!r} cannot name the folder the plugin's files go into: a plugin with a "
            'post-processor is named with letters, digits, "_", "-", and "." or spaces inside.'
        )
    return controls_refused(described.controls, (Choice, NumberField, TextField, Check), set())
