# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""PostProcessingAPI -- the session's builds over a folder of captured images.

Stitch, z-projection, composite, video, Quick Enhance and cell count: each
member takes a folder and its build's own settings, reports progress through
an optional callback, and returns what the build made or raises the typed
outcome (``PathRefusedError`` when nothing is at the folder,
``'path_not_found'``, or a file is, ``'not_a_folder'``;
``PostProcessingRefusedError`` when the folder is there and cannot yield
it; ``PostProcessingFailedError`` when it ended short: its child
``PostProcessingFaultError`` when the build did not produce everything,
``PostProcessingStoppedError`` when a stop ended it).
Every caller -- the GUI, a script, REST -- reaches the same member.

The builds run on their own lane, never on the file lane a protocol run
writes its images through. A build of a large folder takes minutes; on the
run's lane it would hold up the run's writes and, past the stall threshold,
make the run judge its writer stuck. On this lane a run cannot see it.

A member reads nothing from the scope but what the installation and the
scope's capabilities say about the folder (its tiling config, whether the
scope has a turret), so where a build runs can change without changing its
callers.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import functools
import math
import pathlib
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.figure import Figure

from _lumascope.lib.real_numbers import is_integer_number, is_real_number
from _lumascope.lvp_logger import logger
from _lumascope.modules import channel_record, common_utils, graph_analysis, live_work, path_utils
from _lumascope.modules.activity_claim import (
    ActivityHolder,
    a_guarded_write,
    guarded_write,
    the_holder_named,
)
from _lumascope.modules.cell_count_method import (
    CELL_COUNT_LIMITS,
    CellCountLimits,
    CellCountMethod,
)
from _lumascope.lib.real_numbers import is_finite_number
from _lumascope.modules.graph_analysis import Trendline
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    ExcludedInput,
    LeftOutReason,
    PostProcessingFailedError,
    PostProcessingFaultError,
    PostProcessingOperation,
    PostProcessingRefusedError,
    PostProcessingStoppedError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.live_work import WorkItem
from _lumascope.modules.notification_center import cause_in_words
from _lumascope.modules.operation import Operation, refuse_waiting_on_this_thread
from _lumascope.modules.sequential_io_executor import (
    IOTask,
    refuse_blocking_inline,
    refuse_blocking_on_a_lane_worker,
)
from _lumascope.modules.stitch_mode import StitchAlgorithm, StitchMode
from _lumascope.modules.zproject_method import ZProjectMethod
from _lumascope.modules.api_surface import (
    Admission,
    ExistingPath,
    FilePath,
    api,
    api_fields,
    host_wiring,
)

if TYPE_CHECKING:
    import pandas as pd

    from _lumascope.modules.activity_claim import ActivityClaim
    from _lumascope.modules.api_surface import ProgressCallback
    from _lumascope.modules.channel_record import ChannelColors
    from _lumascope.modules.plugins import PluginRegistry, ProcessorResult
    from _lumascope.modules.plugins.panel import PanelValue
    from _lumascope.modules.plugins.processor import DescribedProcessor
    from _lumascope.modules.post_processing import CellCountImage
    from _lumascope.modules.quick_enhance import QuickEnhanceSettings
    from _lumascope.modules.sequenced_capture_runner import FilesStillWriting
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor
    from _lumascope.modules.tiling_config import TilingGrids


# A write of a caller's file, refused while another client holds the control
# session: the session's claim, read as each write starts.
_guarded_write = guarded_write(lambda api: api._claim())


@api_fields('path', 'algorithm', 'fallback_from', 'fallback_message')
@dataclasses.dataclass(frozen=True)
class DegradedOutput:
    """A file a build made by its fallback algorithm, and why.

    Attributes:
        path: The file.
        algorithm: The algorithm that made it.
        fallback_from: The algorithm it fell back from.
        fallback_message: Why the first could not make it.
    """

    path: pathlib.Path
    algorithm: StitchAlgorithm
    fallback_from: StitchAlgorithm
    fallback_message: str


@api_fields('message', 'output_folder', 'artifact_paths', 'degraded_outputs', 'excluded_inputs')
@dataclasses.dataclass(frozen=True)
class BuildResult:
    """What a stitch, z-projection, composite or video build made.

    Attributes:
        message: The outcome in words, with what was skipped and why.
        output_folder: The folder it read and wrote under.
        artifact_paths: Each file it made, where it landed.
        degraded_outputs: The files a fallback algorithm made; empty when
            none.
        excluded_inputs: The files of each kind in the folder the build
            did not take (a stitch's per-tile composites), not counting
            its own earlier outputs; empty when none. The message names
            them, with the route to their output where there is one.
    """

    message: str
    output_folder: pathlib.Path
    artifact_paths: tuple[pathlib.Path, ...]
    degraded_outputs: tuple[DegradedOutput, ...]
    excluded_inputs: tuple[ExcludedInput, ...]


@api_fields('source_path', 'output_path', 'recipe_path')
@dataclasses.dataclass(frozen=True)
class EnhancedFile:
    """One file Quick Enhance derived: its source, the derived image, and its recipe.

    Attributes:
        source_path: The image the enhance was made from.
        output_path: The enhanced image, beside its source, in its source's
            format (``<name>_enhanced.tiff`` or ``<name>_enhanced.ome.tiff``).
        recipe_path: The JSON file beside it recording the settings the
            enhance applied (``<name>_enhanced.recipe.json``).
    """

    source_path: pathlib.Path
    output_path: pathlib.Path
    recipe_path: pathlib.Path


@api_fields('message', 'output_folder', 'created')
@dataclasses.dataclass(frozen=True)
class EnhanceResult:
    """What ``enhance`` made.

    Attributes:
        message: The outcome in words.
        output_folder: The folder the derived files are in.
        created: Each derived file, with its source and recipe.
    """

    message: str
    output_folder: pathlib.Path
    created: tuple[EnhancedFile, ...]


@api_fields('path', 'reason')
@dataclasses.dataclass(frozen=True)
class LeftOutImage:
    """An image in a counted folder the count left out, and why.

    Attributes:
        path: The image, by its name in the folder.
        reason: Why the count left it out.
    """

    path: pathlib.Path
    reason: LeftOutReason


@api_fields('message', 'results_path', 'method_path', 'counted', 'left_out')
@dataclasses.dataclass(frozen=True)
class CellCountResult:
    """What a cell count wrote.

    Attributes:
        message: The outcome in words, naming each image left out.
        results_path: The results table it wrote.
        method_path: The method it counted by, written beside the results
            as a method file ``load_cell_count_method`` reads.
        counted: How many images it counted.
        left_out: Each image in the folder it did not count, and why;
            empty when none.
    """

    message: str
    results_path: pathlib.Path
    method_path: pathlib.Path
    counted: int
    left_out: tuple[LeftOutImage, ...]


@api_fields('num_cells', 'total_object_area_px2', 'total_object_area_um2', 'total_object_intensity')
@dataclasses.dataclass(frozen=True)
class CellCounts:
    """What a cell count measured in one image: the values of its row in ``results.csv``.

    Attributes:
        num_cells: The regions the method kept.
        total_object_area_px2: Their area, in square pixels.
        total_object_area_um2: Their area, in square um; None when the
            image was counted in pixels, with no scale.
        total_object_intensity: Their area in pixels times their mean
            intensity in percent of full scale, so it does not change with
            the scale.
    """

    num_cells: int
    total_object_area_px2: float
    total_object_area_um2: float | None
    total_object_intensity: float


@api_fields('image', 'counts')
@dataclasses.dataclass(frozen=True)
class CellCountPreview:
    """One image counted by a method, its kept regions outlined (``preview_cell_count``).

    Attributes:
        image: The image with the kept regions' outlines drawn on it.
        counts: What the count measured.
    """

    image: np.ndarray
    counts: CellCounts


def _refuse_unless_two_numbers(pair: object, argument: str) -> None:
    """Refuse a slider's pair that is not two numbers, or holds a NaN.

    An infinity is a number past the last stop and answers that stop; a NaN
    interpolates to NaN, a size or position nothing stands for.
    """
    if len(pair) != 2 or not all(is_real_number(value) for value in pair):
        raise ArgumentRefusedError(
            'wrong_kind', argument=argument, value=pair, takes='two numbers, low then high'
        )
    for index, value in enumerate(pair):
        if math.isnan(value):
            raise ArgumentRefusedError('not_a_number', argument=f'{argument}[{index}]', value=value)


@api_fields('positions', 'sizes', 'reach')
@dataclasses.dataclass(frozen=True)
class SizeSliderStops:
    """What a size slider's positions stand for: between two stops, a size in proportion.

    Attributes:
        positions: The slider positions of the stops, ascending.
        sizes: The size each stop stands for, in um (square um
            for an area), or in pixels when the image has no scale.
        reach: The largest size the image can hold; the slider goes no
            further than its position.
    """

    positions: tuple[float, ...]
    sizes: tuple[float, ...]
    reach: float

    @api(in_process=True, reads=True)
    def size_at(self, positions: tuple[float, float]) -> tuple[float, float]:
        """The sizes a slider's two positions stand for.

        Args:
            positions: The slider's low and high positions; a position
                beyond the first or last stop stands for that stop's size.

        Raises:
            ArgumentRefusedError: ``'wrong_kind'``, ``positions`` is not two
                numbers; ``'not_a_number'``, one of them is NaN.
        """
        import numpy as np

        _refuse_unless_two_numbers(positions, 'positions')
        low, high = np.interp(positions, self.positions, self.sizes)
        return float(low), float(high)

    @api(in_process=True, reads=True)
    def positions_of(self, sizes: tuple[float, float]) -> tuple[float, float]:
        """The slider positions that show two sizes.

        Args:
            sizes: The low and high sizes, in the stops' unit; a size beyond
                the first or last stop is shown at that stop's position.

        Raises:
            ArgumentRefusedError: ``'wrong_kind'``, ``sizes`` is not two
                numbers; ``'not_a_number'``, one of them is NaN.
        """
        import numpy as np

        _refuse_unless_two_numbers(sizes, 'sizes')
        low, high = np.interp(sizes, self.sizes, self.positions)
        return float(low), float(high)


@api_fields('pixels_per_um', 'area', 'perimeter')
@dataclasses.dataclass(frozen=True)
class CellCountSizeScale:
    """The scale an image is counted at, and what its size sliders stand for.

    Attributes:
        pixels_per_um: The pixels per um the count measures at, or None
            when it counts in pixels.
        area: The area slider's stops.
        perimeter: The perimeter slider's stops.
    """

    pixels_per_um: float | None
    area: SizeSliderStops
    perimeter: SizeSliderStops


@api_fields('x_axes', 'y_axes', 'trendlines')
@dataclasses.dataclass(frozen=True)
class GraphOptions:
    """What a graph of a results table can be drawn with.

    Attributes:
        x_axes: The columns that can be the X axis: numbers and times.
        y_axes: The columns that can be the Y axis: numbers.
        trendlines: The trendline kinds the axes given take: every kind
            until an axis rules some out (a time X takes no Power or
            Logarithmic).
    """

    x_axes: tuple[str, ...]
    y_axes: tuple[str, ...]
    trendlines: tuple[Trendline, ...]


@api_fields('message', 'path')
@dataclasses.dataclass(frozen=True)
class GraphResult:
    """What a graph save wrote.

    Attributes:
        message: The outcome in words.
        path: The PNG it wrote.
    """

    message: str
    path: pathlib.Path


@api_fields('method')
@dataclasses.dataclass(frozen=True)
class ZProject:
    """A z-projection, as ``build`` takes it: each Z-stack to one image.

    Attributes:
        method: How each stack's slices are reduced.
    """

    method: ZProjectMethod = ZProjectMethod.MAX


@api_fields('mode')
@dataclasses.dataclass(frozen=True)
class Stitch:
    """A stitch, as ``build`` takes it: each tiled scan to one mosaic.

    Attributes:
        mode: How the tiles are registered.
    """

    mode: StitchMode = StitchMode.QUALITY


@api_fields('frame_rate_fps', 'timestamp_overlay')
@dataclasses.dataclass(frozen=True)
class Video:
    """A video, as ``build`` takes it: each position's time series to one video.

    Attributes:
        frame_rate_fps: The playback rate, a finite number of at least 1 or its
            text; None, or text that is blank, plays a recording as it was
            recorded: each frame at the time it was taken, so a lost frame is
            a gap, or evenly at its measured rate when its first frame states
            no time; a protocol's stills then play at 5 frames a second.
        timestamp_overlay: Whether each frame shows its time; shown unless
            the caller says not to, from every client alike.
    """

    frame_rate_fps: float | str | None = None
    timestamp_overlay: bool = True


@api_fields('operation', 'result')
@dataclasses.dataclass(frozen=True)
class BuildStep:
    """One build ``build`` ran, and what it made.

    Attributes:
        operation: The build.
        result: What it made.
    """

    operation: PostProcessingOperation
    result: BuildResult


@api_fields('operation', 'message')
@dataclasses.dataclass(frozen=True)
class SkippedBuild:
    """A build ``build`` was asked for that had nothing to do in the folder.

    Attributes:
        operation: The build.
        message: Why, in the build's own words.
    """

    operation: PostProcessingOperation
    message: str


@api_fields('message', 'built', 'skipped')
@dataclasses.dataclass(frozen=True)
class BuildsResult:
    """What ``build`` made.

    Attributes:
        message: Each build's outcome in words, in the order run.
        built: Each build run and what it made, in the order run.
        skipped: Each build that had nothing to do, and why.
    """

    message: str
    built: tuple[BuildStep, ...]
    skipped: tuple[SkippedBuild, ...]


def _rows_among(files: frozenset[pathlib.Path], images: pd.DataFrame) -> pd.Series:
    """The images among *files*: what the build before carried forward."""
    return images['Filepath'].isin(files)


def _build_result(answer: dict) -> BuildResult:
    """The published record of a builder's answer."""
    root = pathlib.Path(answer['output_folder'])
    return BuildResult(
        message=answer['message'],
        output_folder=root,
        artifact_paths=tuple(pathlib.Path(path) for path in answer['artifact_paths']),
        degraded_outputs=tuple(
            DegradedOutput(
                path=root / degraded['filepath'],
                algorithm=degraded['algorithm'],
                fallback_from=degraded['fallback_from'],
                fallback_message=degraded['fallback_message'],
            )
            for degraded in answer.get('degraded_outputs', ())
        ),
        excluded_inputs=tuple(answer['excluded_inputs']),
    )


def _cell_count_result(answer: dict) -> CellCountResult:
    """The published record of a cell count's answer."""
    return CellCountResult(
        message=answer['message'],
        results_path=pathlib.Path(answer['results_path']),
        method_path=pathlib.Path(answer['method_path']),
        counted=answer['counted'],
        left_out=tuple(
            LeftOutImage(path=pathlib.Path(path), reason=reason)
            for path, reason in answer['left_out']
        ),
    )


def _answering[R](record: Callable[[dict], R], build: Callable[..., dict]) -> Callable[..., R]:
    """``build``, answering ``record`` of what it returns.

    Wrapped so the lane still reads the slow-task budget the build declares.
    """

    @functools.wraps(build)
    def answer(*args, **kwargs) -> R:
        return record(build(*args, **kwargs))

    return answer


def _folder_of(paths) -> pathlib.Path | None:
    """The folder the last of *paths* landed in; None when nothing was written."""
    return pathlib.Path(paths[-1]).parent if paths else None


def _built_folder(result: BuildResult) -> pathlib.Path | None:
    """Where a stitch, z-projection, composite or video build wrote: the subfolder of its output root.

    A re-run whose outputs are all there already writes none, and says so.
    """
    return _folder_of(result.artifact_paths)


def _chained_folder(result: BuildsResult) -> None:
    """``build``'s answer names no folder of its own: ``_chain`` tells each build's as it lands.

    Told there, not from the answer, because a later build's failure answers
    nothing of the builds before it, which did write.
    """
    return None


# Each build the lane runs, by the member that put it there, as a person reads
# it while it runs; the folder it works in follows. A row names a member
# (checked below, once the class is defined); a member with no row fails at
# its first build, so no build is named in code words.
_BUILD_WORDS = {
    'stitch': 'Stitching',
    'zproject': 'Z-projecting',
    'composite': 'Building a composite',
    'video': 'Building a video',
    'build': 'Building',
    'enhance': 'Enhancing',
    'count_cells': 'Counting cells',
    'graph': 'Graphing',
    'start_processor': 'Running a plugin',
    'run_hyperstack': "Building a run's hyperstacks",
    'run_composite': "Merging a run's composites",
    'recording_hyperstack': "Building a recording's hyperstack",
}


def _build_named(member: str, folder) -> str:
    """A lane build as a person reads it: what it does, in which folder."""
    return f'{_BUILD_WORDS[member]} in {pathlib.Path(folder).name}'


def _the_runs_own() -> contextlib.AbstractContextManager[None]:
    """The entry of a run's or a recording's own build, which no control session refuses.

    It is put on the lane by the run or the recording that holds the
    scope, which a control session admits only for its holder.
    """
    return contextlib.nullcontext()


def _a_folder_for_its_files(folder: pathlib.Path, name: str) -> pathlib.Path:
    """A new folder in *folder* named *name*, or the next free numbered name after it.

    Raises:
        PostProcessingRefusedError: ``'capture_location_unusable'``, it
            cannot be made there; ``'names_exhausted'``, every name is taken.
    """
    try:
        return path_utils.allocate_directory(folder / name)
    except path_utils.CaptureLocationError as refused:
        if refused.reason == 'names_exhausted':
            message = (
                f'{folder} already holds "{name}" and every numbered folder after it. Please '
                'move or remove some of them, or choose another folder.'
            )
        else:
            message = (
                f'A folder for the results could not be made in {folder} '
                f'({system_words(refused.__cause__)}). Please choose a folder that can be '
                'written to.'
            )
        raise PostProcessingRefusedError(
            operation=PostProcessingOperation.PLUGIN_PROCESSING,
            reason=refused.reason,
            message=message,
        ) from refused


def _a_waiter() -> concurrent.futures.Future:
    """A future for a build put on the lane, marked running so only the lane settles it."""
    waiter = concurrent.futures.Future()
    waiter.set_running_or_notify_cancel()
    return waiter


def _refuse_unusable_image_scale(pixel_size_um: float | None) -> None:
    """Refuse an image scale a count could not measure at: not a positive number of microns.

    Raises:
        ArgumentRefusedError: ``'not_a_number'``, ``pixel_size_um`` is NaN or
            an infinity; ``'out_of_range'``, it is not above 0.
    """
    if pixel_size_um is None:
        return
    if not is_finite_number(pixel_size_um):
        raise ArgumentRefusedError('not_a_number', argument='pixel_size_um', value=pixel_size_um)
    if pixel_size_um <= 0:
        raise ArgumentRefusedError(
            'out_of_range',
            argument='pixel_size_um',
            value=pixel_size_um,
            takes='above 0 um per pixel, or None for an image that states no scale',
        )


def _existing_file_or_folder(path: pathlib.Path) -> pathlib.Path:
    """*path*, if a file or a folder is there: what an enhance reads."""
    return (
        path
        if path_utils.what_is_at(path) is path_utils.At.FOLDER
        else path_utils.existing_file(path)
    )


def _results_table(results: FilePath):
    """The cell-count results file at *results*, read as the table a graph draws."""
    from _lumascope.modules.post_processing import read_cell_count_results

    return read_cell_count_results(path_utils.existing_file(results))


def _plottable_axes(table, x: str | None, y: str | None) -> tuple[list[str], list[str]]:
    """The columns of *table* each axis can take, once *x* and *y* are among them."""
    from _lumascope.modules.post_processing import results_axes

    x_axes, y_axes = results_axes(table)
    for axis, column, plottable in (('X', x, x_axes), ('Y', y, y_axes)):
        if column is not None and column not in plottable:
            raise PostProcessingRefusedError(
                operation=PostProcessingOperation.GRAPHING,
                reason='axis_not_plottable',
                message=f'{column} cannot be the {axis} axis: the {axis} axis can be '
                f'{", ".join(plottable) or "no column of this file"}.',
            )
    return x_axes, y_axes


def _figure(table, x, y, trendline, x_label, y_label, title) -> Figure:
    """The graph of *y* against *x* from *table*: the axes checked, the trendline fitted."""
    if table is None or x is None or y is None:
        return graph_analysis.draw_graph(
            table,
            None,
            None,
            None,
            x_label=x_label or '',
            y_label=y_label or '',
            title=title,
        )
    _plottable_axes(table, x, y)
    fitted = (
        None if trendline is None else graph_analysis.fit_trendline(trendline, table[x], table[y])
    )
    return graph_analysis.draw_graph(
        table,
        x,
        y,
        fitted,
        x_label=x if x_label is None else x_label,
        y_label=y if y_label is None else y_label,
        title=title,
    )


def _save_graph(results, path, *, x, y, trendline, x_label, y_label, title, on_progress):
    """Draw the graph of the *results* file and write it to *path*: ``graph``'s work on the lane."""
    figure = _figure(_results_table(results), x, y, trendline, x_label, y_label, title)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written whole: a failed save leaves a graph saved there before.
        with path_utils.written_whole(path) as temporary:
            figure.savefig(temporary, format='png')
    except OSError as e:
        raise PostProcessingFaultError(
            operation=PostProcessingOperation.GRAPHING,
            missing=f'The graph could not be written to {path} ({system_words(e)}).',
        ) from e
    return GraphResult(message=f'Saved the graph of {y} against {x} to {path}.', path=path)


# The builds whose folder is asked for in ProtocolData, where a protocol writes its runs.
_BUILT_FROM_PROTOCOL_DATA = frozenset(
    {
        PostProcessingOperation.STITCH,
        PostProcessingOperation.COMPOSITE,
        PostProcessingOperation.VIDEO,
        PostProcessingOperation.PLUGIN_PROCESSING,
    }
)


@host_wiring('lane')
class PostProcessingAPI:
    """The post-processing builds, each run on the post-processing lane."""

    def __init__(
        self,
        *,
        lane: SequentialIOExecutor,
        tiling_grids: TilingGrids,
        has_turret: Callable[[], bool],
        settings_snapshot: Callable[[], dict],
        channel_colors: Callable[[], ChannelColors],
        scope_holder: Callable[[], ActivityHolder | None],
        files_still_writing: Callable[[str], FilesStillWriting | None],
        on_saved: Callable[[pathlib.Path], None],
        claim: Callable[[], ActivityClaim | None],
        plugins: Callable[[], PluginRegistry | None],
    ):
        """
        Args:
            lane: The post-processing lane every build runs on.
            tiling_grids: The installation's tiling grids, the scope's one
                copy, which every protocol a build reads is built against.
            has_turret: Whether the scope has a turret, which decides how a
                folder's images are grouped by objective.
            settings_snapshot: The live user configuration, read when a
                build needs a user setting (the composite's blend
                thresholds).
            channel_colors: Every channel's color, from the Session's one
                read of it, read as each build is asked for.
            scope_holder: What holds the scope now -- a run, a recording, a
                diagnostic, a home -- or None; asked as each build starts.
            files_still_writing: A finished run's files still being written,
                in the words of what waits on them, or None; asked as each
                build starts (``SequencedCaptureRunner.files_still_writing``).
            on_saved: Told the folder a build's files landed in, on the
                lane, before the build answers: of a complete build, of a
                build that failed part way, and of each build ``build``
                chains as it lands.
            claim: The session's activity claim, whose control session
                admits a caller's build and file write, or None for a
                scope no session composes; asked as each one starts.
            plugins: The session's plugins, whose post-processors a person
                runs, or None while none are loaded; read at each ask.
        """
        self._on_saved = on_saved
        self._claim = claim
        self._plugins = plugins
        self.lane = lane
        self._tiling_grids = tiling_grids
        self._has_turret = has_turret
        self._settings_snapshot = settings_snapshot
        self._channel_colors = channel_colors
        self._scope_holder = scope_holder
        self._files_still_writing = files_still_writing
        # Each build submitted through _run, by its lane task, with its
        # progress as its own callback last said; kept from the submit until
        # the call returns, so the lane's running task is named by it.
        self._builds: dict[IOTask, WorkItem] = {}
        self._builds_lock = threading.Lock()
        # Each task of a finished protocol's processors that has not begun
        # them, in the lane's queue or waiting for the run's images.
        self._processors_waiting: set[IOTask] = set()
        # Each build whose answer has been delivered. The lane settles a
        # task's future before it lets the task go, so a caller woken by the
        # answer -- a run's files, a composite's outcome -- would otherwise
        # find the lane still busy with the build it was told has ended.
        self._answered: weakref.WeakSet[IOTask] = weakref.WeakSet()

    def has_work(self) -> bool:
        """Whether the lane is running a build not yet answered, or has one waiting.

        A capture is refused while it does: a capture and a build never
        overlap. A build is over for this once its answer is delivered, so
        a run started from a run's ``files_written`` or a composite's outcome
        is not refused for the build that answered them.
        """
        running = self.lane.running_task
        return self.lane.queue_size() > 0 or (running is not None and running not in self._answered)

    def work(self) -> tuple[WorkItem, ...]:
        """The build the lane is running, how many wait behind it, and the plugins' processing not yet begun.

        A task the lane runs that no member submitted is a protocol's
        processors, which ``submit_processors`` hands it; it reports no
        progress. Until they begin they are counted apart: the close skips
        them, where it waits for a build.
        """
        items = []
        running = self.lane.running_task
        with self._builds_lock:
            build = self._builds.get(running)
            waiting = set(self._processors_waiting)
        if running is not None and running not in waiting:
            items.append(
                build
                if build is not None
                else WorkItem(
                    live_work.WorkKind.POST_PROCESSING, "Post-processing the protocol's images"
                )
            )
        # Counted before they are queued, so a read between the two finds one
        # more waiting than the queue holds.
        queued = self.lane.queue_size() - len(waiting - {running})
        if queued > 0:
            items.append(
                WorkItem(
                    live_work.WorkKind.POST_PROCESSING_QUEUED,
                    'Post-processing waiting to start',
                    left=queued,
                )
            )
        if waiting:
            items.append(
                WorkItem(
                    live_work.WorkKind.PLUGIN_PROCESSING,
                    "Plugins' post-processing waiting to start",
                    left=len(waiting),
                )
            )
        return tuple(items)

    def submit_processors(
        self,
        processors: Callable[[], None],
        *,
        after: Callable[[], object],
        waiter: concurrent.futures.Future,
    ) -> None:
        """Put a finished protocol's *processors* on the lane, to begin once *after* returns.

        Raises:
            HardwareCommandRefusedError: The lane is shut; nothing was submitted.
        """

        def waits_no_more() -> None:
            with self._builds_lock:
                self._processors_waiting.discard(task)

        def in_turn() -> None:
            try:
                after()
            finally:
                waits_no_more()
            processors()

        task = IOTask(action=in_turn)
        with self._builds_lock:
            self._processors_waiting.add(task)
        try:
            self.lane.submit(task, 'plugins.run_protocol_complete_processors', waiter=waiter)
        except BaseException:
            waits_no_more()
            raise

    def stitch_modes(self) -> tuple[StitchMode, ...]:
        """The modes ``stitch(mode=)`` and ``Stitch(mode)`` take.

        Raises:
            Nothing.
        """
        return tuple(StitchMode)

    def projection_methods(self) -> tuple[ZProjectMethod, ...]:
        """The methods ``zproject(method=)`` and ``ZProject(method)`` take.

        Raises:
            Nothing.
        """
        return tuple(ZProjectMethod)

    @api(reads=True)
    def folder_to_choose_from(self, operation: PostProcessingOperation) -> pathlib.Path:
        """Where a window opens its question for the folder, or the one image, ``operation`` is to build from.

        Where that build's captures land: a stitch, a composite, a video or
        a plugin's processing at the live folder's ``ProtocolData``, where a protocol writes its
        runs. A z-projection at the one of ``Manual/Z-Stacks`` (the Z-Stack
        button's) and ``ProtocolData`` (a protocol's) that is there; when
        both are, at the live folder, so neither hides the other's stacks.
        Every other build, and a folder not there yet, at the live folder.

        Args:
            operation: The build the folder or image is asked for.

        Raises:
            Nothing.
        """
        live = pathlib.Path(self._settings_snapshot()['live_folder'])
        if operation in _BUILT_FROM_PROTOCOL_DATA:
            candidates = [live / 'ProtocolData']
        elif operation == PostProcessingOperation.Z_PROJECTION:
            candidates = [live / 'Manual' / 'Z-Stacks', live / 'ProtocolData']
        else:
            candidates = []
        there = [
            folder for folder in candidates if path_utils.what_is_at(folder) is path_utils.At.FOLDER
        ]
        return there[0] if len(there) == 1 else live

    def stitch(
        self,
        folder: FilePath,
        *,
        mode: StitchMode = Stitch.mode,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult:
        """Stitch each tiled scan in *folder* into one mosaic per group.

        Args:
            mode: How the tiles are registered.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, *mode* is not a
                ``StitchMode``, before the build is queued.
            PathRefusedError: ``'path_not_found'``, nothing is at
                *folder*; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: a folder it cannot build from
                (``ProtocolPostProcessor``): ``'protocol_data_unreadable'``,
                ``'no_images'``, ``'unsupported_source_format'``,
                ``'output_outside_folder'``, ``'collision'``,
                ``'excluded_inputs'`` or ``'no_data'``.
            PostProcessingFaultError: some groups could not be built; the
                files that were are named.
        """
        return self._run(
            _answering(_build_result, self._stitch_build(Stitch(mode=mode))),
            'stitch',
            pathlib.Path(folder),
            operation=PostProcessingOperation.STITCH,
            writes_beside=True,
            saved_in=_built_folder,
            on_progress=on_progress,
        )

    def zproject(
        self,
        folder: FilePath,
        *,
        method: ZProjectMethod = ZProject.method,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult:
        """Project each Z-stack in *folder* to one image by *method*
        (a ``ZProjectMethod``).

        Raises:
            ArgumentRefusedError: ``'not_offered'``, *method* is not a
                ``ZProjectMethod``, before the build is queued.
            PathRefusedError: ``'path_not_found'``, nothing is at
                *folder*; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: a folder it cannot build from
                (``ProtocolPostProcessor``): ``'protocol_data_unreadable'``,
                ``'no_images'``, ``'unsupported_source_format'``,
                ``'output_outside_folder'``, ``'collision'``,
                ``'excluded_inputs'`` or ``'no_data'``.
            PostProcessingFaultError: some groups could not be built; the
                files that were are named.
        """
        return self._run(
            _answering(_build_result, self._zproject_build(ZProject(method=method))),
            'zproject',
            pathlib.Path(folder),
            operation=PostProcessingOperation.Z_PROJECTION,
            writes_beside=True,
            saved_in=_built_folder,
            on_progress=on_progress,
        )

    def composite(
        self,
        folder: FilePath,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult:
        """Merge each multi-channel position in *folder* into one composite.

        Each channel's blend threshold is the user's configuration -- the
        same setting a run's own merge uses -- read when the build is asked
        for. A composite is OME-TIFF when every channel it merges is, plain
        TIFF otherwise, whatever the settings say when it is built.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                *folder*; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: a
                folder it cannot build from (``ProtocolPostProcessor``):
                ``'protocol_data_unreadable'``, ``'no_images'``,
                ``'unsupported_source_format'``, ``'output_outside_folder'``,
                ``'collision'``, ``'excluded_inputs'`` or ``'no_data'``.
            PostProcessingFaultError: some groups could not be built; the
                files that were are named.
        """
        return self._run(
            _answering(_build_result, self._live_composite_build()),
            'composite',
            pathlib.Path(folder),
            operation=PostProcessingOperation.COMPOSITE,
            writes_beside=True,
            saved_in=_built_folder,
            on_progress=on_progress,
        )

    def video(
        self,
        folder: FilePath,
        *,
        frame_rate_fps: float | str | None = Video.frame_rate_fps,
        timestamp_overlay: bool = Video.timestamp_overlay,
        on_progress: ProgressCallback | None = None,
    ) -> BuildResult:
        """Build video(s) from *folder*: a protocol scan's time series, or a
        manual frames recording.

        Args:
            frame_rate_fps: The playback rate, a finite number of at least 1 or its
                text; None, or text that is blank, plays a recording as it
                was recorded: each frame at the time it was taken, so a lost
                frame is a gap, or evenly at its measured rate when its first
                frame states no time; a protocol's stills then play at 5
                frames a second. A recording
                is a manual one or a protocol's video step saved as frames.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                *folder*; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: ``'invalid_setting'``,
                *frame_rate_fps* is not a playback rate, before the build is
                queued; or a folder it cannot build from
                (``ProtocolPostProcessor``): ``'protocol_data_unreadable'``,
                ``'no_images'``, ``'unsupported_source_format'``,
                ``'output_outside_folder'``, ``'collision'``,
                ``'excluded_inputs'`` or ``'no_data'``; or
                ``'names_exhausted'``, a manual recording's every numbered
                video name is taken; or ``'manifest_unreadable'``, a manual
                recording's details file is there but cannot be read as one.
            PostProcessingFaultError: some groups could not be built; the
                files that were are named. A protocol recording whose details
                file cannot be read is one such group.
        """
        build = self._video_build(
            Video(frame_rate_fps=frame_rate_fps, timestamp_overlay=timestamp_overlay)
        )
        return self._run(
            _answering(_build_result, build),
            'video',
            pathlib.Path(folder),
            operation=PostProcessingOperation.VIDEO,
            writes_beside=True,
            saved_in=_built_folder,
            on_progress=on_progress,
        )

    @api(in_process=True, admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def build(
        self,
        folder: ExistingPath,
        *,
        zproject: ZProject | None = None,
        stitch: Stitch | None = None,
        composite: bool = False,
        video: Video | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> BuildsResult:
        """Run the chosen builds over ``folder`` in one call, in the order that
        keeps the data honest: z-project, stitch, composite, video.

        A projection is made of raw slices, never of mosaics; a stitched
        composite is made from the stitched channels, never by stitching
        composites. Each build takes only what the build before it in this
        call carried forward -- what that build made, and the images it did
        not consume (an ordinary Add step's image beside a tiled stack) --
        so the call makes the chain's product and its inputs, not every
        combination the folder's images allow: z-project, stitch and
        composite of a 2x2 tiled, 3-slice, 2-channel scan make 8
        projections, 2 stitched projections and 1 composite. Every chosen
        build's settings are checked before any build starts, and the call
        runs as one task on the post-processing lane, so no other build
        touches the folder between its steps.

        A call of one build reads, refuses and answers as that build's own
        member: it takes every image of the folder its member takes, derived
        ones among them (a stitch stitches the folder's z-projections), and a
        build with nothing to do refuses ``'no_data'``. Beside other builds, a
        build with nothing to do in the folder -- video on a single-scan run
        -- is skipped and named in the answer, and the next build takes what
        it was given. Any other refusal or failure stops the call and is
        raised as that build's own outcome, unchanged; the files the earlier
        builds made are in the folder and its record, and the same call made
        again rebuilds nothing already made and resumes at the build that
        stopped, once its cause is gone. One that does not go -- a raw slice
        missing -- stops the call there every time; the later builds can then
        be made only from the raw captures, by a call that leaves that build
        out.

        Args:
            folder: The folder of a protocol's captures; the builds read it
                and write their files into it.
            zproject: The z-projection's settings, or None for no
                z-projection.
            stitch: The stitch's settings, or None for no stitch.
            composite: True to merge each multi-channel position into one
                composite, its thresholds the user's configuration and its
                format its channels'; False for no composite.
            video: The video's settings, or None for no video.
            on_progress: Called with the percentage of the whole call and,
                for a call of several builds, a line naming the build running
                (that build's own detail on the line below it); a call of one
                build passes that build's own words. From the thread the
                builds run on; None for no progress.

        Returns:
            A ``BuildsResult``: ``built``, each build run and what it made,
            and ``skipped``, each build with nothing to do and why, both in
            the order run; ``message``, each build's outcome in words.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_build``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``folder``; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: ``'invalid_setting'``, no build is
                chosen, or a chosen build's setting is one the build cannot
                use (a ``Video.frame_rate_fps`` that is not a number of at
                least 1), before anything is queued; or the refusal of the
                build that stopped the call, its ``operation`` naming it:
                ``'protocol_data_unreadable'``, ``'no_images'``,
                ``'unsupported_source_format'``, ``'output_outside_folder'``,
                ``'collision'``, ``'excluded_inputs'``,
                ``'names_exhausted'`` or ``'manifest_unreadable'`` (a
                recording's details file that cannot be read); ``'no_data'``,
                the one build chosen has nothing to do. Beside other builds, a
                build with nothing to do is skipped, never raised.
            PostProcessingFaultError: the build that stopped the call did not
                produce everything; its ``operation`` names it:
                ``'post_processing_failed'``, it produced nothing;
                ``'post_processing_incomplete'``, it produced part, named in
                ``produced_paths``.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            FrameDepthError: ``'frame_depth_exceeded'``, a frame holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it.
        """
        refuse_waiting_on_this_thread('build')
        return self._build(
            folder,
            zproject=zproject,
            stitch=stitch,
            composite=composite,
            video=video,
            on_progress=on_progress,
            waiter=None,
        )

    @api(stop='Operation.stop', admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def start_build(
        self,
        folder: ExistingPath,
        *,
        zproject: ZProject | None = None,
        stitch: Stitch | None = None,
        composite: bool = False,
        video: Video | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> Operation[BuildsResult]:
        """Start ``build``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The same builds, in the same order, as one task on the
        post-processing lane; the operation is done with what ``build`` would
        have returned or raised. Its ``stop()`` ends the call: the build running
        finishes the unit it is on (an image, a group, a frame) and no later
        build begins, and the operation raises ``PostProcessingStoppedError``
        naming what was made; stopped while it waits, it never starts. The
        admission's refusals (``'scope_held'``, ``'files_writing'`` and the
        rest) are judged on the lane, so the operation raises them, never the
        call. A control session another client holds refuses the call itself,
        before anything is queued.

        Args:
            folder: As for ``build``.
            zproject: As for ``build``.
            stitch: As for ``build``.
            composite: As for ``build``.
            video: As for ``build``.
            on_progress: As for ``build``.

        Raises:
            PostProcessingRefusedError: ``'invalid_setting'``, no build is
                chosen, or a chosen build's setting is one the build cannot
                use (a ``Video.frame_rate_fps`` that is not a number of at
                least 1); nothing was queued. The operation raises the refusal
                of the build that stopped it, as ``build``:
                ``'protocol_data_unreadable'``, ``'no_images'``,
                ``'unsupported_source_format'``, ``'output_outside_folder'``,
                ``'collision'``, ``'excluded_inputs'``, ``'names_exhausted'``,
                ``'manifest_unreadable'``, or ``'no_data'`` when the one build
                chosen has nothing to do. Its ``post_processing`` door is
                asked on the lane, so the door's refusals are the
                operation's too, never the call's.
            PathRefusedError: ``'path_not_found'``, nothing is at ``folder``;
                ``'not_a_folder'``, a file is; the operation raises it, never
                the call.
            PostProcessingFaultError: ``'post_processing_failed'`` or
                ``'post_processing_incomplete'``, the build that stopped the
                call did not produce everything, as ``build``; the operation
                raises it, never the call.
            PostProcessingStoppedError: ``'stopped'``, ``stop()`` ended it;
                ``produced_paths`` names what it made; the operation raises
                it, never the call.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            FrameDepthError: ``'frame_depth_exceeded'``, a frame holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it; the operation raises it.
        """
        stop = threading.Event()
        return Operation.following(
            self._build(
                folder,
                zproject=zproject,
                stitch=stitch,
                composite=composite,
                video=video,
                on_progress=on_progress,
                waiter=_a_waiter(),
                stop=stop,
            ),
            stop=stop.set,
        )

    def _build(
        self,
        folder: FilePath,
        *,
        zproject: ZProject | None,
        stitch: Stitch | None,
        composite: bool,
        video: Video | None,
        on_progress: ProgressCallback | None,
        waiter: concurrent.futures.Future | None,
        stop: threading.Event | None = None,
    ):
        """``build``'s builds put on the lane: answered, or *waiter* returned (``_on_lane``); *stop* ends them."""
        # Each chosen build made now, so every one's settings are checked
        # before any is queued.
        made = (
            (PostProcessingOperation.Z_PROJECTION, zproject and self._zproject_build(zproject)),
            (PostProcessingOperation.STITCH, stitch and self._stitch_build(stitch)),
            (PostProcessingOperation.COMPOSITE, composite and self._live_composite_build()),
            (PostProcessingOperation.VIDEO, video and self._video_build(video)),
        )
        chosen = [(operation, run) for operation, run in made if run]
        if not chosen:
            raise PostProcessingRefusedError(
                operation=PostProcessingOperation.POST_PROCESSING,
                reason='invalid_setting',
                message='No build was chosen: pass the settings of at least one build.',
            )
        # A call of one build is refused and stopped as that build, as its own member is.
        return self._run(
            functools.partial(self._chain, folder=pathlib.Path(folder), chosen=chosen),
            'build',
            pathlib.Path(folder),
            operation=(
                chosen[0][0] if len(chosen) == 1 else PostProcessingOperation.POST_PROCESSING
            ),
            writes_beside=True,
            saved_in=_chained_folder,
            on_progress=on_progress,
            waiter=waiter,
            stop=stop,
        )

    def _chain(
        self,
        path: pathlib.Path,
        *,
        folder: pathlib.Path,
        chosen: list[tuple[PostProcessingOperation, Callable[..., dict]]],
        on_progress: ProgressCallback,
        stop_requested: Callable[[], bool] | None = None,
    ) -> BuildsResult:
        """The chosen builds, in order, on the lane task ``build`` submitted.

        A stop asked of the call (*stop_requested*, None for a call that
        takes none) ends it before the next build begins, or inside the
        build running, which ends it as that build's own outcome.
        """
        from _lumascope.modules.protocol_post_processor import raw_rows

        built: list[BuildStep] = []
        skipped: list[SkippedBuild] = []
        # Each rule of a chain holds for the builds beside it, so a call of
        # one build reads, refuses and speaks as that build's own member.
        several = len(chosen) > 1
        # When a later build follows, the first takes the raw captures, so the
        # later one reads this chain's outputs and no derived image already in
        # the folder.
        takes: Callable | None = raw_rows if several else None
        for index, (operation, run) in enumerate(chosen):
            stage_progress = on_progress
            if several:
                stage = f'Building {index + 1} of {len(chosen)}: {operation.label}'
                self._name_running_build(f'{stage}, in {pathlib.Path(folder).name}')

                def stage_progress(
                    percent: float, detail: str | None = None, index=index, stage=stage
                ):
                    said = stage if detail is None else f'{stage}\n{detail}'
                    on_progress((index + percent / 100) / len(chosen) * 100, said)

            if stop_requested is not None and stop_requested():
                raise PostProcessingStoppedError(operation=operation)
            try:
                answer = run(
                    path, select=takes, on_progress=stage_progress, stop_requested=stop_requested
                )
            except PostProcessingRefusedError as refused:
                # A build with nothing to do is skipped only beside others,
                # so that it never stops the rest.
                if refused.reason != 'no_data' or not several:
                    raise
                skipped.append(SkippedBuild(operation=operation, message=str(refused)))
                continue
            step = BuildStep(operation=operation, result=_build_result(answer))
            built.append(step)
            landed = _built_folder(step.result)
            if landed is not None:
                self._on_saved(landed)
            if index + 1 < len(chosen):
                # Only a build another follows hands on what it carries: a
                # video is last, and one of a manual recording reads no
                # protocol folder to carry anything from.
                takes = functools.partial(_rows_among, answer['carried_forward'])
        said = [f'{step.operation.label}: {step.result.message}' for step in built]
        # A skipped build's words name it, as every post-processing refusal's do.
        said += [f'{step.message} Skipped.' for step in skipped]
        return BuildsResult(message=' '.join(said), built=tuple(built), skipped=tuple(skipped))

    def run_hyperstack(
        self,
        run_dir: pathlib.Path,
        *,
        save_encoding: str,
        channel_colors: ChannelColors,
        written: Callable[[], None],
        stills: bool,
        recordings: bool,
    ) -> concurrent.futures.Future:
        """Put a finished run's per-well hyperstack build on the lane, without waiting.

        Not on the wire: a run's folder does not record the encoding its
        images were saved in, which a stack needs to bring 8-bit planes into
        a 16-bit stack, so only the run that wrote them can ask.
        *save_encoding* and *channel_colors* are the run's own. *written*
        blocks until the run's images are all on disk and raises when they
        will not be; the build waits on it before it starts, so a stack is
        never built from a folder still filling. The run's own files and its
        own hold are no reason to refuse it. *stills* and *recordings* are
        the families the run's formats stack: its stills under the Sequenced
        format, each video step's frames under the recording format.

        Returns:
            The future the build settles: the builder's answer, or what
            *written* raised, or the builder's refusal or failure
            (``ProtocolPostProcessor.load_folder``).

        Raises:
            HardwareCommandRefusedError: the lane is closed.
        """
        from _lumascope.modules.protocol_post_processor import rows_of
        from _lumascope.modules.stack_builder import StackBuilder

        return self._on_lane(
            functools.partial(
                StackBuilder(has_turret=self._has_turret()).load_folder,
                tiling_grids=self._tiling_grids,
                select=rows_of(stills=stills, recordings=recordings),
                save_encoding=save_encoding,
                channel_colors=channel_colors,
            ),
            'run_hyperstack',
            run_dir,
            admit=written,
            reads=path_utils.existing_folder,
            entry=_the_runs_own,
            said=lambda answer: answer['message'],
            waiter=_a_waiter(),
        )

    def run_composite(
        self,
        run_dir: pathlib.Path,
        *,
        thresholds: dict,
        channel_colors: ChannelColors,
        written: Callable[[], None],
    ) -> concurrent.futures.Future:
        """Put a finished composite run's merge on the lane, without waiting.

        Not on the wire: the merge is the composite run's own, made from the
        thresholds and colors the run took at its start, never the live
        settings a caller's composite reads, and in the format its frames
        were saved in, as every composite is. *written* is
        ``run_hyperstack``'s.

        Returns:
            The future the merge settles: the builder's answer, or what
            *written* raised, or the builder's refusal or failure.

        Raises:
            HardwareCommandRefusedError: the lane is closed.
        """
        return self._on_lane(
            self._composite_build(thresholds=thresholds, channel_colors=channel_colors),
            'run_composite',
            run_dir,
            admit=written,
            reads=path_utils.existing_folder,
            entry=_the_runs_own,
            said=lambda answer: answer['message'],
            waiter=_a_waiter(),
        )

    def recording_hyperstack(
        self,
        frames: pd.DataFrame,
        folder: pathlib.Path,
        output: pathlib.Path,
        *,
        save_encoding: str,
        channel_colors: ChannelColors,
    ) -> dict:
        """Build a finished recording's one stack of *frames* at *output*, on the lane.

        Not on the wire, for the reason ``run_hyperstack`` gives; the
        recording asks once its frames are written. The answer is the
        builder's: ``status`` False with its ``error`` when it declined.

        Raises:
            InputFramesUnusableError: frames the stack cannot use.
        """
        from _lumascope.modules.stack_builder import StackBuilder

        def stack(path: pathlib.Path, on_progress: ProgressCallback) -> dict:
            return StackBuilder(has_turret=self._has_turret()).create_single_recording_stack(
                df=frames,
                path=path,
                output_file_loc=output,
                save_encoding=save_encoding,
                channel_colors=channel_colors,
                on_progress=on_progress,
            )

        return self._on_lane(
            stack,
            'recording_hyperstack',
            folder,
            admit=lambda: None,
            reads=path_utils.existing_folder,
            entry=_the_runs_own,
            said=lambda answer: 'built' if answer['status'] else answer['error'],
        )

    def _name_running_build(self, name: str) -> None:
        """Rename the build the lane is running, for ``work`` to say."""
        with self._builds_lock:
            running = self.lane.running_task
            if running in self._builds:
                self._builds[running] = dataclasses.replace(self._builds[running], name=name)

    def _stitch_build(self, settings: Stitch) -> Callable[..., dict]:
        """The stitch of *settings*, whose mode its record judged as it was built."""
        from _lumascope.modules.stitcher import Stitcher

        return functools.partial(
            Stitcher(has_turret=self._has_turret()).load_folder,
            tiling_grids=self._tiling_grids,
            stitching_mode=settings.mode,
            channel_colors=self._channel_colors(),
        )

    def _zproject_build(self, settings: ZProject) -> Callable[..., dict]:
        """The z-projection of *settings*, whose method its record judged as it was built."""
        from _lumascope.modules.zprojector import ZProjector

        return functools.partial(
            ZProjector(has_turret=self._has_turret()).load_folder,
            tiling_grids=self._tiling_grids,
            method=settings.method,
            channel_colors=self._channel_colors(),
        )

    def _live_composite_build(self) -> Callable[..., dict]:
        """A caller's composite, its thresholds read from the live settings now.

        Nothing is checked here: the stored values are kept in range where
        they are written and loaded.
        """
        import _lumascope.modules.config_helpers as config_helpers

        live = self._settings_snapshot()
        return self._composite_build(
            thresholds=config_helpers.get_composite_blend_thresholds(live),
            channel_colors=self._channel_colors(),
        )

    def _composite_build(
        self, *, thresholds: dict, channel_colors: ChannelColors
    ) -> Callable[..., dict]:
        """The composite of the thresholds and colors it is handed: one source per call."""
        from _lumascope.modules.composite_generation import CompositeGeneration

        return functools.partial(
            CompositeGeneration(has_turret=self._has_turret()).load_folder,
            tiling_grids=self._tiling_grids,
            brightness_thresholds_percent=thresholds,
            channel_colors=channel_colors,
        )

    def _video_build(self, settings: Video) -> Callable[..., dict]:
        """The video of *settings*, its rate checked before anything is queued."""
        from _lumascope.modules.video_builder import VideoBuilder

        return functools.partial(
            VideoBuilder(has_turret=self._has_turret()).build_from_folder,
            tiling_grids=self._tiling_grids,
            frame_rate_fps=self._playback_rate(settings.frame_rate_fps),
            enable_timestamp_overlay=settings.timestamp_overlay,
            channel_colors=self._channel_colors(),
        )

    @api(in_process=True, admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def enhance(
        self,
        target: ExistingPath,
        *,
        on_progress: ProgressCallback | None = None,
        on_derived_image: Callable[[np.ndarray, int], None] | None = None,
    ) -> EnhanceResult:
        """Quick Enhance ``target`` -- one image, or every image in a folder --
        each to its own derived file beside its source.

        Each step -- auto-levels, gamma, illumination correction, denoise,
        sharpening -- runs as its switch in the ``quick_enhance`` settings
        says, read when the enhance is asked, so a folder is enhanced one way
        throughout. A switch is changed through ``set_setting``:
        ``set_setting('quick_enhance.sharpen_enabled', False)``. Each file is
        written as a capture under the ``image_mode`` in settings, read at the
        same time: 8 bits under the 8-bit mode, the payload right-aligned under
        Scientific, filling its container under Scaled, and a channel's color
        as that mode gives it (false-color RGB only under the false-color
        mode).

        Args:
            target: The image file, or the folder of images, to enhance.
            on_progress: Called with a percentage and what the enhance is
                doing, from the thread it runs on; None for no progress.
            on_derived_image: Called with each enhanced image and its
                significant bits as it is saved, for a caller that shows it.

        Returns:
            Each derived file, the folder they are in, and the outcome in
            words.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_enhance``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``target``.
            PostProcessingRefusedError: ``'image_unreadable'``, ``target`` is
                a file that is not an image Quick Enhance can read;
                ``'no_images'``, a folder that holds no image file;
                ``'no_data'``, a folder whose images are none it can read.
            PostProcessingFaultError: a file could not be enhanced; a
                folder's images after it are still tried. The disk had no
                room for an image, its size and 500 MB more, as a run's
                write is judged: the enhance stopped there, and no image
                after it was tried. ``'post_processing_failed'``, no image
                was written; ``'post_processing_incomplete'``, some of a
                folder's were, named in ``produced_paths``.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
        """
        refuse_waiting_on_this_thread('enhance')
        return self._enhance_on_lane(
            target, on_progress=on_progress, on_derived_image=on_derived_image, waiter=None
        )

    @api(stop='Operation.stop', admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def start_enhance(
        self,
        target: ExistingPath,
        *,
        on_progress: ProgressCallback | None = None,
        on_derived_image: Callable[[np.ndarray, int], None] | None = None,
    ) -> Operation[EnhanceResult]:
        """Start ``enhance``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The same enhance, its settings read when it is asked, as one task on
        the post-processing lane; the operation is done with what ``enhance``
        would have returned or raised. Its ``stop()`` ends a folder's enhance
        after the image it is on, and the operation raises
        ``PostProcessingStoppedError`` naming the copies made; stopped while it
        waits, it never starts. The admission's refusals (``'scope_held'``,
        ``'files_writing'`` and the rest) are judged on the lane, so the
        operation raises them, never the call. A control session another
        client holds refuses the call itself, before anything is queued.

        Args:
            target: As for ``enhance``.
            on_progress: As for ``enhance``.
            on_derived_image: As for ``enhance``.

        Raises:
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            PathRefusedError: ``'path_not_found'``, nothing is at ``target``;
                the operation raises it, never the call.
            PostProcessingRefusedError: ``'image_unreadable'``,
                ``'no_images'`` or ``'no_data'``, as ``enhance``; the
                operation raises it, never the call. Its ``post_processing``
                door is asked on the lane, so the door's refusals are the
                operation's too, never the call's.
            PostProcessingFaultError: ``'post_processing_failed'`` or
                ``'post_processing_incomplete'``, as ``enhance``; the
                operation raises it, never the call.
            PostProcessingStoppedError: ``'stopped'``, ``stop()`` ended it;
                ``produced_paths`` names what it made; the operation raises
                it, never the call.
        """
        stop = threading.Event()
        return Operation.following(
            self._enhance_on_lane(
                target,
                on_progress=on_progress,
                on_derived_image=on_derived_image,
                waiter=_a_waiter(),
                stop=stop,
            ),
            stop=stop.set,
        )

    def _enhance_on_lane(
        self,
        target: FilePath,
        *,
        on_progress: ProgressCallback | None,
        on_derived_image: Callable[[np.ndarray, int], None] | None,
        waiter: concurrent.futures.Future | None,
        stop: threading.Event | None = None,
    ):
        """``enhance`` put on the lane: answered, or *waiter* returned (``_on_lane``); *stop* ends it."""
        import _lumascope.modules.config_helpers as config_helpers
        from _lumascope.modules.quick_enhance import QuickEnhanceSettings

        # One snapshot for the switches and the image mode, so a folder is
        # enhanced and written one way throughout.
        snapshot = self._settings_snapshot()
        return self._run(
            self._enhance,
            'enhance',
            pathlib.Path(target),
            operation=PostProcessingOperation.QUICK_ENHANCE,
            writes_beside=True,
            saved_in=lambda result: result.output_folder,
            reads=_existing_file_or_folder,
            on_progress=on_progress,
            on_derived_image=on_derived_image,
            channel_colors=self._channel_colors(),
            settings=QuickEnhanceSettings(**snapshot['quick_enhance']),
            save_encoding=config_helpers.get_image_capture_config_from_settings(
                snapshot
            ).save_encoding,
            waiter=waiter,
            stop=stop,
        )

    @api
    @property
    def default_cell_count_method(self) -> CellCountMethod:
        """The default cell-count method, for ``count_cells(method=)``:
        ``CellCountMethod()``.

        Raises:
            Nothing.
        """
        return CellCountMethod()

    @api
    @property
    def cell_count_limits(self) -> CellCountLimits:
        """The values a cell-count method's threshold, sphericity and intensity bounds may take.

        A method holding a value outside them is refused as it is built
        (``'method_invalid'``); a slider for one spans its range.

        Raises:
            Nothing.
        """
        return CELL_COUNT_LIMITS

    @api(reads=True)
    def load_cell_count_method(self, file_path: ExistingPath) -> CellCountMethod:
        """The cell-count method saved in the file at ``file_path``.

        Read on the caller's thread, not the post-processing lane, so a
        form taking a method does not wait behind a build. A file saved
        before the count read each image's scale carries the old fixed
        default of 1.0 pixels per um, which the load drops, saying so
        once.

        Args:
            file_path: The method file to read, as ``save_cell_count_method``
                writes it.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``file_path``; ``'not_a_file'``, a folder is.
            PostProcessingRefusedError: ``'method_unreadable'``, the
                file cannot be read or is not a method file;
                ``'method_invalid'``, it holds a method the count cannot use.
                The message names the file.
        """
        from _lumascope.modules.post_processing import load_cell_count_method

        return load_cell_count_method(file_path)

    @api(admitted_by=(Admission.GUARDED_WRITE,))
    @_guarded_write
    def save_cell_count_method(self, method: CellCountMethod, file_path: FilePath) -> None:
        """Write ``method`` to ``file_path`` as a cell-count method file, which
        ``load_cell_count_method`` reads back.

        Written on the caller's thread, as the load is read, and written
        whole: a write that fails leaves a method saved there before as it
        was.

        Args:
            method: The cell-count method to write.
            file_path: The file to write, its name ending in ``.json``; a missing
                folder is made where it sends it.

        Raises:
            PathRefusedError: ``'not_a_file'``, a folder is at
                ``file_path``; ``'wrong_extension'``, its name does not end in
                ``.json`` (in any case), which is not added; ``'not_a_folder'``,
                a file is where its folder would be. Nothing is written.
            PostProcessingRefusedError: ``'method_invalid'``, a
                ``method`` sent as its fields holds what ``CellCountMethod``
                refuses. Nothing is written.
            PostProcessingFaultError: ``'post_processing_failed'``, the
                disk refused the folder or the write; chained from its
                ``OSError``, and the words give the system's reason. A
                method saved there before is kept.
        """
        from _lumascope.modules import post_processing

        post_processing.save_cell_count_method(method, file_path)

    @api
    def with_pixels_per_um(
        self, method: CellCountMethod, pixels_per_um: float | str | None
    ) -> CellCountMethod:
        """``method``, counting at ``pixels_per_um`` pixels per um.

        A string is read as the number it spells, as a person types it into
        a box: a whole number as an integer, so the box can show back exactly
        what was typed. An empty or blank string, like None, is no override:
        the count reads each image's own scale.

        Args:
            method: The cell-count method to change.
            pixels_per_um: The pixels per um to count at: a number, the words
                typed for one, or None or an empty string for each image's
                own scale.

        Raises:
            PostProcessingRefusedError: ``'method_invalid'``, a string that
                spells no number, a scale the count cannot use, or a
                ``method`` sent as its fields that ``CellCountMethod``
                refuses. Nothing changes.
        """
        from _lumascope.modules.post_processing import with_pixels_per_um

        return with_pixels_per_um(method, pixels_per_um)

    @api
    def cell_count_size_scale(
        self,
        method: CellCountMethod,
        *,
        shape: tuple[int, ...] | None = None,
        pixel_size_um: float | None = None,
    ) -> CellCountSizeScale:
        """The scale ``method`` counts an image of ``shape`` at, and what its size sliders stand for.

        For a client that draws the cell count's size sliders: the size each
        position stands for, and how far the image's sizes reach.

        The scale is the one ``preview_cell_count`` and ``count_cells``
        measure at: the method's ``pixels_per_um``, else ``pixel_size_um``, else
        pixels. Each slider's top stop is the largest size the image holds
        at that scale, and its low end is stretched, so the small sizes most
        methods bound get most of the travel.

        Args:
            method: The cell-count method the image is counted by.
            shape: The image's rows and columns (and channels), or None for
                no image yet, when a slider position stands for its own size.
            pixel_size_um: The image's own scale in um per pixel, or
                None when it states none.

        Returns:
            A ``CellCountSizeScale``: ``pixels_per_um``, the scale the count
            measures at (None when it counts in pixels), and ``area`` and
            ``perimeter``, each slider's stops, whose ``reach`` is the
            largest size the image holds (100 with no ``shape``).

        Raises:
            ArgumentRefusedError: ``'wrong_kind'``, ``shape`` is not an
                image's rows and columns, each at least one;
                ``'not_a_number'`` or ``'out_of_range'``, ``pixel_size_um``
                is not a positive number of um per pixel.
        """
        from _lumascope.modules.post_processing import cell_count_scale, size_slider_stops

        if shape is not None and (
            len(shape) not in (2, 3)
            or not all(is_integer_number(side) and side >= 1 for side in shape)
        ):
            raise ArgumentRefusedError(
                'wrong_kind',
                argument='shape',
                value=shape,
                takes="an image's rows and columns (and channels), each at least 1, or None",
            )
        _refuse_unusable_image_scale(pixel_size_um)
        pixels_per_um = cell_count_scale(method, pixel_size_um)

        def stops(size: str) -> SizeSliderStops:
            if shape is None:
                return SizeSliderStops(positions=(0.0, 100.0), sizes=(0.0, 100.0), reach=100.0)
            positions, sizes, reach = size_slider_stops(size, shape, pixels_per_um)
            return SizeSliderStops(positions=positions, sizes=sizes, reach=reach)

        return CellCountSizeScale(
            pixels_per_um=pixels_per_um, area=stops('area'), perimeter=stops('perimeter')
        )

    @api(in_process=True, reads=True)
    def read_cell_count_image(self, file_path: ExistingPath) -> CellCountImage:
        """The image saved at ``file_path``, as ``preview_cell_count`` counts it.

        One read answers the pixels with their payload depth, the channel
        and the scale the file states, as ``count_cells`` reads each image
        of a folder, so a form previewing a method counts what the folder
        count would. Read on the caller's thread, not the post-processing
        lane.

        Args:
            file_path: The image file to read.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``file_path``; ``'not_a_file'``, a folder is.
            PostProcessingRefusedError: ``'image_unreadable'``, the file is
                not an image, or the system will not read it; the message
                names it.
        """
        from _lumascope.modules.post_processing import read_cell_count_image

        return read_cell_count_image(file_path)

    @api(in_process=True)
    def preview_cell_count(
        self,
        image: CellCountImage,
        method: CellCountMethod,
    ) -> CellCountPreview:
        """Count the cells in ``image`` by ``method``, as ``count_cells`` counts
        each image of a folder, and answer the outlines and the counts.

        Counted on the caller's thread, not the post-processing lane, so a
        form previewing a method while a build or a run goes on is not held
        behind it. The image is measured at the scale ``count_cells`` would
        measure its file at: the method's ``pixels_per_um``, else the image's
        own ``pixel_size_um``, else in pixels. An image of a channel is
        counted as that channel's mono, as ``count_cells`` counts its file.

        The outlined image is red-green-blue: a mono image in its channel's
        color (``ScopeSession.channel_colors``), gray with no channel, and a
        color image in its own colors; the outlines are in the complement of
        the image's color, brightened to full, and orange on gray.

        Args:
            image: The pixels the caller holds, with their depth, channel
                and scale (``read_cell_count_image``), so a form that adjusts
                the method reads no file.
            method: The cell-count method to count by.

        Raises:
            PostProcessingRefusedError: ``'no_scale'``, the image is
                counted in pixels and ``method`` bounds an area or a
                perimeter, which are in um.
            ArgumentRefusedError: ``'out_of_range'``, the image's
                ``significant_bits`` is outside 1 to 16, the depths a frame's
                16-bit container holds, or its ``pixel_size_um`` is not
                above 0; ``'not_a_number'``, its ``pixel_size_um`` is NaN or
                an infinity;
                ``'channel_unknown'``, its ``channel`` is not one of this
                release's channels.
            FrameDepthError: ``'frame_depth_exceeded'``, the image holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it.
        """
        from _lumascope.modules import image_utils
        from _lumascope.modules.post_processing import PostProcessing, cell_count_scale

        image_utils.refuse_unusable_depth(image.significant_bits)
        _refuse_unusable_image_scale(image.pixel_size_um)
        if image.channel is not None:
            channel_record.refuse_unknown_channel(image.channel)
        outlined, stats = PostProcessing().preview_cell_count(
            image,
            method,
            pixels_per_um=cell_count_scale(method, image.pixel_size_um),
            channel_colors=self._channel_colors(),
        )
        summary = stats['summary']
        return CellCountPreview(
            image=outlined,
            counts=CellCounts(
                num_cells=summary['num_regions'],
                total_object_area_px2=summary['total_object_area_px2'],
                total_object_area_um2=summary['total_object_area_um2'],
                total_object_intensity=summary['total_object_intensity'],
            ),
        )

    @api(in_process=True, admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def count_cells(
        self,
        folder: ExistingPath,
        *,
        method: CellCountMethod,
        channel: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> CellCountResult:
        """Count the cells in the images directly in ``folder`` by ``method``,
        writing ``results.csv`` into the folder and ``method`` beside it as
        ``results_method.json``.

        In a run's folder (or a folder inside one) only the images the run's
        record names are counted: its captures and what builds made from
        them. In a folder with no run record every image is, but a Quick
        Enhance copy and a still's copy with the bullseye or crosshairs
        drawn on it. Rows are in the order the images were taken, then by
        name.

        Args:
            folder: The folder of images to count. An earlier count's
                results and method there are kept: this count's pair takes
                the next free number, ``results_001.csv`` with
                ``results_001_method.json``, and the answer names it.
            method: The cell-count method to count by.
            channel: The one channel to count, by its key; None counts
                every channel. An image is of the channel its file states,
                else its run record's, an old run's name (``Blue``) read as
                the channel it names today; one of another channel, or of
                none, is left out.
            on_progress: Called with a percentage and what the count is
                doing, from the thread it runs on; None for no progress.

        Returns:
            The results table, the method file, how many images were
            counted, each image left out and why, and the outcome in words.

        Raises:
            BlockingCallRefusedError: ``'wait_on_ui_thread'``, called on the UI
                thread, whose form is ``start_count_cells``.
                ``'wait_on_motion_monitor'``, called in a position or turret
                listener on the motion monitor's thread. Nothing was started.
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not
                one of this release's channels, before the count is queued.
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``folder``; ``'not_a_folder'``, a file is.
            PostProcessingRefusedError: ``'method_invalid'``, a
                ``method`` sent as its fields holds what ``CellCountMethod``
                refuses; ``'protocol_data_unreadable'``, the run's record,
                its protocol or its post-processing record cannot be read,
                or the protocol is gone; ``'names_exhausted'``, every
                numbered name for the results is taken;
                ``'no_images'``, the folder holds no image file; or its images
                hold nothing to count (``'no_data'``).
            PostProcessingFaultError: ``'post_processing_failed'``, the
                results could not be written, or the method before them;
                ``'post_processing_incomplete'``, the results were written and
                the method after them was not, or some images could not be
                counted: the results hold every image that was, and the error
                names the rest.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            FrameDepthError: ``'frame_depth_exceeded'``, an image holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it.
        """
        refuse_waiting_on_this_thread('count_cells')
        return self._count_cells_on_lane(
            folder, method=method, channel=channel, on_progress=on_progress, waiter=None
        )

    @api(stop='Operation.stop', admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def start_count_cells(
        self,
        folder: ExistingPath,
        *,
        method: CellCountMethod,
        channel: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> Operation[CellCountResult]:
        """Start ``count_cells``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        The same count, as one task on the post-processing lane; the
        operation is done with what ``count_cells`` would have returned or
        raised. Its ``stop()`` ends the count after the image it is on, and the
        operation raises ``PostProcessingStoppedError`` with nothing written: a
        part of a count is never written as the whole; stopped while it waits,
        it never starts. The admission's refusals (``'scope_held'``,
        ``'files_writing'`` and the rest) are judged on the lane, so the
        operation raises them, never the call. A control session another
        client holds refuses the call itself, before anything is queued.

        Args:
            folder: As for ``count_cells``.
            method: As for ``count_cells``.
            channel: As for ``count_cells``.
            on_progress: As for ``count_cells``.

        Raises:
            ArgumentRefusedError: ``'channel_unknown'``, ``channel`` is not
                one of this release's channels; nothing was queued.
            PathRefusedError: ``'path_not_found'``, nothing is at ``folder``;
                ``'not_a_folder'``, a file is; the operation raises it, never
                the call.
            PostProcessingRefusedError: ``'method_invalid'``,
                ``'protocol_data_unreadable'``, ``'names_exhausted'``,
                ``'no_images'`` or ``'no_data'``, as ``count_cells``; the
                operation raises it, never the call. Its ``post_processing``
                door is asked on the lane, so the door's refusals are the
                operation's too, never the call's.
            PostProcessingFaultError: ``'post_processing_failed'`` or
                ``'post_processing_incomplete'``, as ``count_cells``; the
                operation raises it, never the call.
            PostProcessingStoppedError: ``'stopped'``, ``stop()`` ended it;
                ``produced_paths`` names what it made; the operation raises
                it, never the call.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
            FrameDepthError: ``'frame_depth_exceeded'``, an image holds a value
                above the significant bits it states, so it cannot be
                scaled; a fault in what wrote it; the operation raises it.
        """
        stop = threading.Event()
        return Operation.following(
            self._count_cells_on_lane(
                folder,
                method=method,
                channel=channel,
                on_progress=on_progress,
                waiter=_a_waiter(),
                stop=stop,
            ),
            stop=stop.set,
        )

    def _count_cells_on_lane(
        self,
        folder: FilePath,
        *,
        method: CellCountMethod,
        channel: str | None,
        on_progress: ProgressCallback | None,
        waiter: concurrent.futures.Future | None,
        stop: threading.Event | None = None,
    ):
        """``count_cells`` put on the lane: answered, or *waiter* returned (``_on_lane``); *stop* ends it."""
        from _lumascope.modules.post_processing import PostProcessing

        if channel is not None:
            channel_record.refuse_unknown_channel(channel)
        return self._run(
            _answering(_cell_count_result, PostProcessing().apply_cell_count_to_folder),
            'count_cells',
            folder,
            method,
            tiling_grids=self._tiling_grids,
            channel=channel,
            operation=PostProcessingOperation.CELL_COUNT,
            writes_beside=True,
            saved_in=lambda result: result.results_path.parent,
            on_progress=on_progress,
            waiter=waiter,
            stop=stop,
        )

    @api(reads=True)
    def graph_options(
        self, results: ExistingPath, *, x: str | None = None, y: str | None = None
    ) -> GraphOptions:
        """The columns of the cell-count ``results`` file a graph can take, and
        the trendlines the axes given so far take.

        Read on the caller's thread, not the post-processing lane, so a form
        filling its choices does not wait behind a build.

        Args:
            results: The cell-count results file, as ``count_cells`` writes
                it.
            x: The X axis's column chosen so far, or None for none yet.
            y: The Y axis's column chosen so far, or None for none yet.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``results``; ``'not_a_file'``, a folder is.
            PostProcessingRefusedError: ``'results_unreadable'``, the file
                cannot be graphed; ``'axis_not_plottable'``, ``x`` or ``y`` is
                not a column that axis can take.
        """
        table = _results_table(results)
        x_axes, y_axes = _plottable_axes(table, x, y)
        trendlines = graph_analysis.trendline_kinds(
            None if x is None else table[x], None if y is None else table[y]
        )
        return GraphOptions(x_axes=tuple(x_axes), y_axes=tuple(y_axes), trendlines=trendlines)

    @api(in_process=True)
    def draw_graph(
        self,
        results: FilePath | None,
        *,
        x: str | None,
        y: str | None,
        trendline: Trendline | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        title: str = '',
    ) -> Figure:
        """The figure ``graph`` saves for the same arguments, for a GUI in this process to show.

        With no ``results``, or ``x`` or ``y`` None, it is the empty frame a
        graph shows before its axes are chosen.

        Args:
            results: The cell-count results file, or None for none yet.
            x: The column on the X axis, or None for none yet.
            y: The column on the Y axis, or None for none yet.
            trendline: One of the kinds ``graph_options`` names for ``x`` and
                ``y``, or None for none.
            x_label: The X axis's label; None labels it with ``x``.
            y_label: The Y axis's label; None labels it with ``y``.
            title: The graph's title; empty for none.

        Returns:
            Figure: The matplotlib figure, drawn and not saved.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``results``; ``'not_a_file'``, a folder is.
            PostProcessingRefusedError: ``'results_unreadable'``, the file
                cannot be graphed; ``'axis_not_plottable'``, ``x`` or ``y`` is
                not a column that axis can take; ``'fit_impossible'``, the
                values cannot give the ``trendline``.
            ArgumentRefusedError: ``'not_offered'``, the ``trendline`` is not
                one ``x`` and ``y`` take, offering those they take.
        """
        table = None if results is None else _results_table(results)
        return _figure(table, x, y, trendline, x_label, y_label, title)

    @api(admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def graph(
        self,
        results: ExistingPath | None,
        file_path: FilePath,
        *,
        x: str | None,
        y: str | None,
        trendline: Trendline | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        title: str = '',
    ) -> GraphResult:
        """Save the graph of column ``y`` against column ``x`` of the cell-count
        ``results`` file to ``file_path`` as a PNG.

        Drawn and written on the post-processing lane, so it waits for a
        build already running there, and is refused while something holds
        the scope (``'scope_held'``) or a run's files are still being
        written; ``draw_graph`` and ``graph_options`` run on the caller's
        thread and do neither.

        Args:
            results: The cell-count results file, as ``count_cells`` writes
                it; None is refused.
            file_path: The PNG to write, its name ending in ``.png``; a missing
                folder is made where it sends it.
            x: The column on the X axis; None is refused.
            y: The column on the Y axis; None is refused.
            trendline: One of the kinds ``graph_options`` names for ``x`` and
                ``y``, or None for none.
            x_label: The X axis's label; None labels it with ``x``.
            y_label: The Y axis's label; None labels it with ``y``.
            title: The graph's title; empty for none.

        Returns:
            The PNG written and the outcome in words.

        Raises:
            PathRefusedError: ``'path_not_found'``, nothing is at
                ``results``; ``'not_a_file'``, a folder is there or at ``file_path``;
                ``'wrong_extension'``, ``file_path`` does not end in ``.png`` (in
                any case), which is not added; ``'not_a_folder'``, a file is
                where its folder would be. Nothing is written.
            PostProcessingRefusedError: ``'graph_incomplete'``, no ``results``
                file or no ``x`` or ``y`` is given; ``'results_unreadable'``,
                the file cannot be graphed; ``'axis_not_plottable'``, ``x`` or
                ``y`` is not a column that axis can take; ``'fit_impossible'``,
                the values cannot give the ``trendline``. Nothing is written.
            ArgumentRefusedError: ``'not_offered'``, the ``trendline`` is not
                one ``x`` and ``y`` take, offering those they take. Nothing is
                written.
            PostProcessingFaultError: ``'post_processing_failed'``, the
                folder or the file could not be written; the message names the
                file and the system's reason,
                and a graph saved there before is left as it was.
        """
        if results is None or x is None or y is None:
            raise PostProcessingRefusedError(
                operation=PostProcessingOperation.GRAPHING,
                reason='graph_incomplete',
                message='There is nothing to graph yet: please choose a results file and an X and '
                'a Y axis first.',
            )
        file_path = path_utils.file_to_write(file_path, extension='.png')
        return self._run(
            _save_graph,
            'graph',
            results,
            file_path,
            operation=PostProcessingOperation.GRAPHING,
            # The image goes to *file_path*, which may be on another drive than
            # the results it reads.
            writes_beside=False,
            saved_in=lambda result: result.path.parent,
            x=x,
            y=y,
            trendline=trendline,
            x_label=x_label,
            y_label=y_label,
            title=title,
            reads=path_utils.existing_file,
        )

    @api
    @property
    def processors(self) -> tuple[DescribedProcessor, ...]:
        """The post-processors a person can run on a folder, one per plugin that described one, in the order they loaded.

        A plugin that registered a plain callable is not among them: nothing
        says what a person could set.

        Raises:
            Nothing.
        """
        from _lumascope.modules.plugins.processor import DescribedProcessor

        plugins = self._plugins()
        if plugins is None:
            return ()
        return tuple(
            DescribedProcessor(
                plugin_name=name,
                title=described.title,
                button=described.button,
                controls=described.controls,
            )
            for name, described in plugins.post_processing.described().items()
        )

    @api(stop='Operation.stop', admitted_by=(Admission.POST_PROCESSING, Admission.GUARDED_WRITE))
    def start_processor(
        self,
        plugin_name: str,
        folder: ExistingPath,
        *,
        values: Mapping[str, PanelValue] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> Operation[ProcessorResult]:
        """Start a plugin's post-processor on ``folder``; returns its ``Operation`` without waiting for it to end, and ``result()`` waits.

        One task on the post-processing lane, as a build is. The plugin
        writes into a new folder inside ``folder``, named for the plugin and
        numbered when that name is taken, so a run never overwrites
        another's files; it is removed again when the run leaves nothing in
        it. The operation is done with what the plugin answered. Its
        ``stop()`` tells the plugin, which ends between its images, and the
        operation raises ``PostProcessingStoppedError`` naming the files it
        made; stopped while it waits, it never starts. A plugin that failed
        is told as failed, a stop asked before that or not. The admission's
        refusals (``'scope_held'``, ``'files_writing'`` and the rest) are
        judged on the lane, so the operation raises them, never the call. A
        control session another client holds refuses the call itself, before
        anything is queued.

        Args:
            plugin_name: The plugin, by a ``processors`` item's
                ``plugin_name``.
            folder: The folder it processes.
            values: Its controls' values by key, as a window holds them: a
                choice's option, a number box's text (or a number), a text
                box's text, a checkbox's bool. A key left out is its
                control's default; None for every default.
            on_progress: As for ``build``.

        Raises:
            ArgumentRefusedError: ``'not_offered'``, no plugin of that name
                described a post-processor, a key none of its controls
                holds, a choice not among its options or a checkbox given
                other than a bool; ``'not_a_number'``, a number box's text
                spells no number, or is empty where the box has a default,
                naming the box; ``'wrong_kind'``, a text box given other than
                text. Nothing was queued.
            PluginRunRefusedError: ``'plugin_unloaded'``, the plugin has been
                unloaded; nothing was queued.
            PathRefusedError: ``'path_not_found'``, nothing is at ``folder``;
                ``'not_a_folder'``, a file is; the operation raises it, never
                the call.
            PostProcessingRefusedError: ``'capture_location_unusable'``, no
                folder can be made in ``folder``; ``'names_exhausted'``, the
                plugin's folder name and every numbered name after it are
                taken there; the operation raises it, never the call. Its
                ``post_processing`` door is asked on the lane, so the door's
                refusals are the operation's too, never the call's.
            PluginFailedError: ``'plugin_failed'``, the plugin raised, or
                answered a failure or other than a ``ProcessorResult``; its
                words say where files it wrote were left; kept in the
                plugin's health; the operation raises it, never the call. An
                LVP outcome the plugin raised is raised as itself.
            PostProcessingStoppedError: ``'stopped'``, ``stop()`` ended it;
                ``produced_paths`` names what it made; the operation raises
                it, never the call.
            SessionClosingError: ``'session_closing'``, the session's close
                is running or has finished; nothing was started.
        """
        plugins = self._plugins()
        if plugins is None:
            raise ArgumentRefusedError(
                'not_offered', argument='plugin_name', value=plugin_name, offered=()
            )
        run = plugins.processor_run(plugin_name, {} if values is None else values)
        stop = threading.Event()
        return Operation.following(
            self._run(
                functools.partial(self._process, run, plugin_name),
                'start_processor',
                pathlib.Path(folder),
                operation=PostProcessingOperation.PLUGIN_PROCESSING,
                writes_beside=True,
                saved_in=None,
                on_progress=on_progress,
                waiter=_a_waiter(),
                stop=stop,
            ),
            stop=stop.set,
        )

    def _process(
        self,
        run: Callable[..., ProcessorResult],
        plugin_name: str,
        folder: pathlib.Path,
        *,
        on_progress: Callable[[float, str | None], None],
        stop_requested: Callable[[], bool],
    ) -> ProcessorResult:
        """A plugin's processor run into a folder of its own inside *folder*, which is the last save however it ends."""
        output_dir = _a_folder_for_its_files(folder, plugin_name)
        try:
            result = run(folder, output_dir, on_progress=on_progress, stop_requested=stop_requested)
        finally:
            # Removes an empty folder alone: one that holds anything stays.
            with contextlib.suppress(OSError):
                output_dir.rmdir()
            if path_utils.what_is_at(output_dir) is path_utils.At.FOLDER:
                self._on_saved(output_dir)
        # The window's popup and the lane's log line show the message.
        return result if result.message else dataclasses.replace(result, message='Done.')

    def _refuse_while_busy(
        self, operation: PostProcessingOperation, beside: FilePath | None
    ) -> None:
        """Refuse a build that would start while the scope's own work needs the host, or with no room to write.

        *beside* is the folder (or the file, whose folder it is) the build
        writes its outputs beside, already read as there; None for a build
        whose outputs land elsewhere. The build's size is not known before
        it is made, so it is held to the floor a run and a recording start
        above (``common_utils.room_to_start``).

        Raises:
            PostProcessingRefusedError: ``'scope_held'``,
                naming what holds the scope; ``'files_writing'``, a finished
                run's files are still being written, or
                ``'files_writing_stalled'``, its writer has stopped, with the
                recovery that answers it, as a run's start is refused for
                them; ``'disk_space_insufficient'``, the drive
                under *beside* has less free than
                ``common_utils.MIN_REQUIRED_DISK_MB``;
                ``'capture_location_unusable'``, its free space cannot be
                read.
        """
        holder = self._scope_holder()
        if holder is not None:
            raise PostProcessingRefusedError(
                operation=operation,
                reason='scope_held',
                message=(
                    f'{the_holder_named(holder)} is using the microscope. Please try again '
                    'when it ends.'
                ),
                holder=holder.kind,
                holder_trigger=holder.run_started_by,
            )
        writing = self._files_still_writing('building')
        if writing is not None:
            raise PostProcessingRefusedError(
                operation=operation,
                reason=writing.reason,
                message=writing.message,
                holder_trigger=writing.holder_trigger,
                remedy=writing.remedy,
            )
        if beside is None:
            return
        folder = pathlib.Path(beside)
        if path_utils.what_is_at(folder) is not path_utils.At.FOLDER:
            folder = folder.parent
        no_room = common_utils.room_to_start(folder, 'a build')
        if no_room is not None:
            raise PostProcessingRefusedError(
                operation=operation, reason=no_room.reason, message=no_room.message
            )

    def _run(
        self,
        action,
        member: str,
        folder,
        *args,
        operation: PostProcessingOperation,
        saved_in: Callable[[Any], pathlib.Path | None] | None,
        writes_beside: bool,
        reads=path_utils.existing_folder,
        waiter: concurrent.futures.Future | None = None,
        stop: threading.Event | None = None,
        **kwargs,
    ):
        """Run *action* on the post-processing lane and return its answer, or *waiter* given one (``_on_lane``).

        The build says on the lane when it starts and how it ends, so a
        folder's derived files can be traced to the build that wrote them
        and its overlap with a run read back from the log. A build that
        raises is named by its outcome's type only: the reporter where the
        outcome's flight stops logs and shows it once.
        *folder* is the build's first argument, the folder (or, for an
        enhance, the file) it reads. Its progress reaches ``work`` through
        the ``on_progress`` it is handed, the caller's own still called.
        *reads* refuses a *folder* that is not there to read; it is asked
        on the lane, where the build reads it, so the answer cannot go
        stale while an earlier build runs. So is the scope's state: a build
        does not start while something holds the scope or a run's files are
        still being written, since it would share the cores, the
        interpreter lock and the disk with that work; nor does a run or a
        recording start while a build runs or waits here, refused
        ``'post_processing_running'`` (``has_work``). *writes_beside* says whether
        the build's outputs land beside *folder*: its drive is then held to
        the write floor before it starts.
        *saved_in* reads the folder the answer's files landed in, None when
        it wrote none; that folder, or the folder of the last file a build
        that failed part way did write, is told to ``on_saved`` on the lane
        before the build answers, so a caller that reads the session's last
        save after its answer reads its own. A *saved_in* of None is an
        *action* that tells it itself.
        The build is a guarded write from its entry until it is on the
        lane, on the caller's thread: refused ``'control_session_held'``
        while another client holds the control session, before anything
        is queued. Once it is on the lane a take is refused for it
        (``has_work``), so no take falls between the two.
        """

        @functools.wraps(action)
        def saving(path, *a, **kw):
            try:
                result = action(path, *a, **kw)
            except PostProcessingFailedError as short:
                landed = _folder_of(short.produced_paths)
                if landed is not None:
                    self._on_saved(landed)
                raise
            landed = saved_in(result)
            if landed is not None:
                self._on_saved(landed)
            return result

        return self._on_lane(
            action if saved_in is None else saving,
            member,
            folder,
            *args,
            admit=functools.partial(
                self._refuse_while_busy, operation, folder if writes_beside else None
            ),
            reads=reads,
            entry=lambda: a_guarded_write(self._claim()),
            waiter=waiter,
            stop=stop,
            stopped_as=operation,
            **kwargs,
        )

    def _on_lane(
        self,
        action,
        member: str,
        folder,
        *args,
        admit: Callable[[], None],
        reads,
        entry: Callable[[], contextlib.AbstractContextManager[None]],
        said: Callable[[object], str] = lambda result: result.message,
        waiter: concurrent.futures.Future | None = None,
        stop: threading.Event | None = None,
        stopped_as: PostProcessingOperation | None = None,
        **kwargs,
    ):
        """Run *action* on the post-processing lane once *admit* lets it start.

        *admit* is asked on the lane once *reads* has found the folder
        there: it raises when the build may not start, and may wait until
        it can. A folder that is not there is refused as that, whatever
        else would refuse the build. *entry* is held on the caller's thread
        from before the build is queued until it is on the lane, never
        while it is waited for. *said* is what the end of the
        build's log line says of its answer. Given a *waiter*, the build is
        put on the lane without waiting and *waiter* is returned, settled
        with its answer or its raise; without one, the answer is returned.
        A build asked without one from a task the lane is running is part
        of that task, admitted with it: it runs inline, as a call there does.
        Given a *stop*, the build polls it as ``stop_requested`` before each
        unit it begins, and a build stopped while it waits raises
        ``PostProcessingStoppedError`` for *stopped_as* before it reads the
        folder; a build given none takes no poll.
        """
        if stop is not None:
            kwargs['stop_requested'] = stop.is_set
        caller_progress = kwargs.get('on_progress')

        def on_progress(percent: float, detail: str | None = None) -> None:
            with self._builds_lock:
                if task in self._builds:
                    self._builds[task] = dataclasses.replace(
                        self._builds[task], progress_pct=percent
                    )
            if caller_progress is not None:
                caller_progress(percent, detail)

        @functools.wraps(action)
        def build(path, *a, **kw):
            if stop is not None and stop.is_set():
                logger.info(f'[PostProc  ] {member} stopped before it started on {folder}')
                raise PostProcessingStoppedError(operation=stopped_as)
            read = reads(path)
            admit()
            logger.info(f'[PostProc  ] {member} started on {folder}')
            started = time.monotonic()
            try:
                result = action(read, *a, **kw)
            except BaseException as outcome:
                logger.info(
                    f'[PostProc  ] {member} ended after {time.monotonic() - started:.1f} s: '
                    f'{type(outcome).__name__}'
                )
                raise
            logger.info(
                f'[PostProc  ] {member} ended after {time.monotonic() - started:.1f} s: '
                f'{said(result)}'
            )
            return result

        task = IOTask(
            action=build, args=(folder, *args), kwargs={**kwargs, 'on_progress': on_progress}
        )
        with self._builds_lock:
            self._builds[task] = WorkItem(
                live_work.WorkKind.POST_PROCESSING, _build_named(member, folder)
            )

        def forget(*_settled) -> None:
            with self._builds_lock:
                del self._builds[task]
            self._answered.add(task)

        name = f'post_processing.{member}'
        if waiter is None and self.lane.on_its_worker():
            try:
                return self.lane.call(task, name, None)
            finally:
                forget()
        if waiter is None:
            refuse_blocking_on_a_lane_worker(name)
            refuse_blocking_inline(name)
        told = waiter if waiter is not None else _a_waiter()
        try:
            with entry():
                self.lane.submit(task, name, waiter=told)
        except BaseException:
            forget()
            raise
        if waiter is None:
            try:
                return told.result()
            finally:
                forget()
        waiter.add_done_callback(forget)
        return waiter

    @staticmethod
    def _playback_rate(frame_rate_fps: float | str | None) -> float | None:
        # A blank is nothing typed, which the refusal's words offer as the
        # recording's own rate.
        if frame_rate_fps is None or (
            isinstance(frame_rate_fps, str) and not frame_rate_fps.strip()
        ):
            return None
        try:
            rate = float(frame_rate_fps)
        except (TypeError, ValueError):
            rate = None
        # An infinity passes 'at least 1', and the encoder's rate is a fraction of it.
        if rate is None or not is_finite_number(rate) or not rate >= 1:
            raise PostProcessingRefusedError(
                operation=PostProcessingOperation.VIDEO,
                reason='invalid_setting',
                message=(
                    f'{frame_rate_fps!r} is not a playback rate: please give a number of at least '
                    "1 frame per second, or nothing for the recording's own rate."
                ),
            )
        return rate

    @staticmethod
    def _enhance(
        target: pathlib.Path,
        on_progress: ProgressCallback | None,
        on_derived_image: Callable[[np.ndarray, int], None] | None,
        channel_colors: ChannelColors,
        settings: QuickEnhanceSettings,
        save_encoding: str,
        stop_requested: Callable[[], bool] | None = None,
    ) -> EnhanceResult:
        import cv2

        from _lumascope.modules import image_utils
        from _lumascope.modules.quick_enhance import QUICK_ENHANCE_OPERATION, QuickEnhancer

        enhancer = QuickEnhancer()
        if path_utils.what_is_at(target) is path_utils.At.FOLDER:

            def _progress(done: int, total: int, path: pathlib.Path) -> None:
                if on_progress is not None:
                    on_progress(
                        100 if total == 0 else 100 * done / total, f'Image {done} of {total}'
                    )

            result = enhancer.export_folder(
                target,
                settings,
                progress_callback=_progress,
                display_callback=on_derived_image,
                channel_colors=channel_colors,
                save_encoding=save_encoding,
                stop_requested=stop_requested,
            )
            created = result['created']
        else:
            # By the test a folder's images are chosen by, so one file and a
            # folder of them are refused for the same thing.
            if not image_utils.is_image(target):
                raise PostProcessingRefusedError(
                    operation=QUICK_ENHANCE_OPERATION,
                    reason='image_unreadable',
                    message=f'{target.name} is not an image Quick Enhance can read.',
                )
            try:
                created = [
                    enhancer.export_file(
                        target,
                        settings,
                        display_callback=on_derived_image,
                        channel_colors=channel_colors,
                        save_encoding=save_encoding,
                    )
                ]
            except (OSError, ValueError, cv2.error, MemoryError) as e:
                # The system's words, never the error's text, which names the
                # hidden temporary the output was being written to.
                cause = cause_in_words(e)
                raise PostProcessingFaultError(
                    operation=QUICK_ENHANCE_OPERATION,
                    missing=f'{target.name} could not be enhanced: {cause.rstrip(".")}.',
                    errors=[(target.name, cause)],
                ) from e
            if on_progress is not None:
                on_progress(100, 'Image 1 of 1')
        output_folder = QuickEnhancer.output_folder({'created': created})
        return EnhanceResult(
            # The derived files sit beside their sources, so the words do not
            # repeat a path the person just chose.
            message='Enhance complete.',
            output_folder=output_folder,
            created=tuple(
                EnhancedFile(
                    source_path=pathlib.Path(item['source_path']),
                    output_path=pathlib.Path(item['output_path']),
                    recipe_path=pathlib.Path(item['recipe_path']),
                )
                for item in created
            ),
        )


if not set(_BUILD_WORDS) <= set(dir(PostProcessingAPI)):
    raise ImportError(
        f'every _BUILD_WORDS row must name a PostProcessingAPI member: '
        f'{sorted(set(_BUILD_WORDS) - set(dir(PostProcessingAPI)))}'
    )
