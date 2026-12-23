# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import datetime
import json
import pathlib
import typing

import pandas as pd
from av.error import FFmpegError

from _lumascope.lib.real_numbers import is_finite_number
import _lumascope.modules.image_utils as image_utils
import _lumascope.modules.path_utils as path_utils
import _lumascope.modules.channel_record as channel_record
import _lumascope.modules.post_derivation as post_derivation
from _lumascope.modules.channel_record import ChannelColors, Color
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.recording_frames as recording_frames
from _lumascope.modules.common_utils import PostFunction, causes_in_words
from _lumascope.modules.exceptions import (
    ArgumentRefusedError,
    InputFramesUnusableError,
    PathRefusedError,
    PostProcessingOperation,
    PostProcessingRefusedError,
    PostProcessingStoppedError,
    Quiet,
    RefusalCause,
    VideoNotFinishedError,
)
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.api_surface import ProgressCallback
from _lumascope.modules.notification_center import cause_in_words
from _lumascope.modules.protocol_post_processor import (
    ProtocolPostProcessor,
    _Unwritten,
    group_progress,
    rows_of,
)
from _lumascope.modules.protocol_post_processing_result import PostProcResult
from _lumascope.modules.protocol_post_record import ProtocolPostRecord
from _lumascope.modules.tiling_config import TilingGrids
from _lumascope.modules.video_recording import MANIFEST_FILENAME
from _lumascope.modules.video_writer import VideoWriter

from _lumascope.lvp_logger import logger


# The automatic rate where nothing recorded one: a protocol's stills (a
# timelapse, one still a scan, taken at no playback rate), and a recording
# whose first frame states no time and whose manifest states no measured
# rate. The long-standing Create Video default, kept so those builds keep
# working instead of refusing.
DEFAULT_BUILD_FPS = 5

# What a broken recording manifest is told as, whatever about it is broken.
_NOT_A_MANIFEST = 'is not a recording details file LumaViewPro can read.'
# Why a frame is left out of a video played at each frame's own time.
_NO_LATER_TIME = 'it states no time after the frame before it'

_a_recordings_frames = rows_of(stills=False, recordings=True)


def _is_recording(group: pd.DataFrame) -> bool:
    """Whether a video group is a recording's frames, not a protocol's stills.

    A group is one or the other (``VideoBuilder._get_groups`` keys a
    recording by its own folder), so its first row answers for it.
    """
    return bool(_a_recordings_frames(group).iloc[0])


def _recording_folder(filepath: object) -> str:
    """The folder of the recording a row belongs to: a frame's own folder,
    or, for a recording the folder lacks, the recording's folder the run
    recorded."""
    path = pathlib.PurePath(str(filepath))
    return str(path.parent if recording_frames.is_video_frame(path) else path)


def _states_a_time(frame_path: pathlib.Path) -> bool:
    """Whether a frame's record states the time it was taken.

    Read from the record alone, not the pixels. A frame that is gone or
    unreadable states none; the encode skips it and counts it.
    """
    try:
        record = image_utils.read_file_record(frame_path)
    except (PathRefusedError, InputFramesUnusableError):
        return False
    return image_utils.stated_frame_time(record) is not None


def _follows(frame_ts: datetime.datetime | None, previous: datetime.datetime | None) -> bool:
    """Whether a frame's time can come next in a video played at each frame's time.

    It must be stated, compare with the frame before it
    (``image_utils.comparable_times``, the hyperstack's rule), and come after
    it: the writer places each frame at its time, so a frame with none, or
    one at or before the last, has no place in the video.
    """
    if previous is None:
        return frame_ts is not None
    times = image_utils.comparable_times([previous, frame_ts])
    return times is not None and times[1] > times[0]


class _NoVideoError(Quiet, Exception):
    """A group's encode that made no video, leaving its whole-write block untaken.

    ``_create_video`` answers through its status dict, as every group
    algorithm does, having removed its file itself; this carries that answer
    out of the block so no empty file takes the planned name. Caught beside
    the block and returned as that answer, so no caller or reporter meets it.

    Attributes:
        reason: ``'no_video'``.
        result: ``_create_video``'s answer.
    """

    title = 'No Video Made'
    causes: typing.ClassVar[dict[str, RefusalCause | None]] = {'no_video': RefusalCause.STATE}

    def __init__(self, result: dict):
        super().__init__("The group's encode made no video.")
        self.result = result


class VideoBuilder(ProtocolPostProcessor):
    _PLACE = 'scan'
    _ONE_PER_ADD = ' Steps Added together make one video.'

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            post_function=PostFunction.VIDEO,
            **kwargs,
        )
        self._name = self.__class__.__name__

    @staticmethod
    def _get_groups(df: pd.DataFrame) -> pd.DataFrame:
        # One group = one output video. A recording's identity is its own
        # folder: the shared scan key (_with_recording_scan) tells one scan's
        # recordings from another's, but two video steps at one place in one
        # scan (added steps at two Z, say) share it, and their frames would
        # interleave in one video. The stills share one value, so their
        # cross-scan grouping is untouched. Not in the shared key: the
        # hyperstack stacks a recording's channels, one folder a channel.
        df = VideoBuilder._with_recording_scan(df)
        df = df.assign(
            **{
                'Recording Folder': df['Filepath']
                .map(_recording_folder)
                .where(_a_recordings_frames(df), '')
            }
        )
        return df.groupby(
            by=[
                'Well',
                'channel',
                'Objective',
                'X',
                'Y',
                'Z-Slice',
                'Tile',
                'Custom Step',
                'Channel Group ID',
                'Raw',
                'Recording Scan',
                'Recording Folder',
                'Derivation',
            ],
            dropna=False,
        )

    def _derivation_step(self, group: pd.DataFrame, **kwargs) -> post_derivation.Step:
        # A video's frames are drawn at its rate, with or without the time
        # stamped on them, in its channel's colour. At the automatic rate a
        # recording plays as it was recorded, named so (its timing is read
        # from its frames when it is built), and a timelapse of stills at
        # the default, the name it has always had.
        color = channel_record.output_color(group.iloc[0]['channel'], kwargs['channel_colors'])
        rate = kwargs['frame_rate_fps']
        if rate is not None:
            fps = f'{float(rate):g}'
        elif _is_recording(group):
            fps = 'recorded'
        else:
            fps = f'{float(DEFAULT_BUILD_FPS):g}'
        return post_derivation.Step(
            PostFunction.VIDEO,
            (
                ('fps', fps),
                ('timestamp', 'on' if kwargs['enable_timestamp_overlay'] else 'off'),
                ('color', post_derivation.color_text(color)),
            ),
        )

    def _places(self, group: pd.DataFrame) -> pd.Series | None:
        # A timelapse takes one still per scan; interleaving two would make a
        # video of neither. A recording's frames are each their own.
        if recording_frames.is_video_frame(group['Filepath'].iloc[0]):
            return None
        return group['Scan Count']

    def _generate_filename(self, df: pd.DataFrame, post: tuple[str, ...], **kwargs) -> str:
        row0 = df.iloc[0]
        objective_short_name = self._get_objective_short_name_if_has_turret(
            objective_id=row0['Objective']
        )

        # channel, tile and z come from the authoritative columns (a video
        # keeps the source slice's z token, matching the per-image save).

        # One output per recording means one output PER SCAN for recorded
        # video frames; the scan token keeps those names distinct (and
        # mirrors the on-disk recording folder's own name). A stills
        # timelapse spans scans, so its name carries no scan token.
        scan_count = None
        if recording_frames.is_video_frame(row0['Filepath']):
            scan_count = int(row0['Scan Count'])

        name = common_utils.build_step_name(
            common_utils.step_components(
                row0,
                objective=objective_short_name,
                scan_count=scan_count,
                post=post,
            )
        )

        outfile = f'{self._prepend_file_name_prefix(name, kwargs)}.mp4'
        return outfile

    def _filter_ignored_types(self, df: pd.DataFrame) -> pd.DataFrame:

        # Skip self outputs
        df = df[df[self._post_function.value] == False]  # noqa: E712 -- pandas mask

        # Skip stacks
        df = df[df[PostFunction.HYPERSTACK.value] == False]  # noqa: E712 -- pandas mask

        return df

    def _group_algorithm(
        self,
        path: pathlib.Path,
        df: pd.DataFrame,
        **kwargs,
    ):
        # A group's video is named from what it was made from, as every
        # build's output is, so it is written whole onto its planned name:
        # the writer's picker would move a rebuild over an unrecorded file at
        # that name to a numbered copy the record never names, and a crash
        # mid-encode would leave a truncated MP4 under the real name. The
        # routine's temporary is unique, so the picker never moves it.
        planned = pathlib.Path(kwargs['output_file_loc'])
        frame_rate_fps = kwargs['frame_rate_fps']
        vfr = False
        if _is_recording(df):
            # One group is one recording (_get_groups), its frames in its
            # own folder beside its manifest. Filepath is relative to the
            # run's root even when the recording's folder was the one chosen.
            first = min(
                (path / filepath for filepath in df['Filepath']),
                key=lambda frame: recording_frames.frame_number(frame.name),
            )
            try:
                facts = self._manifest_facts(first.parent)
            except PostProcessingRefusedError as broken:
                # One recording's broken manifest costs its own video, not
                # the run's others.
                return PostProcResult.failed(str(broken))
            vfr, frame_rate_fps = self._playback(
                first, frame_rate_fps, None if facts is None else facts['measured_fps']
            )
        elif frame_rate_fps is None:
            frame_rate_fps = DEFAULT_BUILD_FPS
        # A failed move is the build's write failure, which the build loop
        # answers, naming the planned video.
        try:
            with path_utils.written_whole(path / planned) as temporary:
                # One group is one channel (_get_groups), so its first row's
                # channel colours the whole video.
                result = self._create_video(
                    path=path,
                    df=df[['Filepath', 'Scan Count', 'Timestamp']],
                    frame_rate_fps=frame_rate_fps,
                    vfr=vfr,
                    enable_timestamp_overlay=kwargs['enable_timestamp_overlay'],
                    output_file_loc=temporary,
                    on_progress=kwargs['on_progress'],
                    total_groups=kwargs['total_groups'],
                    current_group=kwargs['current_group'],
                    color=channel_record.output_color(
                        df.iloc[0]['channel'], kwargs['channel_colors']
                    ),
                    stop_requested=kwargs['stop_requested'],
                )
                if not result['status']:
                    raise _NoVideoError(result)
        except _NoVideoError as none_made:
            result = none_made.result
        return PostProcResult.from_group_result(result)

    @staticmethod
    def _add_record(
        protocol_post_record: ProtocolPostRecord,
        alg_metadata: dict,
        root_path: pathlib.Path,
        file_path: pathlib.Path,
        row0: pd.Series,
        **kwargs: dict,
    ):
        protocol_post_record.add_record(
            root_path=root_path,
            file_path=file_path,
            timestamp=row0['Timestamp'],
            name=row0['Name'],
            label=row0['Label'],
            scan_count=row0['Scan Count'],
            x=row0['X'],
            y=row0['Y'],
            z=row0['Z'],
            z_slice=row0['Z-Slice'],
            well=row0['Well'],
            color=row0['channel'],
            objective=row0['Objective'],
            tile_group_id=row0['Tile Group ID'],
            tile=row0['Tile'],
            custom_step=row0['Custom Step'],
            channel_group_id=row0['Channel Group ID'],
            **kwargs,
        )

    def _add_source_frame(
        self,
        writer: VideoWriter,
        image_path: pathlib.Path,
        *,
        enable_timestamp_overlay: bool,
        recorded_time: object = None,
        vfr: bool = False,
        previous_ts: datetime.datetime | None = None,
    ) -> tuple[bool, datetime.datetime | None]:
        """Read one saved frame and hand it to the writer with its payload depth.

        Both encode paths (the protocol-post-processor pipeline and the public
        path-based build) funnel through here so a uint16 frame's significant-bit
        depth is always read alongside its pixels and passed to add_frame. A frame
        stored right-aligned (12-bit data, max 4095) renders near-black if scaled
        as a full 16-bit value, so the depth is not optional context -- dropping
        it on any one path silently darkens every frame that path encodes.
        The array and its depth come from a single call so the two cannot drift
        apart, and keeping the read-and-add sequence in one place means a future
        depth change cannot quietly skip one of the two paths.

        When the timestamp overlay is on, the per-frame time comes from each
        frame's own metadata so a video built from recorded frames shows the real
        capture time per frame; when the frame carries none it is the run
        record's time for the frame's row (`image_utils.frame_time`), the one
        answer to a frame's time. The pixels, depth, and timestamp are read
        from a single file open, so an overlay-enabled build opens each frame
        once rather than twice. A build at each frame's own time (``vfr``)
        reads the file's time the same way, overlay or not, in that one open:
        reading the times in a pass of their own would open each file twice,
        a seek a frame on a slow disk. Such a frame
        must follow ``previous_ts`` (``_follows``); one that does not is not
        added. When the overlay is off in an even build, the file's time is
        not read, so the cheaper depth-only read is used.

        Returns whether the frame was handed to the writer, the time it was
        handed with, and why it is not in the video, or None when it is: a
        frame unreadable or with no place in a ``vfr`` video, which the
        caller says the video lacks. The writer's refusal of a frame it was
        handed raises, from ``add_frame``: the output, not the frame, failed.
        """
        try:
            if enable_timestamp_overlay or vfr:
                image, significant_bits, white_bits, stated_ts = (
                    image_utils.load_pixels_with_timestamp(image_path)
                )
                frame_ts = image_utils.frame_time(stated_ts, recorded_time)
            else:
                image, significant_bits, white_bits = image_utils.load_pixels(image_path)
                frame_ts = None
        except InputFramesUnusableError as e:
            # Only a frame the reader refuses is a dropped frame: anything
            # else raised here is a defect, which ends the build as itself.
            logger.error(f'[{self._name}] Failed to read image: {image_path}: {e}')
            return False, None, cause_in_words(e)
        if vfr and not _follows(frame_ts, previous_ts):
            logger.warning(
                f'[{self._name}] {image_path.name} states no time after the frame before it '
                f'({frame_ts} after {previous_ts}), so it has no place in a video played at '
                'each frame time; it is left out'
            )
            return False, None, _NO_LATER_TIME

        # image is mono 2D (a legacy 3-channel replica collapses to mono inside
        # load_pixels). VideoWriter applies the channel false-color, the 8-bit
        # downconvert scaled by significant_bits against white_bits (one frame's
        # white, for a sum), and any cv2 BGR-swap internally.
        writer.add_frame(
            image=image,
            timestamp=frame_ts,
            significant_bits=significant_bits,
            white_bits=white_bits,
        )
        return True, frame_ts, None

    def _create_video(
        self,
        path: pathlib.Path,
        df: pd.DataFrame,
        frame_rate_fps: float | None,
        enable_timestamp_overlay: bool,
        output_file_loc: pathlib.Path,
        on_progress: ProgressCallback | None = None,
        total_groups=1,
        current_group=1,
        *,
        vfr: bool,
        color: Color,
        stop_requested: typing.Callable[[], bool] | None,
    ) -> dict:
        """Encode ``df``'s frames into one video, mono frames shown in ``color``.

        ``stop_requested`` is asked before each frame (None for a build
        that takes no stop): true ends the video, its unfinished file
        deleted, raising ``PostProcessingStoppedError`` with nothing made.

        ``color`` is the caller's: a protocol group's channel color, or a
        manual recording's (gray when it was recorded with false color off).
        With ``vfr`` each frame plays at the time its file states, and a
        frame with no time after the one before it is left out and counted;
        ``frame_rate_fps`` is then the container's nominal rate only (None
        for none). Without it the frames play evenly at ``frame_rate_fps``.
        """

        if recording_frames.is_video_frame(df['Filepath'].values[0]):
            df['Frame Num'] = df['Filepath'].apply(recording_frames.frame_number)
            df = df.sort_values(by=['Frame Num'], ascending=True)

        else:
            df = df.sort_values(by=['Scan Count'], ascending=True)

        output_file_loc_abs = path / output_file_loc
        output_file_loc_abs.parent.mkdir(exist_ok=True, parents=True)
        video = VideoWriter(
            output_path=output_file_loc_abs,
            fps=frame_rate_fps,
            color=color,
            include_timestamp_overlay=enable_timestamp_overlay,
            vfr=vfr,
        )

        # The writer's name, not the request: a taken name has moved it.
        logger.info(f'[{self._name}] Writing video to {video.output_path}')

        report = group_progress(on_progress, current_group=current_group, total_groups=total_groups)
        total_frames = len(df)
        i = 0
        # Each frame not in the video, and why, for the build to say.
        dropped = []
        previous_ts = None
        try:
            for _, row in df.iterrows():
                if stop_requested is not None and stop_requested():
                    raise PostProcessingStoppedError(operation=PostProcessingOperation.VIDEO)
                image_path = path / row['Filepath']
                handed, frame_ts, cause = self._add_source_frame(
                    video,
                    image_path,
                    enable_timestamp_overlay=enable_timestamp_overlay,
                    recorded_time=row['Timestamp'],
                    vfr=vfr,
                    previous_ts=previous_ts,
                )
                if cause is not None:
                    dropped.append((str(row['Filepath']), cause))
                if not handed:
                    continue
                previous_ts = frame_ts

                if report is not None:
                    report((i / total_frames) * 100, None)

                i += 1
        except BaseException as failed:
            # The writer is released on every exit, and its unfinished file
            # goes, as at a failed close below. A frame the file or the
            # encoder refused is the output's failure, told as the video not
            # finished, which the build loop answers as a write; a close
            # that fails after it is the same failure's echo, so it is
            # logged and the frame's failure stays the answer.
            try:
                video.close()
            except VideoNotFinishedError as also:
                logger.warning(f'[{self._name}] After the failed frame: {also}')
            pathlib.Path(video.output_path).unlink(missing_ok=True)
            if isinstance(failed, (OSError, FFmpegError)):
                raise VideoNotFinishedError(video.output_path, failed) from failed
            raise

        try:
            video.close()
        except VideoNotFinishedError:
            # The source frames remain, so the unfinished file goes and the
            # build can be run again. The build loop answers the failure,
            # naming the video's planned name, never the writer's temporary.
            pathlib.Path(video.output_path).unlink(missing_ok=True)
            raise

        if len(dropped) == total_frames:
            # Not one frame reached the video: there is no video to record,
            # and a success here put a file that does not exist in the record,
            # which every later build then skipped as already made. The
            # writer's name was free when it was made, so whatever is there
            # is this build's.
            pathlib.Path(video.output_path).unlink(missing_ok=True)
            return {
                'status': False,
                'error': (
                    f'Cannot build a video: none of its {total_frames} frames could be '
                    f'added: {causes_in_words(dropped)}.'
                ),
                'metadata': {},
            }

        if dropped:
            # The frames ride the group's metadata to the build, which says
            # the video is short, and why, to whoever asked for it.
            logger.warning(
                f'[{self._name}] {len(dropped)} of {total_frames} frames missing '
                f'from output: {causes_in_words(dropped)}'
            )

        logger.debug(f'[{self._name}] - Complete')

        return {
            'status': True,
            'error': None,
            # The writer is the authority on where the file landed (a
            # collision suffix may have moved it from the requested path);
            # the build's answer names the real file, not the request.
            'actual_output_file_loc': video.output_path,
            # Video encodes an 8-bit stream (every frame is downconverted to
            # 8 bits inside the writer), so the output artifact's depth is 8
            # regardless of the source frames' depth.
            'significant_bits': 8,
            'metadata': {'dropped_frames': tuple(dropped)},
        }

    def build_from_folder(
        self,
        path: str | pathlib.Path,
        tiling_grids: TilingGrids,
        on_progress: ProgressCallback | None = None,
        **kwargs: dict,
    ) -> dict:
        """Create video(s) from a captured folder, dispatching by recording type.

        Manual "Frames" recordings carry no protocol_record.tsv and so are
        rejected by the protocol post-processing pipeline; route them to a
        record-less single-video build instead. Protocol scans keep the
        standard load_folder path. Mirrors load_folder's signature so the
        caller can swap one entry point for the other without rewiring.

        The automatic rate (``frame_rate_fps`` None) goes to each video as
        None and is decided there, where the video's frames are known: a
        recording plays as it was recorded (``_playback``), a protocol's
        stills at ``DEFAULT_BUILD_FPS``.
        """
        path = pathlib.Path(path)
        if self._is_manual_recording_folder(path):
            return self._build_manual_recording_video(path, on_progress=on_progress, **kwargs)
        return self.load_folder(
            path=path,
            tiling_grids=tiling_grids,
            on_progress=on_progress,
            **kwargs,
        )

    def _is_manual_recording_folder(self, path: pathlib.Path) -> bool:
        # Positive detection: only a folder that actually holds manually
        # recorded frames takes the record-less path. A protocol folder with a
        # missing or broken record still falls through to load_folder so the
        # user gets the informative protocol error instead of a silent raw build.
        try:
            return path.is_dir() and any(
                recording_frames.is_manual_video_frame(p.name)
                for p in image_utils.find_tiff_files(path)
            )
        except OSError:
            return False

    def _read_recording_manifest(self, path: pathlib.Path) -> dict:
        """Read a manual recording's manifest facts for the video build,
        warning when the folder holds no manifest (see ``_manifest_facts``).

        Manual frames are saved mono at a measured cadence, so both the
        false-color channel and the true capture rate live in the
        manifest, not in the frames. Reads the engine's
        recording_manifest.json first, then the legacy
        session_manifest.json written by pre-engine releases (their
        schemas nest differently). Fields are None when the folder
        predates both manifests or the field is absent -- channel None
        encodes grayscale; rate None means no measured rate is known.
        ``channel_color`` is the channel to color the video by, None when
        it was recorded with false color off: a manifest records the
        channel and a ``false_color`` flag, and one written before the
        flag records the channel only when it was on.

        Returns:
            ``{'channel_color': str | None, 'measured_fps': float | None}``

        Raises:
            PostProcessingRefusedError: ``'manifest_unreadable'``, as
                ``_manifest_facts``.
        """
        facts = self._manifest_facts(path)
        if facts is None:
            # Neither manifest generation is there. Say so: a LOST
            # manifest is otherwise indistinguishable from deliberate
            # grayscale, and the build quietly plays colorless at the
            # default rate. Log-only -- a pre-manifest legacy folder
            # takes this path legitimately, so a popup would misfire.
            logger.warning(
                f'[{self._name}] No recording manifest in {path.name}; '
                f"the video will build grayscale, at its frames' own times or, "
                f'where they state none, the default rate. The manifest carries '
                f'the channel color and measured rate.'
            )
            return {'channel_color': None, 'measured_fps': None}
        return facts

    def _manifest_facts(self, path: pathlib.Path) -> dict | None:
        """A recording folder's manifest facts, None when it holds neither
        manifest generation.

        A manifest that is absent and one that is there but broken are
        different states: the first is a folder from before the manifest,
        which builds at the defaults; the second would build a video
        without the color and rate its recording states, so it is
        refused. A broken engine manifest is never passed over for a
        legacy one beside it.

        A protocol video step's recording is colored by its step's channel,
        so only its rate is read from here, and the manual leg's grayscale
        warning is not its to give.

        Raises:
            PostProcessingRefusedError: ``'manifest_unreadable'``, a manifest
                is there but cannot be opened, is not JSON, or holds a fact
                that is not its kind.
        """
        for name, facts_of in (
            (MANIFEST_FILENAME, self._engine_manifest_facts),
            ('session_manifest.json', self._legacy_manifest_facts),
        ):
            manifest_path = path / name
            try:
                with open(manifest_path, encoding='utf-8') as fh:
                    manifest = json.load(fh)
            except FileNotFoundError:
                continue
            except OSError as e:
                raise self._unreadable_manifest(
                    manifest_path,
                    f'could not be opened ({system_words(e)}). Please close any program '
                    f'that has it open and build again.',
                ) from e
            except ValueError as e:
                # Not JSON: cut short, edited, or not text at all
                # (UnicodeDecodeError is a ValueError too).
                raise self._unreadable_manifest(manifest_path, _NOT_A_MANIFEST) from e
            if not isinstance(manifest, dict):
                raise self._unreadable_manifest(manifest_path, _NOT_A_MANIFEST)
            return facts_of(manifest, manifest_path)
        return None

    def _engine_manifest_facts(self, manifest: dict, manifest_path: pathlib.Path) -> dict:
        if 'false_color' in manifest:
            false_color = manifest['false_color']
            if not isinstance(false_color, bool):
                raise self._unreadable_manifest(manifest_path, _NOT_A_MANIFEST)
            channel_color = (
                self._manifest_channel(manifest.get('channel'), manifest_path)
                if false_color
                else None
            )
        else:
            channel_color = self._manifest_channel(
                manifest.get('channel_color'), manifest_path, absent_ok=True
            )
        return {
            'channel_color': channel_color,
            'measured_fps': self._manifest_rate(manifest.get('measured_fps'), manifest_path),
        }

    def _legacy_manifest_facts(self, legacy: dict, manifest_path: pathlib.Path) -> dict:
        recording = legacy.get('recording', {})
        actual_fps = recording.get('actual_fps', {}) if isinstance(recording, dict) else None
        if not isinstance(actual_fps, dict):
            raise self._unreadable_manifest(manifest_path, _NOT_A_MANIFEST)
        return {
            'channel_color': self._manifest_channel(
                recording.get('channel_color'), manifest_path, absent_ok=True
            ),
            'measured_fps': self._manifest_rate(actual_fps.get('mean'), manifest_path),
        }

    def _manifest_channel(
        self, channel: object, manifest_path: pathlib.Path, *, absent_ok: bool = False
    ) -> str | None:
        """A manifest's channel, refused when it names no channel of this release."""
        if channel is None and absent_ok:
            return None
        try:
            channel_record.refuse_unknown_channel(channel_record.stored_key(channel))
        except ArgumentRefusedError as e:
            raise self._unreadable_manifest(
                manifest_path, f'names a channel this release does not have ({channel!r}).'
            ) from e
        return channel

    def _manifest_rate(self, rate: object, manifest_path: pathlib.Path) -> float | None:
        """A manifest's measured rate: None when it states none or zero, else a finite number."""
        if rate is None:
            return None
        if not is_finite_number(rate):
            raise self._unreadable_manifest(manifest_path, _NOT_A_MANIFEST)
        return float(rate) if rate else None

    def _unreadable_manifest(
        self, manifest_path: pathlib.Path, problem: str
    ) -> PostProcessingRefusedError:
        return self._refuse(
            'manifest_unreadable',
            f"This recording's details file, {manifest_path}, {problem} It holds "
            f"the recording's measured rate, and a manual recording's color. To "
            f'build the video without them, please move the file out of the folder and '
            f'build again.',
        )

    def _playback(
        self,
        first_frame: pathlib.Path,
        frame_rate_fps: float | None,
        measured_fps: float | None,
    ) -> tuple[bool, float | None]:
        """How a recording's frames play: whether each at its own time, and the rate.

        At a chosen ``frame_rate_fps`` the frames play evenly at it. At the
        automatic rate (None) each frame plays at the time it was taken, so
        a frame the recording lost shows as the gap it is, when the
        recording's numerically first frame states a time; the rate is then
        the container's nominal one only, the measured rate or None. When
        the first frame states none, the frames play evenly at the
        recording's measured rate, else at ``DEFAULT_BUILD_FPS``. The
        writer's timing is fixed when it opens, so the first frame decides
        it. Both Create Video legs, a manual recording and a protocol video
        step's, play by this one rule.
        """
        measured = measured_fps if measured_fps is not None and measured_fps > 0 else None
        if frame_rate_fps is not None:
            return False, frame_rate_fps
        if _states_a_time(first_frame):
            logger.info(f'[{self._name}] auto rate: each frame plays at the time it was taken')
            return True, measured
        rate = measured if measured is not None else DEFAULT_BUILD_FPS
        logger.info(
            f'[{self._name}] auto rate: the first frame states no time, so the frames '
            f'play evenly at {rate:.3g} fps'
        )
        return False, rate

    def _build_manual_recording_video(
        self,
        path: pathlib.Path,
        on_progress: ProgressCallback | None = None,
        *,
        frame_rate_fps: float | None,
        enable_timestamp_overlay: bool = False,
        channel_colors: ChannelColors,
        stop_requested: typing.Callable[[], bool] | None = None,
        **_ignored: dict,
    ) -> dict:
        """Build one video from a manual recording's frames.

        The frames play by ``_playback``'s rule; at each frame's time, a
        later frame with no time after the one before it is left out and
        counted.
        """
        frame_paths = [
            p
            for p in image_utils.find_tiff_files(path)
            if recording_frames.is_manual_video_frame(p.name)
        ]
        # The TIFF finder returns lexical order, which wraps at frame
        # 10,000 (five digits sort beside four); order numerically.
        frame_paths.sort(key=lambda p: recording_frames.frame_number(p.name))
        if not frame_paths:
            raise self._refuse(
                'no_data',
                'No recorded video frames were found in the selected folder. '
                'Please check that the folder contains a manual "Frames" recording.',
            )

        # Manual frames are saved as mono with no protocol record. Build the
        # minimal dataframe _create_video needs and drive the one canonical
        # encode path. 'Scan Count' carries the temporal ordinal per the
        # execution-record contract -- within one recording that is the
        # frame ordinal. The channel color comes from the recording manifest
        # (the frames themselves are mono, so the color isn't recoverable
        # from them); without it a false-colored recording would encode
        # grayscale. None (no manifest / old recording / brightfield)
        # encodes grayscale. The per-frame timestamp is read from each
        # frame's own metadata inside _create_video, so the overlay toggle
        # authoritatively controls whether the video shows a timestamp.
        manifest = self._read_recording_manifest(path)
        channel_color = manifest['channel_color']
        vfr, frame_rate_fps = self._playback(
            frame_paths[0], frame_rate_fps, manifest['measured_fps']
        )
        df = pd.DataFrame(
            {
                'Filepath': [p.name for p in frame_paths],
                'Scan Count': range(len(frame_paths)),
                'Timestamp': '',
            }
        )
        output_file_loc = pathlib.Path(f'{path.name}.mp4')

        # The name holds no settings, so a rebuild keeps the earlier video:
        # the writer moves to the next free numbered name.
        try:
            result = self._create_video(
                path=path,
                df=df,
                frame_rate_fps=frame_rate_fps,
                vfr=vfr,
                enable_timestamp_overlay=enable_timestamp_overlay,
                output_file_loc=output_file_loc,
                on_progress=on_progress,
                total_groups=1,
                current_group=1,
                color=channel_record.image_color(channel_color, channel_colors),
                stop_requested=stop_requested,
            )
        except FileExistsError as e:
            raise self._refuse(
                'names_exhausted', f'{e}. Please move or remove earlier videos, then build again.'
            ) from e
        except (OSError, VideoNotFinishedError) as failed:
            # A video that could not be written or finished is answered as a
            # protocol folder's build answers it: the build stopped at it.
            raise self._incomplete(
                group_errors=[],
                attempted=1,
                refused_count=0,
                colliding_names=set(),
                dropped_frames=(),
                artifact_paths=[],
                output_folder=str(path),
                accounting_note='',
                excluded_inputs=(),
                stopped=_Unwritten(output_file_loc, failed, written=False),
            ) from failed

        if on_progress is not None:
            on_progress(100, None)

        # The same contract as a protocol folder's build: only a complete
        # video returns; a failed or short one raises with what was written.
        if not result['status']:
            raise self._incomplete(
                group_errors=[(str(output_file_loc), result.get('error') or 'the encode failed')],
                attempted=1,
                refused_count=0,
                colliding_names=set(),
                dropped_frames=(),
                artifact_paths=[],
                output_folder=str(path),
                accounting_note='',
                excluded_inputs=(),
            )
        dropped = result.get('metadata', {}).get('dropped_frames', ())
        if dropped:
            raise self._incomplete(
                group_errors=[],
                attempted=1,
                refused_count=0,
                colliding_names=set(),
                dropped_frames=dropped,
                artifact_paths=[str(result['actual_output_file_loc'])],
                output_folder=str(path),
                accounting_note='',
                excluded_inputs=(),
            )
        # What a protocol folder's build answers: the file it made, where it
        # landed, so a caller is told the video and not only that it worked.
        # It reads the recording's frames alone, so nothing is left out.
        return {
            'status': True,
            'message': 'Success.',
            'output_folder': str(path),
            'artifact_paths': [str(result['actual_output_file_loc'])],
            'excluded_inputs': (),
        }
