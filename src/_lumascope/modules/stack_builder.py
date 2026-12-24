# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
import concurrent.futures
from collections.abc import Callable
import pathlib

import numpy as np
import pandas as pd

import _lumascope.modules.image_utils as image_utils
import _lumascope.modules.channel_record as channel_record
import _lumascope.modules.post_derivation as post_derivation
import _lumascope.modules.image_mode as image_mode
import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.recording_frames as recording_frames
from _lumascope.modules.common_utils import PostFunction
from _lumascope.modules.exceptions import (
    InputFramesUnusableError,
    HyperstacksSavedNotice,
    HyperstacksSavingNotice,
)
from _lumascope.modules.notification_center import notifications
from _lumascope.modules.api_surface import ProgressCallback
from _lumascope.modules.protocol_post_processor import (
    ProtocolPostProcessor,
    group_progress,
    operation_key,
)
from _lumascope.modules.protocol_post_processing_result import PostProcResult
from _lumascope.modules.protocol_post_record import ProtocolPostRecord

import logging

logger = logging.getLogger('LVP')


def build_hyperstacks_for_run(
    submit: Callable[[], concurrent.futures.Future], on_end: Callable[[], None]
) -> concurrent.futures.Future:
    """Put a finished run's per-well hyperstack build on its way by *submit*, and tell the person.

    *submit* is the run's ``PostProcessingAPI.run_hyperstack``, which puts
    the build on the post-processing lane and returns the future it
    settles; the build waits there for the run's images to land, and its
    raise when they will not -- the bound expired, or some were abandoned
    -- is answered here like any other, after the announcement, so a build
    waiting on a slow disk is not a silent hang. So is the lane's refusal
    to take it, at shutdown.

    Nobody waits on this build, so this is where its outcome is reported:
    announced as it is put on the lane, so a multi-minute build is not a
    silent hang, then answered as it settles -- the stacks saved, or what
    went wrong in its own words -- under the same operation key, so the
    answer replaces the announcement rather than opening beside it.
    *on_end* is called last, however the build ended.

    Returns:
        The future the build settles.
    """
    key = operation_key(PostFunction.HYPERSTACK)
    # A run builds once and answers once, so a second run's announcement or
    # answer inside the repeat window is that run's, never a repeat.
    notifications.report_outcome(
        HyperstacksSavingNotice(),
        solicited=False,
        category='Post-processing',
        operation_key=key,
        once_per_run=True,
    )

    def answer(settled: concurrent.futures.Future) -> None:
        try:
            failure = settled.exception()
            if failure is not None:
                notifications.report_outcome(
                    failure,
                    solicited=False,
                    category='Post-processing',
                    untyped_title='Hyperstacks Not Saved',
                    operation_key=key,
                    once_per_run=True,
                )
                return
            notifications.report_outcome(
                HyperstacksSavedNotice(settled.result()),
                solicited=False,
                category='Post-processing',
                operation_key=key,
                once_per_run=True,
            )
        finally:
            on_end()

    try:
        build = submit()
    except Exception as refused:
        build = concurrent.futures.Future()
        build.set_exception(refused)
    build.add_done_callback(answer)
    return build


class StackBuilder(ProtocolPostProcessor):
    _PLACE = 'plane'
    _ONE_PER_ADD = ' Steps Added together make one hyperstack.'
    # A stack's T axis is its scans, so one the run ended partway through
    # is left out rather than refusing the stack its complete ones.
    _WHOLE_SCANS_ONLY = True
    # Only the run that wrote a folder builds its hyperstacks, so a folder
    # of single images means that run had nothing to stack.
    _SINGLES_ARE_COMPLETE = True

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            post_function=PostFunction.HYPERSTACK,
            **kwargs,
        )
        self._name = self.__class__.__name__

    @staticmethod
    def _get_groups(df: pd.DataFrame) -> pd.DataFrame:
        # A video recording's frames form their own stack per (well, scan)
        # -- one OME-TIFF per recording -- while stills keep grouping
        # across scans (their T axis IS the scan axis). The shared derived
        # key separates the two, so a well holding both stills and video
        # steps yields both artifact families.
        df = StackBuilder._with_recording_scan(df)
        return df.groupby(
            by=[
                'Well',
                'Objective',
                'X',
                'Y',
                'Tile',
                'Custom Step',
                'Channel Group ID',
                'Raw',
                'Recording Scan',
                'Derivation',
            ],
            dropna=False,
        )

    def _derivation_step(self, group: pd.DataFrame, **kwargs) -> post_derivation.Step:
        # A hyperstack holds its raw planes as captured; nothing it is given
        # changes their pixels.
        return post_derivation.Step(PostFunction.HYPERSTACK)

    def _places(self, group: pd.DataFrame) -> pd.Series:
        # One image per scan, slice and channel; a recording's frames are its
        # scans, numbered as the frames are.
        scan = group['Scan Count']
        if recording_frames.is_video_frame(group['Filepath'].iloc[0]):
            scan = group['Filepath'].map(recording_frames.frame_number)
        return scan.astype(str) + ',' + group['Z-Slice'].astype(str) + ',' + group['channel']

    def _generate_filename(self, df: pd.DataFrame, post: tuple[str, ...], **kwargs) -> str:
        row0 = df.iloc[0]

        objective_short_name = self._get_objective_short_name_if_has_turret(
            objective_id=row0['Objective']
        )

        # A hyperstack spans every channel AND every z-slice, so both the
        # channel and z tokens are omitted (channel=None, z_index=None) -- a
        # single slice index would mislabel the whole stack. The per-tile token
        # is kept: a stack is still one tile. Collapsed dimensions are dropped
        # by construction, never by stripping tokens back out of a name.
        # One stack per recording means one stack PER SCAN for recorded video
        # frames; the scan token keeps those names distinct (and mirrors the
        # on-disk recording folder's name). A stills stack spans scans, so its
        # name carries no scan token.
        scan_count = None
        if recording_frames.is_video_frame(row0['Filepath']):
            scan_count = int(row0['Scan Count'])

        name = common_utils.build_step_name(
            common_utils.step_components(
                row0,
                channel=None,
                z_index=None,
                objective=objective_short_name,
                scan_count=scan_count,
                post=post,
            )
        )

        outfile = f'{self._prepend_file_name_prefix(name, kwargs)}.ome.tiff'
        return outfile

    def _filter_ignored_types(self, df: pd.DataFrame) -> pd.DataFrame:

        # Only process raw
        df = df[df['Raw'] == True]  # noqa: E712 -- pandas mask

        return df

    def _group_algorithm(
        self,
        path: pathlib.Path,
        df: pd.DataFrame,
        **kwargs,
    ):
        # A video group's T axis is the frame ordinal within its recording
        # ('Scan Count' carries the temporal ordinal per the execution-record
        # contract; within one recording that is the frame number). The
        # loader keys every frame row to the recording's execution-record
        # row, so all rows arrive sharing the recording's scan -- remap
        # before the grid build. The Recording Scan group key puts stills
        # (sentinel) and video rows in different groups, so row 0 decides
        # for the whole group.
        if len(df) and recording_frames.is_video_frame(df['Filepath'].iloc[0]):
            df = df.assign(**{'Scan Count': df['Filepath'].map(recording_frames.frame_number)})
        return PostProcResult.from_group_result(
            StackBuilder._create_stack(
                path=path,
                df=df,
                output_file_loc=kwargs['output_file_loc'],
                save_encoding=kwargs['save_encoding'],
                channel_colors=kwargs['channel_colors'],
                on_progress=group_progress(
                    kwargs['on_progress'],
                    current_group=kwargs['current_group'],
                    total_groups=kwargs['total_groups'],
                ),
            )
        )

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
            scan_count=-1,
            x=row0['X'],
            y=row0['Y'],
            z=-1,
            z_slice=-1,
            well=row0['Well'],
            color='Stack',
            objective=row0['Objective'],
            # A stack is grouped by its Add, not its tile group: Apply Tiling
            # gives every channel of a position its own tile group.
            tile_group_id=-1,
            tile=row0['Tile'],
            custom_step=row0['Custom Step'],
            channel_group_id=row0['Channel Group ID'],
            **kwargs,
        )

    @staticmethod
    def _generate_image_metadata(
        df: pd.DataFrame,
        path: pathlib.Path,
        output_file_loc: pathlib.Path,
        plane_metadata: dict,
        significant_bits: int,
        channel_colors: channel_record.ChannelColors,
        input_records: list[dict | None],
    ):
        channel_names = df['channel'].unique().tolist()
        # The hyperstack inherits the depth the caller carried from the
        # load_pixels read of the input frames -- no second open to re-derive
        # what those pixels already came tagged with.
        sample_significant_bits = significant_bits

        # The scale travels with the input frame as PhysicalSizeX, written at
        # capture with the real binning already applied. Re-deriving it from an
        # objective focal length recomputed a value the pixels already carry,
        # and did so from whatever focal length the caller happened to hold --
        # which on a scope with no objective selector is a default, not a
        # measurement. Nothing here rebins; planes are stacked as read, so the
        # scale every input states is the output's scale.
        pixel_size_um = image_utils.agreed_facts(input_records).get('pixel_size_um')

        if pixel_size_um is None:
            # Older / third-party / pre-metadata captures carry no scale, and
            # binning is not recoverable to re-derive one. Write the hyperstack
            # with no scale claim rather than an invented one: a wrong
            # PhysicalSizeX is measured off the file forever and is
            # indistinguishable from a real value.
            logger.warning(
                '[StackBuilder] No pixel size every input frame states (PhysicalSizeX '
                'missing or differing) for %s; hyperstack will carry no scale. Re-capture '
                'with current LVP or supply frames carrying pixel-size metadata.',
                df.iloc[0]['Filepath'],
            )
        else:
            pixel_size_um = round(
                pixel_size_um,
                common_utils.max_decimal_precision('pixel_size'),
            )

        metadata = image_utils.build_hyperstack_output_metadata(
            input_records=input_records,
            channel_names=channel_names,
            channel_colors=[
                channel_record.output_color(name, channel_colors) for name in channel_names
            ],
            plane_positions={
                'PositionX': plane_metadata['PositionX'],
                'PositionY': plane_metadata['PositionY'],
                'PositionZ': plane_metadata['PositionZ'],
                'DeltaT': plane_metadata['DeltaT'],
            },
            significant_bits=sample_significant_bits,
            pixel_size_um=pixel_size_um,
        )

        options = {
            'photometric': 'minisblack',
            # tifffile always emits an XResolution tag, defaulting to 1/1. Under
            # CENTIMETER that reads as one pixel per centimetre -- a concrete and
            # wildly wrong scale claim. NONE is the TIFF convention for "ratio
            # only, no absolute unit", which is what an unknown scale means.
            'resolutionunit': 'CENTIMETER' if pixel_size_um is not None else 'NONE',
        }

        # The TIFF resolution tag is a scale claim too, and it is built by
        # dividing by the pixel size. The key is always present so callers can
        # index it; None travels through to the writer, which omits the tag
        # rather than emitting a placeholder that reads as a measurement.
        return {
            'metadata': metadata,
            'options': options,
            'resolution': (
                image_utils.resolution_for_pixel_size(pixel_size_um)
                if pixel_size_um is not None
                else None
            ),
        }

    @staticmethod
    def _create_stack(
        path: pathlib.Path,
        df: pd.DataFrame,
        output_file_loc: pathlib.Path,
        *,
        save_encoding: str,
        channel_colors: channel_record.ChannelColors,
        sort_order: list[str] | None = None,
        on_progress: ProgressCallback | None = None,
    ):
        """Build one stack of *df*'s planes; *on_progress* hears the share of its reads done.

        Every plane is read three times -- its geometry, its depth and
        record, its pixels as they stream into the writer -- and the percent
        counts all three, so it moves from the first read rather than sitting
        at 0 through the two header passes.
        """
        if sort_order is None:
            sort_order = ['Scan Count', 'Z-Slice', 'Channel Index']

        # An empty frame set has no columns to read when it arrives as an
        # empty row list, and satisfies the rectangularity test below by
        # comparing zero to zero when it arrives typed -- so it reaches the
        # sample-row read and dies there. Refuse it here, where len() is
        # the only thing that must be safe.
        if len(df) == 0:
            return {
                'status': False,
                'error': 'Cannot build a hyperstack: no images were captured.',
                'metadata': {},
            }

        # 'Scan Count' is the T axis per the execution-record contract:
        # scan ordinal for protocol wells, frame ordinal for a
        # per-recording (manual frames) build.
        num_t = df['Scan Count'].nunique()
        num_z = df['Z-Slice'].nunique()
        num_c = df['channel'].nunique()

        # A hyperstack is a rectangular T x Z x C cube: every channel must be
        # captured at the same z-slices and scan counts, exactly once each. A
        # protocol that z-stacks one channel but single-shots another leaves
        # holes the dense array could only pad with black planes -- fake data
        # in a scientific image. Refuse the whole set through the post-
        # processor's status=False failure path, naming what was refused so
        # the user can align the protocol or build each channel separately.
        # A protocol's frame set names its well; a manual recording's has no
        # well, and its one way to be non-rectangular is a channel change
        # while it recorded, which each frame's row records truthfully.
        expected_planes = num_t * num_z * num_c
        captured_cells = df.groupby(['Scan Count', 'Z-Slice', 'channel']).ngroups
        if len(df) != expected_planes or captured_cells != expected_planes:
            if 'Well' in df.columns:
                # A custom step has no well, and is named by nothing here.
                well = df['Well'].iloc[0]
                where = f' for well {well}' if well else ''
                error = (
                    f'Cannot build a hyperstack{where}: its '
                    f'channels were not all captured at the same z-slices and scan '
                    f'counts ({len(df)} images for a {num_t} x {num_z} x {num_c} '
                    f'grid). Please use the same z-stack settings on every channel, '
                    f'or build each channel separately.'
                )
            else:
                error = (
                    f'Cannot build a hyperstack for this recording: its frames were '
                    f'not all lit by one channel ({len(df)} frames across {num_c} '
                    f'channels). The frames are saved as recorded; please keep one channel '
                    f'lit for the whole recording to get a hyperstack.'
                )
            return {'status': False, 'error': error, 'metadata': {}}

        _, channel_idx_map = np.unique(df['channel'], return_inverse=True)
        df['Channel Index'] = channel_idx_map

        df = df.sort_values(by=sort_order, ascending=True)

        reads, done = 3 * len(df), 0

        def _counted(value):
            # One plane's read is done; *value* is what it read.
            nonlocal done
            done += 1
            if on_progress is not None:
                on_progress(done / reads * 100, None)
            return value

        row0 = df.iloc[0]
        sample_image_file_loc = path / row0['Filepath']
        sample_image, _, _ = image_utils.load_pixels(
            sample_image_file_loc, collapse_legacy_false_color=False
        )
        h, w = sample_image.shape[0], sample_image.shape[1]
        # A stack whose planes mix uint8 and uint16 (an unsummed channel
        # beside a summed one on an 8-bit camera) is built at uint16, and the
        # writer needs the dtype before the first plane: the OME header is
        # written first, so every plane's dtype is read from its header here.
        # That pair is the one mixture a stack promotes; any other is refused
        # below, plane by plane.
        plane_dtypes = {
            _counted(image_utils.read_image_geometry(path / fp))[1] for fp in df['Filepath']
        }
        promotes_uint8 = plane_dtypes == {np.dtype(np.uint8), np.dtype(np.uint16)}
        stack_dtype = np.dtype(np.uint16) if promotes_uint8 else sample_image.dtype
        # The run's encoding decides how an 8-bit plane enters that stack. A
        # container-filling encoding (scaled, RGB) wrote each 16-bit plane
        # filling its container, so the 8-bit plane fills its container too,
        # as each plane's own file shows it; right-aligned keeps it at its
        # counts, beside the others' counts.
        fill_container = image_mode.encoding_fills_container(save_encoding)

        # The output's depth claim and per-plane timing resolve from every
        # input's header before the write starts -- neither can be collected
        # during the plane stream because the OME metadata is written first.
        headers = [
            _counted(image_utils.read_tiff_depth_and_record(path / fp)) for fp in df['Filepath']
        ]
        output_depth = image_utils.resolve_output_depth([depth for depth, _, _ in headers])
        # The planes keep their inputs' values, so the stack is white where they are.
        output_white = image_utils.resolve_output_white(
            [(depth, white) for depth, white, _ in headers]
        )
        input_records = [record for _, _, record in headers]
        timestamps = [image_utils.stated_frame_time(record) for record in input_records]

        # Each plane states where its frame was taken, as the frame's file
        # recorded it: after an autofocus that is the focus found, and the
        # stage's own stop rather than the step's planned X, Y and Z, which
        # the rows carry only to lay the stack out. A frame with no record,
        # or a record without a position, gives its plane none.
        # Positions only: build_hyperstack_output_metadata derives every
        # unit list itself, so unit entries built here would be dead.
        plate_positions = [(record or {}).get('plate_pos_mm') for record in input_records]
        plane_metadata = {
            'PositionX': [pos['x'] if pos else None for pos in plate_positions],
            'PositionY': [pos['y'] if pos else None for pos in plate_positions],
            'PositionZ': [(record or {}).get('z_um') for record in input_records],
        }

        # Timing is all-or-nothing: DeltaT is the measured list only when
        # EVERY plane carries a capture time comparable with the others, else
        # None (no timing claim). A partial list would misalign planes against
        # times, and None is the honest state for inputs that predate
        # per-frame timestamps or mix times with and without an offset. The
        # key is always present so consumers index it.
        timestamps = image_utils.comparable_times(timestamps)
        if timestamps is not None:
            t0 = min(timestamps)
            plane_metadata['DeltaT'] = [round((ts - t0).total_seconds(), 6) for ts in timestamps]
        else:
            plane_metadata['DeltaT'] = None

        ome_info = StackBuilder._generate_image_metadata(
            df=df,
            path=path,
            output_file_loc=output_file_loc,
            plane_metadata=plane_metadata,
            significant_bits=output_depth,
            channel_colors=channel_colors,
            input_records=input_records,
        )

        def _planes():
            # Planes stream in sorted (T, Z, C) order -- exactly the C-order
            # page sequence of the TZCYX shape declared to the writer. Ordering
            # by sorted RANK rather than indexing a cube with raw Scan Count
            # values also builds rectangular wells whose scan counts are not a
            # dense 0..N-1 range.
            for _, row in df.iterrows():
                t, z, c = row['Scan Count'], row['Z-Slice'], row['Channel Index']
                image, _, _ = _counted(
                    image_utils.load_pixels(
                        path / row['Filepath'], collapse_legacy_false_color=False
                    )
                )

                if image_utils.is_color_image(image):
                    # A channel's plane was baked in its colour; a composite's
                    # is a colour image, read by luminance.
                    image = image_utils.rgb_image_to_gray(
                        image=image,
                        baked=channel_record.stored_key(row['channel'])
                        in common_utils.get_channels(),
                    )

                # Each plane must share the hyperstack's canvas; a per-plane
                # stitch divergence otherwise surfaces as a cryptic tifffile
                # error mid-write.
                image_utils.require_uniform_geometry(
                    [('first plane', sample_image), (f'plane t{t} z{z} c{c}', image)],
                    operation='assemble this hyperstack',
                )

                if promotes_uint8 and image.dtype == np.uint8:
                    # Widening, so nothing is lost: the plane enters the
                    # uint16 stack at its counts, or filling its container.
                    image = image.astype(np.uint16)
                    if fill_container:
                        image <<= 8
                elif image.dtype != stack_dtype:
                    # Any other mixture cannot share one stack: a cast into
                    # the stack dtype would truncate (uint16 into uint8) or
                    # reinterpret (float into an integer) -- wrong data under
                    # a success status.
                    raise InputFramesUnusableError(
                        f'Hyperstack input frame {row["Filepath"]} is {image.dtype} but '
                        f'this stack is {stack_dtype}: mixed pixel types cannot share one '
                        f'hyperstack. Please re-capture the well at one bit depth or build each '
                        f'capture group separately.',
                        'mixed_pixel_types',
                    )

                yield image

        output_file_loc_abs = path / output_file_loc
        output_file_loc_abs.parent.mkdir(exist_ok=True, parents=True)
        # Route through the canonical hyperstack write path so LVP owns
        # the file-creation side of the save pipeline. The caller-built
        # OME dict carries the per-plane depth, so this path needs no
        # scalar significant_bits.
        image_utils.write_hyperstack_tiff(
            planes=_planes(),
            file_loc=output_file_loc_abs,
            shape=(num_t, num_z, num_c, h, w),
            dtype=stack_dtype,
            hyperstack_metadata=ome_info['metadata'],
            hyperstack_options=ome_info['options'],
            hyperstack_resolution=ome_info['resolution'],
            white_bits=output_white,
        )

        return {
            'status': True,
            'error': None,
            'significant_bits': output_depth,
            'metadata': {},
        }

    @staticmethod
    def create_single_recording_stack(
        df: pd.DataFrame,
        path: pathlib.Path,
        output_file_loc: pathlib.Path,
        *,
        save_encoding: str,
        channel_colors: channel_record.ChannelColors,
        on_progress: ProgressCallback | None = None,
    ) -> dict:
        # Manual-recording entry point: sorts by Scan Count alone (Z and
        # Color axes collapse to single values for single recordings)
        # and accepts an absolute output_file_loc that the caller has
        # already resolved against the save folder. Delegates to
        # _create_stack for the canonical write path; output_file_loc
        # is normalized to relative-to-path so _create_stack's internal
        # `path / output_file_loc` join reconstructs the original
        # absolute target.
        try:
            rel_loc = output_file_loc.relative_to(path)
        except ValueError:
            rel_loc = pathlib.Path(output_file_loc.name)
        return StackBuilder._create_stack(
            path=path,
            df=df,
            output_file_loc=rel_loc,
            save_encoding=save_encoding,
            channel_colors=channel_colors,
            sort_order=['Scan Count'],
            on_progress=on_progress,
        )
