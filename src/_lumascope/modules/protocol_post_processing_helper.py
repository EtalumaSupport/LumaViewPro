# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import dataclasses
import os
import pathlib

import pandas as pd

import _lumascope.modules.common_utils as common_utils
import _lumascope.modules.image_utils as image_utils
import _lumascope.modules.path_utils as path_utils
import _lumascope.modules.recording_frames as recording_frames
from _lumascope.modules.acquire_mode import AcquireMode
from _lumascope.lib.lumascope_error import system_words
from _lumascope.modules.protocol import Protocol, StepNotFoundError, StoredNames
from _lumascope.modules.protocol_execution_record import ProtocolExecutionRecord
from _lumascope.modules import post_derivation
from _lumascope.modules.protocol_post_record import ProtocolPostRecord
from _lumascope.modules.tiling_config import TilingGrids

from _lumascope.lvp_logger import logger


# What a look answers when no file is there to read. A file, or a path the
# system will not let us look at, is read, and the read says why it cannot be.
_NOT_A_FILE = (path_utils.At.NOTHING, path_utils.At.FOLDER, path_utils.At.OTHER)


def _raw_row(
    image_name: pathlib.Path, recorded: dict, step: pd.Series, *, missing: str, frames: int
) -> dict:
    """One raw frame's row: its file, its step's columns, and its record's.

    ``step`` is the row of the step ``recorded`` names. ``Missing`` is empty
    for a frame in the folder, else why it is not; ``Frames`` is how many
    frames the row stands for.
    """
    step_index = recorded['Step Index']
    return {
        'Filepath': image_name,
        'Name': step['Name'],
        'Label': step['Label'],
        'Scan Count': recorded['Scan Count'],
        'Step Index': step_index,
        'X': step['X'],
        'Y': step['Y'],
        'Z': step['Z'],
        'Z-Slice': step['Z-Slice'],
        'Well': step['Well'],
        'channel': step['channel'],
        'Objective': step['Objective'],
        'Tile': step['Tile'],
        'Tile Group ID': step['Tile Group ID'],
        'Z-Stack Group ID': step['Z-Stack Group ID'],
        'Channel Group ID': step['Channel Group ID'],
        'Custom Step': step['Custom Step'],
        'Acquire': step['Acquire'],
        'Timestamp': recorded['Timestamp'],
        'Missing': missing,
        'Frames': frames,
    }


def _raw_table(rows: list[dict]) -> pd.DataFrame:
    """Raw frames' rows as a build reads them: every cell filled, each row
    marked raw and made by no build."""
    table = pd.DataFrame(rows).fillna('')
    table['Raw'] = True
    return table.assign(**post_derivation.raw_columns())


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """A run folder's record, read and never written to.

    Attributes:
        root: The run folder, which holds the run record.
        protocol: The run's protocol, read for its steps.
        steps: Each of the protocol's steps, as ``Protocol.step_row`` answers
            it, read once when the run is read: a load builds a row for
            every image, and its step is read here, never from the protocol
            again for each.
        execution_record: The run record: each capture's file, step, scan
            and time.
        protocol_file: The protocol's file.
        execution_record_file: The run record's file.
        post_record_file: The post-processing record's file, None when no
            build has written one.
    """

    root: pathlib.Path
    protocol: Protocol
    steps: tuple[pd.Series, ...]
    execution_record: ProtocolExecutionRecord
    protocol_file: pathlib.Path
    execution_record_file: pathlib.Path
    post_record_file: pathlib.Path | None

    def raw_row(self, image_name: pathlib.Path) -> dict | None:
        """The run's row for a frame it captured, by the frame's name
        relative to the root; None when the run recorded no such frame.

        A recording's frame is recorded by its recording's folder, not by
        the frame's file.
        """
        key = (
            image_name.parent
            if recording_frames.is_protocol_video_frame(image_name.name)
            else image_name
        )
        recorded = self.execution_record.get_data_from_filename(file_path=key)
        if recorded is None:
            return None
        return _raw_row(
            image_name, recorded, self.step(recorded['Step Index']), missing='', frames=1
        )

    def step(self, step_index: int) -> pd.Series:
        """Step ``step_index`` of the run's protocol, as ``Protocol.step_row`` answers it.

        Raises:
            StepNotFoundError: ``'no_such_step'``, the protocol has no such
                step, as ``Protocol.step_row`` refuses it.
        """
        if not 0 <= step_index < len(self.steps):
            raise StepNotFoundError(step_index, len(self.steps))
        return self.steps[step_index]

    def post_rows(self) -> pd.DataFrame | None:
        """The rows of the images builds made in the run folder; None when
        no build has written a record.

        Raises:
            ValueError: the post-processing record cannot be read; the
                message names it, for a person.
        """
        if self.post_record_file is None:
            return None
        try:
            return ProtocolPostRecord.read_rows(self.post_record_file)
        except Exception as e:
            raise ValueError(
                f'The post-processing record {self.post_record_file.name} could not be read '
                f'({system_words(e)}).'
            ) from e


class ProtocolPostProcessingHelper:
    def __init__(self):
        self._name = self.__class__.__name__

    @staticmethod
    def _get_image_filenames_from_folder(
        path: pathlib.Path,
        exclude_subpaths: list | None = None,
        include_subpaths: list | None = None,
    ) -> dict[str, list[pathlib.Path]]:

        if exclude_subpaths is None:
            exclude_subpaths = []
        if include_subpaths is None:
            include_subpaths = []

        raw_image_names = []
        post_image_names = []
        # A run saved a folder per channel under the names it stored, an old
        # run's under its old names.
        raw_image_dirs = ['.', *common_utils.get_stored_channel_names()]

        if (len(include_subpaths) != 0) and (len(exclude_subpaths) != 0):
            raise Exception('Specify only include_subpaths OR exclude_subpaths. Not both.')

        # Every image, not only TIFFs: which file a build may take is the
        # processor's one question to ask, and a walk that answered it here
        # turned a JPG run into "no images".
        images = sorted(p for p in path.rglob('*') if p.is_file() and image_utils.is_image(p))

        # A video recording folder holds frames one level below the
        # protocol folder that owns the execution record; step up so
        # relative names compute against the protocol folder. Told from the
        # frames it holds -- a protocol ROOT whose name carries the token
        # must not step out of itself.
        if recording_frames.is_video_recording_dir(path):
            path = path.parent

        for image in images:
            image_name = pathlib.Path(os.path.relpath(image, path))

            if recording_frames.is_protocol_video_frame(image_name.name):
                parent_dir = str(image_name.parent.parent)

            else:
                parent_dir = str(image_name.parent)

            if (len(exclude_subpaths) > 0 and (parent_dir in exclude_subpaths)) or (
                len(include_subpaths) > 0 and (parent_dir not in include_subpaths)
            ):
                continue

            if parent_dir not in raw_image_dirs:
                post_image_names.append(image_name)
            else:
                raw_image_names.append(image_name)

        return {
            'raw': raw_image_names,
            'post': post_image_names,
        }

    @staticmethod
    def generate_output_dir_name(record: pd.Series) -> pathlib.Path:
        # Filter to only the true values
        record = record[record == True]  # noqa: E712 -- pandas mask

        # Get the post-processing function names, in alphabetical order
        used_functions = sorted(record.keys().to_list())

        return pathlib.Path('-'.join(used_functions))

    def _find_protocol_tsvs(self, path: pathlib.Path) -> dict | None:
        """The run folder's files, or None when neither *path* nor the
        folder above it holds a run record.

        Raises:
            ValueError: the run record cannot be read, or names a protocol
                outside the run folder or one that is not there -- the
                message says which, for a person.
        """

        # If provided a file, change to the parent folder
        if path_utils.what_is_at(path) is not path_utils.At.FOLDER:
            path = path.parent

        loc_data = {}

        # Search for the protocol execution record TSV in the current
        # directory and the parent directory. A record the system will not
        # let us look at is read, so its refusal says why.
        protocol_execution_record_filename = ProtocolExecutionRecord.DEFAULT_FILENAME
        for protocol_root_dir in (path, path.parent):
            protocol_execution_record_file_loc = (
                protocol_root_dir / protocol_execution_record_filename
            )
            if path_utils.what_is_at(protocol_execution_record_file_loc) not in _NOT_A_FILE:
                break
        else:
            return None

        loc_data['protocol_root_dir'] = protocol_root_dir
        loc_data['protocol_execution_record'] = protocol_execution_record_file_loc
        try:
            protocol_execution_record = ProtocolExecutionRecord.from_file(
                file_path=protocol_execution_record_file_loc
            )
        except (OSError, ValueError) as e:
            raise ValueError(
                f'The run record {protocol_execution_record_file_loc.name} could not be read '
                f'({system_words(e)}).'
            ) from e
        loc_data['execution_record'] = protocol_execution_record

        # Search for the post-processing record TSV
        post_record_filename = ProtocolPostRecord.DEFAULT_FILENAME
        post_record_file_loc = protocol_root_dir / post_record_filename
        if path_utils.what_is_at(post_record_file_loc) in _NOT_A_FILE:
            loc_data['protocol_post_record'] = None
        else:
            loc_data['protocol_post_record'] = post_record_file_loc

        # Search for the protocol TSV
        protocol_file_relative_loc = protocol_execution_record.protocol_file_loc()
        protocol_file_loc = protocol_root_dir / protocol_file_relative_loc
        # The record is data in the folder, not the program's own: a path in
        # it that climbs out of the run folder would read a file the run
        # never wrote.
        if not path_utils.resolves_inside(protocol_root_dir, protocol_file_loc):
            raise ValueError(
                f'The run record names its protocol as {str(protocol_file_relative_loc)!r}, '
                f'which is outside the run folder {protocol_root_dir}.'
            )
        if path_utils.what_is_at(protocol_file_loc) in _NOT_A_FILE:
            raise ValueError(
                f'The run record names its protocol as {str(protocol_file_relative_loc)!r}, '
                f'which is not in the run folder {protocol_root_dir}.'
            )

        loc_data['protocol'] = protocol_file_loc

        return loc_data

    def read_run(self, path: pathlib.Path, tiling_grids: TilingGrids) -> RunRecord | None:
        """The record of the run *path* is, or is a folder of, read and
        never written to; None when *path* is not a run folder.

        A run folder holds its run record; a folder inside one (a channel's,
        a build's) finds it one level up.

        Raises:
            ValueError: the run record cannot be read, its protocol is
                outside the run folder, gone, or cannot be read -- the
                message says which, for a person.
        """
        protocol_tsvs = self._find_protocol_tsvs(path=path)
        if protocol_tsvs is None:
            return None
        try:
            # The run's record, read for its steps in the names its files
            # carry and never run or edited: a period saved before the floor,
            # or a step cell a run would refuse, does not refuse it here.
            protocol = Protocol.from_file(
                file_path=protocol_tsvs['protocol'],
                tiling_grids=tiling_grids,
                unit=StoredNames.KEPT,
            )
        except Exception as e:
            raise ValueError(f'Unable to load protocol file: {system_words(e)}') from e
        return RunRecord(
            root=protocol_tsvs['protocol_root_dir'],
            protocol=protocol,
            steps=tuple(
                protocol.step_row(step_index=step_index) for step_index in range(protocol.num_steps)
            ),
            execution_record=protocol_tsvs['execution_record'],
            protocol_file=protocol_tsvs['protocol'],
            execution_record_file=protocol_tsvs['protocol_execution_record'],
            post_record_file=protocol_tsvs['protocol_post_record'],
        )

    def _get_raw_images_df(self, image_names: list, run: RunRecord) -> pd.DataFrame:

        image_data = []

        for image_name in image_names:
            row = run.raw_row(image_name)
            if row is None:
                logger.warning(f'No info found in protocol execution record for {image_name}')
                continue

            image_data.append(row)

        return pd.DataFrame(image_data)

    @staticmethod
    def _get_missing_images(
        run: RunRecord,
        root_path: pathlib.Path,
        include_subpaths: list[str],
    ) -> list[dict]:
        """A marked row for each frame the run recorded that the folder lacks.

        Two kinds: a recorded file that is not in the folder (``Missing`` is
        ``'not_on_disk'``), and a capture the run recorded as leaving no
        file (``Missing`` is the reason word the run wrote). Only what the
        disk walk would have taken counts: an image or a recording's frames
        folder, in the selected subfolder when one is selected; a capture
        that left no file belongs to a subfolder named for its channel.
        ``Frames`` is how many frames the row stands for, so a missing
        recording is a group's worth, not one.
        """
        rows = []
        for entry in run.execution_record.saved_entries():
            reason = entry['No File']
            if reason is None:
                recorded = pathlib.Path(entry['Filename'])
                recording = recording_frames.is_video_recording_dir_name(recorded.name)
                takes = image_utils.is_image(recorded) or recording
                if not takes or (root_path / recorded).exists():
                    continue
                if include_subpaths and str(recorded.parent) not in include_subpaths:
                    continue
                missing = 'not_on_disk'
            else:
                recorded = pathlib.Path(reason)
                color = run.step(entry['Step Index'])['channel']
                if include_subpaths and color not in include_subpaths:
                    continue
                missing = reason
            rows.append(
                _raw_row(
                    recorded,
                    entry,
                    run.step(entry['Step Index']),
                    missing=missing,
                    frames=max(1, entry['Frame Count']),
                )
            )
        return rows

    @staticmethod
    def _get_planned_rows(
        run: RunRecord, last_scan: int, include_subpaths: list[str]
    ) -> list[dict]:
        """A row for each still the protocol plans in its scan *last_scan*.

        Each is the row a capture of its step in that scan would have, with
        no file; a recording plans no still. In a selected subfolder, only
        the steps of the channel it is named for.
        """
        rows = []
        for step_index, step in enumerate(run.steps):
            if step['Acquire'] == AcquireMode.VIDEO:
                continue
            if include_subpaths and step['channel'] not in include_subpaths:
                continue
            planned = {'Step Index': step_index, 'Scan Count': last_scan, 'Timestamp': ''}
            rows.append(_raw_row(pathlib.Path(), planned, step, missing='', frames=1))
        return rows

    def _get_post_images_df(
        self,
        image_names: list[pathlib.Path],
        protocol_post_record: ProtocolPostRecord,
        *,
        include_subpaths: list[str],
    ) -> pd.DataFrame | None:
        """The record's derived images the build may take, as rows.

        An image the disk walk found is taken. One the record names and the
        folder lacks is taken too, marked ``Missing`` ``'not_on_disk'`` as a
        raw frame the run recorded is, so the group it belongs to fails
        instead of building short -- under the walk's own filters: only an
        image the walk would have taken, and only in the selected
        subfolder when one is selected.
        """
        df = protocol_post_record.records()
        if len(df) == 0:
            return df

        def walk_would_take(path) -> bool:
            path = pathlib.Path(path)
            return image_utils.is_image(path) and (
                not include_subpaths or str(path.parent) in include_subpaths
            )

        found = df['Filepath'].isin(image_names)
        gone = ~df['File Exists'].astype(bool) & df['Filepath'].map(walk_would_take).astype(bool)
        df = df[found | gone].copy()
        df['Missing'] = gone[found | gone].map({True: 'not_on_disk', False: ''})
        df['Frames'] = 1
        return df

    @staticmethod
    def _add_zproject_group_index(df: pd.DataFrame) -> pd.DataFrame:
        df['Z-Project Group Index'] = df.groupby(
            by=['Scan Count', 'Well', 'channel', 'Objective', 'X', 'Y', 'Tile', 'Custom Step'],
            dropna=False,
        ).ngroup()
        return df

    def load_folder(
        self,
        path: str | pathlib.Path,
        tiling_grids: TilingGrids,
    ) -> dict:
        selected_path = pathlib.Path(path)
        logger.info(f'{self._name}: Loading folder {selected_path}')

        # Each 'status': False below is a folder this cannot process, which
        # the caller raises as a refusal; the reporter logs it once, so none
        # is logged here.
        try:
            run = self.read_run(selected_path, tiling_grids)
        except ValueError as e:
            return {
                'status': False,
                'message': str(e),
            }
        if run is None:
            return {
                'status': False,
                'message': 'Protocol and/or Protocol Record not found in folder',
            }

        root_path = run.root

        # Special handling for logging this since it may be None or a pathlib file
        protocol_post_record_str = (
            'None' if run.post_record_file is None else run.post_record_file.name
        )

        logger.info(f"""{self._name}: Found ->
            Selected dir:                      {selected_path}
            Protocol root dir:                 {root_path}
            Protocol:                          {run.protocol_file.name}
            Protocol execution record:         {run.execution_record_file.name}
            Protocol post-processing metadata: {protocol_post_record_str}
        """)

        protocol = run.protocol
        protocol_execution_record = run.execution_record

        protocol_post_record = None
        if run.post_record_file is not None:
            try:
                protocol_post_record = ProtocolPostRecord.from_file(
                    file_path=run.post_record_file,
                )
                logger.info(f'Loaded existing protocol post record {run.post_record_file}')
            except Exception as e:
                # An unreadable record must be moved aside, not appended to:
                # a fresh ProtocolPostRecord on it appends its first row to
                # it, and current-format rows under its old header would
                # misalign every column on the next load.
                record_loc = run.post_record_file
                try:
                    preserved_loc = path_utils.move_aside(record_loc, '.unreadable')
                except OSError as move_error:
                    msg = (
                        f'The post-processing record {record_loc.name} could not be '
                        f'read ({system_words(e)}) or moved aside ({system_words(move_error)}). '
                        f'Please close any program holding it open, or remove it, then retry.'
                    )
                    return {
                        'status': False,
                        'message': msg,
                    }
                logger.error(
                    f'{self._name}: Unable to load the protocol post record file '
                    f'{record_loc} ({e}). Preserved it as {preserved_loc.name}; '
                    f'starting a new record.'
                )

        if protocol_post_record is None:
            protocol_post_record = ProtocolPostRecord(
                file_loc=root_path / ProtocolPostRecord.DEFAULT_FILENAME
            )

        if selected_path == root_path:
            include_subpaths = []
        else:
            include_subpaths = [selected_path.name]

        # A selected video recording folder scans itself for images
        # instead of the root folder. Told from the frames it holds -- a
        # root whose name carries the token must keep the normal root scan.
        if recording_frames.is_video_recording_dir(path):
            image_names = self._get_image_filenames_from_folder(
                path=path, exclude_subpaths=[], include_subpaths=[]
            )
        else:
            image_names = self._get_image_filenames_from_folder(
                path=root_path, exclude_subpaths=[], include_subpaths=include_subpaths
            )

        raw_images = self._get_raw_images_df(image_names=image_names['raw'], run=run).to_dict(
            'records'
        )
        # A selected recording folder is its frames only; any other
        # selection also takes what the run recorded and the folder lacks.
        if not recording_frames.is_video_recording_dir(path):
            raw_images += self._get_missing_images(
                run=run,
                root_path=root_path,
                include_subpaths=include_subpaths,
            )
        raw_images_df = _raw_table(raw_images)

        # What the run's last scan was to hold, row for row as its captures'
        # rows are built, so a build that groups them groups both alike. A
        # selected recording folder is its frames only, and plans nothing.
        last_scan = max(
            (entry['Scan Count'] for entry in protocol_execution_record.saved_entries()),
            default=None,
        )
        planned_rows = []
        if last_scan is not None and not recording_frames.is_video_recording_dir(path):
            planned_rows = self._get_planned_rows(
                run=run,
                last_scan=last_scan,
                include_subpaths=include_subpaths,
            )

        post_images_df = self._get_post_images_df(
            image_names=image_names['post'],
            protocol_post_record=protocol_post_record,
            include_subpaths=include_subpaths,
        )
        post_images_df['Raw'] = False

        # Renumbered: each frame arrives with its own 0-based index, and a
        # label shared by a raw row and a post-processed row lets a caller
        # that finds rows by label mistake one for the other. A folder with
        # nothing to build from is an empty table, which the caller refuses
        # as no images.
        df_list = [df for df in (raw_images_df, post_images_df) if not df.empty]
        images_df = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()

        return {
            'status': True,
            'root_path': root_path,
            'selected_path': selected_path,
            'protocol': protocol,
            'protocol_execution_record': protocol_execution_record,
            'protocol_post_record': protocol_post_record,
            'images_df': images_df,
            'last_scan': last_scan,
            'planned_df': _raw_table(planned_rows),
        }
