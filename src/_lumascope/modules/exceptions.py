# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Module/API-layer exception classes (raised from src/_lumascope/modules/, caught at UI).

For driver-layer hardware exceptions (HardwareError), see src/_lumascope/drivers/exceptions.py.
"""

import datetime
import errno
import math
import pathlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, NamedTuple

from _lumascope.lib.real_numbers import is_integer_number, is_real_number
from _lumascope.lib.lumascope_error import (
    INTERNAL_FAULT_SENTENCE,
    Fault,
    LumascopeError,
    NoticeLevel,
    RefusalCause,
    _Umbrella,
    system_words,
)
from _lumascope.lib.stage_interlock import (
    INTERLOCK_OF_REFUSAL,
    INTERLOCK_TITLES,
    INTERLOCK_WORDS,
    REFUSED_BEFORE_MOTION,
    STOPPED_MID_MOVE,
)
from _lumascope.drivers.camera import CameraNodeHasNoValue
from _lumascope.drivers.exceptions import (
    BOARD_NAMED,
    CameraFirmwareMissingError,
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraRunningLumaViewFirmwareError,
    CameraSetupFailedError,
    MotionInterlockError,
    backup_words,
)
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules import scope_parts
from _lumascope.modules.axes import Axis, AxisState, HomeTarget, StageAxis, axis_states
from _lumascope.modules.caller import Caller
from _lumascope.modules.live_work import SCOPE_HOLDERS
from _lumascope.modules.scope_parts import MISSING_PART_REASONS, Board, Part
from _lumascope.modules.timedelta_formatter import duration_in_words, short_duration
from _lumascope.modules.run_outcome import (
    ENDING_TITLES,
    RUNNING_FAILURE_REASONS,
    START_FAILURE_REASONS,
    MergeReason,
    no_composite_made,
)

if TYPE_CHECKING:
    from av.error import FFmpegError

    from _lumascope.modules.channel_record import ChannelIdentity
    from _lumascope.modules.frame_validity import FrameValiditySource
    from _lumascope.modules.host_resources import GpuAdapter, HostReading, ProgramCpu
    from _lumascope.modules.image_mode import RecordingFormat
    from _lumascope.modules.lumascope_api.imaging import SlowCameraStop
    from _lumascope.modules.plugins import PluginNotLoaded
    from _lumascope.modules.tech_support_report import SupportReportKind

# A camera that is connected and not delivering frames: a run refused at its
# start and a capture refused at its call carry the one heading.
CAMERA_NOT_STREAMING_TITLE = 'Camera Not Streaming'

# A held control session refuses a lane's task, a take of the scope and a
# guarded write alike: each carries the one heading.
UNDER_CONTROL_TITLE = 'Under Remote Control'

# A capture and a build never overlap: a run and a recording refused while a
# build is on the post-processing lane carry the one heading and sentence.
POST_PROCESSING_RUNNING_TITLE = 'Post-Processing Running'
POST_PROCESSING_RUNNING_MESSAGE = (
    'Post-processing is still running. Please try again when it has finished.'
)


# What holds the microscope when a refusal names its holder: the kinds that
# hold the scope, by their WorkKind words, and an autofocus sweep still in
# flight after its run ended. Built from SCOPE_HOLDERS, so the claim and the
# refusal spell the holding kinds once.
Holder = StrEnum(
    'Holder',
    [(kind.name, kind.value) for kind in sorted(SCOPE_HOLDERS)] + [('AUTOFOCUS', 'autofocus')],
    module=__name__,
)
Holder.__doc__ = 'What holds the microscope when a refusal names its holder.'


def _holder(kind: str | None) -> Holder | None:
    """The holder a refusal names, from the claim's kind or a member; None for none."""
    return None if kind is None else Holder(kind)


def kept_clause(recording_format: 'RecordingFormat') -> str:
    """What a recording that ended early can say was kept, by what its format writes.

    A frames recording's every written frame is a finished file, so what was
    saved is kept the moment the recording stops. An MP4 is one file whose
    index is written at its close alone, so its stop can claim nothing about
    it: a close that fails tells itself (``VideoNotFinishedError``).
    """
    return ' What was saved before it is kept.' if recording_format.writes_frames else ''


def a_type_named(value: object) -> str:
    """*value*'s type as a person reads it after "is": ``an int``, ``a str``, ``an Image``.

    The article is read from the name's first letter, so a sentence written
    for one type reads right for any other the value turns out to be.
    """
    name = type(value).__name__
    return f'{"an" if name[:1].lower() in "aeiou" else "a"} {name}'


def ended(text: str) -> str:
    """*text* as a whole sentence: one period added unless it already ends one.

    For words a sentence closes but another party wrote (a plugin's message,
    an exception's text), which may or may not end in their own stop.
    """
    text = text.rstrip()
    return text if text.endswith(('.', '!', '?')) else f'{text}.'


class RemedyName(StrEnum):
    """The remedies an outcome can name, each one the Session applies (``ScopeSession.apply_remedy``)."""

    RECOVER_FILE_WRITER = 'recover_file_writer'
    REPAIR_CAMERA_DRIVER = 'repair_camera_driver'


@api_fields('name', 'confirm_text', 'cancel_text')
@dataclass(frozen=True)
class Remedy:
    """The one action that answers an outcome, a refusal's or a fault's, offered to whoever met it.

    Data, not a callable: what raises the outcome cannot reach the member
    that answers it (a run's engine refuses; the Session recovers), and a
    REST caller receives the remedy as data and sends its ``name`` back
    (``ScopeSession.apply_remedy``), the one place a name becomes an action.
    The offer's prompt is the outcome's own title and message, so its words
    live in one place.

    Attributes:
        name: The remedy that answers the outcome, which the Session applies.
        confirm_text: The words that take the remedy, naming what it costs.
        cancel_text: The words that decline it and leave things as they are.
    """

    name: RemedyName
    confirm_text: str
    cancel_text: str


class Refusal(LumascopeError):  # noqa: N818 -- a kind of outcome, not an error
    """A request the scope declined: nothing broke, and the person who asked can act on it.

    Mixed into an exception whose message is written for that person. It is
    shown as a warning under ``title``, in its own words, and logged as one
    line with no traceback: a refusal is a designed outcome, not a crash.

    Every reason a refusal carries maps to its ``RefusalCause``, listed
    under its class in Outcomes: whether the same request could succeed
    later with the caller changing nothing.

    A refusal with a remedy (the root's ``remedy``) is shown as an offer to
    take it.
    """

    title: str
    _needs_cause = True


class PathRefusedError(Refusal, ValueError):
    """A path the caller gave was refused: it cannot be used as the member uses it.

    Raised by ``ScopeSession.live_folder_path`` for a wire caller's name,
    which may reach only the live folder: a name that is a path of its own,
    or that climbs out, reaches the rest of the machine. Raised by the
    members that take a path, for one that is missing or of the wrong
    kind, before the member reads or writes it.

    Attributes:
        reason: ``'outside_live_folder'`` -- the name is empty, absolute,
            carries a drive or a network share, or leads outside the live
            folder through ``..`` or a link. ``'inside_installation'`` -- the
            live folder is LumaViewPro's installation folder or holds it, and
            the name leads into it, whose files a wire caller never reaches.
            ``'capture_location_unusable'``
            -- the live folder itself is missing or not a folder.
            ``'path_not_found'`` -- nothing is at the path. ``'not_a_file'`` --
            a folder is where a file is expected. ``'not_a_folder'`` -- a
            file is where a folder is expected. ``'wrong_extension'`` -- a
            file to write is named without its kind's extension (a
            protocol's ``.tsv``); the name given is the name written, so
            nothing adds it. ``'file_exists'`` -- a file to create is
            already there; an upload never replaces a file.
            ``'no_room_to_write'`` -- the drive the file would be written
            to has less free than the file's size and the 500 MB a run's
            writes keep, judged as a run's write is; nothing was written.
        name: The name or path that was given.
    """

    # A missing live folder is an unplugged drive, which comes back; a path
    # that is missing or of the wrong kind is answered again unchanged, so a
    # polling client must not wait on it. A file already there is answered
    # again unchanged too: an upload never replaces one, so the caller gives
    # a new name. A full drive is the drive's state, met by a retry once
    # room is made.
    causes: ClassVar[dict[str, RefusalCause]] = {
        'outside_live_folder': RefusalCause.REQUEST,
        'inside_installation': RefusalCause.REQUEST,
        'capture_location_unusable': RefusalCause.STATE,
        'path_not_found': RefusalCause.REQUEST,
        'not_a_file': RefusalCause.REQUEST,
        'not_a_folder': RefusalCause.REQUEST,
        'wrong_extension': RefusalCause.REQUEST,
        'file_exists': RefusalCause.REQUEST,
        'no_room_to_write': RefusalCause.STATE,
    }
    titles: ClassVar[dict[str, str]] = {
        **dict.fromkeys(causes, 'Path Not Available'),
        'capture_location_unusable': 'Save Location Unusable',
        'no_room_to_write': 'Not Enough Disk Space',
    }

    def __init__(self, reason: str, name: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.name = name


class LiveFolderFileNotWrittenError(Fault, Exception):
    """A file put into the live folder could not be written.

    Raised by ``ScopeSession.put_live_folder_file``, chained from the
    ``OSError`` of the write, so the words name the file and the operating
    system's own reason -- a read-only or full disk, a denied permission.
    Nothing is left at the name.

    Attributes:
        name: The name under the live folder the file was to be written at.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'live_folder_file_not_written': None}
    words_for_person = True
    title = 'File Not Written'

    def __init__(self, name: str, cause: OSError):
        reason = system_words(cause)
        super().__init__(f'{name} was not written to the live folder ({reason}).')
        self.name = name


class Quiet(LumascopeError):  # noqa: N818 -- a kind of outcome, not an error
    """An outcome that is recorded and never shown: nothing failed and nothing was declined.

    Mixed into an exception that tells a caller something it may need to act
    on -- a script learning its handle is stale -- but that the person at the
    instrument has no reason to see. It is logged at INFO in its own words and
    never becomes a notification. Whether an outcome is quiet belongs to its
    type, never to the code that raises or catches it, so every client reads
    the same answer. A message on a quiet exception is written for the log.

    Every reason maps to its ``RefusalCause``, as a refusal's does, since a
    quiet outcome answers a caller's request too.
    """

    _needs_cause = True


class Notice(LumascopeError):  # noqa: N818 -- a kind of outcome, not an error
    """An outcome that tells the person something: nothing failed and nothing was declined.

    Mixed into an exception whose message is written for the person -- a
    capture saved without its position, a long operation starting, a move
    someone else stopped. Most are reported, never raised: nothing waits on
    them, so the reporter is the whole of their flight. One that ends a
    caller's request is raised, as a stopped move is, and reported where
    its flight stops. It is shown as a notice under ``title`` in its own
    words, and logged at NOTICE. Its kind belongs to its type, as a
    refusal's does, so every client that hears it reads the same answer.

    A notice that is raised maps its reason to whether the same request
    could succeed later, as a refusal's does; one that is only reported maps
    it to None.

    Every notice's type declares how much it matters, ``notice_level`` (a
    ``NoticeLevel``), one for the type or one per reason where its reasons
    differ: ``WARNING`` when its case can lose a run or its data, or leaves
    the scope unable to do what it is asked until the person acts;
    ``CAUTION`` when it may slow or degrade the work, or leaves something
    the person may want to change; ``NONE`` when it only reports what
    happened.
    """

    title: str
    notice_level: NoticeLevel
    _needs_cause = None
    _needs_level = True


class ExposureAtMaximumNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Auto-gain reached its exposure ceiling and its gain limit, and the
    scene was still too dark.

    The setting keeps the ceiling; the person can add light or raise either
    limit.
    """

    title = 'Exposure at the Maximum'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'exposure_at_maximum': None}

    def __init__(self, max_exposure_ms: float, max_gain_db: float):
        super().__init__(
            f'Auto-gain reached its {_figures(max_exposure_ms)} ms exposure ceiling and its '
            f'{_figures(max_gain_db)} dB gain limit, and the scene was still too dark. '
            "Please add light, or raise the channel's exposure ceiling or the auto-gain gain limit."
        )


class ExposureAtMinimumNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Auto-gain settled at or below the channel's usable exposure floor.

    The setting keeps the floor, since it cannot hold the raw value.
    """

    title = 'Exposure at the Minimum'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'exposure_at_minimum': None}

    def __init__(self, floor_ms: float):
        super().__init__(
            f'The scene is too bright: auto-exposure is at its {_figures(floor_ms)} ms '
            'minimum. Please reduce the light.'
        )


class AutoGainStillMovingNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """An image was taken while auto-gain was still adjusting, so its exposure may be wrong.

    Its record says so (``auto_gain_convergence`` ``not_settled``).
    """

    title = 'Auto-Gain Still Adjusting'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'auto_gain_still_moving': None}

    def __init__(self):
        super().__init__(
            'Auto-gain was still adjusting when this image was taken, so it may be too dark '
            'or too bright. Please wait for the live view to hold steady, then take it again.'
        )


class CapturePositionNotRecordedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A still was saved, without its well or position, because X or Y is unknown."""

    title = 'Position Not Recorded'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'position_not_recorded': None}

    def __init__(self):
        super().__init__(
            'The stage position is unknown, so this image was saved without a well '
            'or position. Please home the scope to record them.'
        )


class RecordingPositionNotRecordedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A frames recording started that cannot yet record where its frames are.

    An unknown axis is recorded from the moment it becomes known; with no
    labware or stage offset there is no plate frame to record X and Y in.

    Attributes:
        unknown_axes: The axes whose position is unknown at the start.
        has_plate: Whether a plate frame exists to record X and Y in.
    """

    title = CapturePositionNotRecordedNotice.title
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'position_not_recorded': None}
    same_fact_as = (CapturePositionNotRecordedNotice,)

    def __init__(self, *, unknown_axes: list[str], has_plate: bool):
        sentences = []
        if unknown_axes:
            sentences.append(
                f'The scope does not know its {", ".join(unknown_axes)} position, so '
                'frames record it only once it is known. Please home the scope to record it.'
            )
        if not has_plate:
            sentences.append(
                'No labware or stage offset is selected, so frames record no plate position.'
            )
        super().__init__(' '.join(sentences))
        self.unknown_axes = list(unknown_axes)
        self.has_plate = has_plate


class DuplicateCaptureFilenamesNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A loaded protocol has steps that would save to the same file name.

    The file still loads, so the steps can be renamed in the app; the run is
    refused at start until each step's file name is unique.
    """

    title = 'Duplicate Filenames in Protocol'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'duplicate_capture_filenames': None}

    def __init__(self, *, colliding_steps: int, shared_names: int):
        super().__init__(
            f'{colliding_steps} steps share {shared_names} capture filenames. Please '
            'rename them before running the protocol.'
        )


class ProtocolStepsInvalidNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A protocol holds a step the run will refuse, after a load or an edit.

    The load and the edit still succeed, so the step can be fixed in the
    app; the run is refused at start until every step is valid. The words
    are the validator's own lines, one per field.
    """

    title = 'Protocol Has Steps That Cannot Run'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'protocol_steps_invalid': None}

    def __init__(self, *, errors: list[str]):
        super().__init__(
            f'Please fix these {len(errors)} step field(s) before running the protocol:\n'
            + '\n'.join(errors)
        )


class ProtocolControlsNotOfferedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A loaded protocol turned on controls its channels do not offer, each now off.

    The protocol loads and runs with them off: False Color and Sum on
    transmitted light, auto-gain on luminescence. A Sum is off at one frame.
    An earlier release saved each of those cells for every channel, and
    could save a transmitted step with False Color on that nobody chose.
    The protocol reads as changed, so a save keeps it so. The raiser passes
    the facts; the words are the type's.

    Attributes:
        dropped: ``(where, channel, column)`` for each control turned off:
            the step's name or ``'Layer Settings'``, the channel, and the
            column (``'False_Color'``, ``'Auto_Gain'``, ``'Sum'``).
    """

    title = 'Protocol Controls Turned Off'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'protocol_controls_not_offered': None}

    def __init__(self, *, dropped: list[tuple[str, str, str]]):
        listed = '; '.join(
            f'{where}, {channel} {column.replace("_", " ")}' for where, channel, column in dropped
        )
        super().__init__(
            'This protocol turned on controls its channels do not offer, so each is off '
            f'and the run goes ahead without it: {listed}. Please save the protocol to keep it so.'
        )
        self.dropped = dropped


class SlowFileWritesNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A run spent long enough waiting on the save disk to say so at its end."""

    title = 'Very Slow File Writes'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'slow_file_writes': None}

    def __init__(self):
        super().__init__(
            'Very slow writes are occurring on the save disk. '
            'Please confirm your computer and storage are OK.'
        )


class RunBehindScheduleNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A run's scans outlasted its period, so it fell behind the schedule it set out on.

    Told once, at the run's end, however it ended. The raiser passes the
    facts; the words are the type's.

    Attributes:
        behind_schedule_s: How far behind the run had fallen, in seconds.
    """

    title = 'Run Fell Behind Schedule'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'run_behind_schedule': None}

    def __init__(self, *, behind_schedule_s: float, period_s: float):
        super().__init__(
            f'This run fell {short_duration(behind_schedule_s)} behind its schedule. That '
            f'happens when a scan takes longer than the interval ({duration_in_words(period_s)}). '
            'To keep to the schedule, please set a longer interval or image fewer steps.'
        )
        self.behind_schedule_s = behind_schedule_s


class RecordingSavedLateNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A recording kept every frame, and saving them finished long after it ended.

    Told once saving has finished, never during a recording: the notice is a
    pop-up, which would take the person's next tap, Stop included. The
    raiser passes the facts; the words are the type's.
    """

    title = 'Recording Saved Slowly'
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'recording_saved_late': None}

    def __init__(self, *, save_wait_s: float, as_frames: bool, protocol_run: bool):
        waited = (
            f'the run waited {save_wait_s:.0f} s at its end for its videos to finish saving'
            if protocol_run
            else f'saving finished {save_wait_s:.0f} s after the recording ended'
        )
        faster = (
            'record to MP4 or lower the maximum recording frame rate'
            if as_frames
            else 'lower the maximum recording frame rate'
        )
        super().__init__(f'Every frame was kept, but {waited}. To avoid the wait, please {faster}.')


class SingleScanNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A timed run will perform one scan, because of its period and duration."""

    title = 'Single Scan'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'single_scan': None}

    def __init__(self, *, period_s: float, duration_s: float):
        if period_s == 0:
            because = 'the interval is 0'
        else:
            # Shown as H:MM:SS, as a person reads a schedule.
            duration = datetime.timedelta(seconds=duration_s)
            period = datetime.timedelta(seconds=period_s)
            because = f'the duration ({duration}) is shorter than two intervals ({period} each)'
        super().__init__(f'This run performs a single scan because {because}.')


class HyperstacksSavingNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A run's hyperstacks are being built, which can take minutes."""

    title = 'Saving Hyperstacks'
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'hyperstacks_saving': None}

    def __init__(self):
        super().__init__(
            'Building hyperstacks from the run. This can take several minutes; '
            'a message will confirm completion.'
        )


class HyperstacksSavedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A run's hyperstacks were built: how many and where, or what was degraded.

    Attributes:
        reason: ``'hyperstacks_saved'`` -- every hyperstack was built as
            asked, or there was nothing to stack. ``'hyperstacks_degraded'``
            -- one or more hyperstacks were saved in a lesser form, which
            the words name.
    """

    title = 'Hyperstacks Saved'
    notice_levels: ClassVar[dict[str, NoticeLevel]] = {
        'hyperstacks_saved': NoticeLevel.NONE,
        'hyperstacks_degraded': NoticeLevel.CAUTION,
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(notice_levels)

    def __init__(self, result: dict):
        degraded = bool(result.get('degraded'))
        if degraded:
            message = result['message']
        elif result['nothing_to_combine']:
            # Said of the folder alone: a run stopped after its first scan
            # leaves the same folder as a run of one scan.
            message = (
                f'Nothing to stack: no place in {result["output_folder"]} has more than one '
                f'image; its images are saved.{result["accounting_note"]}'
            )
        else:
            message = (
                f'{len(result["artifact_paths"])} hyperstack(s) saved to {result["output_folder"]}.'
                f'{result["accounting_note"]}'
            )
        super().__init__(message)
        self.reason = 'hyperstacks_degraded' if degraded else 'hyperstacks_saved'


class NoHardwareDetectedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Nothing came up at bring-up: no LED board, no motor board, no camera.

    One notice for the whole scope, in place of one per part: the person
    with no instrument attached needs to be told once, not three times.

    Attributes:
        reason: ``'no_hardware'`` -- nothing was found on USB.
            ``'no_hardware_driver_unavailable'`` -- nothing was found, and a
            driver this scope could be using did not load on this
            installation.
    """

    title = 'No Microscope Connected'
    notice_level = NoticeLevel.WARNING

    _CONNECT: ClassVar[dict[str, str]] = {
        'no_hardware': '',
        'no_hardware_driver_unavailable': (
            ' The Lumascope Classic driver did not load. {declined} If this is not a '
            'Lumascope Classic, please power on the scope and reconnect the USB cable, then '
            'restart LumaViewPro.'
        ),
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_CONNECT)

    def __init__(self, *, declined_words: str | None):
        """*declined_words* is why the driver this scope could be using did not
        load (``DeclinedDriver.person_words``), or None when none was declined."""
        reason = 'no_hardware' if declined_words is None else 'no_hardware_driver_unavailable'
        super().__init__(
            f'No microscope connected.{self._CONNECT[reason].format(declined=declined_words)}'
        )
        self.reason = reason


class LowSystemResourcesNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """This PC may slow LumaViewPro: its memory, save drive, CPU or GPU was past a limit as the startup motion ended.

    Told once a session, by the session's startup reading
    (``ScopeSession.host_reading``), when available memory, free space on
    the drive LumaViewPro saves to, or another program's share of the CPU
    is past its line, or when LumaViewPro draws on the integrated GPU of a
    PC Windows types as hybrid, beside its discrete one. A PC like that looks to the
    person like a LumaViewPro defect: slow, freezing, a camera that seems
    to drop, a live view slower than the camera. The message says each
    thing past its line in a line of its own, memory, the save drive,
    other programs, then the GPU, each with what to do where the person can
    act, and that the save folder's free space could not be read when it
    could not.

    Attributes:
        reading: The whole reading (``HostReading``).
        ram_low: Available memory is under its line.
        disk_low: Free space on the save drive is under its line; False
            when the save folder could not be read.
        busy: Each other program over the CPU line (``ProgramCpu``),
            largest share first.
        preferred_gpu: The discrete GPU of a hybrid PC, the one Windows'
            Graphics setting names High performance, when LumaViewPro is
            drawing on its integrated one (``GpuAdapter``); None otherwise.
    """

    title = 'This PC May Slow LumaViewPro'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'low_system_resources': None}

    def __init__(
        self,
        reading: 'HostReading',
        *,
        ram_low: bool,
        disk_low: bool,
        busy: 'tuple[ProgramCpu, ...]',
        preferred_gpu: 'GpuAdapter | None',
    ):
        lines = []
        if ram_low:
            lines.append(
                f'Only {_gb(reading.ram_available_bytes)} of memory is free, so LumaViewPro may '
                'run slowly or drop frames. Please try closing other programs. If you keep seeing '
                'this message, this PC may need more memory (RAM).'
            )
        if disk_low:
            lines.append(
                f'Only {_gb(reading.disk_free_bytes)} is free on the save drive, so long runs '
                'and recordings may not fit. Please free space or switch to a different drive '
                'before a long run.'
            )
        for program in busy:
            lines.append(
                f'{program.name} is using {program.cpu_pct:.0f}% of the CPU, so LumaViewPro may '
                'run slowly. If you can, please close it, or wait until it finishes.'
            )
        if preferred_gpu is not None:
            # The judge names a preferred GPU only for a reading with a window drawing.
            lines.append(
                f'LumaViewPro is drawing on the {reading.drawing_gpu.renderer}, not the '
                f'{preferred_gpu.description}, so the live view may be slow. To change that, '
                'please open Windows Settings > System > Display > Graphics, set LumaViewPro (or, '
                'from source, its Python) to High performance, then restart it.'
            )
        if reading.disk_free_bytes is None:
            lines.append(
                f'The free space on {reading.live_folder} could not be read. Please check '
                'that the drive is connected.'
            )
        super().__init__('\n'.join(lines))
        self.reading = reading
        self.ram_low = ram_low
        self.disk_low = disk_low
        self.busy = busy
        self.preferred_gpu = preferred_gpu


class WindowsUpdateNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Windows can stop a run on this PC: a restart is waiting to finish updates.

    Told on Windows when a session's startup motion ends, once a session,
    and when a full protocol run starts, as an answer to its start. A
    restart for an update stops the run, and Windows offers a program no
    way to hold it off, so the words say what the person can do. That the
    PC can reach an update source is logged with every read, never told: a
    notice at every start of every online PC is a dialog nobody reads.
    """

    title = 'Windows Can Stop a Run'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'windows_update_can_stop_a_run': None}

    def __init__(self):
        super().__init__(
            'Windows is waiting to restart this PC to finish updates, and may restart it '
            'during a run. Please restart the PC before a long run. See "Setting up Windows for a '
            'time-lapse" in the user manual.'
        )


class CameraStopStalledNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The camera took far longer to stop streaming than any exposure explains.

    Told once a session, by the imaging API's stream check, the first time
    the session's longest stop of the camera outlasts its maximum exposure
    by the check's margin, and kept on
    ``Status.slow_camera_stop`` for a client that was not listening. The
    change that stopped the camera completed; every frame-size, binning or
    pixel-format change stops it again, and on a camera that stalls once each
    may take as long. The words name no cause: the driver measured only how
    long the stop took.

    Attributes:
        stop: The stop told (``SlowCameraStop``): how long it took, and
            whether the camera is reset when LumaViewPro connects to it,
            which decides what the words say clears it.
    """

    title = 'Camera Slow to Stop'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_stop_stalled': None}

    def __init__(self, stop: 'SlowCameraStop'):
        clears = (
            'Restarting LumaViewPro resets the camera, which usually clears it for a while.'
            if stop.resets_at_connect
            else 'Turning the scope off and on again may clear it.'
        )
        super().__init__(
            f'The camera took {stop.stop_s:.0f} s to stop streaming. If it happens again, '
            'each change of frame size, binning or pixel format may take as long. ' + clears
        )
        self.stop = stop


class SimulatorTierFallbackNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A simulated scope runs the fast tier where its settings chose another.

    The firmware and realistic tiers run the boards' firmware in a
    MicroPython process, and this computer has no runtime for it. Told once,
    at the session's create, and kept on ``Status.simulator_tier`` for a
    client that was not listening; the setting is left as chosen.

    Attributes:
        declared: The tier the settings chose.
        missing: Why the runtime is not there, as the runtime check says it.
    """

    title = 'Simulator on the Fast Tier'
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'simulator_tier_fallback': None}

    def __init__(self, declared: str, missing: str):
        super().__init__(
            f'The simulator runs the fast tier, not {declared}: this computer has no '
            f'MicroPython runtime for the firmware ({missing}). Moves and homes end at once, '
            'except on a Classic scope.'
        )
        self.declared = declared
        self.missing = missing


def _figures(number: float) -> str:
    """A number as a sentence states it: in figures, thousands grouped.

    ``:g`` turns to an exponent from a million on, and the longest wait a
    caller may pass is 2,592,000 s.
    """
    return f'{number:,.15g}'


def _gb(size_bytes: int) -> str:
    """A size in binary gigabytes, labeled GB as Windows shows it."""
    return f'{size_bytes / 2**30:.1f} GB'


class CellCountScaleDroppedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A saved cell-count method's scale was dropped: the count now reads each image's own.

    Every method file saved before the count did so carries the old default
    of 1.0 pixels per um, which described no image, so the load drops it
    and the count measures each image at its own scale. A person who meant 1.0 types it again.
    """

    title = 'Cell-Count Scale Dropped'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'cell_count_scale_dropped': None}

    def __init__(self, path):
        super().__init__(
            f'The method in {path} had the old fixed scale of 1.0 pixels per micron, '
            'which is no longer used. Each image is counted at its own scale, or in '
            'pixels when it has none; to use another, please set one and save the method.'
        )


class ScopeModelDeferredNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A scope model saved that is not the one running.

    The scope takes its model from the selection, so the selection applies
    when it is next brought up and changes nothing yet.
    """

    title = 'Scope Model Applies at Next Start'
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'scope_model_deferred': None}

    def __init__(self, model: str):
        super().__init__(
            f'{model} is saved as the configured model and applies the next time LumaViewPro starts.'
        )
        self.model = model


class BinningSubstitutedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The saved binning is one this camera does not offer; bring-up ran at the camera's.

    The camera's binning is stored in the saved value's place: the binning
    is half of the frame's geometry, and the store holds the pair the
    camera delivered.
    """

    title = 'Saved Binning Not Supported'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'binning_substituted': None}

    def __init__(self, saved: int, used: int):
        super().__init__(
            f'The saved {saved}x{saved} binning is not supported by this camera; it '
            f'runs at {used}x{used}, which is now the saved binning.'
        )


class CameraConfigNotAppliedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The camera came up without some of its connect-time configuration.

    Each step of the configuration is tried whatever an earlier one did, so
    the camera runs with the rest applied; the ones it did not take are
    named, the image orientation among them when it is one.

    Attributes:
        not_applied: The configuration steps the camera did not take, by name.
    """

    title = 'Camera Configuration Incomplete'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_config_not_applied': None}

    def __init__(self, not_applied: tuple[str, ...]):
        self.not_applied = tuple(not_applied)
        super().__init__(
            f'The camera came up without {", ".join(self.not_applied)}; the rest of its '
            f'configuration was applied. Please reconnect the camera, then restart LumaViewPro.'
        )


class FrameRefittedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The saved frame is not one this scope delivers; bring-up ran the frame the API gives.

    That frame is the saved one floored to the camera's alignment, raised to
    its minimum and capped at the scope's maximum, as a binning change
    derives one. It is stored in the saved frame's place, as the
    substituted binning is, so the next bring-up has nothing to refit.
    """

    title = 'Saved Frame Refitted'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'frame_refitted': None}

    def __init__(self, saved: tuple[int, int], used: tuple[int, int], binning_size: int):
        super().__init__(
            f'The {saved[0]}x{saved[1]} frame at {binning_size}x{binning_size} binning is not '
            f'one this scope delivers; it runs at {used[0]}x{used[1]}, which is now the saved '
            'frame.'
        )


class CameraFeatureAbsentNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A camera feature saved on that this camera does not have; it is now saved off.

    A camera without high conversion gain or line-noise reduction is at its
    standard setting, which is known, so that setting is stored in the saved
    value's place, as a substituted binning is.

    Attributes:
        feature: The feature, in words (``'high conversion gain'``).
    """

    title = 'Saved Camera Feature Not Available'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_feature_absent': None}

    def __init__(self, feature: str):
        self.feature = feature
        super().__init__(
            f'The saved settings turn on {feature}, which this camera does not have; it '
            'runs without it, which is now the saved setting.'
        )


class FanAbsentNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A fan setting saved for a fan this unit does not have; it is now cleared.

    A fan not fitted is driven by nothing, so the saved choice is replaced
    by none, as a camera feature the camera lacks is saved off.

    Attributes:
        fan: The fan, in words (``'PWM fan'``).
    """

    title = 'Saved Fan Setting Not Available'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'fan_absent': None}

    def __init__(self, fan: str):
        self.fan = fan
        super().__init__(
            f'The saved settings set the {fan}, which this microscope does not have; '
            'the setting is now cleared.'
        )


class FanOffNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The on/off fan was turned off at start-up, as the saved settings say.

    Told once a start, so a person who turned it off in an earlier session
    learns it is off; the fan cools the electronics.
    """

    title = 'Fan Off'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'fan_off': None}

    def __init__(self):
        super().__init__(
            "The microscope's on/off fan is off, as it was saved. Please set it to high or "
            'low to cool the electronics.'
        )


class ChannelBlockSupersededNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The motor board carries the old Layers block, which is no longer read.

    The unit's channels and filterset are its model's. A board's own channels
    are its ``Channels`` block, beside its ``Filterset``.
    """

    title = 'Board Channel Block Not Read'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'channel_block_superseded': None}

    def __init__(self, model: str | None):
        source = f"the {model} model's" if model else "its model's"
        super().__init__(
            "This unit's motor board describes its channels in an old format, so the scope "
            f'uses {source} channels and filterset.'
        )


class ChannelBlockUnusableNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The motor board's Channels block cannot be used, so the scope has no channels.

    The block describes one filter assembly, so a block that contradicts
    itself is not read in part: no row can be trusted over another.
    """

    title = 'Board Channel Block Unusable'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'channel_block_unusable': None}

    def __init__(self, why: str):
        super().__init__(
            f"This unit's motor board describes its channels in a block LumaViewPro cannot use "
            f"({why}), so the scope has no channels. Please correct the board's motorconfig.json."
        )


class ChannelRowsSkippedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Rows of the motor board's Channels block that could not be read; the rest are the scope's.

    One notice names every skipped row, as one load's replaced settings are
    one notice.

    Attributes:
        skipped: Each skipped row's key and why it was not read.
    """

    title = 'Board Channels Not Read'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'channel_rows_skipped': None}

    def __init__(self, skipped: dict[str, str]):
        self.skipped = dict(skipped)
        rows = '; '.join(f'{key}: {why}' for key, why in self.skipped.items())
        super().__init__(
            "This unit's motor board names channels LumaViewPro cannot read, so the scope "
            f'runs without them: {rows}.'
        )


class StoredSettingReplacedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Saved settings that could not be used as saved, each replaced at load.

    A value no write could store takes the shipped value; a key the file
    holds twice keeps its last value; an old channel block beside its stock
    key's is dropped, to None. One notice names every value one load
    replaced: the notification center shows one notice of a kind at a time,
    so a notice per value showed the first and hid the rest. Each value is
    replaced for its key alone, in the settings the app runs on and so in
    the file at its next save.

    Attributes:
        replacements: ``(path, saved, used)`` for each replaced setting: its
            dotted path, the value the settings file held, and the value now
            in its place.
    """

    title = 'Saved Settings Replaced'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'stored_setting_replaced': None}

    def __init__(self, replacements: list[tuple[str, object, object]]):
        listed = '; '.join(f'{path} {saved!r} -> {used!r}' for path, saved, used in replacements)
        super().__init__(
            f'These saved settings could not be used as saved, so each now holds the value '
            f'after its arrow: {listed}.'
        )
        self.replacements = replacements


class _SettingWords(NamedTuple):
    """A setting as a person reads it: its name, and the unit after its value."""

    name: str
    unit: str


# Every setting a clamp can name, by its key, in the words a person reads.
_CLAMPED_SETTING_WORDS = {
    'gain_db': _SettingWords('gain', 'dB'),
    'exposure_ms': _SettingWords('exposure', 'ms'),
    'black_level': _SettingWords('black level', ''),
    'frame_width': _SettingWords('frame width', 'px'),
    'frame_height': _SettingWords('frame height', 'px'),
    'frames_summed': _SettingWords('frames summed', ''),
    'illumination_ma': _SettingWords('LED current', 'mA'),
    'stim_illumination_ma': _SettingWords('stimulation LED current', 'mA'),
}


def _clamps_in_words(
    clamped: list[tuple[str, str, float, float]], identity: 'ChannelIdentity', *, became: str
) -> list[str]:
    """Each clamped value as a person reads it: ``'405 nm Excitation: gain 60 dB was set to 48 dB'``.

    A channel of ``identity`` is named by its drawer's title. Anything else a
    value was written to (the camera, an LED address, a run's step) is named as
    it is given: a step's words carry its channel's key, which is what the
    step list shows. ``became`` joins the value asked for to the one in effect.
    """
    # Deferred: channel_record imports this module.
    from _lumascope.modules.channel_record import channel_title

    def value_words(value: float, unit: str) -> str:
        number = int(value) if float(value).is_integer() else value
        return f'{number} {unit}'.rstrip()

    said = []
    for where, setting, asked, applied in clamped:
        record = identity.find(where)
        place = channel_title(record) if record is not None else where[:1].upper() + where[1:]
        name, unit = _CLAMPED_SETTING_WORDS[setting]
        said.append(
            f'{place}: {name} {value_words(asked, unit)} {became} {value_words(applied, unit)}'
        )
    return said


class ChannelSettingClampedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Saved channel gains, exposures or currents outside this scope's range; each runs at the limit.

    The saved value is the person's intent and is kept: a camera or an LED
    board that can reach it applies it again. One notice names every clamped channel value
    one bring-up found, as ``StoredSettingReplacedNotice`` names every
    replaced one, since the notification center shows one notice of a kind
    at a time.

    Attributes:
        clamped: ``(channel, setting, stored, applied)`` for each clamped value:
            the channel, ``'gain_db'``, ``'exposure_ms'`` or
            ``'illumination_ma'``, the saved value and the limit it runs at,
            the camera's or the LED board's. The words name each channel by
            its title on the attached scope (``identity``).
    """

    title = "Saved Channel Settings Outside This Scope's Range"
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'channel_setting_clamped': None}

    def __init__(self, clamped: list[tuple[str, str, float, float]], identity: 'ChannelIdentity'):
        listed = '; '.join(_clamps_in_words(clamped, identity, became='runs at'))
        super().__init__(
            'This scope cannot reach these saved channel settings, so each runs at its '
            f'limit: {listed}.'
        )
        self.clamped = clamped


class ValueClampedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Values written past the attached hardware's limit; each was set at the limit.

    Reported once per call by the writer that held the values to the limit,
    every value of the call in one notice, so the person, and a client on
    the event stream, learn that what runs is not what was asked. The value
    set is what the writer answers and what it stores. Never reported for a
    value the writer was not handed: a stored value applied at bring-up is
    ``ChannelSettingClampedNotice``'s.

    Attributes:
        clamped: ``(where, setting, asked, applied)`` for each value: what
            was written to (``'camera'``, a channel, or a run's step), the
            setting, the value asked for and the limit it was set at. Every
            value is here; the words name the first five and count the rest,
            each channel by its title on the attached scope (``identity``).
    """

    title = 'Set at the Hardware Limit'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'value_clamped': None}

    def __init__(self, clamped: list[tuple[str, str, float, float]], identity: 'ChannelIdentity'):
        # Deferred: common_utils imports this module. A run's list grows
        # with its protocol, so the words name the first few.
        from _lumascope.modules.common_utils import first_few

        listed = first_few(_clamps_in_words(clamped, identity, became='was set to'), separator='; ')
        super().__init__(
            f'These values are past what this scope can do, so each was set at its limit: {listed}.'
        )
        self.clamped = clamped


class SettingsNotSavedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The session's accepted settings writes are kept in memory, not saved: the user's file could not be used.

    Told once a session, at the first save the session withholds: the app
    is running on the shipped template because the user's file could not be
    used, and that file is left as it is until they decide. The write itself
    was accepted and is in effect, so nothing was refused, but a person who
    expects it at the next start must hear that it will not be there. A save
    withheld because no microscope came up is logged, not told: the person
    has already been told no microscope is connected.

    Attributes:
        file: The file the writes would have been saved to.
    """

    title = 'Settings Not Saved'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {'settings_provisional': None}

    def __init__(self, file: str):
        super().__init__(
            f'{file} could not be used, so LumaViewPro is running on its default settings. '
            'Changes last for this session only.'
        )
        self.file = file


class KeepAwakeNotHeldNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """This computer may go to sleep while LumaViewPro is open.

    A session is open -- whatever it is doing, a run, a recording, or nothing
    between runs -- and the operating system's request to stay awake could
    not be taken, or a hold it granted ended. LumaViewPro goes on: a
    computer that might sleep is told, never turned into a session that
    cannot start. Told at most once per session and reason.

    Attributes:
        reason: ``'keep_awake_unsupported'`` -- this computer has no way to
            take the request to stay awake (a platform LumaViewPro does not
            support it on, a Linux without ``systemd-inhibit``);
            ``'keep_awake_refused'`` -- the operating system declined the
            request to stay awake, or a hold it had granted ended by itself.
        detail: The operating system's own words.
    """

    title = 'Computer May Sleep'
    notice_level = NoticeLevel.WARNING
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'keep_awake_unsupported': None,
        'keep_awake_refused': None,
    }

    def __init__(self, reason: str, detail: str):
        super().__init__(
            f'LumaViewPro cannot keep this computer awake ({detail}): please set its screen '
            'and sleep times to Never before a long run or recording.'
        )
        self.reason = reason
        self.detail = detail


class ProtocolError(_Umbrella, Exception):
    """A protocol's file, steps or run.

    Its children's words are written for the person unless a child says
    otherwise.
    """

    words_for_person = True


class ProtocolNotLoadedError(Fault, ProtocolError):
    """A protocol file could not be read.

    Raised by ``ScopeSession.load_protocol``, chained from the ``OSError`` of the
    read, so the words name the file and the operating system's own reason
    -- a missing file, a denied permission, a drive that went away. A file
    that was read but is not a protocol LumaViewPro can take is
    ``ProtocolFormatError`` instead.

    Attributes:
        file: The path that could not be read.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'protocol_not_loaded': None}

    title = 'Protocol Not Loaded'

    def __init__(self, file, cause: OSError):
        reason = system_words(cause)
        super().__init__(f'The protocol at {file} could not be read ({reason}).')
        self.file = file


class ProtocolNotSavedError(Fault, ProtocolError):
    """A protocol could not be written to its file.

    Raised by ``ScopeSession.save_protocol``, chained from the ``OSError`` of the write,
    so the words name the file and the operating system's own reason -- a
    missing or read-only folder, a full disk, a file another program holds --
    rather than guessing one. The write goes to a file beside the target
    first, so a file already there is unchanged.

    Attributes:
        file: The path the protocol was to be written to.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'protocol_not_saved': None}

    title = 'Protocol Not Saved'

    def __init__(self, file, cause: OSError):
        reason = system_words(cause)
        super().__init__(
            f'The protocol was not saved to {file} ({reason}). A file already there is unchanged. '
            'Please check the folder and its free space, or save to another folder.'
        )
        self.file = file


class FocusNotWrittenError(Refusal, ProtocolError):
    """The focus a scan found was not written, because the protocol's steps changed under it.

    Reported when an autofocus scan of a protocol's steps ends and the
    protocol it writes its focus into no longer has the steps the scan
    focused: a different number of them, or a step at a different position,
    channel or objective. Each focused Z belongs to the
    step it was found at, so writing it into a different step would give that
    step a focus nobody measured. The protocol is left unchanged; scanning
    again focuses the steps it has now.

    Attributes:
        reason: ``'focus_not_written'``.
        difference: What no longer matches, in the words the person reads.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'focus_not_written': RefusalCause.STATE}
    title = 'Focus Not Written'

    def __init__(self, difference: str):
        super().__init__(
            f'The focus found by the scan was not saved: {difference} since the scan '
            'started. The protocol is unchanged; please run the scan again to focus its steps.'
        )
        self.difference = difference


class ConfigError(_Umbrella, Exception):
    """The application's configuration or settings.

    Its children's words are written for the person unless a child says
    otherwise.
    """

    words_for_person = True


class ConfigurationDefectError(Fault, ConfigError):
    """The program, the installation or the scope's composition broke a configuration contract.

    Not the request's and not the scope's state: no caller can change what it
    sent to make it succeed, so it is a fault, never a refusal. Raised where
    a value every door has already judged arrives unjudged, where a scope is
    used before it is composed, or where the installation lacks what the
    release ships. Its words are a developer's, kept in the log, except where
    the reason's are written for the person.

    Attributes:
        reason: ``'settings_not_prepared'`` -- a capture configuration names
            an output format this build does not write, so the stored image
            output format was never judged by the settings' preparation.
            ``'composite_thresholds_missing'`` -- a composite was asked for
            without a brightness threshold for every fluorescence channel it
            blends. ``'composite_threshold_out_of_range'`` -- a composite's
            brightness threshold is not a number from 0 to 100 percent.
            ``'capture_config_inconsistent'`` -- a capture configuration's
            capture depth and save encoding do not match its image mode.
            ``'tail_id_mode_unknown'`` -- a file name was asked for with a
            tail id mode the namer does not implement.
            ``'labware_not_given'`` -- an image's record was written with no
            labware to state. ``'channels_unresolved'`` -- this scope's channels
            could not be resolved from its model, so no channel can be acted
            on. ``'scope_not_composed'`` -- a scope that no session has
            bound was used for work that reads or saves settings, or a
            session that was not brought up was asked for the protocol the
            person has open.
            ``'zstack_reference_unchecked'`` -- a Z-stack's position
            reference is none of top, center and bottom.
            ``'route_shadowed'`` -- a Session member has the name of one of
            the REST server's own routes, so a client could not reach it.
            ``'wire_switch_unknown'`` -- a member is served over REST by a
            ``rest_api`` key the REST server does not read, so it could
            never be turned on.
            ``'record_schemas_differ'`` -- a record is described one way as
            an argument and another as an answer, so its one published
            schema would describe what the server does not do.
    """

    titles: ClassVar[dict[str, str]] = {
        'settings_not_prepared': 'Configuration Fault',
        'composite_thresholds_missing': 'Configuration Fault',
        'composite_threshold_out_of_range': 'Configuration Fault',
        'capture_config_inconsistent': 'Configuration Fault',
        'tail_id_mode_unknown': 'Configuration Fault',
        'labware_not_given': 'Configuration Fault',
        'channels_unresolved': 'Scope Model Not Known',
        'scope_not_composed': 'Configuration Fault',
        'zstack_reference_unchecked': 'Configuration Fault',
        'route_shadowed': 'Configuration Fault',
        'wire_switch_unknown': 'Configuration Fault',
        'record_schemas_differ': 'Configuration Fault',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)
    _FOR_PERSON: ClassVar[frozenset[str]] = frozenset({'channels_unresolved'})

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason

    @property
    def words_for_person(self) -> bool:
        return self.reason in self._FOR_PERSON


class InstallationFileError(Fault, Exception):
    """A file the installation ships is missing, unreadable, or not the shape its reader needs.

    The installation is at fault, not the user's settings, so this is
    deliberately not a ``ConfigError``: a host that answers a ``ConfigError``
    by falling back to the shipped settings template would replace good
    settings and still fail on the same file. The reader raises it and logs
    nothing; whoever catches it logs it once.

    The words advise the step that fixes the file where it is. An installed
    build keeps its data in Documents, where the installer writes nothing
    and each launch puts back a shipped file that is missing, so a file
    there is mended, or removed for the launch to put the shipped copy
    back; mending comes first, since the file can hold the user's own
    edits. Any other file, the build's own or a run that is not installed,
    is reinstalled or restored.

    Attributes:
        file_path: The file that could not be used.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'installation_file_unusable': None}

    words_for_person = True
    title = 'Installation File Unusable'

    def __init__(self, file_path, problem: str):
        # Deferred: path_utils imports this module.
        from _lumascope.modules.path_utils import installed_data_root

        file_path = pathlib.Path(file_path)
        installed = installed_data_root()
        if installed is not None and file_path.is_relative_to(installed / 'data'):
            advice = (
                'please fix the file, or remove it and start LumaViewPro again to put back '
                'the shipped copy'
            )
        else:
            advice = 'please reinstall LumaViewPro or restore the file'
        super().__init__(f'{file_path.name} in {file_path.parent} {problem}; {advice}')
        self.file_path = file_path


@api_fields('pid', 'command')
@dataclass(frozen=True)
class HoldingProcess:
    """Another program on this computer holding the installation's instance lock.

    Attributes:
        pid: Its process id.
        command: Its command line, its words joined by spaces; its program's
            name when the command line cannot be read.
    """

    pid: int
    command: str

    def __str__(self) -> str:
        return f'process {self.pid}, {self.command}'


@api_fields('held_by')
class ScopeInUseError(Refusal, Exception):
    """A real scope was asked for while another is driving the microscope.

    Raised by a real scope's construction, before any of its hardware is
    opened, when another process holds the installation's instance lock --
    a LumaViewPro, a REST server or a script -- or another real scope in
    this process holds it: a process drives one real scope. Nothing was
    opened: the whole scope is refused.

    Attributes:
        reason: ``'scope_in_use'``.
        held_by: The other process holding the lock, named in the message
            too; None when it is this process's other real scope, or when no
            process could be found holding it.
    """

    held_by: HoldingProcess | None

    causes: ClassVar[dict[str, RefusalCause | None]] = {'scope_in_use': RefusalCause.STATE}
    title = 'Microscope in Use'

    def __init__(self, held_by: HoldingProcess | None = None):
        driving = 'is driving it on this computer'
        if held_by is not None:
            driving += f': {held_by}'
        super().__init__(
            'The microscope was not opened, because another LumaViewPro, REST server '
            f'or script {driving}. Please close that one and try again.'
        )
        self.held_by = held_by


_LOGGING_CONFIGURATIONS = {
    'declined': 'with no log files',
    'lumascope': "with its log files on LumaViewPro's own loggers",
    'root': 'by a LumaViewPro program, its log files on the root logger',
}


class LoggingConfigurationRefusedError(Refusal, Exception):
    """LumaViewPro's logging was not configured as asked: it is already configured another way.

    Raised by ``configure_logging`` when the process's logging is already
    configured otherwise: a decline after the log files opened, the files
    after a decline, or either in a process a LumaViewPro program owns. A
    process's logging is configured once and never changed, so nothing was
    changed: files already open stay open and keep being written, and a
    process that declined them opens none. Asking for what the process
    already has is no refusal.

    Attributes:
        reason: ``'logging_configured_otherwise'``.
        has: How this process's logging is configured: ``'declined'``,
            ``'lumascope'`` or ``'root'``.
        asked: What the refused call asked for, in the same words.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'logging_configured_otherwise': RefusalCause.RESTART
    }
    title = 'Logging Already Configured'

    def __init__(self, *, has: str, asked: str):
        self.has = has
        self.asked = asked
        super().__init__(
            f"LumaViewPro's logging was not configured {_LOGGING_CONFIGURATIONS[asked]}: "
            f"this process's logging is already configured {_LOGGING_CONFIGURATIONS[has]}, "
            "and that is unchanged. A process's logging is configured once; to choose, call "
            'configure_logging before the first session call.'
        )


class BringUpError(_Umbrella, Exception):
    """A part of the scope did not come up as it should have; the rest of the scope runs.

    Reported, never raised: bring-up goes on without the part, and the
    person is told once what is missing and what to do about it. The record
    of the bring-up (``ScopeSession.bring_up_record``) keeps the fact for a
    client that asks later. The subject its children share, each a fault
    naming what did not come up; never built itself.

    Attributes:
        reason: The machine-readable code a client branches on, the child's.
    """

    words_for_person = True

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


class CameraNotAvailableError(Fault, BringUpError):
    """The camera did not come up; the heading and the advice follow the cause.

    Attributes:
        reason: ``'port_in_use'`` -- the part was found and its port could
            not be opened, most often because another program holds it.
            ``'not_detected'`` -- no driver found the part on USB.
            ``'camera_driver_unavailable'`` -- no camera was found, and a
            camera driver this scope could be using did not load on this
            installation.
            ``'camera_firmware_missing'`` -- the firmware file a Classic's
            driver uploads to the camera is not installed.
            ``'camera_driver_unusable'`` -- Windows has a Classic on no
            driver, on a package not LumaViewPro's, or on LumaViewPro's
            and did not start it (a problem code).
            ``'camera_running_lumaview_firmware'`` -- a Classic is still
            running the firmware LumaView loaded into it, until it is
            power-cycled.
            ``'camera_not_initialized'`` -- the camera was found and could not
            be opened, one another application holds included, or did not come
            up for any other hardware cause before its open.
            ``'camera_setup_failed'`` -- the camera was found and opened, and
            setting it up failed; no cable or other program explains that.
            ``'camera_bring_up_failed'`` -- LumaViewPro's own code failed while
            bringing the camera up; nothing says the camera is at fault.
        remedy: Repair (``'repair_camera_driver'``) for a
            ``'camera_driver_unusable'`` camera the Session can repair: an
            installed Windows build carrying the Classic driver package; None
            otherwise.
    """

    _WORDS: ClassVar[dict[str, tuple[str, str]]] = {
        'port_in_use': (
            'Port in Use',
            'Camera port is in use by another program. Please close the other program and restart '
            'LumaViewPro.',
        ),
        'not_detected': (
            'Not Found',
            "Camera not found. Please check the camera's cable and power, then restart "
            'LumaViewPro.',
        ),
        'camera_driver_unavailable': (
            'Not Found on USB',
            'Camera not found, and the Lumascope Classic driver did not load. {detail} '
            'If this is not a Lumascope Classic, please check the USB cable and power, then '
            'restart LumaViewPro.',
        ),
        'camera_firmware_missing': (
            CameraFirmwareMissingError.title,
            "The camera's firmware file is missing from this installation. Please reinstall "
            'LumaViewPro.',
        ),
        'camera_driver_unusable': (
            'Camera Driver Not Usable',
            '{detail}.',
        ),
        'camera_running_lumaview_firmware': (
            CameraRunningLumaViewFirmwareError.title,
            CameraRunningLumaViewFirmwareError.person_words,
        ),
        'camera_not_initialized': (
            'Camera Not Opened',
            'The camera was found but could not be opened. Please close any other program using '
            'it, then restart LumaViewPro; if it happens again, unplug the camera and plug '
            'it back in.',
        ),
        'camera_setup_failed': (
            CameraSetupFailedError.title,
            'The camera was found and opened, but setting it up failed. Please restart '
            'LumaViewPro, and send a support report if it happens again.',
        ),
        'camera_bring_up_failed': (
            'Camera Not Brought Up',
            f'The camera was not brought up. {INTERNAL_FAULT_SENTENCE} '
            'Restart LumaViewPro to try again.',
        ),
    }
    titles: ClassVar[dict[str, str]] = {reason: title for reason, (title, _) in _WORDS.items()}
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WORDS)
    same_fact_as = (
        CameraFirmwareMissingError,
        CameraRunningLumaViewFirmwareError,
        CameraSetupFailedError,
    )

    # What 'camera_driver_unusable' tells the person to do, by whether the
    # driver can be installed from here.
    _UNUSABLE_ANSWER: ClassVar[dict[bool, str]] = {
        True: (
            ' LumaViewPro can install its driver: Windows asks an administrator to approve it, then '
            'whether to install software from Etaluma. Then please restart LumaViewPro.'
        ),
        False: (
            ' LumaViewPro installs the Lumascope Classic driver only from a complete installation: '
            'please install LumaViewPro with its installer (again, if it is installed), then '
            'restart LumaViewPro.'
        ),
    }

    def __init__(self, reason: str, *, repairable: bool = False, detail: str | None = None):
        """Build the notice for ``reason``.

        Args:
            reason: One of the class's reasons.
            repairable: Offer Repair (``repair()``) as the answer; only for
                ``'camera_driver_unusable'``.
            detail: What the cause found, as a person reads it, for the
                reasons whose words carry it and only for them: for
                ``'camera_driver_unavailable'`` why the driver did not load
                (``DeclinedDriver.person_words``), for
                ``'camera_driver_unusable'`` each device and its driver
                (``CameraUsbDriverUnusableError.refused_words``).
        """
        self.reason = reason
        if repairable and reason != 'camera_driver_unusable':
            raise TypeError(f'Repair answers camera_driver_unusable, not {reason!r}')
        _, message = self._WORDS[reason]
        if (detail is None) == ('{detail}' in message):
            raise TypeError(f'{reason!r} is built {"with" if detail is None else "without"} detail')
        message = message.format(detail=detail)
        if reason == 'camera_driver_unusable':
            message += self._UNUSABLE_ANSWER[repairable]
        super().__init__(message, reason)
        self.remedy = self.repair() if repairable else None

    @staticmethod
    def repair() -> Remedy:
        """The offer of Repair, on 'camera_driver_unusable' where the Session can take it.

        An installed Windows build that carries the Classic driver package
        (``fx2_driver_step.repair_refusal``). Built when it is offered, not
        when this module loads: a ``Remedy`` is judged as it is built, and
        the judge's refusal is defined in this module.
        """
        return Remedy(
            name=RemedyName.REPAIR_CAMERA_DRIVER,
            confirm_text='Install the driver (needs an administrator)',
            cancel_text='Not now',
        )


class CameraDriverRepairRefusedError(Refusal, Exception):
    """Repair of the Lumascope Classic's driver binding was asked for and cannot run.

    Repair runs the installed driver step as an administrator, so it needs
    Windows, an installed build that carries the signed package, an
    administrator who approves the prompt, the person's yes to Windows'
    question whether to install Etaluma's driver, and a binding that needs it.

    Attributes:
        reason: ``'repair_needs_windows'`` -- the computer is not Windows,
            which alone binds a USB device to a driver.
            ``'repair_needs_installed_build'`` -- LumaViewPro is running from
            source or from a build in ``dist``, not from an installation.
            ``'repair_needs_driver_package'`` -- the installation is missing
            the driver step's executable or the Classic driver package.
            ``'no_classic_bindings'`` -- the scope reads no Classic USB
            device, such as a simulated one without an FX2.
            ``'repair_declined'`` -- the administrator's prompt was not
            approved. ``'driver_not_accepted'`` -- Windows did not take the
            package: installing it was declined at its question, or Windows
            refused it. ``'driver_already_ours'`` -- a camera is up, or
            every present device is on LumaViewPro's driver, started by
            Windows. ``'no_classic_plugged_in'`` -- no device of either
            Classic USB identity is plugged in.
    """

    title = 'Camera Driver Not Repaired'
    # Declined, not accepted and not plugged in are the ones a person can
    # answer by acting and asking again; the others are answered the same
    # until the host, the build or the binding changes.
    causes: ClassVar[dict[str, RefusalCause]] = {
        'repair_needs_windows': RefusalCause.REQUEST,
        'repair_needs_installed_build': RefusalCause.REQUEST,
        'repair_needs_driver_package': RefusalCause.REQUEST,
        'no_classic_bindings': RefusalCause.REQUEST,
        'repair_declined': RefusalCause.STATE,
        'driver_not_accepted': RefusalCause.STATE,
        'driver_already_ours': RefusalCause.REQUEST,
        'no_classic_plugged_in': RefusalCause.STATE,
    }
    _WORDS: ClassVar[dict[str, str]] = {
        'repair_needs_windows': "The camera's driver can be repaired only on Windows.",
        'repair_needs_installed_build': (
            "Please install LumaViewPro on the scope's PC with its installer, then install the "
            'driver from there.'
        ),
        'repair_needs_driver_package': (
            "This LumaViewPro installation is missing the Lumascope Classic driver's files. "
            'Please install LumaViewPro again with its installer, and install the driver from '
            'there.'
        ),
        'no_classic_bindings': (
            'This scope reads no Lumascope Classic USB device, so there is no driver to install.'
        ),
        'repair_declined': (
            "Windows asked for an administrator's approval to install the camera's driver, and it "
            'was not given. Please try again and approve it (a standard account needs an '
            "administrator's password)."
        ),
        'driver_not_accepted': (
            "Windows did not take the camera's driver: installing it was declined at Windows' "
            'question, or Windows refused the package. Please try again to be asked again.'
        ),
        'driver_already_ours': (
            "The camera is up, or its USB devices are already on LumaViewPro's driver, started "
            'by Windows; there is nothing to repair.'
        ),
        'no_classic_plugged_in': (
            'No Lumascope Classic is plugged in to this computer, so there is no driver to '
            'repair. Please plug the scope in, turn it on, and try again.'
        ),
    }

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(self._WORDS[reason])


class FirmwareUpdateRefusedError(Refusal, Exception):
    """A board's firmware update was offered, asked for or begun, and cannot be; nothing on the board changed.

    Attributes:
        board: The board the update is of.
        reason: ``'board_absent'`` -- the board is not connected to this
            computer: none came up, or the one the update was asked for is
            gone. ``'no_package'`` -- the scope has no such board that runs
            firmware of LumaViewPro's: a Lumascope Classic's LED is on the
            camera's USB, an LS720's motors are on a board of another make,
            and a manual scope has no motor board.
            ``'another_board_unfinished'`` -- the motor board connected is
            not the one whose update was begun and did not finish, by its
            chip's id. That update is finished, or withdrawn, first.
            ``'needs_lvp_not_confirmed'`` -- the request did not confirm the
            LumaViewPro version the board will need afterwards.
            ``'not_released'`` -- the update is not yet released, and is
            asked for only in engineering mode.
            ``'package_changed'`` -- the firmware this LumaViewPro carries is
            not the one the update was asked for with, as when another
            version of LumaViewPro started in its place.
    """

    title = 'Board Firmware Not Updated'
    causes: ClassVar[dict[str, RefusalCause]] = {
        'board_absent': RefusalCause.STATE,
        'no_package': RefusalCause.REQUEST,
        'another_board_unfinished': RefusalCause.STATE,
        'needs_lvp_not_confirmed': RefusalCause.REQUEST,
        'not_released': RefusalCause.STATE,
        'package_changed': RefusalCause.REQUEST,
    }
    _WORDS: ClassVar[dict[str, str]] = {
        'board_absent': (
            "The {board} board's firmware was not updated: the board is not connected to this "
            'computer. Nothing on the board was changed. Please connect the scope and ask for the '
            'update again.'
        ),
        'no_package': 'This scope has no {board} board whose firmware LumaViewPro updates.',
        'another_board_unfinished': (
            "The {board} board's firmware update cannot be asked for: the update of another "
            '{board} board was begun and did not finish, and the board connected now is not that '
            'one. Please connect that board and ask again, or withdraw its update first.'
        ),
        'needs_lvp_not_confirmed': (
            "The {board} board's firmware update was not asked for: the request did not confirm "
            'the LumaViewPro version the board will need afterwards. Nothing was recorded.'
        ),
        'not_released': (
            "The {board} board's firmware update is not yet released: it can be asked for only in "
            'engineering mode.'
        ),
        'package_changed': (
            "The {board} board's firmware was not updated: this LumaViewPro carries another "
            'firmware than the one the update was asked for with. Nothing on the board was '
            'changed. Please ask for the update again to install the firmware this LumaViewPro '
            'carries.'
        ),
    }

    def __init__(self, reason: str, *, board: Board):
        self.reason = reason
        self.board = board
        super().__init__(self._WORDS[reason].format(board=BOARD_NAMED[board]))


class FirmwareUpdateRecordError(Fault, Exception):
    """The record of a firmware update waiting for the next start could not be written, read or removed.

    The record is LumaViewPro's own file in the installation's data
    folder, so the words name it, what was being done to it and why: the
    operating system's own reason, chained from its ``OSError``, or that
    the file is not a request this LumaViewPro wrote. A record that cannot
    be read is removed by withdrawing the update.

    Attributes:
        board: The board the update is of.
        file_path: The record's file.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'firmware_update_record_unusable': None}
    words_for_person = True
    title = 'Firmware Update Not Recorded'

    def __init__(self, board: Board, file_path: pathlib.Path, doing: str, problem: str):
        super().__init__(
            f"The {BOARD_NAMED[board]} board's firmware update waiting for the next start could "
            f'not be {doing} '
            f'({file_path}: {problem}). Please withdraw the update and ask for it again.'
        )
        self.board = board
        self.file_path = file_path


class FirmwareUpdatedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """A board's firmware was updated, and the board answers as the build installed.

    Attributes:
        board: The board updated.
        build: The build installed, as the board's firmware states it.
        backup: The folder holding the board's files as they were.
    """

    title = 'Board Firmware Updated'
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'firmware_updated': None}

    def __init__(self, *, board: Board, build: str, backup: pathlib.Path):
        super().__init__(
            f"The {BOARD_NAMED[board]} board's firmware was updated to build {build}, and the "
            f"board answers as it. The board's files as they were are in {backup}."
        )
        self.board = board
        self.build = build
        self.backup = backup


class FirmwareUpdateWithdrawnNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """An update was withdrawn that had changed its board, or that may have.

    LumaViewPro no longer tells an unfinished update at its start once it is
    withdrawn, and an update asked for afterwards begins anew, so the words
    say what state the board may be in and where its files are.

    Attributes:
        board: The board the update was of.
        reason: ``'firmware_update_withdrawn'`` -- the update had changed
            the board and had not finished.
            ``'firmware_update_withdrawn_unread'`` -- the update's record
            could not be read, so how far it had come is not known.
        backup: The folder holding the board's files as they were, or None
            when the update was cut off before it held them. For a record
            that could not be read, the folder every update of the board
            keeps them in, or None when none has.
    """

    title = 'Board Firmware Update Withdrawn'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'firmware_update_withdrawn': None,
        'firmware_update_withdrawn_unread': None,
    }
    _WORDS: ClassVar[dict[str, str]] = {
        'firmware_update_withdrawn': (
            "The {board} board's firmware update was withdrawn before it finished, so the board "
            'may not work until its firmware is updated.'
        ),
        'firmware_update_withdrawn_unread': (
            "The {board} board's firmware update was withdrawn. Its record could not be read, so "
            'if the board does not work, please ask for its firmware update again.'
        ),
    }

    def __init__(self, reason: str, *, board: Board, backup: pathlib.Path | None):
        self.reason = reason
        self.board = board
        self.backup = backup
        super().__init__(
            self._WORDS[reason].format(board=BOARD_NAMED[board]) + backup_words(backup)
        )


class CameraDriverRepairFailedError(Fault, Exception):
    """The driver step Repair ran as an administrator did not bind the camera.

    The step logs every action and every Windows answer, so the words name
    its log folder.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_driver_repair_failed': None}
    title = 'Camera Driver Repair Failed'

    words_for_person = True

    def __init__(self, what: str, logs: pathlib.Path):
        super().__init__(
            f"The camera's driver was not installed: {what}. The driver step's log is in {logs}. "
            'Please try again, or send that log to Etaluma support.'
        )


# A bind's errno for an address that is not this computer's: POSIX's, and
# Windows' socket error, which Python raises under its own number.
_ADDRESS_NOT_HERE = frozenset(
    {errno.EADDRNOTAVAIL, getattr(errno, 'WSAEADDRNOTAVAIL', errno.EADDRNOTAVAIL)}
)


class RestServerNotStartedError(Fault, Exception):
    """The REST server was not started: a ``rest_api`` setting cannot be used, or its port could not be taken.

    Raised by ``build_server``, through which every host serves,
    before anything is served. A setting that cannot be used is named with
    why; a port that could not be taken is chained from the ``OSError`` of
    the bind, so the words name the address and the operating system's own
    reason -- another program on the port, or an address that is not this
    computer's (an unplugged cable withdraws its address). The GUI runs on
    without a server; the headless server exits.

    Attributes:
        brief: Why, in a few words: the operating system's reason, or the
            settings that cannot be used.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'rest_server_not_started': None}
    title = 'REST Server Not Started'

    words_for_person = True

    def __init__(
        self, address: object, port: object, cause: OSError | tuple[tuple[str, str], ...]
    ) -> None:
        if isinstance(cause, OSError):
            reason = system_words(cause)
            brief = reason
            if cause.errno in _ADDRESS_NOT_HERE:
                advice = (
                    'rest_api.address must be an address of this computer on a connected '
                    'network. Please check the cable or correct the address, then restart '
                    'LumaViewPro.'
                )
            else:
                advice = (
                    'If another program uses that port, please set rest_api.port to a free one.'
                )
            words = f'The REST server was not started on {address}:{port} ({reason}). {advice}'
        else:
            # Each refused setting as its path and why.
            refused = '; '.join(f'{path}: {why}' for path, why in cause)
            brief = ', '.join(path for path, _ in cause) + ' cannot be used'
            words = (
                f'The REST server was not started: its settings cannot be used ({refused}). '
                'Please correct rest_api in the settings file while LumaViewPro is closed.'
            )
        super().__init__(words)
        self.brief = brief


@api_fields('loc', 'msg', 'type')
class UnfitArgument(NamedTuple):
    """One argument of a request that does not fit its member, as the request reader found it.

    A request refused ``'invalid_request'`` carries one for each such
    argument, its problem's ``errors``.

    Attributes:
        loc: Where the argument is: ``'body'``, ``'query'`` or ``'path'``,
            then its name and, inside it, the key or index.
        msg: Why it does not fit, in the reader's words.
        type: The reader's code for why.
    """

    loc: tuple[str | int, ...]
    msg: str
    type: str


@api_fields('errors')
class ServerRefusedError(Refusal, Exception):
    """A request the REST server itself answers: it never reached a member.

    Raised by the REST server for a request it answers itself: from its request
    reader, its handle and job stores, its idempotency keys, its live view
    and its close. What the refusal is lives here; how it is sent -- each
    reason's status, the ``Retry-After`` header for a refusal that waiting
    may lift (``'overloaded'``, ``'no_frame_yet'``) -- is the server's,
    read from this record.

    Attributes:
        reason: The machine-readable code. ``'not_found'`` -- the route, or
            the handle or the job its URL names, is not there.
            ``'invalid_request'`` -- the request's arguments do not fit its
            member, a handle or a job an argument names that is not held
            among them. ``'method_not_allowed'`` -- the route does not answer the
            method it was asked with. ``'unsupported_media_type'`` -- the
            request's body is not JSON. ``'body_too_large'`` -- the
            request's body is larger than its route takes; nothing past the
            ceiling was held, and nothing ran. ``'body_too_slow'`` -- the
            request's body did not arrive within its deadline; nothing ran,
            and the connection is closed. ``'overloaded'`` -- the server
            holds as many jobs or uploads as it keeps; asking again
            later may succeed. ``'too_many_handles'`` -- the server holds
            as many handles as it keeps, and holds each until a client
            forgets it: forgetting the handles no longer needed lifts it,
            and waiting does not.
            ``'session_closing'`` -- the session is closing, and the server
            first: it finishes what is under way, answers nothing new, and
            exits; ``SessionClosingError`` is the same fact at the session. ``'no_frame_yet'`` -- the live view has
            no frame to show, because the camera sent none in time; asking
            again later may succeed. ``'not_stoppable'`` -- the job is a
            call held as a job when it outlived its wait, and holds no
            operation to stop. ``'job_running'`` -- the job asked to be
            forgotten has not ended; it is stopped by its own route, and
            forgotten once it has ended. ``'idempotency_key_reused'`` -- the
            ``Idempotency-Key`` was sent before with a different request; a
            key is sent again only to retry the same request.
            ``'client_not_allowed'`` -- the scope serves only the clients its
            ``rest_api.allowed_clients`` names, and the request came from
            another address. ``'wrong_host'`` -- the request's ``Host``
            names another server than the address and port it serves on.
            ``'foreign_origin'`` -- a page from another site sent the
            request. ``'not_allowed_on_this_server'`` -- the member is served
            only where the installation's ``rest_api`` turns it on
            (``rest_api.allow_firmware_update``), and it is off here; the
            member did not run.
        errors: For ``'invalid_request'``, each argument that does not fit:
            from the request reader, or the one argument naming a handle or
            a job that is not held (``type`` ``'not_held'``); None otherwise.
    """

    errors: tuple[UnfitArgument, ...] | None
    # Seconds to wait before asking again, sent as ``Retry-After``; None when
    # no wait helps.
    retry_after_s: float | None

    causes: ClassVar[dict[str, RefusalCause]] = {
        'not_found': RefusalCause.REQUEST,
        'invalid_request': RefusalCause.REQUEST,
        'method_not_allowed': RefusalCause.REQUEST,
        'unsupported_media_type': RefusalCause.REQUEST,
        'body_too_large': RefusalCause.REQUEST,
        # The same request sent whole in time may succeed.
        'body_too_slow': RefusalCause.STATE,
        'overloaded': RefusalCause.STATE,
        'too_many_handles': RefusalCause.STATE,
        'session_closing': RefusalCause.RESTART,
        'no_frame_yet': RefusalCause.STATE,
        'not_stoppable': RefusalCause.STATE,
        'job_running': RefusalCause.STATE,
        'idempotency_key_reused': RefusalCause.REQUEST,
        'client_not_allowed': RefusalCause.REQUEST,
        'wrong_host': RefusalCause.REQUEST,
        'foreign_origin': RefusalCause.REQUEST,
        'not_allowed_on_this_server': RefusalCause.REQUEST,
    }

    titles: ClassVar[dict[str, str]] = {
        'not_found': 'Not Found',
        'invalid_request': 'Invalid Request',
        'method_not_allowed': 'Method Not Allowed',
        'unsupported_media_type': 'Unsupported Media Type',
        'body_too_large': 'Body Too Large',
        'body_too_slow': 'Body Too Slow',
        'overloaded': 'Overloaded',
        'too_many_handles': 'Too Many Handles',
        'session_closing': 'Closing',
        'no_frame_yet': 'No Frame Yet',
        'not_stoppable': 'Not Stoppable',
        'job_running': 'Job Running',
        'idempotency_key_reused': 'Idempotency Key Reused',
        'client_not_allowed': 'Client Not Allowed',
        'wrong_host': 'Wrong Host',
        'foreign_origin': 'Foreign Origin',
        'not_allowed_on_this_server': 'Not Allowed on This Server',
    }

    def __init__(
        self,
        reason: str,
        detail: str,
        *,
        errors: tuple[UnfitArgument, ...] | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(detail)
        self.reason = reason
        self.errors = errors
        self.retry_after_s = retry_after_s


class CameraDriverRepairedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """Repair bound the Lumascope Classic to LumaViewPro's driver; the camera connects at the next start."""

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_driver_repaired': None}
    title = 'Camera Driver Repaired'
    notice_level = NoticeLevel.NONE

    def __init__(self):
        super().__init__(
            "The camera is on LumaViewPro's driver now. Please restart LumaViewPro so the camera "
            'connects.'
        )


class LedBoardUnavailableError(Fault, BringUpError):
    """The LED board did not come up on a scope whose other parts did.

    Said once at bring-up rather than once per failed illumination command:
    without it the first symptom is a sample under a dark objective and
    controls that appear to do nothing. The advice follows the cause.

    Attributes:
        reason: The hardware registry's cause, ``'not_detected'`` and
            ``'port_in_use'`` as ``CameraNotAvailableError`` explains them,
            or: ``'not_responding'`` -- the board's port opened and the board
            answered nothing. ``'no_firmware'`` -- the board's MicroPython
            answered and no firmware runs on it. ``'connect_failed'`` -- the
            board's driver raised while connecting. ``'firmware_mismatch'``
            -- the board works, and no driver in this LumaViewPro speaks its
            firmware. ``'no_driver'`` -- no driver for the real board is
            registered on this installation.
            ``'led_driver_unavailable'`` -- no LED board was found, and an
            LED driver this scope could be using did not load on this
            installation.
    """

    _ADVICE: ClassVar[dict[str, str]] = {
        'not_detected': (
            'The LED control board was not found on USB, so illumination is not '
            'available this session. Please check the USB cable and 24V power, then restart '
            'LumaViewPro.'
        ),
        'port_in_use': (
            'The LED control board was found but its port could not be opened, so '
            'illumination is not available this session. Please close other programs holding '
            'the port (a serial monitor, Thonny), then restart LumaViewPro.'
        ),
        'not_responding': (
            'The LED control board did not respond, so illumination is not available '
            'this session. Please power-cycle the microscope and restart LumaViewPro to '
            'restore illumination.'
        ),
        'no_firmware': (
            'The LED controller is powered but its firmware is not running, so the LEDs '
            'cannot be used this session. Please contact Etaluma support to reinstall its firmware.'
        ),
        'connect_failed': (
            'Could not connect to the LED control board, so illumination is not '
            'available this session. Please check the USB cable and 24V power, then restart '
            'LumaViewPro.'
        ),
        'firmware_mismatch': (
            "The LED controller's firmware and this version of LumaViewPro do not work "
            'together, so illumination is not available this session. Please install the latest '
            'LumaViewPro. If this message comes back, please contact Etaluma support.'
        ),
        'no_driver': (
            'No LED control board driver is installed, so illumination is not available '
            'this session. Please reinstall LumaViewPro.'
        ),
        'led_driver_unavailable': (
            'The LED control board was not found, and the Lumascope Classic driver did '
            'not load, so illumination is not available this session. {declined} If this '
            'is not a Lumascope Classic, please check the USB cable and 24V power, then restart '
            'LumaViewPro.'
        ),
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_ADVICE)
    titles: ClassVar[dict[str, str]] = {
        'not_detected': CameraNotAvailableError.titles['not_detected'],
        'port_in_use': CameraNotAvailableError.titles['port_in_use'],
        'not_responding': 'Not Responding',
        'no_firmware': 'Firmware Not Running',
        'connect_failed': 'Connection Failed',
        'firmware_mismatch': 'Firmware Mismatch',
        'no_driver': 'Driver Not Installed',
        'led_driver_unavailable': CameraNotAvailableError.titles['camera_driver_unavailable'],
    }
    same_fact_as = (CameraNotAvailableError,)

    def __init__(self, reason: str, *, declined_words: str | None = None):
        """*declined_words* is why the driver did not load
        (``DeclinedDriver.person_words``), for ``'led_driver_unavailable'`` and only for it."""
        if (declined_words is None) != (reason != 'led_driver_unavailable'):
            raise TypeError(f'declined_words goes with led_driver_unavailable, not {reason!r}')
        advice = self._ADVICE[reason].format(declined=declined_words)
        super().__init__(f'{advice} The rest of the microscope is working.', reason)


class MotorBoardUnavailableError(Fault, BringUpError):
    """The motor controller did not come up on a scope whose model has one.

    Said once at bring-up, with the advice its cause needs: without it the
    first symptom is a stage that does not move and a home refused.

    Attributes:
        reason: The hardware registry's cause, one of the seven
            ``DriverFallback.cause`` names, as ``LedBoardUnavailableError``
            explains them.
    """

    _ADVICE: ClassVar[dict[str, str]] = {
        'not_detected': (
            'The motor controller was not found on USB, so the stage cannot move this '
            'session. Please check the USB cable and 24V power, then restart LumaViewPro.'
        ),
        'port_in_use': (
            'The motor controller was found but its port could not be opened, so the '
            'stage cannot move this session. Please close other programs holding the port (a '
            'serial monitor, Thonny), then restart LumaViewPro.'
        ),
        'not_responding': (
            'The motor controller did not respond, so the stage cannot move this '
            'session. Please power-cycle the microscope and restart LumaViewPro.'
        ),
        'no_firmware': (
            'The motor controller is powered but its firmware is not running, so the stage '
            'cannot move this session. Please contact Etaluma support to reinstall its firmware.'
        ),
        'connect_failed': (
            'Could not connect to the motor controller, so the stage cannot move this '
            'session. Please check the USB cable and 24V power, then restart LumaViewPro.'
        ),
        'firmware_mismatch': (
            "The motor controller's firmware and this version of LumaViewPro do not work "
            'together, so the stage cannot move this session. Please install the latest '
            'LumaViewPro. If this message comes back, please contact Etaluma support.'
        ),
        'no_driver': (
            'No motor controller driver is installed, so the stage cannot move this '
            'session. Please reinstall LumaViewPro.'
        ),
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_ADVICE)
    titles: ClassVar[dict[str, str]] = {
        reason: LedBoardUnavailableError.titles[reason] for reason in _ADVICE
    }
    # The registry's seven causes are one fact for every board; the LED board's
    # notice carries all seven, beside its own driver-unavailable cause.
    same_fact_as = (LedBoardUnavailableError,)

    def __init__(self, reason: str):
        super().__init__(f'{self._ADVICE[reason]} The rest of the microscope is working.', reason)


class FirmwareUpdateUnfinishedError(Fault, BringUpError):
    """A board's firmware update was begun and has not finished.

    Said at every start until the update is asked for again and finishes, or
    is withdrawn, whether or not the board came up: a board cut off part way
    can be waiting in its bootloader or run no firmware, and its absence's
    own advice, a cable or support, would not bring it back.

    Attributes:
        reason: ``'firmware_update_unfinished'``.
        board: The board the update is of.
        backup: The folder holding the board's files as they were, or None
            when the update was cut off before it held them.
    """

    title = 'Board Firmware Update Not Finished'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'firmware_update_unfinished': None}

    def __init__(self, *, board: Board, backup: pathlib.Path | None):
        super().__init__(
            f"The {BOARD_NAMED[board]} board's firmware update was begun and did not finish, so "
            'the board may not work until it does. Please ask for the update again, then close '
            'LumaViewPro and start it again to finish it. If that fails, switch the microscope off '
            'and unplug its USB cable, wait a few seconds, connect both again, and ask once more.'
            f'{backup_words(backup)}',
            'firmware_update_unfinished',
        )
        self.board = board
        self.backup = backup


class LedSafetyOffNotTakenError(Fault, BringUpError):
    """The LED board connected but did not confirm the LEDs-off sent on connect.

    Sample safety: firmware before the confirmation existed can leave channels
    on, photobleaching whatever is on the stage.

    Attributes:
        reason: ``'safety_off_failed'``.
    """

    title = 'LED Safety Off Not Confirmed'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'safety_off_failed': None}

    def __init__(self, detail: str):
        super().__init__(
            f'The LEDs were not confirmed off ({detail}). If they are lit, please turn off '
            'illumination manually before placing a sample.',
            'safety_off_failed',
        )


class MotorUnitFileUnusableError(Fault, BringUpError):
    """The motor board is up and cannot take its axes from its unit file.

    The board answers and nothing on it moves: a file that is missing,
    damaged or incomplete, which no cable or restart mends.

    Attributes:
        reason: ``'unit_file_unusable'``.
    """

    title = 'Motor Controller Unit File Not Usable'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'unit_file_unusable': None}

    def __init__(self, said: str):
        super().__init__(
            f"The motor controller cannot use this microscope's unit file ({said}), so the "
            'stage cannot move this session. Please send a support report to Etaluma support. The '
            'rest of the microscope is working.',
            'unit_file_unusable',
        )


class NoSavedFocusError(Refusal, ConfigError):
    """A channel's saved focus was asked for, and none was ever saved.

    A channel with no saved focus is imaged at the stage's current Z when a
    step is built for it, so there is no height to go to; answering with a
    stored placeholder is what sent every such channel to one fixed height.

    Attributes:
        reason: ``'no_saved_focus'``; ``ScopeSession.set_channel_settings``
            saves one, as its ``focus_z_um``.
        channel: The channel asked about.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'no_saved_focus': RefusalCause.STATE}
    title = 'No Focus Saved'

    def __init__(self, channel: str):
        super().__init__(
            f'No focus is saved for {channel}. Please focus {channel} and save its focus to set '
            'one.'
        )
        self.channel = channel


class ObjectiveUnknownError(Refusal, ConfigError):
    """No one can say which objective is in the light path.

    On a turreted scope the active objective is the objective assigned to
    the slot in the light path, so it is unknown when the slot is unknown
    (the turret has not been homed or moved since it was last lost), when
    the slot has no assignment, or when its assignment names nothing in
    the objective catalog. Raised instead of answering with a stored
    objective, because an objective that is not in the light path puts a
    wrong scale into every image it names.

    On a scope with no turret it is unknown until a person has confirmed
    the selected objective: the shipped template's, or one put in place of
    a stored one the catalog does not hold, is not known to be mounted.

    Attributes:
        reason: ``'slot_unknown'`` -- the turret is in no known slot: it has
            not been homed or moved since its slot was last lost, or a
            turret command is still under way. The sentence names the two
            remedies that work in both: wait for the turret, or home the
            scope. A turret home or move is not one of them, since both
            are refused while any axis has no known position.
            ``'slot_unassigned'`` -- the slot in the light path has no
            objective assigned. ``'slot_objective_not_in_catalog'`` -- the slot in the
            light path is assigned an objective that is not in the objective
            catalog. ``'objective_not_confirmed'`` -- no objective has been
            confirmed, as on a scope with no turret before a person says
            which objective is installed; ``ScopeSession.confirm_objective``
            answers it.
        slot: The slot in the light path, or None when that is what is
            unknown.
    """

    title = 'Objective Unknown'

    _SENTENCES: ClassVar[dict[str, str]] = {
        'slot_unknown': (
            'the turret is in no known slot -- please wait for the turret to stop, or home the '
            'scope'
        ),
        'slot_unassigned': (
            'turret slot {slot} has no objective assigned -- please assign the objective installed '
            'there'
        ),
        'slot_objective_not_in_catalog': (
            'turret slot {slot} is assigned an objective that is not in the catalog'
            ' -- please assign the objective installed there'
        ),
        'objective_not_confirmed': 'no objective has been confirmed -- please confirm the '
        'installed objective',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)

    def __init__(self, reason: str, slot: int | None = None):
        super().__init__(
            'The objective in the light path is unknown: '
            + self._SENTENCES[reason].format(slot=slot)
            + '.'
        )
        self.reason = reason
        self.slot = slot


class PixelSizeUnknownError(Refusal, Exception):
    """The objective is known and a camera is connected, but no distance on the sample can be measured.

    A distance on the sample is a number of the camera's pixels times the
    size of one: the objective's focal length, the scope's tube lens and
    sensor pixel (its declared optics) and the camera's binning, over the
    frame the camera delivers. Raised instead of moving or measuring by a
    guessed scale. An unknown objective is ``ObjectiveUnknownError`` and
    no camera the camera's ``'not_connected'``; this is what is left.

    Attributes:
        reason: ``'optics_undeclared'`` -- the scope does not declare its
            tube lens or its sensor's pixel size, so no scale can be
            derived on it. ``'binning_unread'`` -- the camera has not
            reported its binning. ``'frame_size_unread'`` -- the camera has
            not reported the size of its frames.
    """

    _SENTENCES: ClassVar[dict[str, str]] = {
        'optics_undeclared': (
            'this scope does not declare its optics, so no distance on the sample can be'
            ' measured -- please contact Etaluma support'
        ),
        'binning_unread': 'the camera has not reported its binning -- please wait for the camera',
        'frame_size_unread': 'the camera has not reported its frame size -- please wait for the '
        'camera',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'optics_undeclared': RefusalCause.REQUEST,
        'binning_unread': RefusalCause.STATE,
        'frame_size_unread': RefusalCause.STATE,
    }
    titles: ClassVar[dict[str, str]] = {
        **dict.fromkeys(causes, 'Pixel Size Unknown'),
        'frame_size_unread': 'Frame Size Unknown',
    }

    def __init__(self, reason: str):
        super().__init__('The size of a pixel on the sample is unknown: ' + self._SENTENCES[reason])
        self.reason = reason


def _offered_words(offered: Iterable[object]) -> str:
    # What a refusal offers, in its words. An empty offer is said, as
    # "nothing": joined, it left a sentence with a hole where the list goes.
    return ', '.join(str(o) for o in offered) or 'nothing'


@api_fields('argument', 'offered')
class CatalogNameRefusedError(Refusal, ConfigError):
    """A labware, objective or scope model name the installation's catalog does not hold.

    Raised by the catalog's lookup -- ``Lumascope.labware`` for a plate,
    ``Lumascope.objective`` for an objective, ``ScopeSession.select_model``'s
    for a scope model -- before anything is stored, so every door that names
    one is refused alike. A scope model is also refused at bring-up when the
    scope is to be built as a model the catalog does not list. A
    ``ConfigError``, because the same check reads a stored setting at
    bring-up and the callers that recover from a bad stored name catch that
    type.

    The catalog is the installation's, fixed for the process, so the same
    name is refused every time it is sent.

    Attributes:
        reason: ``'labware_unknown'`` -- the labware name is no plate in the
            labware catalog. ``'objective_not_in_catalog'`` -- the
            objective name is no key of the objective catalog.
            ``'model_unknown'`` -- the model is none the scope catalog
            lists: with no board naming its own, the model is a scope's
            whole description (its axes, channels and optics), so one the
            catalog lacks would bring a scope up with none of them.
        argument: Where the name came from, so the person who gave it can
            find it: the owner's parameter (``labware_id``,
            ``objective_id``, ``model``), or, for a model met at bring-up,
            the stored setting ``microscope`` or the ``simulated_scope``
            ``ScopeSession.create`` was handed.
        value: What was given, as given.
        offered: The catalog's keys, in the catalog's order.

    ``argument`` and ``offered`` are published, so a REST problem carries
    them beside the words. The run's ``ProtocolRunRefusedError`` names the
    same fact for a protocol's steps; ``argument`` is on this type only.
    """

    argument: str
    offered: tuple[str, ...]
    _WORDS: ClassVar[dict[str, tuple[str, str]]] = {
        'labware_unknown': (
            'Labware Not Known',
            '{argument} must be a plate in the labware catalog, one of {offered}; '
            '{value!r} is not one.',
        ),
        'objective_not_in_catalog': (
            'Objective Not Known',
            '{argument} must be a key of the objective catalog, one of {offered}; '
            '{value!r} is not one.',
        ),
        'model_unknown': (
            'Scope Model Not Known',
            '{argument} must be a model in the scope catalog, one of {offered}; '
            '{value!r} is not one.',
        ),
    }
    titles: ClassVar[dict[str, str]] = {reason: title for reason, (title, _) in _WORDS.items()}
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WORDS, RefusalCause.REQUEST)

    def __init__(self, reason: str, *, argument: str, value: object, offered: tuple[str, ...]):
        self.reason = reason
        _, words = self._WORDS[reason]
        super().__init__(
            words.format(argument=argument, value=value, offered=_offered_words(offered))
        )
        self.argument = argument
        self.value = value
        self.offered = offered


@api_fields('min', 'max')
@dataclass(frozen=True)
class Limits:
    """The lowest and highest value a setting, argument or move takes, ends included.

    One shape for every range the API states: one a refusal names, a
    setting's, an argument's or a move's, and one a member reads
    (``CameraAPI.read_black_level_range``), so a client reads the two ends
    by name wherever it meets them, as ``FilterBounds`` and ``SliderSpan``
    are read.

    Attributes:
        min: The lowest value taken, in the value's unit.
        max: The highest value taken, in the value's unit.
    """

    min: float
    max: float


@api_fields('path', 'member', 'limits')
class SettingRefusedError(Refusal, ConfigError):
    """A settings write was refused; nothing was written.

    Raised by ``ScopeSession.set_setting`` and ``set_live_folder``, by
    the members that own a ranged setting (``set_channel_settings``,
    ``set_image_mode``) and for a settings dict handed to a session, at
    ``create``'s door. A caller that maps refusals to
    responses branches on ``reason``; a person reads the message.

    Attributes:
        reason: ``'has_member'`` -- the setting is changed by its own
            member, named in ``member`` by its path from the session (the
            camera's as ``scope.camera.<name>``). ``'host_only'`` -- that
            member is in-process or not published: only the application
            hosting the scope changes the setting, and a REST client reads
            it. ``'not_a_setting'`` -- no
            setting has this path. ``'block'`` -- the path names a block of
            settings, which is written one setting at a time.
            ``'installation_only'`` -- the setting is read only from the
            installation's settings file. ``'not_a_number'`` -- the setting
            holds a number and the value is not a finite one: a string, a
            ``bool``, NaN or an infinity, as an argument is refused for it
            (``ArgumentRefusedError``). ``'wrong_kind'`` -- the value is
            not the other kind the setting holds, or is a number with a
            fraction where the setting holds a whole number, or is a folder's
            path no file system can name (a NUL byte).
            ``'out_of_range'`` -- the value is outside the setting's range.
            ``'model_named_by_board'`` -- the scope model was chosen on a
            scope whose board names its own, which it runs as at every
            start (``ScopeSession.select_model``).
            ``'not_offered'`` -- the setting holds a closed set (a
            ``StrEnum``, such as ``image_mode``'s ``ImageMode``, or the log
            level's names, taken in any case) and the value is not one of
            its values. ``'capture_location_unusable'`` -- the live folder
            given cannot be created (``ScopeSession.set_live_folder``).
        path: The dotted path that was written.
        detail: Why, as a clause about the value (``'it must be above 0,
            not 0'``), for a caller that names the setting its own way: a
            protocol step's column.
        member: The member that changes the setting, for ``'has_member'``,
            and for ``'host_only'`` when that member is published
            (in-process); otherwise None.
        limits: The lowest and highest value the setting takes, for an
            ``'out_of_range'`` or ``'wrong_kind'`` whose rule includes both
            its ends; otherwise None. A rule with one end, or an end the value must be past
            (``'above 0 and at most 1'``), has no lowest or highest value to
            name: its words are the message's alone.
        takes: The range the value is outside, as a clause (``'at least
            0'``, ``'above 0 and at most 1'``, ``'a whole number between 1
            and 100'``), for an ``'out_of_range'`` or ``'wrong_kind'``
            refused by a range's bound or a whole number's, and for the log
            level's ``'not_offered'``, whose names no ``StrEnum`` lists;
            otherwise None. In-process: a REST
            problem carries the message, as its ``detail``, not this. A
            caller judging an argument by a setting's rule says it in the
            argument's own words.

    ``path``, ``member`` and ``limits`` are published, so a REST problem
    names the setting refused, the member and the range, beside the words:
    for ``'has_member'`` the member to call instead, for ``'host_only'``
    the in-process one only the host calls.
    """

    path: str
    member: str | None
    limits: Limits | None
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        (
            'out_of_range',
            'not_a_number',
            'wrong_kind',
            'not_offered',
            'not_a_setting',
            'block',
            'has_member',
            'host_only',
            'installation_only',
            'model_named_by_board',
        ),
        RefusalCause.REQUEST,
    ) | {'capture_location_unusable': RefusalCause.STATE}
    same_fact_as = (PathRefusedError,)
    titles: ClassVar[dict[str, str]] = {
        **dict.fromkeys(causes, 'Setting Not Changed'),
        'capture_location_unusable': PathRefusedError.titles['capture_location_unusable'],
        'out_of_range': 'Value Out of Range',
        'not_a_number': 'Not a Number',
        'wrong_kind': 'Wrong Kind of Value',
        'not_offered': 'Not One of the Values Offered',
        'not_a_setting': 'Not a Setting',
        'has_member': 'Setting Has Its Own Member',
    }

    def __init__(
        self,
        reason: str,
        path: str,
        detail: str,
        *,
        member: str | None = None,
        limits: Limits | None = None,
        takes: str | None = None,
        subject: str | None = None,
    ):
        # A detail may be another refusal's whole sentence, its period included.
        super().__init__(f'{subject or path} was not changed: {detail.removesuffix(".")}.')
        self.reason = reason
        self.path = path
        self.detail = detail
        self.member = member
        self.limits = limits
        self.takes = takes

    def naming(self, subject: str) -> 'SettingRefusedError':
        """This refusal, its sentence naming the setting as ``subject``, as the caller passed it.

        For a member whose argument names a setting otherwise than its path
        (``set_channel_settings``' ``composite_brightness_threshold_pct``
        writes ``<channel>.composite_brightness_threshold``): every field,
        ``path`` among them, is this one's.
        """
        return SettingRefusedError(
            self.reason,
            self.path,
            self.detail,
            member=self.member,
            limits=self.limits,
            takes=self.takes,
            subject=subject,
        )


class SettingsFileNotReplacedError(Fault, ConfigError):
    """The unreadable settings file could not be moved aside after the user chose to start over.

    Raised by ``ScopeSession.retire_set_aside_settings``, chained from the
    operating system's ``OSError``, whose own reason the words give: another
    program holding the file is the common cause on Windows. The settings
    stay provisional, so nothing is lost and the question can be answered
    again.

    Attributes:
        file: The settings file that is still in place.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'settings_file_not_replaced': None}

    title = 'Settings File Not Replaced'

    def __init__(self, file: str, cause: OSError):
        reason = system_words(cause)
        super().__init__(
            f'{file} could not be moved aside ({reason}). Please close any program that has '
            'it open, then choose again.'
        )
        self.file = file


class SettingsFileNotWrittenError(Fault, ConfigError):
    """The session's settings could not be written to its settings file.

    Reported by the session's save, chained from the ``OSError`` of the
    write, so the words name the file and the operating system's own reason.
    The write goes beside the file first, so the file already there is
    unchanged; the next accepted write, and the close, save again.

    Attributes:
        file: The settings file that was to be written.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'settings_file_not_written': None}

    title = 'Settings File Not Written'

    def __init__(self, file: str, cause: OSError):
        reason = system_words(cause)
        super().__init__(
            f'The settings were not saved to {file} ({reason}). The file already there is '
            'unchanged; the next settings change saves again.'
        )
        self.file = file


# ``reason`` is required rather than defaulted: a default would let a new
# raise site stay untyped while every caller still had to guess which raises
# carry a usable code and which a placeholder.
class CaptureError(_Umbrella, Exception):
    """Image capture, save or processing.

    Attributes:
        reason: Machine-readable failure code for callers that map
            failures to responses (REST status codes, UI branches).
            Without it a caller has to regex the prose to tell a timeout
            from a failed merge from a camera that returned nothing.

    ``title`` is the heading the reporter shows above the message, which is
    written for the person. It is each child's, read from its own table; the
    subject has none, as it has no kind.
    """

    words_for_person = True

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


@api_fields('source')
class CaptureFailedError(Fault, CaptureError):
    """A capture or a recording was attempted and produced nothing.

    Raised by ``capture_still`` and the engineering grab for a capture that
    got no frame, and by ``capture_still`` for one whose frame's record could
    not be read; a camera that is not there is refused instead
    (``HardwareCommandRefusedError``, ``'not_connected'``).

    Attributes:
        reason: One of:

            - ``'no_frame'`` -- the camera delivered no new frame within its
              grab window, whether the capture was draining, grabbing or
              waiting for a sum's next frame.
            - ``'deadline_expired'`` -- the scope's state kept changing for
              longer than the capture's budget.
            - ``'chunk_rejected'`` -- frames came, but none was exposed at
              the ``source`` setting asked.
            - ``'no_fresh_frame'`` -- frames came, but none within the
              capture's bound counted for the ``source`` change: each was
              exposed, by its source's rule, before that change reached it.
            - ``'record_read_failed'`` -- a frame came, but the camera did
              not answer a read its record needs (the gain, exposure or
              black level), so it was not kept; chained from the
              ``CameraReadFailedError``.
            - ``'unknown_save_encoding'`` -- a frame was handed an encoding
              no writer knows, which the program, not the person, got wrong.
        source: The source the capture failed for: for
            ``'chunk_rejected'`` the setting no frame matched, ``EXPOSURE``
            or ``GAIN``; for ``'no_fresh_frame'`` the change no frame came
            after (``Z_MOVE``, ``LED``); None otherwise.
    """

    source: 'FrameValiditySource | None'

    # Each source's change as a person says it, in the words of a
    # ``'no_fresh_frame'`` failure. Keyed by each ``FrameValiditySource``'s
    # value, which its member finds: importing the set here closes an import
    # cycle through the camera driver.
    _CHANGE_WORDS: ClassVar[dict[str, str]] = {
        'led': 'the LED change',
        'gain': 'the gain change',
        'exposure': 'the exposure change',
        'xy_move': 'the stage move',
        'z_move': 'the focus move',
        'turret': 'the turret move',
        'auto_gain': 'auto gain turning on',
        'pixel_format': 'the pixel format change',
        'frame_size': 'the frame size change',
        'binning': 'the binning change',
        'black_level': 'the black level change',
        'high_conversion_gain': 'the high conversion gain change',
        'line_noise_reduction': 'the line noise reduction change',
        'caller': 'the change made before the capture was asked for',
    }

    _WORDS: ClassVar[dict[str, tuple[str, str]]] = {
        'no_frame': (
            'Capture Failed',
            'The camera delivered no new frame in time, so nothing was captured. '
            'Please check that the camera is delivering frames; if it is not, check its '
            'cable.',
        ),
        'deadline_expired': (
            'Capture Failed',
            "The microscope's state kept changing for longer than the capture could "
            'wait, so nothing was captured. Please try again once the stage and lights '
            'have settled.',
        ),
        'chunk_rejected': (
            'Capture Failed',
            'The camera kept delivering frames that were not exposed at the '
            '{source} asked for, so none was captured. Please try again; if it repeats, '
            'the camera is holding a different {source} than was set.',
        ),
        'no_fresh_frame': (
            'Capture Failed',
            'No frame the camera delivered in time was exposed after {change}, '
            'so nothing was captured. Please try again; if it repeats, check that the '
            'camera is delivering frames.',
        ),
        'record_read_failed': (
            'Capture Failed',
            'The camera did not answer a read of a setting the frame is saved '
            'with (its gain, exposure or black level), so nothing was captured. '
            "Please try again; if it repeats, check the camera's cable.",
        ),
        'unknown_save_encoding': (
            'Capture Failed',
            'A frame was handed the save encoding {encoding!r}, which no image '
            'writer knows, so it was not saved.',
        ),
    }
    titles: ClassVar[dict[str, str]] = {reason: title for reason, (title, _) in _WORDS.items()}
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WORDS)

    def __init__(
        self,
        reason: str,
        *,
        source: 'FrameValiditySource | None' = None,
        encoding: str | None = None,
    ):
        self.reason = reason
        if (source is None) == (reason in ('chunk_rejected', 'no_fresh_frame')):
            raise TypeError(
                f'a {reason!r} capture failure takes source= exactly when '
                'chunk_rejected or no_fresh_frame'
            )
        if source is not None and source not in self._CHANGE_WORDS:
            raise TypeError(f'CaptureFailedError has no source {source!r}')
        if (encoding is None) == (reason == 'unknown_save_encoding'):
            raise TypeError(
                f'a {reason!r} capture failure takes encoding= exactly when unknown_save_encoding'
            )
        _, words = self._WORDS[reason]
        change = self._CHANGE_WORDS.get(source)
        super().__init__(words.format(source=source, change=change, encoding=encoding), reason)
        self.source = source

    @property
    def words_for_person(self) -> bool:
        return self.reason != 'unknown_save_encoding'


@api_fields('holder', 'holder_trigger', 'unconnected_parts', 'axes_without_position', 'missing')
class ProtocolRunRefusedError(Refusal, ProtocolError):
    """A sequenced run, or the protocol it would run, was refused before any state was committed.

    Raised by a ``ProtocolRunner`` start when a run cannot begin
    (already running, files still writing, empty protocol, validation
    errors, hardware not connected), by the protocols API when a protocol
    or a step names something this scope cannot do, and by the protocol
    builder for a z-stack asked for with no range. Each of those raises it
    without reporting it: the boundary the caller sits behind reports it
    once, so a REST caller is answered and a GUI user is shown it.

    Its message is the sentence a person reads, so a script that
    prints it prints what the GUI shows.

    Attributes:
        reason: Machine-readable refusal code for callers that map
            refusals to responses (REST status codes, UI branches).
            ``'already_running'`` -- a run already holds the scope; its
            ``Operation.stop()`` ends it (over REST, ``POST
            /api/v1/jobs/{id}/stop``), or wait for it.
            ``'scope_held'`` -- another exclusive activity,
            such as a diagnostic, a home or a run, holds the scope, and the
            work asked for is not made under it.
            ``'recording_active'`` -- a video recording is in progress, or
            a previous one is still finishing.
            ``'files_writing'`` -- the last run is still writing its files;
            wait on its ``Operation.files``.
            ``'files_writing_stalled'`` -- the last run's file writer has
            stopped making progress, and has to be recovered before a new
            run starts. ``'post_processing_running'`` -- a build is on the
            post-processing lane, and a capture never overlaps one.
            ``'autofocus_running'`` -- an autofocus sweep from a run that
            has ended did not stop, and still occupies the autofocus
            thread; also a sweep asked for while another runs, refused by
            the autofocus thread. ``'not_connected'`` -- a part the work needs is not
            connected, and none reconnects during a session (its cable,
            then a restart); the boards are
            ``unconnected_parts``.
            ``'camera_not_streaming'`` -- the camera is connected and
            delivers no frames; ``ImagingAPI.enable_streaming`` starts it.
            ``'camera_not_delivering'`` -- the run has
            a video step and no ``video.max_fps``, and no delivered rate
            of the camera's was measured within the run start's wait, so
            the disk the step will write cannot be sized;
            ``ImagingAPI.enable_streaming``, or a ``video.max_fps``, answers it.
            ``'frame_size_unread'`` -- the run saves images and the
            camera has not reported its frame size or depth, so what it will
            write cannot be sized. ``'disk_space_insufficient'`` -- free space
            at the save location is below what starting needs: what the
            whole run will write, and never less than the floor every start
            shares, which the message states.
            ``'capture_location_unusable'`` -- the run's save location
            cannot hold the run folder, or its free space cannot be read.
            ``'position_unknown'`` -- an axis this scope has does not know
            its position, so the scope has to be homed first, before a run
            starts or a step is added or updated; the axes are
            ``axes_without_position``. ``'lid_open_before_motion'`` -- the stage's lid is
            open, so the stage refuses to move.
            ``'stage_unpowered_before_motion'`` -- the stage has no power.
            ``'no_acquiring_channel'`` -- no channel, or not the step's, is
            set to acquire, so there is no step to make.
            ``'channel_already_in_add'`` -- another step added with this one
            already takes the channel, and steps added together are one
            composite with one image per channel.
            ``'composite_two_transmitted_channels'`` -- a composite run has
            more than one transmitted channel set to capture.
            ``'composite_video_channel'`` -- a composite run has a channel
            set to capture video; a composite merges still images.
            ``'objective_in_several_slots'`` -- a step recorded no turret slot,
            and its objective is assigned to two or more; answered by
            ``point_steps_at_turret_slot``.
            ``'turret_slot_reassigned'`` -- the turret slot a step recorded
            now holds another objective; answered by
            ``point_steps_at_turret_slot``.
            ``'turret_objectives_unassigned'`` -- the protocol
            uses an objective no turret slot is assigned.
            ``'objective_not_mounted'`` -- on a scope with no turret, the
            protocol names an objective other than the selected one.
            ``'no_room_above_the_floor'`` -- a Find focus run's objective
            has its safe maximum Z at or below the floor focus, so there is
            no height to search between them.
            ``'empty_protocol'`` -- the protocol has no steps.
            ``'validation_failed'`` -- the protocol's steps fail the
            pre-run validation; the message names the errors. A load or a
            go-to-step refuses it too, for a step naming an objective the
            installation's catalog lacks.
            ``'composite_needs_two_channels'`` -- a composite run has fewer
            than two channels set to capture. ``'tiling_unknown'`` -- the
            tile grid asked for is not one this installation offers.
            ``'tiling_scale_unknown'`` -- the scope cannot report its pixel
            size, so a tile grid's spacing is unknown.
            ``'zstack_not_configured'`` -- a z-stack's range or step size is
            not greater than zero. ``'already_tiled'`` -- every step of the
            protocol is tiled already, so a grid has no step to tile.
            ``'objective_not_in_catalog'`` -- a step being tiled names an
            objective the scope's catalog does not hold, so its tile
            spacing is unknown.
            ``'tiles_outside_travel'`` -- tiles of the grid fall outside the
            stage's travel. ``'zslices_outside_travel'`` -- z-slices of the
            stack fall outside Z's travel.
            ``'positions_outside_travel'`` -- steps of the protocol, a step
            being added, or a scan's return position fall outside the
            stage's travel.
            ``'camera_range_unread'`` -- the
            camera's gain and exposure range could not be read after its last
            readout change, so no step's value can be held to it; it is
            read again at the next binning, frame size or pixel format
            change. ``'positions_unreachable'`` -- the
            work needs motion on an axis this scope has no motor for.
            ``'step_position_missing'`` -- steps have no position on an axis
            this scope moves, having been recorded on a scope without it, or
            a step being added was given none there.
            ``'not_on_this_scope'`` -- steps take a channel this scope
            does not have, as ``HardwareCommandRefusedError`` explains it
            (``missing``: the first such channel's part; the words name
            every one, and the steps). ``'channel_unknown'`` -- steps name a channel no
            release has, a typo or a hand edit.
            ``'objectives_require_turret'`` -- the protocol
            changes objective between steps, and this scope has no turret
            to change it. ``'objective_not_given'`` -- a protocol with a
            channel set to acquire was built from a configuration that
            names no objective. ``'focus_not_given'`` -- a channel has no
            saved focus, and the configuration names no current Z to image
            it at. ``'overlap_out_of_range'`` -- the tile overlap is outside
            0 to 50 percent. ``'values_out_of_range'`` -- channel settings the
            protocol would store hold values no channel setting takes; the
            message names each. ``'controls_not_offered'`` -- steps turn on a control
            their channel does not offer (auto-gain on luminescence, a Sum
            above 1 or False Color on transmitted light), in a protocol that
            did not come through ``ScopeSession.load_protocol``, which turns
            each off; the message names the steps and the controls.
        message: The sentence; the same text as the exception's message.
        holder: The kind of activity holding the scope (``AUTOFOCUS``
            for a sweep in flight), or None when the refusal is not holder-shaped
            (validation, hardware, file drain).
        holder_trigger: Who started the run that holds the scope --
            ``'gui'``, ``'rest'`` or ``'api'``; for a file-drain refusal the
            just-finished run's, for an autofocus sweep the run that
            dispatched it. None when no run is behind the holder -- a
            recording's kind IS the holder.
        remedy: The action that answers this refusal, or None. A stalled
            file writer has one (recover it); a writer still making
            progress does not, since its files will land.
        unconnected_parts: The boards not connected, each a ``Board``, for
            ``'not_connected'``, which always names at least one; empty for
            every other reason.
        axes_without_position: Each axis that does not know its position,
            mapped to its ``AxisState``, in the scope's axis order, as
            ``MotionAPI.axes_without_position`` answers it, for
            ``'position_unknown'``, which always names at least one; empty
            for every other reason.
        missing: The part the protocol needs and the scope does not have,
            for ``'not_on_this_scope'``, as a hardware command names it;
            None for every other reason.

    ``holder``, ``holder_trigger``, ``unconnected_parts``,
    ``axes_without_position`` and ``missing`` are published, so a REST
    problem carries who holds the scope, which boards are missing, which
    axes have no position and which part the scope lacks, beside the words.
    """

    holder: Holder | None
    holder_trigger: Caller | None
    unconnected_parts: tuple[Board, ...]
    axes_without_position: dict[Axis, AxisState]
    missing: 'MissingPart | None'

    # What a protocol holds is the request's, whoever made it: a client
    # changes the protocol, and the scope's state never makes it runnable.
    # So are a stage's travel, a camera's range and hardware the scope does
    # not have, which no wait changes, and a stop naming an ended run.
    causes: ClassVar[dict[str, RefusalCause]] = {
        'already_running': RefusalCause.STATE,
        'scope_held': RefusalCause.STATE,
        'recording_active': RefusalCause.STATE,
        'files_writing': RefusalCause.STATE,
        'files_writing_stalled': RefusalCause.STATE,
        'post_processing_running': RefusalCause.STATE,
        'autofocus_running': RefusalCause.STATE,
        'not_connected': RefusalCause.RESTART,
        'camera_not_streaming': RefusalCause.STATE,
        'camera_not_delivering': RefusalCause.STATE,
        'position_unknown': RefusalCause.STATE,
        'lid_open_before_motion': RefusalCause.STATE,
        'stage_unpowered_before_motion': RefusalCause.STATE,
        'capture_location_unusable': RefusalCause.STATE,
        'frame_size_unread': RefusalCause.STATE,
        'disk_space_insufficient': RefusalCause.STATE,
        'no_acquiring_channel': RefusalCause.STATE,
        'channel_already_in_add': RefusalCause.REQUEST,
        'composite_two_transmitted_channels': RefusalCause.REQUEST,
        'composite_video_channel': RefusalCause.REQUEST,
        'objective_in_several_slots': RefusalCause.STATE,
        'turret_slot_reassigned': RefusalCause.STATE,
        'turret_objectives_unassigned': RefusalCause.STATE,
        'objective_not_mounted': RefusalCause.STATE,
        'no_room_above_the_floor': RefusalCause.STATE,
        'empty_protocol': RefusalCause.REQUEST,
        'validation_failed': RefusalCause.REQUEST,
        'composite_needs_two_channels': RefusalCause.REQUEST,
        'tiling_unknown': RefusalCause.REQUEST,
        'tiling_scale_unknown': RefusalCause.REQUEST,
        'zstack_not_configured': RefusalCause.REQUEST,
        'already_tiled': RefusalCause.REQUEST,
        'objective_not_in_catalog': RefusalCause.REQUEST,
        'tiles_outside_travel': RefusalCause.REQUEST,
        'zslices_outside_travel': RefusalCause.REQUEST,
        'positions_outside_travel': RefusalCause.REQUEST,
        'camera_range_unread': RefusalCause.STATE,
        'positions_unreachable': RefusalCause.REQUEST,
        'step_position_missing': RefusalCause.REQUEST,
        'not_on_this_scope': RefusalCause.REQUEST,
        'channel_unknown': RefusalCause.REQUEST,
        'objectives_require_turret': RefusalCause.REQUEST,
        'objective_not_given': RefusalCause.REQUEST,
        'focus_not_given': RefusalCause.REQUEST,
        'overlap_out_of_range': RefusalCause.REQUEST,
        'values_out_of_range': RefusalCause.REQUEST,
        'controls_not_offered': RefusalCause.REQUEST,
    }
    same_fact_as = (
        PathRefusedError,
        CatalogNameRefusedError,
        PixelSizeUnknownError,
    )

    # Keyed as ``causes`` is. The three step refusals share one heading: the
    # step was not saved, whether it was being added or updated.
    titles: ClassVar[dict[str, str]] = {
        'already_running': 'Already Running',
        'scope_held': 'Microscope Busy',
        'recording_active': 'Recording Active',
        'files_writing': 'Files Still Writing',
        'files_writing_stalled': ENDING_TITLES['file_writer_stalled'],
        'post_processing_running': POST_PROCESSING_RUNNING_TITLE,
        'autofocus_running': 'Autofocus Running',
        'not_connected': 'Not Connected',
        'camera_not_streaming': CAMERA_NOT_STREAMING_TITLE,
        'camera_not_delivering': 'Camera Not Delivering Frames',
        'position_unknown': 'Scope Not Homed',
        'lid_open_before_motion': INTERLOCK_TITLES['lid_open'],
        'stage_unpowered_before_motion': INTERLOCK_TITLES['stage_unpowered'],
        'capture_location_unusable': PathRefusedError.titles['capture_location_unusable'],
        'frame_size_unread': PixelSizeUnknownError.titles['frame_size_unread'],
        'disk_space_insufficient': 'Not Enough Disk Space',
        'no_acquiring_channel': 'No Channel Set to Acquire',
        'channel_already_in_add': 'Step Not Saved',
        'composite_two_transmitted_channels': 'One Transmitted Channel',
        'composite_video_channel': 'No Video in a Composite',
        'objective_in_several_slots': 'Objective in Several Slots',
        'turret_slot_reassigned': 'Turret Slot Reassigned',
        'turret_objectives_unassigned': 'Turret Configuration Required',
        'objective_not_mounted': 'Objective Not Mounted',
        'no_room_above_the_floor': 'No Room to Find Focus',
        'empty_protocol': 'No Steps',
        'validation_failed': 'Validation Failed',
        'composite_needs_two_channels': 'Not Enough Channels',
        'tiling_unknown': 'Tiling Not Available',
        'tiling_scale_unknown': 'Tiling Not Available',
        'zstack_not_configured': 'Z-Stack Not Configured',
        'already_tiled': 'Protocol Already Tiled',
        'objective_not_in_catalog': CatalogNameRefusedError._WORDS['objective_not_in_catalog'][0],
        'tiles_outside_travel': 'Tiles Outside Stage Travel',
        'zslices_outside_travel': 'Z-Stack Outside Z Travel',
        'positions_outside_travel': 'Positions Outside Stage Travel',
        'camera_range_unread': 'Camera Range Not Read',
        'positions_unreachable': 'Position Not Reachable',
        'step_position_missing': 'Step Has No Position',
        'not_on_this_scope': 'Not on This Microscope',
        'channel_unknown': 'Not a Channel',
        'objectives_require_turret': 'One Objective at a Time',
        'objective_not_given': 'No Objective Given',
        'focus_not_given': 'No Focus Given',
        'overlap_out_of_range': 'Tile Overlap Out of Range',
        'values_out_of_range': 'Protocol Values Out of Range',
        'controls_not_offered': 'Protocol Controls Not Offered',
    }

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        holder: 'Holder | None' = None,
        holder_trigger: Caller | None = None,
        remedy: Remedy | None = None,
        unconnected_parts: tuple[Board, ...] = (),
        axes_without_position: dict[Axis, AxisState] | None = None,
        missing: 'MissingPart | None' = None,
    ):
        super().__init__(message)
        if (missing is None) != (reason != 'not_on_this_scope'):
            raise TypeError(
                f"a {reason!r} refusal was given the part {missing!r}: a 'not_on_this_scope' "
                'refusal names the part the scope lacks, and no other refusal names one'
            )
        self.missing = missing
        self.reason = reason
        self.message = message
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger
        self.remedy = remedy
        self.unconnected_parts = tuple(Board(part) for part in unconnected_parts)
        if bool(self.unconnected_parts) != (reason == 'not_connected'):
            raise TypeError(
                f'a {reason!r} refusal was given the boards {self.unconnected_parts!r}: '
                "a 'not_connected' refusal names the boards not connected, and no other "
                'refusal names any'
            )
        self.axes_without_position = axis_states(axes_without_position)
        if bool(self.axes_without_position) != (reason == 'position_unknown'):
            raise TypeError(
                f'a {reason!r} refusal was given the axes {self.axes_without_position!r}: '
                "a 'position_unknown' refusal names the axes "
                'without a position, and no other refusal names any'
            )


class RunCheckFailedError(Fault, ProtocolError):
    """A run could not be checked before it started: a check itself crashed.

    Raised by a ``ProtocolRunner`` start when validating the protocol
    raised instead of answering. Not a refusal: nothing was declined -- the
    question could not be asked, and the crash that stopped it is chained as
    ``__cause__`` so its traceback is logged with this. Nothing is committed
    and nothing needs unwinding, as for a refusal. Not reported where it is
    raised: the caller that asked for the run reports it. A hardware read the check makes is not wrapped: what the camera or
    the stage raises reaches the caller as itself, in that part's own words.

    Attributes:
        reason: Machine-readable cause. ``'validation_crashed'`` -- the
            protocol's pre-run validation raised before it produced an
            answer.
        message: The sentence a user reads; the same text as the
            exception's message.
    """

    titles: ClassVar[dict[str, str]] = {
        'validation_crashed': 'Cannot Validate Protocol',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


class _RunStartError(Fault, ProtocolError):
    """A sequenced run failed after it was committed but before it ran.

    The counterpart of ProtocolRunRefusedError on the other side of the
    commit line: a refusal means nothing started and nothing needs
    unwinding, while this means the run was committed, the terminal
    callback will fire and cleanup will run. Carries the same three
    fields so both sides deliver one shape to a caller, a REST handler
    and the popup.

    Attributes:
        reason: Machine-readable cause, one of the three start failures
            the run's own setup meets (``'dispatch_refused'``,
            ``'capture_location_failed'``, ``'run_dir_init_failed'``), each
            meaning what ``RunEndReason`` says.
        message: The sentence a user reads -- never a raw exception
            string; those belong in the log.
    """

    titles: ClassVar[dict[str, str]] = ENDING_TITLES
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        ('dispatch_refused', 'capture_location_failed', 'run_dir_init_failed')
    )

    def __init__(self, reason: str, message: str):
        super().__init__(f'{reason}: {message}')
        self.reason = reason
        self.message = message


@api_fields('holder', 'holder_trigger')
class RecordingRefusedError(Refusal, CaptureError):
    """A video recording start was refused before any state was committed.

    Raised when a recording cannot begin: a run or another recording
    already holds the scope, or the recorder is still draining the last
    one. The recording controllers raise it too for the refusals they
    own: a previous recording still finishing, an inactive camera,
    insufficient disk. Mirrors the
    ProtocolRunRefusedError shape so callers reconcile state the same way
    in both directions. Nothing reports it as it is raised: the caller that
    asked for the recording reports it.

    Attributes:
        reason: Machine-readable refusal code for callers that map
            refusals to responses (REST status codes, UI branches). A
            reason it shares with another refusal is explained there: with
            ``ProtocolRunRefusedError``. ``'capture_location_unusable'``,
            the free space where it would write cannot be read, and
            ``'names_exhausted'``, the name and every numbered variant are
            taken, are the same facts wherever they are carried. Its
            own: ``'falsifying_change_in_flight'`` -- an objective,
            camera frame or LED-lighting change is under way, which a
            recording would capture through. ``'other_led_lit'`` -- an LED other than
            the shown channel's is lit, and the recording is named for the
            shown channel. ``'camera_holds_another_channel'`` -- the camera
            holds another channel's settings than the shown channel's, which
            the recording is named for. ``'changes_not_in_force'`` -- a
            change the scope recorded (a setting, the light, a move) did
            not come into force within a capture's limit, so the first
            frame would have been made before it.
        message: One-sentence user-facing refusal body; the same text as
            the exception's message.
        holder: The kind of activity holding the scope, or None when the
            refusal is not about a holder.
        holder_trigger: Who started the holding run (``'gui'``,
            ``'rest'``, ``'api'``) when the holder is 'protocol'; None for
            a recording holder.

    ``holder`` and ``holder_trigger`` are published.
    """

    holder: Holder | None
    holder_trigger: Caller | None

    titles: ClassVar[dict[str, str]] = {
        'recording_active': ProtocolRunRefusedError.titles['recording_active'],
        'scope_held': ProtocolRunRefusedError.titles['scope_held'],
        'post_processing_running': POST_PROCESSING_RUNNING_TITLE,
        'capture_location_unusable': ProtocolRunRefusedError.titles['capture_location_unusable'],
        'names_exhausted': 'No File Name Free',
        'disk_space_insufficient': ProtocolRunRefusedError.titles['disk_space_insufficient'],
        'falsifying_change_in_flight': 'Microscope Changing',
        'other_led_lit': 'Another Light Is On',
        'camera_holds_another_channel': 'Camera on Another Channel',
        'changes_not_in_force': 'Microscope Not Settled',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles, RefusalCause.STATE)
    same_fact_as = (ProtocolRunRefusedError,)

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        holder: 'Holder | None' = None,
        holder_trigger: Caller | None = None,
    ):
        super().__init__(message, reason)
        self.message = message
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger


class HyperstackNotBuiltError(Fault, CaptureError):
    """The hyperstack builder did not build a recording's frames into one file.

    Raised by the manual recording's finish when the builder answers
    status=False, raises ``InputFramesUnusableError`` because a frame
    cannot be read or cannot share the stack, or cannot write the stack's
    file: the frames are on disk as recorded.
    The builder's own sentence rides in ``message`` so the notification the
    user sees says why, in the builder's words, rather than telling them to
    read a log.

    Its reasons are its own, not the input refusal's it may follow: that one
    refuses a build asked of frames it cannot use, this one is the recording
    failing to get its stack.

    Attributes:
        message: The builder's one-paragraph reason, user-facing.
        reason: ``'builder_declined'`` -- the builder declined to make the
            hyperstack; the message says why;
            ``'unreadable_input_frame'`` -- a frame could not be read;
            ``'input_frames_not_one_size'`` -- the frames are not all one
            size; ``'mixed_input_pixel_types'`` -- frames of different pixel
            types cannot share one stack; ``'hyperstack_not_written'`` -- the
            disk refused the stack's file.
    """

    title = 'Hyperstack Not Built'
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        (
            'builder_declined',
            'unreadable_input_frame',
            'input_frames_not_one_size',
            'mixed_input_pixel_types',
            'hyperstack_not_written',
        )
    )

    def __init__(self, message: str, reason: str):
        super().__init__(message, reason)
        self.message = message


class InputFramesUnusableError(Refusal, CaptureError, ValueError):
    """Frames handed to an image operation cannot be used, naming each frame.

    Raised by the image reader for a frame that is missing or will not
    decode, by the canvas check for frames of different shapes, and by the
    hyperstack builder for frames whose pixel types cannot share one stack.
    A post-processing build answers it as the one group's failure and goes
    on with the others, so a damaged frame costs its group, not the run's
    other outputs. A ``ValueError``, so a caller that skips a frame it
    cannot read keeps doing so.

    Attributes:
        reason: ``'image_unreadable'`` -- a frame is missing or will not decode;
            ``'images_not_one_shape'`` -- the frames are not all one shape:
            their rows and columns differ, or a mono frame is beside a color one;
            ``'mixed_pixel_types'`` -- the frames' pixel types cannot share
            one output.
        detail: What is wrong with the one frame, without naming it ("Permission
            denied"), for a build that names its frames itself; None when the
            message alone says it.
    """

    titles: ClassVar[dict[str, str]] = {
        'image_unreadable': 'Image Not Readable',
        'images_not_one_shape': 'Images Not One Shape',
        'mixed_pixel_types': 'Images Not One Pixel Type',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles, RefusalCause.REQUEST)

    def __init__(self, message: str, reason: str, *, detail: 'str | None' = None):
        super().__init__(message, reason)
        self.detail = detail


class PostProcessingOperation(StrEnum):
    """Every post-processing operation: a code's value, and the name a person reads (``label``).

    A post-processing outcome's words lead with its operation's label, so
    the operations are a closed set: an operation outside it fails where
    its outcome is built, and no operation is declared without its label.
    """

    _label: str

    def __new__(cls, value: str, label: str) -> 'PostProcessingOperation':
        member = str.__new__(cls, value)
        member._value_ = value
        member._label = label
        return member

    COMPOSITE = 'composite', 'Composite'
    STITCH = 'stitch', 'Stitch'
    Z_PROJECTION = 'z_projection', 'Z-Projection'
    VIDEO = 'video', 'Video'
    HYPERSTACK = 'hyperstack', 'Hyperstack'
    CELL_COUNT = 'cell_count', 'Cell Count'
    GRAPHING = 'graphing', 'Graphing'
    TRENDLINE = 'trendline', 'Trendline'
    QUICK_ENHANCE = 'quick_enhance', 'Quick Enhance'
    PLUGIN_PROCESSING = 'plugin_processing', 'Plugin Processing'
    # Several builds in one call (PostProcessingAPI.build), for its own refusals.
    POST_PROCESSING = 'post_processing', 'Post-Processing'

    @property
    def label(self) -> str:
        """The operation as a person reads it: ``Z-Projection``."""
        return self._label


@api_fields('holder', 'holder_trigger')
class PostProcessingRefusedError(Refusal, CaptureError):
    """What a post-processing operation was given cannot yield the output asked of it.

    Nothing broke: the folder holds no images, no groups this operation can
    combine, only derived outputs, only groups whose outputs would share a
    name, source images in a format the operation cannot re-read, protocol
    data that could not be loaded, a recording's details file that cannot be
    read, or outputs the folder's protocol would
    name outside the folder; or the cell-count method it was
    given cannot be used. The message says which, in words written for the
    person, and what to do. Or the scope's state refused it: a build
    started while something holds the scope or a run's files are still
    being written would share the process's cores, interpreter lock and
    disk with that work (``'scope_held'``,
    ``'files_writing'``), and the same request may succeed once it ends, or
    once the stalled file writer is recovered (``'files_writing_stalled'``,
    with that recovery as its ``remedy``); or the drive it would write on
    has less free than a run needs to start (``'disk_space_insufficient'``).

    Attributes:
        operation: The operation refused (``STITCH``); its ``label`` leads the words.
        reason: Machine-readable refusal code.
            ``'axis_not_plottable'`` -- a graph's X or Y names a column of
            the results file that axis cannot take. ``'collision'`` -- every
            image group would write an output under a name another group's
            output shares, so nothing could be built.
            ``'excluded_inputs'`` -- the folder holds only derived outputs,
            which the build does not take as input. ``'fit_impossible'`` --
            the graphed values cannot give the trendline asked for.
            ``'graph_incomplete'`` -- a graph was asked for without a results
            file, an X axis and a Y axis. ``'invalid_path'`` -- no folder
            was given to process. ``'invalid_setting'`` -- a setting of the
            build is not one it can use: no build chosen, or a playback rate
            below 1 frame per second. ``'manifest_unreadable'`` -- a recording's details
            file is there but cannot be opened, is not JSON, or holds a fact
            that is not its kind, so the video would build without the
            color and rate it records. ``'method_invalid'`` -- the cell-count method holds
            something the count cannot use. ``'method_unreadable'`` -- the
            cell-count method file cannot be read, is not JSON, or has no
            metadata naming its type and version. ``'no_data'`` -- the
            folder holds images, but not the data this operation needs: no
            Z-stack for a z-projection, no recording frames for a video,
            nothing a count could count, or a recording where stills are
            needed. ``'no_images'`` -- the folder holds no image files.
            ``'no_scale'`` -- the image states no scale, so it is counted in
            pixels, and the method filters a size in um; the method's
            ``pixels_per_um`` gives it one.
            ``'output_outside_folder'`` -- the folder's protocol names a
            step whose output would be written outside the folder.
            ``'protocol_data_unreadable'`` -- the folder's protocol data
            could not be loaded. ``'results_unreadable'`` -- the cell-count
            results file cannot be read as one LumaViewPro writes.
            ``'unsupported_source_format'`` -- the source images are not
            TIFF or OME-TIFF, which the build re-reads.
            ``'scope_held'``, ``'files_writing'``,
            ``'files_writing_stalled'`` and ``'disk_space_insufficient'``
            (the drive the build writes on has less free than a run needs
            to start), as ``ProtocolRunRefusedError`` explains them,
            ``'capture_location_unusable'`` (the free space where the build
            would write cannot be read), ``'image_unreadable'`` (a source frame
            that is missing or will not decode), and ``'names_exhausted'`` (a cell
            count's results and every numbered name after them are taken),
            are the same facts.
        holder: The kind of activity holding the scope, for
            ``'scope_held'``; else None.
        holder_trigger: Who started the run behind the refusal --
            ``'gui'``, ``'rest'`` or ``'api'``: the run that holds the scope,
            or the finished run whose files are still being written; None
            when no run is behind it.
        remedy: The file writer's recovery, for
            ``'files_writing_stalled'``; else None.

    ``holder`` and ``holder_trigger`` are published, so a REST problem
    carries who holds the scope beside the words, as a run's start does.
    """

    holder: Holder | None
    holder_trigger: Caller | None

    causes: ClassVar[dict[str, RefusalCause]] = {
        'axis_not_plottable': RefusalCause.REQUEST,
        'collision': RefusalCause.REQUEST,
        'excluded_inputs': RefusalCause.REQUEST,
        'fit_impossible': RefusalCause.REQUEST,
        'graph_incomplete': RefusalCause.REQUEST,
        'invalid_path': RefusalCause.REQUEST,
        'invalid_setting': RefusalCause.REQUEST,
        'manifest_unreadable': RefusalCause.REQUEST,
        'method_invalid': RefusalCause.REQUEST,
        'method_unreadable': RefusalCause.REQUEST,
        'no_data': RefusalCause.REQUEST,
        'no_images': RefusalCause.REQUEST,
        'no_scale': RefusalCause.REQUEST,
        'output_outside_folder': RefusalCause.REQUEST,
        'protocol_data_unreadable': RefusalCause.REQUEST,
        'results_unreadable': RefusalCause.REQUEST,
        'image_unreadable': RefusalCause.REQUEST,
        'unsupported_source_format': RefusalCause.REQUEST,
        'scope_held': RefusalCause.STATE,
        'files_writing': RefusalCause.STATE,
        'files_writing_stalled': RefusalCause.STATE,
        'disk_space_insufficient': RefusalCause.STATE,
        'capture_location_unusable': RefusalCause.STATE,
        'names_exhausted': RefusalCause.STATE,
    }
    same_fact_as = (
        InputFramesUnusableError,
        ProtocolRunRefusedError,
        RecordingRefusedError,
    )

    titles: ClassVar[dict[str, str]] = {
        'axis_not_plottable': 'Column Not Plottable',
        'collision': 'Output Names Collide',
        'excluded_inputs': 'Only Derived Images',
        'fit_impossible': 'Fit Not Possible',
        'graph_incomplete': 'Graph Not Set Up',
        'invalid_path': 'No Folder Given',
        'invalid_setting': 'Setting Not Usable',
        'manifest_unreadable': 'Recording Details Unreadable',
        'method_invalid': 'Method Not Usable',
        'method_unreadable': 'Method File Unreadable',
        'no_data': 'Needed Data Not Found',
        'no_images': 'No Images Found',
        'no_scale': 'Image Has No Scale',
        'output_outside_folder': 'Output Outside Folder',
        'protocol_data_unreadable': 'Protocol Data Unreadable',
        'results_unreadable': 'Results File Unreadable',
        'image_unreadable': InputFramesUnusableError.titles['image_unreadable'],
        'unsupported_source_format': 'Source Format Not Supported',
        'scope_held': ProtocolRunRefusedError.titles['scope_held'],
        'files_writing': ProtocolRunRefusedError.titles['files_writing'],
        'files_writing_stalled': ProtocolRunRefusedError.titles['files_writing_stalled'],
        'disk_space_insufficient': ProtocolRunRefusedError.titles['disk_space_insufficient'],
        'capture_location_unusable': ProtocolRunRefusedError.titles['capture_location_unusable'],
        'names_exhausted': RecordingRefusedError.titles['names_exhausted'],
    }

    # Refused for lack of Z-stack data, a z-projection names the thing the
    # folder is missing and where such a folder lives, rather than leaving
    # the person to guess which folder would have worked.
    _ADVICE: ClassVar[dict[tuple[PostProcessingOperation, str], str]] = {
        (PostProcessingOperation.Z_PROJECTION, 'no_data'): (
            ' Please pick a folder that contains a Z-stack run -- look under '
            "'Manual/Z-Stacks/<timestamp>/' for a manual Z-stack, or a "
            "'ProtocolData/<timestamp>/' folder whose protocol included Z-stack steps."
        ),
    }

    def __init__(
        self,
        *,
        operation: PostProcessingOperation,
        reason: str,
        message: str,
        detail: 'str | None' = None,
        holder: 'Holder | None' = None,
        holder_trigger: Caller | None = None,
        remedy: Remedy | None = None,
    ):
        self.reason = reason
        self.operation = PostProcessingOperation(operation)
        # What is wrong with the one file, without naming it, as the reader's
        # refusal states it; None when the message alone says it.
        self.detail = detail
        # What holds the scope and who started it, for
        # 'scope_held'; a finished run's starter for the
        # file reasons; None otherwise.
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger
        self.remedy = remedy
        # The words lead with the operation refused, which the title does not name.
        advice = self._ADVICE.get((self.operation, reason), '')
        super().__init__(f'{self.operation.label}: {message}{advice}', reason)


@api_fields('operation', 'count')
@dataclass(frozen=True)
class ExcludedInput:
    """Files of one kind a post-processing build found in the folder and did not take.

    A build's own earlier outputs are not among them: those it has already
    made.

    Attributes:
        operation: The build that made the files: ``COMPOSITE``, ``STITCH``,
            ``Z_PROJECTION``, ``VIDEO`` or ``HYPERSTACK``. A recording's
            frames, which only a video or a hyperstack takes, are never
            among them.
        count: How many.
    """

    operation: PostProcessingOperation
    count: int


class LeftOutReason(StrEnum):
    """Why a cell count left out an image in the folder it counted.

    ``NOT_IN_RECORD``: the folder is a run's, and its record names no
    capture or build that wrote the image. ``QUICK_ENHANCE_COPY``: the
    image is a Quick Enhance copy, told by its recipe beside it, in a folder
    with no run record. ``OVERLAY_COPY``: the image is a still's copy with
    the bullseye or the crosshairs drawn on it, told by its record, in a
    folder with no run record. ``OTHER_CHANNEL``: the count was of one
    channel, and the image was taken in another, or states none.
    """

    NOT_IN_RECORD = 'not_in_record'
    QUICK_ENHANCE_COPY = 'quick_enhance_copy'
    OVERLAY_COPY = 'overlay_copy'
    OTHER_CHANNEL = 'other_channel'


class PostProcessingFailedError(CaptureError, _Umbrella):
    """A post-processing build ended without producing everything it was asked for.

    ``except PostProcessingFailedError`` catches every way a build ends
    short; the child raised says which, and its kind with it:
    ``PostProcessingFaultError`` when the build failed,
    ``PostProcessingStoppedError`` when a stop ended it. What WAS produced
    rides along on the Python exception (``produced_paths``), so a caller
    that keeps artifacts keeps them, and no caller can read a short build
    as a complete one.

    Attributes:
        operation: The operation that ended short (``STITCH``); its ``label`` leads the words.
        produced_paths: Every artifact that was written.
        output_folder: The folder the artifacts went under, or None.
        reason: The child's code for how the build ended.
    """

    def __init__(
        self,
        words: str,
        reason: str,
        *,
        operation: PostProcessingOperation,
        produced_paths: tuple[str, ...],
        output_folder: 'str | None',
    ):
        self._refuse_if_bare()
        super().__init__(words, reason)
        self.operation = operation
        self.produced_paths = produced_paths
        self.output_folder = output_folder

    @staticmethod
    def _saved(produced_paths: tuple[str, ...], output_folder: 'str | None') -> str:
        """The sentence saying what the build wrote before it ended."""
        if produced_paths:
            return f'{len(produced_paths)} output(s) were saved to {output_folder}.'
        return 'Nothing was saved.'


@api_fields('excluded_inputs')
class PostProcessingFaultError(Fault, PostProcessingFailedError):
    """A post-processing build failed to produce everything it was asked for.

    Raised whether nothing or only part was produced: a group that failed,
    a group refused because its output would share a name with another's,
    or frames a video could not add. A REST problem carries only
    ``excluded_inputs``.

    Attributes:
        errors: Every item that failed and why, in order, as (item, cause)
            pairs; the message states each cause once.
        excluded_inputs: The files of each kind the build did not take, as
            a complete build's result names them; empty for an operation
            that reads no protocol folder (Quick Enhance, a cell count).
        reason: ``'post_processing_failed'`` -- the build produced nothing.
            ``'post_processing_incomplete'`` -- the build produced part of
            what it was asked for, named in ``produced_paths``.
    """

    excluded_inputs: tuple[ExcludedInput, ...]

    titles: ClassVar[dict[str, str]] = {
        'post_processing_failed': 'Post-Processing Failed',
        'post_processing_incomplete': 'Post-Processing Incomplete',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)

    def __init__(
        self,
        *,
        operation: PostProcessingOperation,
        missing: str,
        produced_paths: Iterable[str] = (),
        output_folder: 'str | None' = None,
        errors: 'Iterable[tuple[str, str]]' = (),
        excluded_inputs: 'Iterable[ExcludedInput]' = (),
    ):
        produced_paths = tuple(produced_paths)
        operation = PostProcessingOperation(operation)
        # The words lead with the operation, which the title does not name.
        super().__init__(
            f'{operation.label}: {missing} {self._saved(produced_paths, output_folder)}',
            'post_processing_incomplete' if produced_paths else 'post_processing_failed',
            operation=operation,
            produced_paths=produced_paths,
            output_folder=output_folder,
        )
        self.errors = tuple(errors)
        self.excluded_inputs = tuple(excluded_inputs)


class RecordingFinalizeError(Fault, CaptureError):
    """A recording finished but its output could not be fully assembled.

    Raised around what failed in the finish of a manual recording or of a
    protocol video step, and chained from it. Its words say what was saved
    is kept only for a recording saved as frames, each a finished file; an
    MP4 is finished at its close alone.

    Attributes:
        protocol_step: True for a protocol video step, False for a manual
            recording; each is named in its own words.
    """

    title = 'Recording Finalize Failed'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'recording_finalize_failed': None}

    def __init__(self, *, protocol_step: bool, recording_format: 'RecordingFormat'):
        kept = kept_clause(recording_format)
        if protocol_step:
            message = (
                'A video step finished but its output could not be fully assembled.'
                f'{kept} {INTERNAL_FAULT_SENTENCE}'
            )
        else:
            message = (
                'The recording finished but its output could not be fully assembled.'
                f'{kept} {INTERNAL_FAULT_SENTENCE}'
            )
        super().__init__(message, 'recording_finalize_failed')
        self.protocol_step = protocol_step


class FramesLostIn(StrEnum):
    """Where a ``VideoFramesDroppedError``'s frames were lost, which its words name."""

    MANUAL_RECORDING = 'manual_recording'
    # One protocol video step: its own report, written to the log.
    VIDEO_STEP = 'video_step'
    # Every video step of a protocol run together: the one report the run's
    # end shows.
    RUN = 'run'


@api_fields(
    'write_failures',
    'frames_skipped',
    'frames_unstamped',
    'frames_lost_at_camera',
    'frames_selected',
)
class VideoFramesDroppedError(Fault, CaptureError):
    """Frames the camera sent a recording were not all saved, so its video has gaps.

    A frame is lost when its write failed; when it came from the camera
    without its timestamp in a recording whose times are the camera's, so
    it was never kept; when it was skipped because frames waited to be
    saved while the PC's memory ran short; or when the camera numbered it
    and it never reached the recording. Every kept frame states its own
    time, so each loss shows as a gap. The recording's manifest carries the
    counts too.

    Attributes:
        write_failures: Selected frames that could not be written.
        failed_writes: Each of them as (the frame, why), in the words a
            person reads; said once per cause.
        frames_selected: Frames the recording selected.
        frames_unstamped: Frames that came without the camera's timestamp and were
            left out.
        frames_skipped: Frames skipped because this PC could not save frames as
            fast as the camera sent them.
        frames_lost_at_camera: Frames the camera sent from the recording's
            start on that never reached the recording; None for a camera
            that numbers no frames, whose losses are not known.
        lost_in: A manual recording, one protocol video step, or every video
            step of a protocol run together.

    The counts are published, so a REST problem carries them beside the
    words.
    """

    write_failures: int
    frames_selected: int
    frames_unstamped: int
    frames_skipped: int
    frames_lost_at_camera: int | None
    title = 'Video Frames Dropped'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'video_frames_dropped': None}

    def __init__(
        self,
        failed_writes: 'Sequence[tuple[str, str]]',
        frames_selected: int,
        *,
        frames_unstamped: int,
        frames_skipped: int,
        frames_lost_at_camera: int | None,
        lost_in: FramesLostIn,
    ):
        from _lumascope.modules.common_utils import causes_in_words

        failed_writes = tuple(failed_writes)
        write_failures = len(failed_writes)
        what, during, reached, gaps = {
            FramesLostIn.MANUAL_RECORDING: ('', '', 'the recording', 'the saved video has gaps'),
            FramesLostIn.VIDEO_STEP: (
                'in a video step ',
                ' during a video step',
                'the recording',
                'that video has gaps',
            ),
            FramesLostIn.RUN: (
                "in the run's video steps ",
                " during the run's video steps",
                'their recordings',
                'those videos have gaps',
            ),
        }[lost_in]
        lost = []
        if write_failures:
            lost.append(
                f'{write_failures} of {frames_selected} frame(s) {what}could not be written'
            )
        if frames_unstamped:
            lost.append(
                f'{frames_unstamped} frame(s) {what}came from the camera without their timestamps '
                'and were left out'
            )
        if frames_skipped:
            lost.append(
                f'{frames_skipped} frame(s) {what}were skipped because this PC could not save '
                'frames as fast as the camera sent them'
            )
        if frames_lost_at_camera:
            lost.append(
                f'{frames_lost_at_camera} frame(s) the camera sent{during} never reached {reached}'
            )
        said = []
        if write_failures:
            said.append(f'Not written: {causes_in_words(failed_writes)}.')
        if frames_skipped:
            said.append('A lower maximum recording frame rate avoids the skips.')
        super().__init__(
            ' '.join([f'{"; ".join(lost)}, so {gaps}.', *said]),
            'video_frames_dropped',
        )
        self.write_failures = write_failures
        self.failed_writes = failed_writes
        self.frames_selected = frames_selected
        self.frames_unstamped = frames_unstamped
        self.frames_skipped = frames_skipped
        self.frames_lost_at_camera = frames_lost_at_camera
        self.lost_in = lost_in


class RecordingFramesUnstampedError(Fault, CaptureError):
    """A recording's frames all came from the camera without their timestamps.

    In a recording whose times are the camera's frame starts, a frame
    without its tick has no time on that clock and is not kept, so a
    recording sent only such frames saved none. The camera was delivering:
    this is not a stalled camera and not an empty feed.

    Attributes:
        frames_unstamped: Frames the camera sent without their timestamps.
        protocol_step: True for a protocol video step, False for a manual
            recording.
    """

    title = 'Recording Saved No Frames'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'frames_unstamped': None}

    def __init__(self, frames_unstamped: int, *, protocol_step: bool):
        what = 'the video step' if protocol_step else 'the recording'
        super().__init__(
            f'The camera sent {frames_unstamped} frame(s) without their timestamps, so {what} '
            'saved none. Please restart LumaViewPro before recording again.',
            'frames_unstamped',
        )
        self.frames_unstamped = frames_unstamped
        self.protocol_step = protocol_step


class VideoWriterFailedError(Fault, CaptureError):
    """The recording's video writer stopped working, so the recording ended.

    Chained from what escaped the writer. Its words say what was saved is
    kept only for a recording saved as frames, each a finished file; an MP4
    is finished at its close alone. On a protocol video step the run is
    stopped too, and the run's ending carries these same words, so a caller
    reading the run's outcome reads what the person was shown.

    Attributes:
        protocol_step: True for a protocol video step, False for a manual
            recording; each is named in its own words.
    """

    title = ENDING_TITLES['video_writer_died']
    causes: ClassVar[dict[str, RefusalCause | None]] = {'video_writer_died': None}

    def __init__(self, *, protocol_step: bool, recording_format: 'RecordingFormat'):
        stopped = (
            ', so the recording and the run were stopped'
            if protocol_step
            else ' and the recording was aborted'
        )
        super().__init__(
            f'The video writer stopped working{stopped}.{kept_clause(recording_format)} '
            f'{INTERNAL_FAULT_SENTENCE}',
            'video_writer_died',
        )
        self.protocol_step = protocol_step


class RecordingDetailsNotSavedError(Fault, CaptureError):
    """A recording's details file could not be written; its frames are whole.

    Raised from the write's error, which its words state. The details file
    is the only record of the recording's channel color and measured rate,
    so a video built from these frames later falls back to grayscale and a
    default rate.

    One recording's (a manual recording, a protocol video step) says so of
    itself; a protocol run's end says it once for every video step that lost
    its file, naming the first.
    """

    title = 'Recording Details Not Saved'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'recording_details_not_saved': None}

    def __init__(self, failed: OSError, *, in_run: 'Sequence[str] | None'):
        """*in_run* is None for one recording; for a protocol run's end, each
        recording that lost its details file, *failed* being the first's error."""
        if in_run is None:
            message = (
                'The video frames are safe on disk, but the recording details file '
                f'could not be written ({system_words(failed)}). Videos built from this '
                'recording may be grayscale and use a default frame rate.'
            )
        else:
            count = len(in_run)
            more = f', and {count - 1} more' if count > 1 else ''
            message = (
                f"{count} of the run's video recordings "
                f'{"has" if count == 1 else "have"} no details file: {in_run[0]} '
                f'({system_words(failed)}){more}. Their frames are safe on disk; videos '
                'built from them may be grayscale and use a default frame rate.'
            )
        super().__init__(message, 'recording_details_not_saved')


class VideoNotFinishedError(Fault, CaptureError):
    """A video file could not be finished, so it may not open.

    Raised when the encoder's last flush or the file's close fails at the
    end of a recording or a video build (a full disk, a drive lost at the
    close), chained from what failed, whose words it states. The file is
    released either way; a recording keeps it, since it is the only copy of
    what was captured, and a video build removes it, since its source frames
    remain.

    Attributes:
        output_path: The video file that was not finished.
    """

    title = 'Video Not Finished'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'video_not_finished': None}

    def __init__(self, output_path, failed: 'OSError | FFmpegError'):
        super().__init__(
            f'The video {output_path} could not be finished ({system_words(failed)}) '
            'and may not open.',
            'video_not_finished',
        )
        self.output_path = output_path


class ImageSaveError(Fault, CaptureError):
    """An image could not be written to disk.

    Raised from the ``OSError`` of an image's write -- a missing or
    read-only folder, a full disk, a denied permission -- so the words point
    at the disk. A failure before the write (encoding, metadata)
    is not this and propagates as itself.

    Attributes:
        file_loc: The path the image was to be written to.
    """

    title = 'Image Save Failed'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'image_save_failed': None}

    def __init__(self, file_loc):
        super().__init__(
            f'Failed to save image to {file_loc}. Please check disk space and permissions.',
            'image_save_failed',
        )
        self.file_loc = file_loc


class RunFilesNotWrittenError(Fault, CaptureError):
    """A build that reads a run's images back found them not all written.

    Raised by the wait a post-run build makes on its run's writes -- the
    composite merge and the hyperstack build -- so neither builds from a
    folder that is still filling or that lost images: the artifact would be
    silently incomplete. Nothing is built. ``RunImagesNotSavedError``
    carries every reason but the first as the same facts.

    Attributes:
        reason: ``'write_batch_timeout'`` -- the run's writes did not finish
            within the time a build waits for them.
            ``'write_batch_abandoned'`` -- some of the run's writes never ran: the file writer was recovered, or
            the app shut down, while they were outstanding.
            ``'write_batch_not_taken'`` -- some of the run's images never
            reached the file writer: it was stuck, or had stopped taking
            work, when they were handed over. ``'write_batch_save_failed'``
            -- saving some of the run's images failed on disk.
            ``'write_batch_disk_full'`` -- some of the run's images were
            refused because the save drive was nearly full.
            ``'write_batch_video_unfinished'`` -- a video step's file did
            not finish.
        unfinished_video: For ``'write_batch_video_unfinished'``, the first
            video that did not finish and why, as (the video, the cause),
            which the words state.
    """

    title = 'Run Images Not Saved'
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        (
            'write_batch_timeout',
            'write_batch_abandoned',
            'write_batch_not_taken',
            'write_batch_save_failed',
            'write_batch_disk_full',
            'write_batch_video_unfinished',
        )
    )

    def __init__(
        self,
        reason: str,
        *,
        bound_s: float | None = None,
        unfinished_video: 'tuple[str, str] | None' = None,
    ):
        self.reason = reason
        self.unfinished_video = unfinished_video
        if reason == 'write_batch_timeout':
            message = (
                f"The run's images did not finish writing within {bound_s:.0f} s, "
                'so nothing was built from them.'
            )
        elif reason in ('write_batch_abandoned', 'write_batch_not_taken'):
            message = (
                "Some of the run's images were not saved, so nothing was built from the "
                'folder. Please run again.'
            )
        elif reason == 'write_batch_save_failed':
            message = (
                "Some of the run's images failed to save to disk, so nothing "
                'was built from the incomplete folder. Please check that the save '
                'drive is connected and has space.'
            )
        elif reason == 'write_batch_disk_full':
            message = (
                "Some of the run's images were not saved because the save drive "
                'was nearly full, so nothing was built from the incomplete '
                'folder. Please free space on the drive and run again.'
            )
        else:
            video, cause = unfinished_video
            message = (
                "A video step's file did not finish, so nothing was built from "
                f'the incomplete folder. {video}: {cause}'
            )
        super().__init__(message, reason)


class RunImagesNotSavedError(Fault, CaptureError):
    """Images a run captured are not on disk.

    Reported once, when the run's last write lands -- the one moment the
    count is known, since a run's images keep landing after it ends.

    Attributes:
        reason: Why images are not on disk, as ``RunFilesNotWrittenError``
            explains it.
        not_written: Images the run captured that are not on disk.
        written: Images that landed.
    """

    title = RunFilesNotWrittenError.title
    _WORDS: ClassVar[dict[str, str]] = {
        'write_batch_abandoned': 'the file writer was recovered or LumaViewPro shut down',
        'write_batch_not_taken': 'the file writer was stuck',
        'write_batch_save_failed': 'saving failed on disk',
        'write_batch_disk_full': 'the save drive was nearly full',
        'write_batch_video_unfinished': "a video step's file did not finish",
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WORDS)
    same_fact_as = (RunFilesNotWrittenError,)

    def __init__(self, *, written: int, not_written: int, reason: str):
        self.reason = reason
        super().__init__(
            f'{not_written} of the images this run captured '
            f'{"is" if not_written == 1 else "are"} not on disk ({self._WORDS[reason]}); '
            f'{written} were saved.',
            reason,
        )
        self.written = written
        self.not_written = not_written


class RunCleanupFailedError(Fault, CaptureError):
    """Steps that put the scope back after a run did not finish.

    The run's own ending stands; what failed is the restore after it, so
    the LEDs, the camera's gain and exposure or the stage may not be where
    the person expects. The run's outcome names the steps too.

    Attributes:
        steps: Each failed step's name, in the order they failed.
    """

    title = 'Run Cleanup Failed'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'cleanup_failed': None}

    def __init__(self, failures: list[tuple[str, str]]):
        lines = '\n'.join(f'  - {step}: {detail}' for step, detail in failures)
        # "ended", not "completed": a stopped or failed run is cleaned up too.
        super().__init__(
            f'Protocol ended but {len(failures)} cleanup step(s) failed:\n{lines}\n'
            'Please check LED state, camera settings, and stage position.',
            'cleanup_failed',
        )
        self.steps = [step for step, _ in failures]


class RecordIncompleteError(Fault, CaptureError):
    """Captures a run made are missing from its execution record.

    Post-processing reads the record to find a run's images, so an image
    with no row is skipped by stitching and video builds.

    Attributes:
        missing: Captures with no row.
        attempted: Captures the run attempted.
        lost: Each row the record knows it lost, as (step name, why): a
            row whose own write failed. A shortfall with none lost is the
            captures that never reached a row, such as images not written.
    """

    title = 'Protocol Record Incomplete'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'record_incomplete': None}

    def __init__(
        self,
        *,
        missing: int,
        attempted: int,
        record_name: str,
        lost: 'Sequence[tuple[str, str]]',
    ):
        """*lost* is each row the record knows it lost, as (step name, why)."""
        from _lumascope.modules.common_utils import causes_in_words

        why = f': {causes_in_words(lost)}' if lost else ''
        super().__init__(
            f'{missing} of {attempted} captures were not written to the protocol '
            f'record ({record_name}){why}. Those images, if saved, will be missing from '
            'stitching and video builds.',
            'record_incomplete',
        )
        self.missing = missing
        self.attempted = attempted
        self.lost = tuple(lost)


class RunEndedByStopNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """STOP was pressed while a run was live, or a STOP cut a move of the run, so the run ended.

    The run's outcome carries it as status ``'aborted'``, reason
    ``'stage_stopped'``, in these words, and the person is told once when the
    run ends: the run's owner may not be the one who pressed STOP (a REST
    client, the GUI's button). A STOP the run never heard ends it the same
    way once it cuts a move the run made: a client's stop of an earlier move
    of its own, which halts every axis, or a press whose tell found no run
    yet. A STOP the board did not take is reported as that failure, where
    it was sent.
    """

    title = ENDING_TITLES['stage_stopped']
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'stage_stopped': None}

    def __init__(self):
        super().__init__('The run was stopped.')


class FocusKeptNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """An Autofocus All Steps scan ended before it finished: how many steps keep the focus it found.

    Told once, by the run's focus write, when the scan was stopped or
    failed partway. Each step whose autofocus found a focus keeps it; a step
    not reached, or whose autofocus found nothing, keeps its Z. A scan whose
    write was refused because the protocol's steps changed is told that
    refusal instead ('Focus Not Written').

    Attributes:
        focused: The steps that keep a focus the scan found, a z-stack's
            slices each counted.
        steps: The protocol's steps.
    """

    title = 'Autofocus Scan Ended Early'
    notice_level = NoticeLevel.CAUTION
    causes: ClassVar[dict[str, RefusalCause | None]] = {'focus_kept': None}

    def __init__(self, *, focused: int, steps: int):
        self.focused = focused
        self.steps = steps
        if focused:
            words = (
                f'{focused} of {steps} steps were focused and keep the new focus; '
                'the others keep their Z.'
            )
        else:
            words = 'No step was focused, and the protocol is unchanged.'
        super().__init__(f'The autofocus scan ended before it finished. {words}')


class RunIncompleteError(Fault, CaptureError):
    """A run reached its end without every capture it was asked for.

    The run's outcome carries it as status ``'incomplete'``, reason
    ``'captures_failed'``, in these words; the person is told once when the
    run ends. The images that were captured are saved.

    Attributes:
        asked: Captures the run was asked for.
        captured: Captures that produced an image.
        failed_steps: The name of each step whose capture failed, in the
            order they failed.
    """

    title = ENDING_TITLES['captures_failed']
    causes: ClassVar[dict[str, RefusalCause | None]] = {'captures_failed': None}

    def __init__(self, *, asked: int, captured: int, failed: 'Sequence[tuple[str, str]]'):
        """*failed* is each failed capture's (step name, cause), in the order they failed."""
        from _lumascope.modules.common_utils import causes_in_words

        failed = tuple(failed)
        missing = asked - captured
        message = f'{missing} of the {asked} captures this run was asked for produced no image'
        if failed:
            message += f': {causes_in_words(failed)}'
        never_reached = missing - len(failed)
        if never_reached:
            message += f'; {never_reached} were never reached'
        message += '. The images that were captured are saved.'
        super().__init__(message, 'captures_failed')
        self.asked = asked
        self.captured = captured
        self.failed_steps = [step for step, _ in failed]


class RunFailedError(Fault, CaptureError):
    """The instrument ended a run: the fault that ended it, in its own words.

    Fatal: the person is told even during an unattended run, since the run
    they left is no longer running. The title and words are the run's
    ending's, so a client reading the run's outcome and one hearing this
    read the same.

    Attributes:
        reason: The ending's machine-readable cause, one of ``RunEndReason``'s
            failures a run that took a step ends with, each meaning what the
            set says: every failure but those only a start meets, with
            ``'camera_disconnected'`` in both.
    """

    fatal = True

    titles: ClassVar[dict[str, str]] = ENDING_TITLES
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(RUNNING_FAILURE_REASONS)
    same_fact_as = (VideoWriterFailedError, RunIncompleteError)

    def __init__(self, *, reason: str, message: str):
        super().__init__(message, reason)


class RunFailedToStartError(Fault, CaptureError):
    """A run was committed to and did not start, in its ending's words.

    Not fatal: it is reported after the run's cleanup has lifted the
    unattended mute, so the person who started it sees it.

    Attributes:
        reason: The ending's machine-readable cause, one of the eight
            failures a run that never took a step ends with, each meaning
            what ``RunEndReason`` says; ``'camera_disconnected'`` ends a
            running run too, as ``RunFailedError``.
    """

    titles: ClassVar[dict[str, str]] = ENDING_TITLES
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(START_FAILURE_REASONS)
    same_fact_as = (_RunStartError, CameraReadFailedError, RunFailedError)

    def __init__(self, *, reason: str, message: str):
        super().__init__(message, reason)


class RecordingStoppedError(Fault, CaptureError):
    """A manual recording was stopped before anyone asked it to stop.

    Built by the recording's own watch when the camera stops delivering
    frames, the free disk falls below what it needs or the save location
    refuses its frames, and reported where it is detected: no caller is
    waiting on a recording that is running. Its words say what was saved is
    kept only for a recording saved as frames, each a finished file; an
    MP4's close is still to run, and tells itself if it fails
    (``VideoNotFinishedError``).

    Attributes:
        reason: ``'camera_disconnected'`` -- the camera was found
            disconnected, in a recording or a run.
            ``'camera_stalled'`` -- the camera stopped delivering frames for
            longer than the recording's exposure allows.
            ``'disk_space_critical'`` -- free disk at the save location fell
            below what the recording or run needs, so it stopped to save
            what it has.
            ``'write_failed'`` -- the save location refused two frames in a
            row of a recording or of a run's video step, so it stopped; the
            message gives the operating system's reason.
    """

    titles: ClassVar[dict[str, str]] = {
        'camera_disconnected': ENDING_TITLES['camera_disconnected'],
        'camera_stalled': 'Recording Stopped',
        'disk_space_critical': ENDING_TITLES['disk_space_critical'],
        'write_failed': ENDING_TITLES['write_failed'],
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)
    same_fact_as = (RunFailedError,)
    # Each filled with the format's kept clause, and write_failed with the
    # refusal's own words, in the system's.
    _WORDS: ClassVar[dict[str, str]] = {
        'camera_disconnected': (
            'The camera stopped delivering frames, so the recording was stopped.{kept} '
            'Please check the camera connection before recording again.'
        ),
        'disk_space_critical': (
            'Free disk space fell below the safety floor, so the recording was '
            'stopped early.{kept} Please free up space before recording again.'
        ),
        'write_failed': (
            'A frame could not be saved ({cause}), so the recording was stopped.{kept}'
        ),
    }
    _WORDS['camera_stalled'] = _WORDS['camera_disconnected']

    def __init__(
        self,
        reason: str,
        *,
        recording_format: 'RecordingFormat',
        refusal: 'OSError | FFmpegError | None' = None,
    ):
        """Build the stop for *reason*; *refusal* is the write's, for ``'write_failed'`` alone.

        Raises:
            TypeError: *refusal* given for another reason, or missing for
                ``'write_failed'``, whose words are the refusal's.
        """
        if (reason == 'write_failed') != (refusal is not None):
            raise TypeError(f'a refusal is the cause of write_failed alone, not of {reason!r}')
        cause = system_words(refusal) if refusal is not None else None
        words = self._WORDS[reason].format(kept=kept_clause(recording_format), cause=cause)
        super().__init__(words, reason)


@api_fields('run_ending', 'merge_failure')
class CompositeFailedError(Fault, CaptureError):
    """A run's composite was not merged; the run's own images stand.

    Its reasons are its own: what the run ended with, or what the merge
    raised, is a field, since each is another vocabulary's string. Its
    words are its reason's, the same from every raise.

    Attributes:
        reason: ``'run_not_completed'`` -- the run ended before a composite
            was made. Otherwise the run's ``MergeReason``, why the merge
            produced no file: ``'no_run_dir'`` -- the run has no folder to
            merge from. ``'no_composite_config'`` -- the run carries no
            composite thresholds. ``'merge_wrote_no_file'`` -- the merge
            finished without writing a file. ``'merge_raised'`` -- the merge
            raised. ``'settling_raised'`` -- settling the run's outcome after it
            ended raised, so no merge was waited for.
        run_ending: The run's ending reason, for ``'run_not_completed'``;
            otherwise None.
        merge_failure: The reason of the outcome the merge failed with, for
            ``'merge_raised'`` when it had one; otherwise None.
    """

    run_ending: str | None
    merge_failure: str | None
    title = 'Composite Failed'
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        ('run_not_completed', *MergeReason)
    )

    # A merge reason's words are its member's, which a 'composite_failed'
    # ending states too.
    _WORDS: ClassVar[dict[str, str]] = {
        'run_not_completed': 'the run ended before it finished',
        **{reason: reason.words for reason in MergeReason},
    }

    def __init__(
        self,
        reason: str,
        *,
        run_ending: str | None = None,
        merge_failure: str | None = None,
    ):
        # Set first: the declared-reason check refuses an undeclared one
        # before its words are looked up.
        self.reason = reason
        super().__init__(no_composite_made(self._WORDS[reason]), reason)
        self.run_ending = run_ending
        self.merge_failure = merge_failure


class AutoGainNotSettledError(Fault, CaptureError):
    """Auto-gain locked with no usable exposure or gain from the camera.

    The previous settings were kept, so a capture taken with it had no
    exposure check.
    """

    title = 'Auto-Gain Did Not Settle'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'auto_gain_not_settled': None}

    def __init__(self):
        super().__init__(
            'Auto-gain did not finish, so any capture used the previous settings. '
            'Please check the live view, then try again.',
            'auto_gain_not_settled',
        )


class AutofocusFailedError(Fault, CaptureError):
    """An autofocus sweep chose no focus; the stage goes back to where it started.

    Attributes:
        reason: ``'no_focus_scores'`` -- the sweep got no usable focus
            score (one finite and above zero): none at the end of a pass
            so far, so nothing aims the next one, or none in the final
            pass, whose points alone place the focus. A curve's shape is
            never refused. ``'travel_exhausted'`` -- a
            window the sweep reached after it moved the stage reaches past
            Z's travel; refused before the stage moves there.
            ``'best_at_safe_max'`` -- a Find focus run's final pass scored
            highest at the objective's safe maximum Z, so it found no focus
            below that height: a focus above it, a curve still climbing and
            an empty field's noise score alike there.
            ``'unexpected_error'`` -- the sweep raised; its cause is
            chained.
    """

    title = ENDING_TITLES['autofocus_failed']
    _WORDS: ClassVar[dict[str, str]] = {
        'no_focus_scores': (
            'Autofocus got no usable focus scores -- please check the light, the exposure '
            'and that a sample is in view.'
        ),
        'travel_exhausted': (
            'Autofocus would search past the end of Z travel -- please start it further from the '
            "travel limit, or narrow the objective's autofocus range."
        ),
        'best_at_safe_max': (
            "Find focus scored highest at this objective's safe maximum Z, so it found no "
            'focus below that height.'
        ),
        'unexpected_error': f'Autofocus stopped. {INTERNAL_FAULT_SENTENCE}',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WORDS)

    def __init__(self, reason: str):
        super().__init__(self._WORDS[reason], reason)


class AutofocusOutOfTravelError(Refusal, CaptureError):
    """An autofocus whose first window reaches past Z's travel, refused before the stage moves.

    The window is centered on where Z stands, so the same autofocus started
    further from the travel limit runs. A window the sweep reaches later,
    after the stage has moved, is ``AutofocusFailedError('travel_exhausted')``.

    Attributes:
        reason: ``'out_of_travel'``.
    """

    title = ENDING_TITLES['autofocus_not_started']
    causes: ClassVar[dict[str, RefusalCause | None]] = {'out_of_travel': RefusalCause.STATE}

    def __init__(self):
        super().__init__(
            'Autofocus would search past the end of Z travel -- please start it further from the '
            "travel limit, or narrow the objective's autofocus range.",
            reason='out_of_travel',
        )


class AutofocusZNotRestoredError(Fault, CaptureError):
    """Autofocus stopped without a result and could not put a known Z back.

    The restore's target was refused, so Z is known, where the sweep parked
    it. A restore on a lost Z is not this: the fault that lost Z is told
    where it was found, and the run ends on the lost position.

    Attributes:
        reason: ``'z_left_at_search_position'``.
    """

    title = 'Z Position Not Restored'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'z_left_at_search_position': None}

    def __init__(self):
        super().__init__(
            'Could not restore Z position after autofocus stopped. '
            'Z was left at the last autofocus search position. Please check the focus before you '
            'capture.',
            'z_left_at_search_position',
        )


class RunWriteRefusedError(Refusal, CaptureError):
    """A write was handed to a run whose writes have ended.

    A run's writes end when its cleanup closes them, or when a writer
    recovery or a shutdown abandons them. A write arriving after that
    belongs to no run: taken, it would count toward the next run's files or
    land after the finished run said its files were written. The caller
    says what was not saved. Nothing broke in declining it, and the same
    write into a live run is taken, so its cause is the state.

    Attributes:
        reason: ``'run_writes_ended'`` -- the run's cleanup closed its
            writes. ``'writes_abandoned'`` -- a writer recovery or a
            shutdown abandoned the run's remaining writes.
            ``'writer_shut_down'`` -- the file lane itself no longer takes
            work.
    """

    title = 'Not Saved'

    _WHY: ClassVar[dict[str, str]] = {
        'run_writes_ended': 'the run it belongs to has ended',
        'writes_abandoned': "the run's remaining writes were given up",
        'writer_shut_down': 'the file writer has shut down',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_WHY, RefusalCause.STATE)

    def __init__(self, reason: str, what: str):
        super().__init__(f'{what} was not saved: {self._WHY[reason]}.', reason)
        self.what = what


class FileWriterNotStuckError(Refusal, Exception):
    """File-writer recovery was asked for while nothing is stuck.

    Recovery discards the images still waiting to be written, so it runs
    only when the write in flight has stopped making progress. A writer that
    is behind but moving finishes on its own; discarding its images then
    would be data loss for nothing.

    Attributes:
        reason: ``'file_writer_not_stuck'``.
        pending: The writes still outstanding when asked.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'file_writer_not_stuck': RefusalCause.STATE}
    title = 'File Writer Not Stuck'

    def __init__(self, pending: int):
        if pending:
            state = f'{pending} image(s) are still being written and the writer is making progress'
        else:
            state = 'nothing is waiting to be written'
        super().__init__(f'The file writer is not stuck: {state}.')
        self.pending = pending


class CameraStreamStalledError(Fault, CaptureError):
    """The camera stopped delivering frames while it was not known to be removed.

    A camera's link or grab loop can stall without the device being removed:
    it reports itself connected and grabbing, and no frame arrives. Nothing
    is waiting on the stream when that happens, so the imaging API reports it
    when its stream check sees the frame count stand still for ten times the
    longest exposure the camera may be using (the sensor's maximum while the
    exposure is unknown), and never less than 5 s. A pulled cable meets the same
    check first when its driver reports the removal later than that (the IDS
    SDK reports it seconds after the pull), so the words never say the camera
    is still connected.

    Attributes:
        seconds: How long no new frame had arrived when the stall was seen.
    """

    title = 'Camera Not Delivering Frames'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_stream_stalled': None}

    def __init__(self, seconds: float):
        super().__init__(
            f"The camera has delivered no new frame for {seconds:.0f} s. Please check the camera's "
            'cable and power connections; if frames do not resume, restart LumaViewPro.',
            'camera_stream_stalled',
        )
        self.seconds = seconds


class FileWriterStalledError(Fault, CaptureError):
    """A finished run's file writer stopped making progress on one of its files.

    Nobody is waiting on a run's files once it has ended, so the run engine
    reports the stall when it sees it, offering the recovery that answers it.
    The run refusal for the same stall makes the same offer: the sentences
    and the remedy below are the one wording of both.

    Attributes:
        remedy: Recovering the file writer, which gives up on the unsaved images.
    """

    title = ENDING_TITLES['file_writer_stalled']
    causes: ClassVar[dict[str, RefusalCause | None]] = {'file_writer_stalled': None}
    same_fact_as = (RunFailedError,)

    def __init__(self, run: str, stuck: str, unsaved: int):
        super().__init__(
            f'{self.stalled_sentence(run, stuck)} Recovering the file writer unlocks '
            f'LumaViewPro: {self.cost_sentence(unsaved)}',
            'file_writer_stalled',
        )
        self.remedy = self.recovery(unsaved)

    @staticmethod
    def stalled_sentence(run: str, stuck: str) -> str:
        """What stopped: *run* names the run, *stuck* the write in flight."""
        return f'{run} has stopped writing its files ({stuck}).'

    @staticmethod
    def cost_sentence(unsaved: int) -> str:
        """What recovering loses."""
        return f'its {unsaved} unsaved image(s) will be lost.'

    @staticmethod
    def recovery(unsaved: int) -> Remedy:
        """The offer that answers the stall."""
        return Remedy(
            name=RemedyName.RECOVER_FILE_WRITER,
            confirm_text=f'Discard {unsaved} unsaved and unlock',
            cancel_text='Keep waiting',
        )


class FileWriterReplacedError(Fault, CaptureError):
    """The file writer was replaced while this write ran, and nobody waits for it now.

    Given to whoever waited on the write that held the file writer when its
    recovery replaced it. The stuck write may still finish and leave its
    file; nothing will say when.
    """

    title = 'File Writer Replaced'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'file_writer_replaced': None}

    def __init__(self, stuck: str):
        super().__init__(
            f'The file writer was replaced while it was writing ({stuck}); that write may '
            'still finish and leave its file.',
            'file_writer_replaced',
        )


class FrameHandlerRemovedNotice(Notice, Exception):  # noqa: N818 -- a notice, not an error
    """The API stopped calling a frame handler that kept failing or kept running too long.

    Nothing raises it: the frame thread that removes the handler has no
    caller to raise to, so it is built to be reported. A notice -- something
    the API did that nobody asked for, not a request it declined -- so it is
    shown as a notice, its words naming what the handler's author can fix.
    A frame handler is any frame listener: a plugin's, a recording's or the
    live view's.

    Attributes:
        name: The handler's display name.
        reason: ``'handler_over_budget'`` -- the frame handler ran past its
            time budget on too many frames in a row; ``'handler_raised'`` --
            the frame handler raised on too many frames in a row, the first
            of the errors named in the words.
    """

    title = 'Frame Handler Removed'
    notice_level = NoticeLevel.CAUTION
    # Only reported, never an answer, so no reason maps to a cause.
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'handler_over_budget': None,
        'handler_raised': None,
    }

    def __init__(
        self,
        name: str,
        reason: str,
        *,
        budget_ms: int,
        drop_k: int,
        last_ms: float = 0.0,
        first_error: str | None = None,
    ) -> None:
        """*first_error* is the first of the run of errors, its type and text, for ``'handler_raised'``."""
        if (first_error is None) != (reason != 'handler_raised'):
            raise TypeError(f'first_error goes with handler_raised, not {reason!r}')
        if reason == 'handler_over_budget':
            cause = (
                f'exceeded the {budget_ms}ms budget for {drop_k} consecutive frames '
                f'(last: {last_ms:.0f}ms)'
            )
            fix = "Please reduce the handler's per-frame cost"
        else:
            cause = f'raised an error on {drop_k} consecutive frames'
            fix = f"Please fix the handler's error (the first: {first_error})"
        super().__init__(
            f"The frame handler '{name}' {cause}, so it was disabled. {fix} and "
            're-register it, or restart the application.'
        )
        self.name = name
        self.reason = reason


class PluginError(_Umbrella, Exception):
    """A plugin failed or was refused: it did not load, or it failed after loading.

    A plugin is separately versioned and may not be ours, so its failure is
    a fault for the person to hear about while the rest of the application
    carries on. A fault is chained from the plugin's exception when there is
    one, so the log record carries that traceback. Where the plugin host has
    no caller to raise to (a load, a post-processor, a callback) it reports
    the fault; a panel's run, or a post-processor's a person or client
    started, that failed raises ``PluginFailedError`` from its ``Operation``,
    to whoever started it.

    The refusals are raised to the caller: ``PluginRegistrationError`` to
    the plugin's ``register(ctx)``, by a namespace it asked for what this
    release does not give, which the loader reports as that plugin's load
    failure; ``PluginRunRefusedError`` to whoever asked for a run that was
    not started.

    Each kind's title is its class's; the words name the plugin.
    """

    words_for_person = True


class PluginNotLoadedError(Fault, PluginError):
    """Plugins found at discovery did not load, every one of them in one outcome.

    Discovery reports once, when it ends: the reporter merges notices that
    share a title within its window, so one outcome per plugin would show
    only the first of several failing together. The host chains every
    plugin's own exception, as an ``ExceptionGroup``, so the one log record
    carries each traceback.

    Attributes:
        failures: What did not load, each with its name and why, in the
            order discovery found them.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'plugin_not_loaded': None}
    title = 'Plugin Not Loaded'

    def __init__(self, failures: 'Sequence[PluginNotLoaded]'):
        super().__init__(
            ' '.join(ended(f'The "{f.name}" plugin did not load: {f.message}') for f in failures)
            + ' The rest of LumaViewPro is unaffected.'
        )
        self.failures = tuple(failures)


class PluginFailedError(Fault, PluginError):
    """A loaded plugin failed while the host was calling it.

    Attributes:
        plugin_name: The plugin that failed.
        hook: What the host was calling the plugin for.
        detail: The plugin's own account of the failure, when it gave one.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'plugin_failed': None}
    title = 'Plugin Error'

    # What became of the work a hook's failure happened in, by hook: these
    # only tell the plugin or are told by it, so the work goes on without them.
    _went_on: ClassVar[dict[str, str]] = {
        'on_stop': 'the stop went on',
        'progress': 'the run went on',
        'processor_progress': 'the run went on',
    }

    def __init__(
        self,
        plugin_name: str,
        hook: str,
        detail: str = '',
        *,
        files_left: int = 0,
        left_in: str = '',
        then_stopped: bool = False,
    ):
        """
        Args:
            plugin_name: The plugin that failed.
            hook: What the host was calling the plugin for.
            detail: The plugin's own account of the failure.
            files_left: How many files it wrote before it failed.
            left_in: The folder they are in.
            then_stopped: Whether its stop had been asked too.
        """
        went_on = self._went_on.get(hook)
        became = f', and {went_on}' if went_on else ', so that action did not complete'
        said = f' It said: {ended(detail)}' if detail else ''
        left = f' {files_left} file(s) it wrote are in {left_in}.' if files_left else ''
        asked = ' It had been asked to stop.' if then_stopped else ''
        super().__init__(
            f'The "{plugin_name}" plugin failed ({hook}){became}.{left}{asked} '
            f'The rest of LumaViewPro is unaffected.{said}'
        )
        self.plugin_name = plugin_name
        self.hook = hook
        self.detail = detail


class PluginProcessorSkippedError(Fault, PluginError):
    """A run's post-processing by a plugin did not run: the plugin was unloaded first.

    The session's close unloads plugins before it waits for the work under
    way, because unloading a plugin is what stops its own work; a
    run that finishes during that wait -- or after a host unloaded the
    plugins itself -- then hands its folder to processors no longer loaded. The folder and its images are complete; only the
    plugin's processing of it is missing, so the person is told which run
    to process again.

    Attributes:
        run: The run whose folder was not processed, by its protocol name
            or its folder.
        folder: The run's folder.
        plugin_name: The plugin whose processing did not run.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'processor_skipped': None}
    title = 'Post-Processing Skipped'

    def __init__(self, plugin_name: str, run: str, folder: str):
        super().__init__(
            f'The "{plugin_name}" plugin was unloaded before the run "{run}" finished, so '
            f'it did not process it. The images are in {folder}; please process them when '
            'the plugin is next loaded.',
        )
        self.plugin_name = plugin_name
        self.run = run
        self.folder = folder


@api_fields('plugin_name', 'run_label', 'live_plugin_name', 'live_run_label')
class PluginRunRefusedError(Refusal, PluginError):
    """A plugin's run was not started: a panel's (``PanelRegistry.start_run``) or its post-processor's (``PostProcessingAPI.start_processor``); nothing was started.

    Attributes:
        reason: ``'plugin_run_live'`` -- a plugin's run is already live, in
            this panel or another: one plugin run runs at a time.
            ``'plugin_unloaded'`` -- the plugin has been unloaded, as
            LumaViewPro's close does first. ``'runs_not_hosted'`` -- this
            plugin registry was built with no session to run on, as a
            plugin's own test builds one: it registers and checks panels,
            and runs none.
        plugin_name: The plugin whose run was asked for.
        run_label: The label of the run asked for, or the post-processor's title.
        live_plugin_name: For ``'plugin_run_live'``, the plugin whose run is
            live; None otherwise.
        live_run_label: For ``'plugin_run_live'``, the live run's label; None
            otherwise.
    """

    title = 'Plugin Run Not Started'
    plugin_name: str
    run_label: str
    live_plugin_name: str | None
    live_run_label: str | None
    causes: ClassVar[dict[str, RefusalCause]] = {
        'plugin_run_live': RefusalCause.STATE,
        'plugin_unloaded': RefusalCause.RESTART,
        'runs_not_hosted': RefusalCause.REQUEST,
    }

    def __init__(
        self,
        reason: str,
        plugin_name: str,
        run_label: str,
        *,
        live_plugin_name: str | None = None,
        live_run_label: str | None = None,
    ):
        if (reason == 'plugin_run_live') != (live_run_label is not None):
            raise TypeError(
                "PluginRunRefusedError names the live run exactly for 'plugin_run_live'"
            )
        if reason == 'plugin_run_live':
            why = (
                f'"{live_run_label}" of the "{live_plugin_name}" plugin is running. '
                'Please start it again when that ends.'
            )
        elif reason == 'plugin_unloaded':
            why = 'the plugin has been unloaded.'
        else:
            why = (
                "this plugin registry runs no runs. A session's plugins "
                '(ScopeSession.plugins) run them.'
            )
        super().__init__(f'"{run_label}" of the "{plugin_name}" plugin was not started: {why}')
        self.reason = reason
        self.plugin_name = plugin_name
        self.run_label = run_label
        self.live_plugin_name = live_plugin_name
        self.live_run_label = live_run_label


@api_fields('plugin_name', 'run_label')
class PanelRunStoppedError(Quiet, Exception):
    """A plugin panel's run ended because it was stopped: by its Stop, a client's stop or LumaViewPro's close.

    The outcome of a stopped run's ``Operation``, and what ``PanelRunInputs.ask``
    raises once the run's stop has been asked. Quiet: the person asked for
    the stop. A run function that has its own stop may raise this too; a
    run reads as stopped only when its stop was asked, whatever it raised.

    Attributes:
        reason: ``'panel_run_stopped'``.
        plugin_name: The plugin whose run was stopped.
        run_label: The run's label.
    """

    title = 'Plugin Run Stopped'
    plugin_name: str
    run_label: str
    causes: ClassVar[dict[str, RefusalCause | None]] = {'panel_run_stopped': RefusalCause.STATE}

    def __init__(self, plugin_name: str, run_label: str):
        super().__init__(f'The "{plugin_name}" run "{run_label}" was stopped.')
        self.reason = 'panel_run_stopped'
        self.plugin_name = plugin_name
        self.run_label = run_label


@api_fields('holder', 'holder_trigger', 'missing')
class HardwareCommandRefusedError(Refusal, Exception):
    """A hardware command was refused: something else has the scope, the lane is closed, or nothing is connected to take it.

    Raised to whoever made the command -- a public hardware member (LED,
    camera and motion commands), the Session's objective writers, a task
    handed to a hardware lane -- and never dropped: a command refused without a
    raise reaches no hardware and reports success. While a run, a
    diagnostic or a home holds the scope, a lane refuses any task not made under
    the holder's taking with this. While a control session is held, a
    lane refuses any task not made for its holder with
    ``ControlSessionRefusedError``, as a guarded write is refused.

    The Session's objective writers (select, slot assign and slot clear)
    raise it too while a run, a diagnostic or a home holds the scope: the run
    stamps the active objective's scale into each capture, so a change
    mid-run is a command against the run's hardware state. The Session's
    scale bar setter (``set_scale_bar_enabled``) raises it while a run, a diagnostic,
    a home or a recording holds the scope, since a run's stills are drawn
    under the setting it started with.

    A motion or LED command for hardware the scope does not have raises it
    too, and ``missing`` names the part: ``'not_connected'`` when the model
    has a motor controller and none is connected, whose remedy is the cable
    and a restart, or when no LED controller is connected; ``'axis_absent'`` when the
    scope does not have the motion part -- a Z-only scope asked for X, a
    scope with no turret asked for one, a manual scope asked for any
    motion; ``'not_on_this_scope'`` when it does not have another part -- an
    LS560 asked to light Ex589, a motor controller without fan control asked
    to drive the fan. Nothing was driven. So does a move whose drive needs a
    position the controller did not report (``'position_unread'``): the
    relative base, or Z for the backlash approach. Nothing was driven and
    the axis keeps its state. So does a fan command on a motor controller
    that would not state its fans when it came up (``'fans_not_known'``):
    which fans the unit has is not known, so nothing was sent; the board's
    words are the refusal's cause and the bring-up record's motor part.
    So does a move or a home the stage's own interlock refused before
    anything moved: ``'lid_open_before_motion'``, the lid is open, or
    ``'stage_unpowered_before_motion'``, the stage has no power; the refused
    axis is where it was, its position known.
    A capture asked of a camera that is connected but not streaming is
    refused ``'camera_not_streaming'``: nothing can deliver its frame.

    A declined request, not a fault, so it is a ``Refusal``: the lane shows
    it as a warning in its own words and logs one line without a
    traceback. The message is written for the person at the scope and
    names the holder; ``reason`` and ``member`` are for code that maps a
    refusal to a response (REST status codes, SDK branches) and for the
    log.

    Attributes:
        reason: Machine-readable refusal code.
            ``'scope_held'``, ``'not_connected'``,
            ``'camera_not_streaming'``, ``'lid_open_before_motion'`` and
            ``'stage_unpowered_before_motion'`` are explained by
            ``ProtocolRunRefusedError``, which carries them as the same fact.
            Of the commands, only a home is refused
            ``'stage_unpowered_before_motion'``: a move is not checked against
            the stage's power.
            ``'capture_in_flight'`` -- an earlier still has not finished: its
            files are still being written, for another still; the camera is
            still taking it, for a change of the shown channel or a light of
            a dark LED, which would falsify it.
            ``'files_writing_stalled'`` -- a still was asked while a finished
            run's file writer has stopped, so its files would wait behind
            the stuck write; ``ProtocolRunRefusedError`` explains it as the
            same fact, and ``remedy`` is the writer's recovery. ``'home_in_flight'`` -- another home holds the
            scope. ``'home_not_stoppable'`` -- a home drives on a motor
            controller that cannot stop one. ``'scope_disconnected'`` -- the
            scope's lanes are closed, so it takes no command until the
            application restarts. ``'monitor_ended'`` -- the motion monitor
            has ended, so nothing would judge the move.
            ``'position_unread'`` -- the move's drive needs a position the
            motor controller did not report: the relative base, or Z for the
            backlash approach.
            ``'fans_not_known'`` -- the motor controller did not state its fans
            when it came up, so no fan is read or set until the application
            restarts.
            ``'axis_absent'`` -- the scope does not have the motion part
            asked for. ``'not_on_this_scope'`` -- the scope does not have
            another part asked for, such as an LED channel or fan control.
            ``'activity_ended'`` -- the command was made under an activity
            that has ended. ``'not_the_activity'`` -- a command only the
            activity holding the scope makes was made by a caller outside
            it. ``'other_led_lit'`` -- a capture held at a channel
            would be lit by another LED, which ``RecordingRefusedError``
            explains as the same fact. ``'channel_not_shown'`` -- a still was
            asked of a channel other than the shown one;
            ``ScopeSession.show_channel`` shows it.
        member: The member or task that was refused, for the log.
        holder: The kind of activity holding the scope, when known.
        holder_trigger: The holding run's starter, for a run (``'gui'``,
            ``'rest'``, ``'api'``); None otherwise.
        missing: The part the command needed and the scope does not have,
            for ``'not_connected'``, ``'axis_absent'`` and
            ``'not_on_this_scope'``: its ``part``, with the axis, channel
            or address that says which where it is one of several; None
            otherwise.
        remedy: The file writer's recovery, for ``'files_writing_stalled'``;
            None otherwise.

    ``holder``, ``holder_trigger`` and ``missing`` are published.
    """

    holder: Holder | None
    holder_trigger: Caller | None
    missing: 'MissingPart | None'

    # A part the scope does not have is never found by asking again, and a
    # task made under a taking that has ended is never sent under it. A
    # scope whose lanes are shut, or whose motion monitor has ended, takes
    # no command again until the application restarts, and nor does a part
    # that is not connected: nothing reconnects one during a session.
    causes: ClassVar[dict[str, RefusalCause]] = {
        'scope_held': RefusalCause.STATE,
        'capture_in_flight': RefusalCause.STATE,
        'files_writing_stalled': RefusalCause.STATE,
        'home_in_flight': RefusalCause.STATE,
        'home_not_stoppable': RefusalCause.STATE,
        'scope_disconnected': RefusalCause.RESTART,
        'monitor_ended': RefusalCause.RESTART,
        'position_unread': RefusalCause.STATE,
        'fans_not_known': RefusalCause.RESTART,
        'lid_open_before_motion': RefusalCause.STATE,
        'stage_unpowered_before_motion': RefusalCause.STATE,
        'not_connected': RefusalCause.RESTART,
        'camera_not_streaming': RefusalCause.STATE,
        'axis_absent': RefusalCause.REQUEST,
        'not_on_this_scope': RefusalCause.REQUEST,
        'activity_ended': RefusalCause.REQUEST,
        'not_the_activity': RefusalCause.REQUEST,
        'other_led_lit': RefusalCause.STATE,
        'channel_not_shown': RefusalCause.STATE,
    }
    same_fact_as = (ProtocolRunRefusedError, RecordingRefusedError)

    # Keyed as ``causes`` is: a refusal for who holds the scope reads as the
    # microscope being busy; one for the hardware's state names that state.
    titles: ClassVar[dict[str, str]] = {
        'activity_ended': 'Microscope Busy',
        'not_the_activity': 'Microscope Busy',
        'capture_in_flight': 'Microscope Busy',
        'files_writing_stalled': ProtocolRunRefusedError.titles['files_writing_stalled'],
        'scope_held': ProtocolRunRefusedError.titles['scope_held'],
        'home_in_flight': 'Microscope Busy',
        'home_not_stoppable': 'Microscope Busy',
        'not_connected': ProtocolRunRefusedError.titles['not_connected'],
        'scope_disconnected': 'Not Connected',
        'camera_not_streaming': CAMERA_NOT_STREAMING_TITLE,
        'monitor_ended': 'Motion Monitor Stopped',
        'axis_absent': 'Not on This Microscope',
        'not_on_this_scope': ProtocolRunRefusedError.titles['not_on_this_scope'],
        'position_unread': 'Motor Controller Not Responding',
        'fans_not_known': 'Fans Not Known',
        'lid_open_before_motion': INTERLOCK_TITLES['lid_open'],
        'stage_unpowered_before_motion': INTERLOCK_TITLES['stage_unpowered'],
        'other_led_lit': RecordingRefusedError.titles['other_led_lit'],
        'channel_not_shown': 'Another Channel Is Shown',
    }

    def __init__(
        self,
        reason: str,
        member: str,
        holder: Holder | None = None,
        *,
        missing: 'MissingPart | None' = None,
        holder_trigger: Caller | None = None,
        message: str | None = None,
        remedy: Remedy | None = None,
    ):
        """
        Args:
            message: The sentence for ``'files_writing_stalled'``, worded by
                what judged the drain, which alone knows the run, the stuck
                write and the images a recovery loses; given for that reason
                and for no other, with its ``remedy``.
        """
        if (missing is None) != (reason not in MISSING_PART_REASONS):
            raise TypeError(f'a {reason!r} refusal takes missing= exactly when it names a part')
        if missing is not None and missing.reason != reason:
            raise TypeError(f'{missing} is refused as {missing.reason!r}, not {reason!r}')
        in_the_drains_words = reason == 'files_writing_stalled'
        if (message is not None) != in_the_drains_words or (remedy is not None) != (
            in_the_drains_words
        ):
            raise TypeError(
                f'a {reason!r} command refusal was given the sentence {message!r} and the '
                f"remedy {remedy!r}: a 'files_writing_stalled' refusal takes the drain's "
                'words and its recovery, and no other refusal takes either'
            )
        if missing is not None:
            sentence = missing.sentence
        elif message is not None:
            sentence = message
        else:
            sentence = _command_refused_sentence(reason, holder)
        super().__init__(sentence)
        self.reason = reason
        self.member = member
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger
        self.missing = missing
        self.remedy = remedy


# The refusals a stage's own interlock raises: the hardware is in a state
# that does not let it move, and the person's remedy is at the scope. The
# interlocks' one list names them.
INTERLOCK_REASONS = frozenset(REFUSED_BEFORE_MOTION.values())

# The refusals that describe the hardware's state rather than who holds the
# scope: no board, a board that did not report a position (the turret home's
# Z park) or would not state its fans, an interlock. A home refused for one of them is reported where it
# was asked for, as a missing board is; any other refusal of a home is a
# caller's defect.
HARDWARE_STATE_REASONS = (
    frozenset({'not_connected', 'position_unread', 'fans_not_known'}) | INTERLOCK_REASONS
)


@api_fields('address', 'axis', 'channel', 'part')
@dataclass(frozen=True)
class MissingPart:
    """The part a refused command needed that the scope does not have.

    The refusal's reason and its sentence are the part's (``Part``), so no
    raise words its own: a board the model has is not connected, a motion
    part -- the motors, a stage axis's motor, the turret, the XY stage --
    is absent, and every other part -- a channel, a channel's LED, an LED
    address, a feature a board lacks -- is not on this scope. A part that
    is one of several says which beside it: a stage axis's motor its
    ``axis``, a channel and a channel's LED their ``channel``, an LED board
    address its ``address``; every other part carries none.

    Attributes:
        part: The part.
        axis: The stage axis, for ``Part.AXIS``; None for every other part.
        channel: The channel, as the command named it, for ``Part.CHANNEL``
            and ``Part.CHANNEL_LED``; None for every other part.
        address: The LED board address, as the command named it, for
            ``Part.LED_ADDRESS``; None for every other part.

    Raises:
        TypeError: a part given a qualifier it does not take, or not given
            the one it takes.
    """

    part: Part
    axis: StageAxis | None = None
    channel: str | None = None
    address: int | None = None

    def __post_init__(self) -> None:
        takes = scope_parts.words_of(self.part).takes
        given = [q for q in ('axis', 'channel', 'address') if getattr(self, q) is not None]
        if given != ([takes] if takes else []):
            raise TypeError(
                f'the {self.part} part takes {takes or "no qualifier"}, given {", ".join(given) or "none"}'
            )

    @classmethod
    def of_axis(cls, axis: Axis) -> 'MissingPart':
        """The part for a motion axis, X, Y, Z or T (the turret).

        Raises:
            ValueError: ``axis`` is not one of them.
        """
        part, stage_axis = scope_parts.axis_part(axis)
        return cls(part, axis=stage_axis)

    @property
    def reason(self) -> str:
        """What the part's absence is refused as."""
        return scope_parts.words_of(self.part).reason

    @property
    def name(self) -> str:
        """The part as a sentence and the log name it: ``Ex589 LED``."""
        return self._worded(scope_parts.words_of(self.part).noun)

    @property
    def sentence(self) -> str:
        """What the person at the scope is told."""
        return self._worded(scope_parts.words_of(self.part).sentence)

    def _worded(self, words: str) -> str:
        return words.format(axis=self.axis, channel=self.channel, address=self.address)


_HOLDER_NOUNS = {
    'protocol': 'A run',
    'diagnostic': 'A diagnostic',
    'recording': 'A recording',
    'home': 'A home',
    'control': 'Remote control',
}


def the_activity_named(kind: str | None) -> str:
    """Name an activity holding the scope by its kind, to open a sentence.

    The one table every refusal and lockout sentence reads, so a kind is
    worded the same wherever it is named. 'Another activity' when the kind
    is unknown -- a holder that released before it could be read.
    """
    return _HOLDER_NOUNS.get(kind, 'Another activity')


def _command_refused_sentence(reason: str, holder: Holder | None) -> str:
    if reason == 'capture_in_flight':
        return 'A still is being taken or saved. Please try again in a moment.'
    if reason == 'home_in_flight':
        return 'The microscope is already homing. Please wait for the home to finish.'
    if reason == 'home_not_stoppable':
        return 'This microscope cannot stop a home; the home runs to its end.'
    if reason == 'activity_ended':
        return 'The activity that sent this command has ended, so the command was not sent.'
    if reason == 'not_the_activity':
        return 'Only the activity using the microscope can send this, so nothing was sent.'
    if reason == 'scope_disconnected':
        return 'The microscope has been disconnected, so the command was not sent.'
    if reason == 'monitor_ended':
        return (
            'The software that watches moves has stopped, so nothing was moved. '
            'Please restart the application.'
        )
    if reason == 'position_unread':
        return (
            'The motor controller did not report the stage position, so the move '
            'was not sent. Please try again; if it repeats, check the USB cable.'
        )
    if reason == 'fans_not_known':
        return (
            'The motor controller did not say which fans it has when it came up, so '
            'no fan was read or set. Please check its fan settings, then restart LumaViewPro.'
        )
    if reason in INTERLOCK_REASONS:
        return INTERLOCK_WORDS[INTERLOCK_OF_REFUSAL[reason]]
    if reason == 'other_led_lit':
        return (
            "An LED other than the shown channel's is lit, so nothing was captured. "
            'Please turn it off, or show its channel, then capture.'
        )
    if reason == 'channel_not_shown':
        return 'A still is taken of the shown channel. Please show the channel, then capture.'
    if reason == 'camera_not_streaming':
        return (
            'The camera is connected but is not delivering frames, so nothing was '
            "captured. Please start the camera's live feed and try again."
        )
    return f'{the_activity_named(holder)} is using the microscope. Please try again when it ends.'


@api_fields('holder', 'holder_trigger')
class DiagnosticRefusedError(Refusal, Exception):
    """A diagnostic could not take the scope: another activity holds it.

    Raised by ``ScopeSession.diagnostic_claim()`` when a run, a recording, a
    home or another diagnostic already holds the scope;
    a control session held by someone else refuses it with
    ``ControlSessionRefusedError``, as it does every lane. A diagnostic drives the
    hardware directly (homes, LED modes, forced grabs), so it runs only on a
    scope nothing else is using, and a caller told why can wait for the
    holder or stop it. Nothing was committed.

    Attributes:
        reason: Machine-readable refusal code for callers that map refusals
            to responses (REST status codes, SDK branches):
            ``'scope_held'``, as ``ProtocolRunRefusedError``
            explains it.
        message: One-sentence user-facing refusal body.
        holder: The activity kind holding the claim at refusal time.
        holder_trigger: Who started the holding run (``'gui'``, ``'rest'``,
            ``'api'``) when the holder is a run; None otherwise.

    ``holder`` and ``holder_trigger`` are published.
    """

    holder: Holder | None
    holder_trigger: Caller | None

    titles: ClassVar[dict[str, str]] = {
        'scope_held': ProtocolRunRefusedError.titles['scope_held'],
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles, RefusalCause.STATE)
    same_fact_as = (HardwareCommandRefusedError,)

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        holder: 'Holder | None' = None,
        holder_trigger: Caller | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger


class SessionClosingError(Refusal, Exception):
    """Something was asked of the session while it is closing, and was not done.

    Raised for a run, a recording, a home or a
    diagnostic while ``ScopeSession.shutdown`` runs: the close finishes the
    work already under way, then releases the hardware, so nothing new may
    start in between. Once the close has finished, nothing takes the scope
    again: a start whose own checks come first is refused by them, finding
    the scope disconnected, and any other is refused here when it takes the
    scope -- a home, or a run that passed its checks before the close
    finished. Work inside an activity already under way -- a run's video
    step under its run -- is not refused. Nothing was taken.

    Raised too for work on one of the session's own executors (the file
    writer, post-processing, the worker pool, diagnostics) that had not
    started when the executor closed, and for work put on one after it
    closed: that work was not done. And for a setting or file write asked
    once the session has closed, which would be read back and never saved.

    Attributes:
        reason: ``'session_closing'``.
        activity: The kind of activity that was refused; None for work an
            executor did not do.
        work: The work an executor did not do, for the log; None for an
            activity.
    """

    # A closing session never takes the scope again.
    title = ServerRefusedError.titles['session_closing']
    causes: ClassVar[dict[str, RefusalCause | None]] = {'session_closing': RefusalCause.RESTART}
    same_fact_as = (ServerRefusedError,)

    def __init__(self, activity: str | None, *, work: str | None = None):
        if (activity is None) == (work is None):
            raise TypeError('a SessionClosingError names an activity or a piece of work, not both')
        if activity is not None:
            sentence = f'{the_activity_named(activity)} was not started: LumaViewPro is closing.'
        else:
            sentence = 'The work was not done: LumaViewPro is closing.'
        super().__init__(sentence)
        self.activity = activity
        self.work = work


@api_fields('holder', 'holder_trigger', 'control_session_name')
class ControlSessionRefusedError(Refusal, Exception):
    """Control of the scope was not taken or used: someone else's work holds it.

    Raised when a control session is asked for while
    another one is held, while an activity holds the scope, while a setting
    or file write is still under way, or while work that has let the scope
    go is still finishing -- so a client never takes the scope over the
    operator's work, or over a write half done. While a session is held,
    it is the one refusal of anything asked for by anyone but the
    holder (``'control_session_held'``): a guarded write (a setting, a
    file), a command on a hardware lane, and the start of a run, a
    recording, a diagnostic or a home. Raised too for a request naming a control
    session that is not the live one: it was ended, or never was. Nothing
    was taken or written.

    Attributes:
        reason: ``'control_session_held'`` -- a control session is held, and
            the request is not its holder's. ``'write_in_flight'`` -- a
            setting or a file is still being written, so control is not
            taken over it half done. ``'control_session_ended'`` -- the
            request names a control session that is not the live one: it
            has ended, or was never issued. ``'scope_held'``
            (an activity holding the scope, or a run or a recording still
            ending after it let the scope go, which occupies it as it did
            while it held it), ``'files_writing'`` and
            ``'files_writing_stalled'`` (a finished run's images or video
            still being written), and ``'post_processing_running'`` (a
            build), are ``ProtocolRunRefusedError``'s to explain.
        holder: The kind of activity holding the scope, for
            ``'scope_held'``; None otherwise.
        holder_trigger: Who holds the scope: the control session's taker,
            or the holding run's starter (``'gui'``, ``'rest'``, ``'api'``);
            None when neither is known.
        control_session_name: The name of the control session that holds,
            for ``'control_session_held'``; None otherwise.
        remedy: The file writer's recovery, for
            ``'files_writing_stalled'``; else None.

    ``holder``, ``holder_trigger`` and ``control_session_name`` are published.
    """

    holder: Holder | None
    holder_trigger: Caller | None
    control_session_name: str | None

    # An id that is not the live session's never becomes it again: the
    # caller takes control anew.
    causes: ClassVar[dict[str, RefusalCause]] = {
        'control_session_held': RefusalCause.STATE,
        'scope_held': RefusalCause.STATE,
        'write_in_flight': RefusalCause.STATE,
        'files_writing': RefusalCause.STATE,
        'files_writing_stalled': RefusalCause.STATE,
        'post_processing_running': RefusalCause.STATE,
        'control_session_ended': RefusalCause.REQUEST,
    }
    same_fact_as = (HardwareCommandRefusedError, ProtocolRunRefusedError)

    titles: ClassVar[dict[str, str]] = {
        'control_session_held': UNDER_CONTROL_TITLE,
        'scope_held': ProtocolRunRefusedError.titles['scope_held'],
        'write_in_flight': 'Microscope Busy',
        'files_writing': ProtocolRunRefusedError.titles['files_writing'],
        'files_writing_stalled': ProtocolRunRefusedError.titles['files_writing_stalled'],
        'post_processing_running': ProtocolRunRefusedError.titles['post_processing_running'],
        'control_session_ended': 'Control Session Ended',
    }

    def __init__(
        self,
        reason: str,
        *,
        holder: Holder | None = None,
        holder_trigger: Caller | None = None,
        control_session_name: str | None = None,
        message: str | None = None,
        remedy: Remedy | None = None,
    ):
        """
        Args:
            message: The sentence for a file-drain reason, worded by what
                judged the drain, which alone knows the run, the stuck write
                and the images a recovery loses; given for those two reasons
                and for no other.
        """
        if (message is not None) != (reason in _CONTROL_REFUSED_IN_THE_DRAINS_WORDS):
            raise TypeError(
                f'a {reason!r} control refusal was given the sentence {message!r}: a '
                "'files_writing' or 'files_writing_stalled' refusal is worded by the drain's "
                'judgment, and no other refusal is given words'
            )
        self.reason = reason
        super().__init__(
            message
            if message is not None
            else _control_refused_sentence(reason, holder, holder_trigger, control_session_name)
        )
        self.holder = _holder(holder)
        self.holder_trigger = holder_trigger
        self.control_session_name = control_session_name
        self.remedy = remedy


# The control refusals worded by what judged the drain -- a run's images by
# ``SequencedCaptureRunner.files_still_writing``, a run's video by the
# session's finishing work -- never here.
_CONTROL_REFUSED_IN_THE_DRAINS_WORDS = frozenset({'files_writing', 'files_writing_stalled'})


def _control_refused_sentence(
    reason: str,
    holder: Holder | None,
    holder_trigger: Caller | None,
    control_session_name: str | None,
) -> str:
    if reason == 'control_session_held':
        return under_control_sentence(holder_trigger, control_session_name)
    if reason == 'scope_held':
        return (
            f'{the_activity_named(holder)} is using the microscope. Please take control when '
            'it ends.'
        )
    if reason == 'write_in_flight':
        return 'A setting or a file is being written. Please take control when it finishes.'
    if reason == 'post_processing_running':
        return 'A post-processing build is running. Please take control when it has finished.'
    return (
        'No live control session has that id: it has ended, or was never issued. '
        'Please take control again to go on.'
    )


def under_control_sentence(holder_trigger: Caller | None, control_session_name: str | None) -> str:
    """The one sentence for every refusal a held control session makes: who holds, and the way out.

    The way out is the one every asker has, since the refusal does not know
    who asks and only the window can take control back.
    """
    who = f'"{control_session_name}"' if control_session_name else 'A client'
    through = f' ({holder_trigger.words})' if holder_trigger is not None else ''
    return f'{who}{through} has control of the microscope. Please try again when it ends.'


@api_fields('argument', 'board', 'labware_id', 'limits', 'member', 'offered', 'takes')
class ArgumentRefusedError(Refusal, ValueError):
    """An argument the scope cannot act on: it breaks a fixed rule, or names an objective no turret slot holds.

    Raised by the member that owns the rule, before anything is commanded
    or stored, so every caller -- REST, the SDK, the GUI, a run's own
    engine -- is refused alike. A ``ValueError``, as the bare raises it
    replaces were, so a caller catching a bad argument keeps working.

    Attributes:
        reason: One of:

            - ``'not_offered'`` -- a value of a closed set (a ``StrEnum``)
              that is not one of ``offered``: not a member, nor a member's
              plain string, or a member the taker does not take. Values
              are exact: ``'off'`` is not ``'Off'``. Also a still's
              ``frames_summed`` above 1 under a channel that does not sum
              (``offered`` ``(1,)``), and an auto-gain arm composed for a
              channel whose kind of light offers none (``offered``, the
              channels that do).
            - ``'not_a_number'`` -- a number was needed and the value is
              not a finite one: NaN, an infinity, a ``bool`` or not a
              number at all. Every comparison with NaN is False, so a
              range check alone passes it.
            - ``'plate_frame_axis'`` -- a plate coordinate for an axis the
              plate frame does not define (``offered``: X and Y).
            - ``'well_unknown'`` -- a well label the selected plate
              (``labware_id``) does not have.
            - ``'out_of_range'`` -- a number outside the fixed rule its
              member holds it to (``takes``, in words: ``'at least 0'``, a
              whole number of at least 1, ``'from 0 to 100'``), with
              ``limits`` where the rule includes both its ends. A value past the
              attached hardware's limit is clamped to it and told
              (``'value_clamped'``), not refused.
            - ``'channel_unknown'`` -- the name is not one of this release's
              channels (``offered``, the catalog). Names are exact:
              ``'bf'`` is not ``'BF'``. A channel this model lacks is a
              name, and is refused as absent hardware, not here.
            - ``'no_channel_selected'`` -- the member needs a channel and was
              given None (``offered``, the catalog).
            - ``'led_address_unknown'`` -- an LED address that is not one of
              the attached LED board's addresses (``offered``). A ``bool`` is
              not an address.
            - ``'led_total_exceeded'`` -- a light that would take the
              currents lit across the LED board past the most the board
              drives at once (``takes``, ``capabilities.max_led_total_ma``
              in words); ``value`` is the total it would light, in mA.
              Nothing was written. The lights already on count, so REST
              answers it 409: lower or turn off another LED, or ask for
              less.
            - ``'missing_key'`` -- an argument its member reads with the
              others given was not given, or a dictionary argument lacks a
              key its member reads; ``argument`` names it, or the key's path.
            - ``'not_read'`` -- an argument given where its member does not
              read it, or a key of a dictionary argument its member does not
              read (``takes``: when it is read, in words).
            - ``'wrong_kind'`` -- an argument, or a value in a dictionary
              argument, is not of the kind its member reads (``takes``, in
              words).
            - ``'protocol_source_ambiguous'`` -- not exactly one of the
              protocol sources ``offered`` was given.
            - ``'not_a_setting'`` -- a dotted path that names no setting.
              The same fact a write is refused for as
              ``SettingRefusedError('not_a_setting')``; this type says a
              read asked it.
            - ``'has_member'`` -- a dotted path to a setting that has a read
              of its own, named in ``member`` by its path from the session,
              so one setting has one read.
            - ``'needs_simulated_scope'`` -- an argument that exists only
              on a simulated scope, given for a real one.
            - ``'needs_settings'`` -- a save file named for a bring-up
              that reads the installation's own settings, which saves to
              the installation's own file.
            - ``'needs_simulated_camera'`` -- an argument that exists only
              on the simulated camera, given for a model simulated with
              an FX2.
            - ``'needs_simulated_firmware'`` -- an argument that exists only
              on a simulated firmware (the ``firmware`` and ``realistic``
              simulator tiers, on a model with an EL-0940 board; a motor
              fan on the ``simulator_firmware`` setting ``5.0`` alone),
              given for a simulated scope whose board, named in ``board``,
              does not run it.
            - ``'exposure_not_recorded'`` -- a frame the simulated camera
              holds no exposure record for: one it did not deliver, or one
              older than the records it keeps.
            - ``'not_an_installation'`` -- a folder the caller named that
              holds no settings template, so it is not an LVP installation
              root.
            - ``'binning_size_invalid'`` -- a binning label that is not a
              positive square ``NxN``.
            - ``'fault_unknown'`` -- a simulated fault's board, or a
              device's hardware ID, that is not one of ``offered``: sets
              this scope's boards and this machine's devices decide.
            - ``'fault_bound'`` -- a simulated fault's count, fraction or
              time outside what it takes (``takes``, in words).
            - ``'not_injectable_on_board'`` -- a simulated fault the board
              that would present it cannot produce; ``argument`` names the
              ``scope.simulation`` member, ``board`` the board.
            - ``'argument_not_on_board'`` -- an argument of a simulated
              fault the board cannot take; ``board`` names the board,
              ``takes`` what it takes for that argument.
            - ``'slot_not_holding_objective'`` -- a turret slot given for
              steps naming an objective the slot does not hold now
              (``offered``: the slots that hold it).
            - ``'objective_in_several_slots'`` -- an objective to turn
              the turret to that two or more slots hold (``offered``: the
              slots), so no one slot is meant, answered by a turn by slot.
            - ``'turret_objectives_unassigned'`` -- an objective to turn
              the turret to that no slot holds (``offered``: the objectives
              the slots hold, in slot order). The same fact a run is
              refused for (``ProtocolRunRefusedError``), and answered the
              same way: assign the objective to its slot and ask again. The
              scope's state, not the request, so REST answers it 409.
            - ``'slot_required'`` -- an objective confirmed on
              a turret scope with no slot named; the confirmation records
              the glass in a slot.
            - ``'gain_range_inverted'`` -- auto-gain settings whose
              ``min_gain_db`` is above their ``max_gain_db``; ``value``
              holds the two.
            - ``'command_moves_a_motor'`` -- a diagnostic command to the
              motor board that moves, stops or repositions a motor, which
              the motion API carries so the axis and turret record stays
              true.
            - ``'command_changes_an_led'`` -- a diagnostic command to the LED
              board that changes what an LED emits, which the illumination
              API carries so the LED record stays true.
            - ``'control_name_invalid'`` -- a control session's name that is
              blank, longer than its limit or not one printable line
              (``takes``, in words): the person at the scope reads it in a
              banner beside the button that takes control back.
        argument: The name of the argument refused.
        value: What was given, as given.
        offered: The values the argument takes, where it takes a list;
            None otherwise.
        limits: The lowest and highest value the argument takes, for an
            ``'out_of_range'`` whose rule includes both its ends; None
            otherwise, a rule with one end or an end the value must be past
            (``'above 0 and at most 1'``) said in ``takes`` alone.
        takes: The value the argument takes, in words, for
            ``'out_of_range'``, ``'wrong_kind'``, ``'fault_bound'``,
            ``'argument_not_on_board'`` and ``'control_name_invalid'``, the board's total for
            ``'led_total_exceeded'``, and when it is read, for
            ``'not_read'``; None otherwise.
        board: The simulated board, in words, for
            ``'not_injectable_on_board'``, ``'argument_not_on_board'`` and
            ``'needs_simulated_firmware'``; None otherwise.
        labware_id: The ``Labware.id`` of the plate looked on, for
            ``'well_unknown'``; None otherwise.
        member: The member to read instead, for ``'has_member'``; None
            otherwise.

    ``argument``, ``offered``, ``limits``, ``takes``, ``board``,
    ``labware_id`` and ``member`` are published, so a REST problem carries
    them beside the words; the client already holds the value it sent.
    """

    argument: str
    offered: tuple[str | int, ...] | None
    limits: Limits | None
    takes: str | None
    board: str | None
    labware_id: str | None
    member: str | None
    _WORDS: ClassVar[dict[str, tuple[str, str]]] = {
        'not_offered': (
            SettingRefusedError.titles['not_offered'],
            '{argument} must be one of {offered}; {value!r} is not one.',
        ),
        'not_a_number': (
            SettingRefusedError.titles['not_a_number'],
            '{argument} must be a finite number; {value!r} is not one.',
        ),
        'plate_frame_axis': (
            'Not a Plate Axis',
            'Plate coordinates are defined for {offered} only; {argument} {value!r} is not one of them.',
        ),
        'well_unknown': (
            'Not a Well',
            '{labware_id} has no well {value!r}.',
        ),
        'out_of_range': (
            SettingRefusedError.titles['out_of_range'],
            '{argument} must be {takes}; {value!r} is outside it.',
        ),
        'channel_unknown': (
            ProtocolRunRefusedError.titles['channel_unknown'],
            '{argument} must be one of {offered}; {value!r} is not one.',
        ),
        'no_channel_selected': (
            'No Channel Selected',
            'No channel is selected; {argument} must be one of {offered}.',
        ),
        'led_address_unknown': (
            'Not an LED Address',
            "{argument} must be one of the LED board's addresses, {offered}; {value!r} is not one.",
        ),
        'led_total_exceeded': (
            'LED Total Too High',
            'The LED board drives at most {takes} across all its channels; {argument} '
            'would bring the total lit to {value} mA.',
        ),
        'missing_key': (
            'Value Missing',
            '{argument} is required and was not given.',
        ),
        'wrong_kind': (
            SettingRefusedError.titles['wrong_kind'],
            '{argument} must be {takes}; {value!r} is not.',
        ),
        'protocol_source_ambiguous': (
            'Protocol Source Ambiguous',
            'Pass exactly one of {offered}; {value} were given.',
        ),
        'binning_size_invalid': (
            'Not a Binning Size',
            '{argument} must be NxN, with N a whole number of at least 1, such as 2x2; '
            '{value!r} is not.',
        ),
        'not_a_setting': (
            SettingRefusedError.titles['not_a_setting'],
            '{argument} names no setting; {value!r} is not a dotted path to one.',
        ),
        'has_member': (
            SettingRefusedError.titles['has_member'],
            "{value!r} is read by {member}, the setting's own read; {argument} reads a "
            'setting that has none.',
        ),
        'needs_simulated_scope': (
            'Needs a Simulated Scope',
            '{argument} needs a simulated scope (simulate=True).',
        ),
        'needs_settings': (
            'Needs Settings',
            "{argument} needs settings: a bring-up that reads the installation's own "
            'settings saves them to its own file.',
        ),
        'needs_simulated_camera': (
            'Needs the Simulated Camera',
            '{argument} needs the simulated camera; this model is simulated with an FX2.',
        ),
        'needs_simulated_firmware': (
            'Needs a Simulated Firmware',
            '{argument} is read only by a simulated firmware that {board} does not run.',
        ),
        'exposure_not_recorded': (
            'No Exposure Record',
            '{argument} is not a frame the simulated camera holds a record for: one it did '
            'not deliver, or one older than the records it keeps.',
        ),
        'not_an_installation': (
            'Not an Installation',
            '{argument} is not a LumaViewPro installation root: {value!r} holds no '
            'data/settings.json template.',
        ),
        'fault_unknown': (
            'Not a Simulated Fault',
            '{argument} must be one of {offered}; {value!r} is not one.',
        ),
        'fault_bound': (
            'Not a Simulated Fault',
            '{argument} must be {takes}; {value!r} is not.',
        ),
        'not_injectable_on_board': (
            'Fault Not Injectable',
            'On {board}, {argument} is not a fault that can be injected.',
        ),
        'argument_not_on_board': (
            'Fault Not Injectable',
            '{argument} {value!r} is not taken by {board}; it takes {takes}.',
        ),
        'slot_not_holding_objective': (
            'Slot Does Not Hold That Objective',
            '{argument} must be a slot holding the objective, one of {offered}; {value!r} is not.',
        ),
        'objective_in_several_slots': (
            ProtocolRunRefusedError.titles['objective_in_several_slots'],
            '{value!r} is in turret slots {offered}; please turn the turret to the slot to use.',
        ),
        'turret_objectives_unassigned': (
            ProtocolRunRefusedError.titles['turret_objectives_unassigned'],
            '{value!r} is in no turret slot; the turret holds {offered}. Please assign it to the '
            'slot it is installed in.',
        ),
        'gain_range_inverted': (
            'Auto-Gain Range Inverted',
            '{argument} sets a minimum gain above its maximum: {value!r}.',
        ),
        'command_moves_a_motor': (
            'Command Moves a Motor',
            '{argument} {value!r} moves, stops or repositions a motor, which the diagnostics '
            'channel does not carry: use the motion API (home, move_turret, move_xy, move_z, '
            'stop_motion), which keeps the axis and turret record.',
        ),
        'command_changes_an_led': (
            'Command Changes an LED',
            '{argument} {value!r} changes what an LED emits, which the diagnostics channel does '
            'not carry: use the illumination API (led_on, led_off, leds_off) or '
            'run_led_selftest, which keep the LED record.',
        ),
        'not_read': (
            'Value Not Used',
            '{argument} is read only {takes}; leave it out.',
        ),
        'slot_required': (
            'Turret Slot Not Named',
            '{argument} is needed on a scope with a turret: the confirmation records the '
            'objective in a slot.',
        ),
        'control_name_invalid': (
            'Not a Control Session Name',
            '{argument} must be {takes}; {value!r} is not.',
        ),
    }
    titles: ClassVar[dict[str, str]] = {reason: title for reason, (title, _) in _WORDS.items()}
    # Every reason is the request's but three: an objective no slot holds, or
    # two or more hold, is the turret's assignment, which the scope's state
    # holds and a retry after assigning it meets, as a run's start is
    # refused for it; and a light past the LED board's total is refused for
    # the lights already on, which a retry after lowering one meets.
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        **dict.fromkeys(_WORDS, RefusalCause.REQUEST),
        'led_total_exceeded': RefusalCause.STATE,
        'objective_in_several_slots': RefusalCause.STATE,
        'turret_objectives_unassigned': RefusalCause.STATE,
    }
    same_fact_as = (
        SettingRefusedError,
        ProtocolRunRefusedError,
    )

    def __init__(
        self,
        reason: str,
        *,
        argument: str,
        value: object,
        offered: tuple[str | int, ...] | None = None,
        limits: Limits | None = None,
        takes: str | None = None,
        board: str | None = None,
        labware_id: str | None = None,
        member: str | None = None,
    ):
        self.reason = reason
        _, words = self._WORDS[reason]
        if reason == 'out_of_range' and takes is None and limits is not None:
            # A rule with two ends is said by them.
            takes = f'from {_figures(limits.min)} to {_figures(limits.max)}'
        if ('{offered}' in words) != (offered is not None):
            raise TypeError(
                f'ArgumentRefusedError({reason!r}) takes offered values exactly when its words name them'
            )
        if limits is not None and reason != 'out_of_range':
            raise TypeError(
                f"ArgumentRefusedError({reason!r}) takes no limits: only 'out_of_range' has them"
            )
        for name, given in (('takes', takes), ('board', board), ('labware_id', labware_id)):
            if ('{' + name + '}' in words) != (given is not None):
                raise TypeError(
                    f'ArgumentRefusedError({reason!r}) takes {name} exactly when its words name it'
                )
        if ('{member}' in words) != (member is not None):
            raise TypeError(
                f'ArgumentRefusedError({reason!r}) takes a member exactly when its words name it'
            )
        super().__init__(
            words.format(
                argument=argument,
                # A member of a closed set is named by its word, as a caller
                # writes it; its repr is the class's, not the caller's.
                value=str(value) if isinstance(value, StrEnum) else value,
                offered=_offered_words(offered or ()),
                takes=takes,
                board=board,
                labware_id=labware_id,
                member=member,
            )
        )
        self.argument = argument
        self.value = value
        self.offered = offered
        self.limits = limits
        self.takes = takes
        self.board = board
        self.labware_id = labware_id
        self.member = member


@api_fields('member', 'argument', 'declared')
class ArgumentTypeRefusedError(Refusal, TypeError):
    """An argument whose type its member does not take, refused before the member runs.

    Raised by the ``@api`` door for every caller alike -- the GUI, a
    script, a plugin, a member calling another -- from the
    member's own annotation, so the body never meets a value of another
    type. A ``TypeError``, as Python raises for a call it cannot take. The
    door judges the type only: a number's range and finiteness, a name's
    membership and a dictionary's contents stay their member's. A record
    a caller builds for a member (``SimulatedScope``) asks the door's
    checks of its own fields as it is built, and raises this for a field.

    Attributes:
        reason: ``'wrong_argument_type'``.
        member: The member called, as ``Class.member``; for a record's
            field, the record's class.
        argument: The name of the argument refused, or of the field.
        declared: The type the member takes, as its annotation reads.
        value: What was given, as given.
    """

    member: str
    argument: str
    declared: str
    causes: ClassVar[dict[str, RefusalCause | None]] = {'wrong_argument_type': RefusalCause.REQUEST}
    title = 'Wrong Type of Argument'

    def __init__(self, *, member: str, argument: str, declared: str, value: object):
        shown = repr(value)
        if len(shown) > 80:
            shown = shown[:77] + '...'
        super().__init__(
            f'{member} takes {argument} as {declared}; {shown} is {a_type_named(value)}.'
        )
        self.member = member
        self.argument = argument
        self.declared = declared
        self.value = value


class PositionUnit(StrEnum):
    """The unit a refused move's request and limits are in."""

    UM = 'um'
    MM = 'mm'
    SLOT = 'slot'


# The unit each quantity a move refusal names is in: a stage position or
# distance in um, a plate position in mm, a turret slot by its number.
_UNIT_OF_QUANTITY: dict[str, PositionUnit] = {
    'position': PositionUnit.UM,
    'distance': PositionUnit.UM,
    'plate position': PositionUnit.MM,
    'slot': PositionUnit.SLOT,
}


@api_fields('axis', 'requested', 'unit', 'limits')
# ``bound`` and ``quantity`` are an optional argument each rather than a
# second exception class: the refusal is the same event, and only the
# sentence differs. ``unit`` is derived from ``quantity``, never passed, so
# the two cannot disagree. The words state a plate position to two decimals,
# since one converted from a click is a float of sixteen digits; the
# attributes keep the exact values.
class PositionOutOfRangeError(Refusal, ValueError):
    """An absolute move was commanded beyond the axis's travel.

    The move is not made: the stage is not sent to the nearest limit
    in place of the position asked for. The message names the axis, the
    request and the range that refused it, rounded to two decimals;
    ``requested`` and ``limits`` are exact. Correct the move from them and
    ``unit``, which a REST problem carries too. Also a ``ValueError``.

    Attributes:
        axis: The axis whose position or distance was refused.
        requested: What was asked for, in ``unit``.
        unit: The unit of ``requested`` and ``limits``, read from the
            quantity refused: ``'um'`` for a stage position or distance,
            ``'mm'`` for a plate position, ``'slot'`` for a turret slot.
        limits: The lowest and highest value ``bound`` allows, in ``unit``.
        bound: Which limit refused it: ``'travel range'``, the axis's own;
            ``'reachable range'``, the plate positions the stage reaches;
            ``'turret slots'``; or ``'safety limit'``, 1 m either way, which
            refuses a distance to move by before the travel range is asked.
        quantity: What was refused: ``'position'``, ``'distance'``,
            ``'plate position'`` or ``'slot'``.
    """

    axis: Axis
    requested: float
    unit: PositionUnit
    limits: Limits

    # The travel is the model's, fixed for the scope's life, so a target
    # outside it is refused every time it is sent.
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'position_out_of_range': RefusalCause.REQUEST
    }
    title = 'Position Out of Range'

    def __init__(
        self,
        axis: Axis,
        requested: float,
        low: float,
        high: float,
        bound: str = 'travel range',
        quantity: str = 'position',
    ):
        unit = _UNIT_OF_QUANTITY[quantity]
        # A measure is read in its unit; a slot is a count the quantity
        # already names ("T slot 7"), so a unit after it would repeat it.
        stated_unit = '' if unit == PositionUnit.SLOT else f' {unit}'
        super().__init__(
            f'{axis} {quantity} {_as_stated(requested)}{stated_unit} is outside the {bound} '
            f'{_as_stated(low)} to {_as_stated(high)}{stated_unit}.'
        )
        self.axis = Axis(axis)
        self.requested = requested
        self.unit = unit
        self.limits = Limits(low, high)
        self.bound = bound
        self.quantity = quantity


def _as_stated(value: object) -> str:
    """A number as a refusal's sentence states it: a whole number as one, any other to two decimals.

    Anything that is not a number, a bool included (an int in Python, so
    ``True`` would read as 1), is stated as given: a turret slot is refused
    whatever was sent for it.
    """
    if not is_real_number(value):
        return str(value)
    if is_integer_number(value):
        return str(int(value))
    number = float(value)
    if math.isfinite(number) and number.is_integer():
        return str(int(number))
    return f'{number:.2f}'


def _names(names: list[str]) -> str:
    """Axis names as a person lists them: "Z", "X and Y", "X, Y and Z"."""
    return names[0] if len(names) == 1 else f'{", ".join(names[:-1])} and {names[-1]}'


def describe_unknown_positions(axes: dict[str, str]) -> str:
    """Say which axes do not know their position, in the words a user acts on.

    One wording for every refusal and ending that names an unknown
    position -- a run's start refusal, its mid-run ending, and a refused
    move or save -- so they never describe the same state differently. A
    homing axis is named apart from a lost one because the user does
    different things about them: wait for the one, home the other.

    Args:
        axes: Axis name to state, as ``MotionAPI.axes_without_position``
            answers it. Must not be empty.

    Returns:
        str: A clause such as "Z is still homing; the X and Y positions
            are unknown", with no leading capital or closing full stop, so
            each caller ends it with the action its own situation needs.
    """

    homing = [axis for axis, state in axes.items() if state == AxisState.HOMING]
    lost = [axis for axis, state in axes.items() if state != AxisState.HOMING]
    parts = []
    if homing:
        parts.append(f'{_names(homing)} {"is" if len(homing) == 1 else "are"} still homing')
    if lost:
        parts.append(
            f'the {_names(lost)} position{"" if len(lost) == 1 else "s"} '
            f'{"is" if len(lost) == 1 else "are"} unknown'
        )
    return '; '.join(parts)


def sentence_start(clause: str) -> str:
    """*clause* as a sentence's start: its first character upper-cased, nothing else.

    Never ``str.capitalize()``, which lower-cases the rest and so changes a
    name inside the clause ('the Z-stack run' would read 'The z-stack run').

    Args:
        clause: Words written to follow other words, e.g. 'the Z-stack run'.

    Returns:
        str: e.g. 'The Z-stack run'; an empty clause unchanged.
    """
    return clause[:1].upper() + clause[1:]


def sentence_end(words: str) -> str:
    """*words* ending a sentence: a full stop added unless one already ends them.

    Args:
        words: A sentence, or the clause that ends one.

    Returns:
        str: e.g. 'it is not a text file.'; words ending in '.', '?' or '!'
            unchanged.
    """
    return words if words.endswith(('.', '?', '!')) else f'{words}.'


# The end of an unknown-position refusal whose caller names no next step:
# "Please home the scope, then try again." One default for the refusal and every
# read that raises it.
TRY_AGAIN = 'try again'


def unknown_positions_sentence(axes: dict[str, str], then: str) -> str:
    """The whole refusal a user reads: what is unknown, and what to do about it.

    Args:
        axes: Axis name to state, as ``MotionAPI.axes_without_position``
            answers it. Must not be empty.
        then: What the user does once the scope knows its position, ending
            the sentence (e.g. ``'move it'``, ``'add the step'``).

    Returns:
        str: e.g. "The X and Y positions are unknown. Please home the scope,
            then move it." -- or, when every axis named is still homing,
            "Please wait for the home to finish" in place of "Please home
            the scope".
    """
    clause = describe_unknown_positions(axes)
    waiting = all(state == AxisState.HOMING for state in axes.values())
    remedy = 'Please wait for the home to finish' if waiting else 'Please home the scope'
    return f'{sentence_start(clause)}. {remedy}, then {then}.'


@api_fields('axes_without_position')
class AxisStateUnknownError(Refusal, Exception):
    """An axis whose position is not known was asked to move, or to be recorded.

    Raised to a move while any axis of the scope is ``UNKNOWN``, whichever
    axis was asked to move: a home failed, the board vanished mid-move, or
    a move stalled out. Home the scope and send it again. Also raised when
    a position is about to be saved (a step, a focus, a bookmark) while
    an axis does not know where it is: the cached number is the last one
    the axis reported, real-looking and no longer true.

    Nothing moves past it: the operations that clear the state it guards,
    the whole-scope home and the Z home, drive without passing the gate.
    The turret home parks Z, which is a move, so it is refused too.

    The message names every axis in one sentence, so a refusal of a
    several-axis move reads as one.

    Attributes:
        reason: ``'position_unknown'``; a home answers it
            (``MotionAPI.start_home``, or the startup motion,
            ``ScopeSession.startup_motion``).
        axes_without_position: Every refused axis, mapped to its
            ``AxisState``, in the scope's axis order; never empty.

    ``axes_without_position`` is published, so a REST problem carries the
    axes beside the words, as a run's ``ProtocolRunRefusedError`` does.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'position_unknown': RefusalCause.STATE}
    same_fact_as = (ProtocolRunRefusedError,)
    title = ProtocolRunRefusedError.titles['position_unknown']

    axes_without_position: dict[Axis, AxisState]

    def __init__(self, axes_without_position: dict[Axis, AxisState], then: str = TRY_AGAIN):
        """Build the refusal for ``axes_without_position``.

        Args:
            axes_without_position: Axis to state for every axis refused.
                Must not be empty.
            then: What the user does once the scope knows its position,
                ending the sentence (e.g. ``'save the focus'``); by
                default ``'try again'``.
        """
        if not axes_without_position:
            raise TypeError('an unknown position names the axes without one, and none was given')
        self.axes_without_position = axis_states(axes_without_position)
        super().__init__(unknown_positions_sentence(self.axes_without_position, then))


class XyCalibrationRefusedError(Refusal, ValueError):
    """An XY calibration was refused: the two centered places do not calibrate the stage. The calibration in use stands.

    Attributes:
        reason: ``'corners_do_not_fit'`` -- the places of wells A1 and AF48
            are not as far apart as the plate's two corner wells: another
            well was centered, or the plate is not seated flat.
            ``'a1_not_centered'`` -- A1's place is where the scope puts the
            well, where ``MotionAPI.start_move_to_calibration_well`` sends
            the stage, so nobody centered it.
            ``'af48_not_centered'`` -- AF48's place is the one A1's predicts,
            where ``MotionAPI.start_move_to_calibration_well`` sends the
            stage, so nobody centered it and it checks nothing.
            ``'index_position_changed'`` -- the index positions are not the
            ones the two places were read under, so the places are in
            another frame.
    """

    causes: ClassVar[dict[str, RefusalCause]] = {
        'corners_do_not_fit': RefusalCause.REQUEST,
        'a1_not_centered': RefusalCause.REQUEST,
        'af48_not_centered': RefusalCause.REQUEST,
        'index_position_changed': RefusalCause.REQUEST,
    }
    title = 'XY Calibration Not Changed'
    _SENTENCES: ClassVar[dict[str, str]] = {
        'corners_do_not_fit': (
            'The two wells centered are not corner wells A1 and AF48 of the 1536 well plate, '
            'or the plate is not seated flat. Please seat the plate and center both wells again.'
        ),
        'a1_not_centered': (
            'Well A1 was not centered. Please center it under the crosshairs, then try again.'
        ),
        'af48_not_centered': (
            'Well AF48 was not centered. Please center it under the crosshairs, then accept.'
        ),
        'index_position_changed': (
            'The XY calibration changed after these wells were centered. '
            'Please center both wells again.'
        ),
    }

    def __init__(self, reason: str):
        super().__init__(self._SENTENCES[reason])
        self.reason = reason


class AxisMovingError(Refusal, Exception):
    """A position to keep was asked for while an axis it records is moving.

    While an axis moves, the number it answers is the place it left until
    the motion monitor first reads it after the move's write, then the
    monitor's last poll, so a focus, a bookmark or a step saved then
    records a place the axis was passing through, real-looking and never
    where it stopped. The state and the number are read in one snapshot,
    so a move that ends between the two cannot pass a number taken while
    it ran.

    A moving axis knows its frame and needs only to stop; the user waits,
    never homes.

    Attributes:
        reason: ``'axis_moving'``.
        axes: Every moving axis asked for, in the order asked, each an
            ``Axis``.
        axis: The first of them, for a Python caller that branches on a
            single axis; a REST problem carries neither.
    """

    title = 'Axis Moving'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'axis_moving': RefusalCause.STATE}

    def __init__(self, axes: Iterable[Axis]):
        """Build the refusal for ``axes``.

        Args:
            axes: Every moving axis. Must not be empty.
        """
        axes = [Axis(axis) for axis in axes]
        moving = 'is' if len(axes) == 1 else 'are'
        them = 'it' if len(axes) == 1 else 'them'
        super().__init__(
            f'{_names(axes)} {moving} still moving. Please wait for {them} to stop, then try again.'
        )
        self.axes = axes
        self.axis = axes[0]


class MoveNotCompletedError(_Umbrella, Exception):
    """A move ended without its axis arriving at the target.

    A waited move that returns means the axis arrived; this move could not
    say that, so it raises instead of reporting a position nobody reached.
    ``except MoveNotCompletedError`` catches every way a move ends short;
    the child raised says which, and its kind with it: ``MoveFaultError``
    when the move failed, ``MoveStoppedError`` when a stop ended it,
    ``MoveSupersededError`` when a later command did, and
    ``MoveBehindAFailureError`` for a person's request queued behind
    their own move that failed.

    Attributes:
        axis: The axis whose move did not complete, an ``Axis``; for
            ``MoveBehindAFailureError``, the axis of the failed move that
            answers the request.
        reason: The child's code for how the move ended.
    """

    _SENTENCES: ClassVar[dict[str, str]]

    def __init__(self, axis: Axis, reason: str):
        self._refuse_if_bare()
        super().__init__(
            f'The {axis} move did not complete: ' + self._SENTENCES[reason].format(axis=axis)
        )
        self.axis = Axis(axis)
        self.reason = reason


class MoveFaultError(Fault, MoveNotCompletedError):
    """A move failed: the motor may have traveled any part of the way.

    Attributes:
        reason: ``'driver_failed'`` -- the motor board did not take the
            command (chained from the driver's error). ``'driver_fault'`` --
            the board refused it because the axis's motor driver, the chip
            that drives the motor, failed the board's check
            (``diagnostics.motor_info.drivers``). ``'stalled'`` --
            the motion monitor gave the axis up: its position stopped
            changing short of its target, and the stage was halted.
            ``'monitor_ended_mid_move'`` -- the motion monitor ended while the
            axis moved, so nothing could judge the move. ``'board_lost'`` -- the
            motor board was lost while the axis moved: found by the drive's
            own command or by the motion monitor.
            ``'faulted'`` -- something else set the axis UNKNOWN during
            the move, carrying no fault of its own, with no stop before it.
            ``'position_unread_after_move'`` -- the board did not report
            where the axis is: within the stall window after it reported the
            axis arrived, or when a home read every axis's position.
            ``'status_unread'`` -- the board did not report whether the
            axis arrived, within the stall window. Each leaves the axis
            UNKNOWN.
    """

    words_for_person = True
    _SENTENCES: ClassVar[dict[str, str]] = {
        'driver_failed': (
            'the motor board did not take the command. The {axis} position is now '
            'unknown -- please home the scope before moving it again.'
        ),
        'driver_fault': (
            'the motor board reports that the driver of the {axis} motor has failed. The '
            '{axis} position is now unknown -- please send a support report to Etaluma support.'
        ),
        'stalled': (
            'it stopped moving before it reached its target, and the stage was '
            'halted. Please check for an obstruction, then home the axis and retry.'
        ),
        'monitor_ended_mid_move': (
            'the software that watches moves stopped while it moved. The {axis} '
            'position is now unknown -- please restart the application before moving it again.'
        ),
        'board_lost': (
            'the motor board was lost while it moved, so the move was aborted. '
            'Please check the USB cable, then restart LumaViewPro.'
        ),
        'faulted': (
            'it stalled or the board was lost during the move. The {axis} position '
            'is now unknown -- please home the scope before moving it again.'
        ),
        'position_unread_after_move': (
            'it stopped, but the motor board did not report where. The {axis} '
            'position is now unknown -- please home the scope before moving it again.'
        ),
        'status_unread': (
            'the motor board did not report whether it arrived. The {axis} '
            'position is now unknown -- please home the scope before moving it again.'
        ),
    }

    titles: ClassVar[dict[str, str]] = {
        'driver_failed': 'Motor Command Failed',
        'driver_fault': 'Motor Driver Failed',
        'faulted': 'Move Did Not Complete',
        'stalled': 'Motor Axis Stalled',
        'monitor_ended_mid_move': 'Motion Monitor Stopped',
        'board_lost': 'Motor Board Disconnected',
        'position_unread_after_move': 'Motor Position Unknown',
        'status_unread': 'Motor Position Unknown',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)

    def __init__(self, axis: Axis, reason: str):
        super().__init__(axis, reason)


class MoveStoppedError(Notice, MoveNotCompletedError):
    """A move was ended before it arrived by a stop: nothing failed.

    A notice: the person whose move someone else stopped is told so, as
    information, and a REST caller is answered 409. The axis is where the
    stop left it, which its position reports; after the scope is closed its
    position is unknown. A move a later command ended is
    ``MoveSupersededError``.

    Attributes:
        reason: ``'stopped'`` -- a stop sent while it moved ended it:
            ``stop_motion``, or the close's, even one the board did not take
            (that failure is reported once, as itself); a turret is then in
            no known slot. ``'lid_open_mid_move'`` -- the lid was opened while
            it moved, and the stage stopped every axis: no one's Stop, and a
            run that meets it ends naming the lid.
    """

    _SENTENCES: ClassVar[dict[str, str]] = {
        'stopped': 'the motors were stopped before it arrived.',
        STOPPED_MID_MOVE['lid_open']: (
            "the microscope's lid was opened, so the stage stopped where it was. "
            'Please close the lid to move it again.'
        ),
    }
    titles: ClassVar[dict[str, str]] = {
        'stopped': ENDING_TITLES['stopped'],
        STOPPED_MID_MOVE['lid_open']: INTERLOCK_TITLES['lid_open'],
    }
    # The lid ends a move nobody stopped and needs the person; a stop only
    # reports what someone asked for.
    notice_levels: ClassVar[dict[str, NoticeLevel]] = {
        'stopped': NoticeLevel.NONE,
        STOPPED_MID_MOVE['lid_open']: NoticeLevel.WARNING,
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)


class ClampedToTravel(Quiet, Exception):  # noqa: N818 -- a quiet outcome, not an error
    """A person's gesture whose target was past the end of an axis's travel went to that end instead.

    Reported, never raised, by the members a person drives the stage with by
    hand: ``start_jog`` once per jog that moved toward the end,
    ``start_center_on`` once per axis that moved toward the end, and
    ``start_move_to_plate_nearest`` once per axis whose target was held.
    Quiet: the person is watching the stage, for whom "as far as it goes"
    is what the gesture asks, and one shown outcome per wheel tick or click
    would stop the gesture it answers. A caller reads where the stage ended
    from ``axis_positions``.

    Attributes:
        reason: ``'clamped_to_travel'``.
        member: The member whose target was held.
        axis: The axis held.
        asked_um: The target the gesture asked for.
        end_um: The end of travel it went to.
    """

    title = 'Stopped at the End of Travel'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'clamped_to_travel': RefusalCause.REQUEST}

    def __init__(self, member: str, axis: StageAxis, asked_um: float, end_um: float):
        super().__init__(
            f'{member}: {axis} asked for {asked_um:.1f} um, past the end of travel, '
            f'and went to {end_um:.1f} um'
        )
        self.member = member
        self.axis = axis
        self.asked_um = asked_um
        self.end_um = end_um


class MoveSupersededError(Quiet, MoveNotCompletedError):
    """A move was ended before it arrived by a later command on its axis: nothing failed.

    Quiet: whoever gave the later command asked for it, and that command's
    own outcome says where the axis went, so the move it replaced is
    logged and shown to nobody -- a jog held down, a center asked again
    mid-move. A REST caller is answered 409. Not a ``MoveStoppedError``,
    which is told to the person whose move it ended; ``except
    MoveNotCompletedError`` catches both.

    Attributes:
        reason: ``'superseded'`` -- another move or a home took the axis
            before this one arrived; also a new target that ended a move
            ``SimulationAPI.start_hold_axis`` held.
    """

    title = 'Move Superseded'
    _SENTENCES: ClassVar[dict[str, str]] = {
        'superseded': 'another command on the {axis} axis was given before it arrived.',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)


class MoveBehindAFailureError(Quiet, MoveNotCompletedError):
    """A person's request, asked while an earlier move of theirs was under way, met that move's failure: it is not run.

    Quiet: the failure lost the axis's position and was shown to that
    person when it happened, so a request of theirs queued behind it, asked
    while the position was still known, is answered by that failure rather
    than by a second message. Raised only to a request from a window
    (``Caller.GUI``) running on the motion lane, behind a move of a window's
    that ended ``'faulted'``. A request asked after the loss, or behind a
    failure a window was not shown, is refused ``AxisStateUnknownError``.
    ``except MoveNotCompletedError`` catches it.

    Attributes:
        axis: The axis whose failed move answers the request, which need not
            be the axis the request drives.
        reason: ``'behind_a_failure'``.
    """

    title = ProtocolRunRefusedError.titles['position_unknown']
    _SENTENCES: ClassVar[dict[str, str]] = {
        'behind_a_failure': (
            'a request asked while it was under way is not run, and the failure '
            'already told is its answer.'
        ),
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)


# ``TimeoutError`` is the last base, so its ``OSError`` constructor never
# reads the axis and reason as an errno.
class MoveWaitExpiredError(MoveNotCompletedError, Quiet, TimeoutError):
    """The caller's own wait ran out with the axis still moving: nothing failed.

    A ``TimeoutError``, as a caller's own wait expiring always is, and quiet:
    the move goes on, and the axis keeps the state its own move gives it.

    Attributes:
        reason: ``'still_moving'``.
    """

    title = 'Still Moving'
    _SENTENCES: ClassVar[dict[str, str]] = {
        'still_moving': 'the {axis} axis was still moving when the wait ran out of time.',
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)


class HoldEndedError(Notice, Exception):
    """A simulated hold on an axis ended before its move reached it: nothing failed.

    Raised by the operation ``SimulationAPI.start_hold_axis`` returns, which is
    otherwise done once the held move has halted at the hold. A notice, as
    a stopped move is: the hold's caller acted on a move that was already
    over, and a REST caller is answered 409.

    Attributes:
        axis: The axis the hold was on, an ``Axis``.
        reason: ``'stopped'`` -- a STOP ended the move, or came before it.
            ``'homed'`` -- a home of the axis ended it.
            ``'released'`` -- the hold was cleared (``clear``) before the
            move reached it. A new target on the axis that ended the held
            move is ``MoveSupersededError``, as it is for any move.
    """

    _SENTENCES: ClassVar[dict[str, str]] = {
        'stopped': 'the motors were stopped first.',
        'homed': 'the {axis} axis was homed.',
        'released': 'the hold was cleared.',
    }
    titles: ClassVar[dict[str, str]] = {
        'stopped': MoveStoppedError.titles['stopped'],
        'homed': 'Hold Ended',
        'released': 'Hold Ended',
    }
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_SENTENCES, RefusalCause.STATE)
    same_fact_as = (MoveStoppedError,)

    def __init__(self, axis: Axis, reason: str):
        super().__init__(
            f'The hold on {axis} ended before its move reached it: '
            + self._SENTENCES[reason].format(axis=axis)
        )
        self.axis = Axis(axis)
        self.reason = reason


class LaneCallStillRunningError(Fault, Exception):
    """The caller is no longer waiting for a call that has not finished.

    The call may still finish: nothing says it failed, nor that it will not
    change the scope after this. A fault, never a ``TimeoutError``, which
    means only that the caller's own wait ran out.

    Attributes:
        reason: ``'call_overran'`` -- the API's own bound on the call ran
            out: the hardware has stopped answering or is slower than the
            bound allows. ``'lane_closed'`` -- the lane carrying the call
            closed while the call ran: the scope disconnected, or
            LumaViewPro closed.
        member: The API member whose call is still running.
        timeout_s: The bound that ran out, for ``'call_overran'``; None
            otherwise.
    """

    words_for_person = True
    title = 'Still Running'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'call_overran': None, 'lane_closed': None}

    def __init__(self, reason: str, member: str, timeout_s: float | None = None):
        if (timeout_s is None) != (reason == 'lane_closed'):
            raise TypeError(f'{reason!r} takes timeout_s exactly when a bound ran out')
        if reason == 'call_overran':
            sentence = (
                f'{member} did not finish within {_figures(timeout_s)} s and may still finish.'
            )
        else:
            sentence = f'{member} was still running when its lane closed, and may still finish.'
        super().__init__(f'{sentence} Please check the scope before asking again.')
        self.reason = reason
        self.member = member
        self.timeout_s = timeout_s


class MotorStopFailedError(Fault, Exception):
    """The motor STOP command failed, so the stage may still be moving.

    Raised by ``stop_motion`` when the board did not take the STOP, chained
    from the driver's error. A failure, not a refusal: the STOP was sent
    and nothing vouches that it landed. A move being waited for at the time
    does not answer that it arrived.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'motor_stop_failed': None}

    words_for_person = True
    title = 'Motor Stop Failed'

    def __init__(self):
        super().__init__(
            'The motor STOP command failed. If the stage is still moving, '
            'please power-cycle the microscope.'
        )


class DisconnectStep(StrEnum):
    """What the scope's shutdown does to a board: the LEDs' off, the motor STOP, the board's own disconnect."""

    LEDS_OFF = 'leds_off'
    MOTOR_STOP = 'motor_stop'
    DISCONNECT = 'disconnect'


# Each step a board's teardown takes, and what the person at the scope is
# told when it fails. A board's disconnect leaves its serial port or the
# camera held; the LEDs' off and the motor STOP leave the sample lit or
# the stage moving, so each names the power-cycle.
_DISCONNECT_WORDS: dict[tuple[Board, DisconnectStep], str] = {
    (Board.LED, DisconnectStep.LEDS_OFF): (
        'The LEDs were not confirmed off, so the sample may still be lit; '
        'please power-cycle the microscope to turn them off.'
    ),
    (Board.MOTOR, DisconnectStep.MOTOR_STOP): (
        'The motor STOP command failed; if the stage is still moving, please power-cycle the '
        'microscope.'
    ),
    (Board.LED, DisconnectStep.DISCONNECT): (
        f'The {Board.LED.noun} did not shut down cleanly; its serial port may be '
        'left open, and reconnecting may require a restart.'
    ),
    (Board.MOTOR, DisconnectStep.DISCONNECT): (
        f'The {Board.MOTOR.noun} did not shut down cleanly; its serial port may be '
        'left open, and reconnecting may require a restart.'
    ),
    (Board.CAMERA, DisconnectStep.DISCONNECT): (
        'The camera did not shut down cleanly; it may stay held until LumaViewPro restarts.'
    ),
}


@api_fields('board', 'reason', 'step')
@dataclass(frozen=True)
class DisconnectFailure:
    """One step of a board's teardown that did not complete.

    The LEDs' off is the LED controller's step and the motor STOP the motor
    controller's; every board has its own disconnect. A board can fail
    more than one step: an LED controller whose off and disconnect both
    raised is two failures.

    Attributes:
        board: The board.
        step: What failed on it.
        reason: The failed step's reason; None for an error that carries none.

    Raises:
        TypeError: a step the board does not take.
    """

    board: Board
    step: DisconnectStep
    reason: str | None = None

    def __post_init__(self) -> None:
        if (self.board, self.step) not in _DISCONNECT_WORDS:
            raise TypeError(f'the {self.board} board has no {self.step} step')

    @property
    def sentence(self) -> str:
        """What the person at the scope is told."""
        return _DISCONNECT_WORDS[(self.board, self.step)]


@api_fields('failures')
class ScopeDisconnectFailedError(Fault, Exception):
    """One or more parts of the microscope did not shut down cleanly.

    Raised by the scope's shutdown (``ScopeSession.shutdown``) only after every teardown step has
    run, so one part's failure never leaves the others connected. Names
    each step that failed, on its board, in the order the teardown reached
    it, and is chained from the first one's error. Each step's error is
    kept private and logged where it was caught: an exception has no wire
    form, so what a client reads is each failure's reason. A failure, not
    a refusal.

    Attributes:
        reason: ``'disconnect_failed'``.
        failures: The steps that failed, in teardown order.
    """

    failures: tuple[DisconnectFailure, ...]
    words_for_person = True
    title = 'Disconnect Failed'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'disconnect_failed': None}

    def __init__(self, errors: dict[tuple[Board, DisconnectStep], BaseException]):
        self.failures = tuple(
            DisconnectFailure(Board(board), DisconnectStep(step), getattr(error, 'reason', None))
            for (board, step), error in errors.items()
        )
        super().__init__(' '.join(failure.sentence for failure in self.failures))


class HomingFailedError(_Umbrella, Exception):
    """A home ended without establishing a reference position.

    ``except HomingFailedError`` catches every way a home ends short; the
    child raised says which, and its kind with it: ``HomingFaultError``
    when the home failed, ``HomingStoppedError`` when a Stop ended it.

    Attributes:
        home: What was homed, a ``HomeTarget``.
        reason: The child's code for how the home ended.
        axes: The axes left without a known position, each an ``Axis``.
        homed: The axes this home homed, each with a known position, in the
            order they homed.
    """

    _SUBJECTS: ClassVar[dict[HomeTarget, str]] = {
        HomeTarget.ALL: 'Homing',
        HomeTarget.Z: 'Z axis homing',
        HomeTarget.T: 'Turret homing',
    }

    def __init__(
        self,
        home: HomeTarget,
        reason: str,
        axes: Iterable[Axis],
        homed: Iterable[Axis] = (),
    ):
        self._refuse_if_bare()
        self.home = HomeTarget(home)
        self.reason = reason
        self.axes = tuple(Axis(axis) for axis in axes)
        self.homed = tuple(Axis(axis) for axis in homed)
        super().__init__(self._sentence(self._SUBJECTS[self.home]))

    def _positions(self) -> str:
        """Which axes have no known position and which homed, as the end of a sentence."""
        said = []
        if self.axes:
            have = 'has' if len(self.axes) == 1 else 'have'
            said.append(f'{", ".join(self.axes)} {have} no known position')
        if self.homed:
            said.append(f'{", ".join(self.homed)} homed')
        return '; '.join(said) or 'the position is as it was'

    def _sentence(self, subject: str) -> str:
        raise NotImplementedError


class HomingFaultError(Fault, HomingFailedError):
    """A home failed: the driver raised, or a homed axis's position could not be read.

    Each leaves the axes UNKNOWN, so no caller may take the scope as
    knowing where it is. The motors may have moved. Chained from the
    driver's exception when there is one.

    Its reasons are a failed move's words for the same facts, so a caller
    branching on one reads it the same from a home and from a move.

    Attributes:
        reason: ``'driver_failed'`` -- the home raised; ``'driver_fault'`` --
            the board refused it because the motor driver of an axis it
            homes failed the board's check, and none of them moved;
            ``'board_lost'`` --
            the home raised and the motor board is no longer connected;
            ``'position_unread_after_move'`` -- homed, but ``axes`` could
            not be read; ``'lid_open'`` -- the lid was opened while the home
            was moving; ``'stage_unpowered'`` -- every axis homed, and the
            stage had no power for the move to its position after home.
            ``'stalled'``, ``'faulted'``, ``'monitor_ended_mid_move'``,
            ``'status_unread'`` -- every axis homed, and the move of one to
            its position after home failed, as ``MoveFaultError`` says.
    """

    words_for_person = True
    titles: ClassVar[dict[str, str]] = {
        'driver_failed': MoveFaultError.titles['driver_failed'],
        'driver_fault': MoveFaultError.titles['driver_fault'],
        'board_lost': MoveFaultError.titles['board_lost'],
        'position_unread_after_move': MoveFaultError.titles['position_unread_after_move'],
        'stalled': MoveFaultError.titles['stalled'],
        'faulted': MoveFaultError.titles['faulted'],
        'monitor_ended_mid_move': MoveFaultError.titles['monitor_ended_mid_move'],
        'status_unread': MoveFaultError.titles['status_unread'],
        **INTERLOCK_TITLES,
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)
    same_fact_as = (MotionInterlockError, MoveFaultError)

    # Each reason's sentence: what happened, then, after which axes are known,
    # what to do about it.
    _HAPPENED_AND_REMEDY: ClassVar[dict[str, tuple[str, str]]] = {
        'driver_failed': (
            '{subject} encountered an error:',
            'Please home the microscope again.',
        ),
        'driver_fault': (
            '{subject} stopped: the motor board reports that a motor driver has failed.',
            'Please send a support report to Etaluma support.',
        ),
        'board_lost': (
            '{subject} stopped: the motor board is not connected.',
            'Please check the USB cable, then restart LumaViewPro.',
        ),
        'position_unread_after_move': (
            '{subject} finished but the position of {axes} could not be read.',
            'Please home the microscope again.',
        ),
        'lid_open': (
            "{subject} stopped: the microscope's lid was opened.",
            'Please close the lid, then home the microscope again.',
        ),
        'stage_unpowered': (
            '{subject} stopped: the stage has no power.',
            "Please check the stage's power supply, then home the microscope again.",
        ),
        'stalled': (
            '{subject} stopped: an axis stopped moving on the way to its position after the home.',
            'Please check for an obstruction, then home the microscope again.',
        ),
        'faulted': (
            '{subject} stopped: an axis did not reach its position after the home.',
            'Please home the microscope again.',
        ),
        'monitor_ended_mid_move': (
            '{subject} stopped: the software that watches moves has stopped.',
            'Please restart LumaViewPro, then home the microscope again.',
        ),
        'status_unread': (
            '{subject} stopped: the motor board did not report whether an axis reached its '
            'position after the home.',
            'Please home the microscope again.',
        ),
    }

    def _sentence(self, subject: str) -> str:
        happened, remedy = self._HAPPENED_AND_REMEDY[self.reason]
        happened = happened.format(subject=subject, axes=', '.join(self.axes))
        return f'{happened} {self._positions()}. {remedy}'


class HomingStoppedError(Notice, HomingFailedError):
    """A home was ended by a Stop: nothing failed.

    A notice: the person whose home someone else stopped is told so, as
    information, and a REST caller is answered 409. A Stop that landed
    before the driver was asked to home names no axis: nothing it homes
    had moved. One that landed between two axes' homes names those already
    homed, the rest as they were.

    Attributes:
        reason: ``'stopped'`` -- a Stop ended the home.
        axes: The axes left without a known position; empty when no axis
            was being homed as the Stop landed.
    """

    title = ENDING_TITLES['stopped']
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'stopped': RefusalCause.STATE}
    same_fact_as = (MoveStoppedError,)

    def _sentence(self, subject: str) -> str:
        if not self.axes and not self.homed:
            return f'{subject} was stopped before it began: {self._positions()}.'
        remedy = ' Please home the microscope before moving it.' if self.axes else ''
        return f'{subject} was stopped: {self._positions()}.{remedy}'


# Below MoveStoppedError: a class names in same_fact_as only a carrier already defined.
class PostProcessingStoppedError(Notice, PostProcessingFailedError):
    """A post-processing build was ended by a stop: nothing failed.

    A notice: the person who stopped it is told what it made, as
    information, and a REST caller is answered 409. The build finished the
    unit it was on (an image, a group, a frame) and began no other; what it
    wrote stays in the folder and its record.

    Attributes:
        reason: ``'stopped'`` -- a stop ended the build.
    """

    title = ENDING_TITLES['stopped']
    notice_level = NoticeLevel.NONE
    causes: ClassVar[dict[str, RefusalCause | None]] = {'stopped': RefusalCause.STATE}
    same_fact_as = (MoveStoppedError,)

    def __init__(
        self,
        *,
        operation: PostProcessingOperation,
        produced_paths: Iterable[str] = (),
        output_folder: 'str | None' = None,
    ):
        produced_paths = tuple(produced_paths)
        operation = PostProcessingOperation(operation)
        super().__init__(
            f'{operation.label} was stopped. {self._saved(produced_paths, output_folder)}',
            'stopped',
            operation=operation,
            produced_paths=produced_paths,
            output_folder=output_folder,
        )


class AutofocusAborted(_Umbrella, Exception):  # noqa: N818 -- cancellation/abort signal, not an error; non-Error suffix is intentional
    """An autofocus sweep cut short before it chose a focus.

    ``except AutofocusAborted`` catches every way a sweep is cut short; the
    child raised says which, and its kind with it.
    """


class AutofocusStopped(Quiet, AutofocusAborted):
    """The sweep was stopped by its caller: a Stop, the run's cleanup, the app closing.

    Recorded, never shown: the run's own end is the report.

    Attributes:
        reason: ``'sweep_stopped'``.
    """

    title = 'Autofocus Stopped'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'sweep_stopped': RefusalCause.STATE}

    def __init__(self):
        super().__init__('Autofocus was stopped before it chose a focus.')


class AutofocusRunEnded(Quiet, AutofocusAborted):
    """The run a sweep belongs to had ended when the sweep went to take its LEDs.

    Recorded, never shown: whatever holds the LEDs now is not that run, and
    the run's own end is the report.

    Attributes:
        reason: ``'sweep_run_ended'``.
    """

    title = 'Autofocus Not Started'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'sweep_run_ended': RefusalCause.STATE}

    def __init__(self):
        super().__init__('Autofocus did not start: the run it belongs to had ended.')


class AutofocusLedsHeldError(Refusal, AutofocusAborted):
    """The autofocus did not start: its run is live, but other work holds the LEDs.

    That work's lease is on top of the run's. Without the LEDs the sweep
    would scan an unlit field and commit a wrong Z, so it does not start. The run goes on and captures at its fallback Z.

    Attributes:
        reason: ``'leds_held'``.
        holder: The purpose of the lease that holds the LEDs.
    """

    title = 'LEDs in Use'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'leds_held': RefusalCause.STATE}

    def __init__(self, holder: str):
        super().__init__(
            f'Autofocus did not start: {holder!r} holds the LEDs. '
            'The step is captured at its fallback focus.'
        )
        self.holder = holder


# A camera setting's value as a refusal states it: a number, a frame size, a
# pixel format or mode name (an auto mode is a str), or a toggle.
_CameraSettingValue = float | int | str | bool | dict[str, int]


@api_fields('setting', 'requested', 'in_effect')
class CameraSettingFailedError(Fault, Exception):
    """The camera driver rejected a state-changing setting apply.

    Raised by CameraAPI setters (frame size, binning, image mode, gain,
    exposure) when a LIVE driver refuses the apply -- distinct from a
    camera that is not there, before or during the write, which is refused
    as ``HardwareCommandRefusedError('not_connected')``. Success is observed by receiving the
    applied/delivered value, failure by this raise, so a caller cannot
    record a rejected apply as applied by forgetting to check a return code.

    A driver's failed node write reaches a caller as this,
    ``'camera_rejected'``, chained from the driver's fault.

    A fault, not a refusal: the camera did not take a value it should
    have, and the words, written for a person, say so.

    Attributes:
        reason: ``'camera_rejected'`` -- the camera refused the write, or
            its driver raised from it. ``'camera_no_answer'`` -- the camera
            did not answer the write, sent twice, so whether it took it is
            not known. ``'camera_read_failed'`` -- a read the write needs
            failed, so the setting was not written and the camera keeps its
            previous value of it. The setting is in ``setting`` and in the words.
        setting: Machine-readable setting name (e.g. 'frame_size').
        requested: The value the caller asked for.
        in_effect: For ``'camera_rejected'``, the value the camera holds
            for the setting, read from it after the refusal (a write of
            several nodes may have landed some); None when that read failed,
            for a setting no driver reads back, and for the other reasons.
            A tuple, in ``requested``'s order, on a combined refusal.

    ``setting``, ``requested`` and ``in_effect`` are published, so a REST
    problem carries them. A value is a number, a frame size's
    ``{'width', 'height'}``, a pixel format or a mode's name, or a toggle's
    flag.
    """

    setting: str
    requested: _CameraSettingValue | tuple[_CameraSettingValue | None, ...] | None
    in_effect: _CameraSettingValue | tuple[_CameraSettingValue | None, ...] | None
    words_for_person = True
    titles: ClassVar[dict[str, str]] = {
        'camera_rejected': 'Camera Setting Not Applied',
        'camera_no_answer': 'Camera Did Not Answer',
        'camera_read_failed': CameraReadFailedError.title,
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(titles)
    same_fact_as = (CameraNoAnswerError, CameraReadFailedError)

    def __init__(
        self,
        setting: str,
        requested,
        *,
        message: str,
        reason: str = 'camera_rejected',
        in_effect=None,
    ):
        super().__init__(message)
        self.reason = reason
        self.setting = setting
        self.requested = requested
        self.in_effect = in_effect


class CameraSettingUnsupportedError(Refusal, ValueError):
    """A camera setting this camera does not offer was asked for.

    Declined before anything reaches the camera: the value is outside the
    list the camera itself reports (its binning factors), so nothing
    broke and the person can pick one it offers. A ``ValueError`` too,
    for a caller that treats it as the bad argument it is.

    Attributes:
        reason: Machine-readable refusal code, ``'<setting>_unsupported'``.
            ``'auto_gain_unsupported'`` -- this camera has no automatic
            gain to turn on. ``'auto_exposure_unsupported'`` -- this camera
            has no automatic exposure to turn on.
            ``'binning_unsupported'`` -- the binning size is not one this
            camera reports. ``'black_level_unsupported'`` -- this camera has
            no black level setting. ``'high_conversion_gain_unsupported'``
            -- this camera has no high conversion gain.
            ``'line_noise_reduction_unsupported'`` -- this camera has no
            line noise reduction to turn on. ``'camera_node_unsupported'``
            -- this camera has no named settings to read by name (a
            Classic's, the simulated camera's).
        setting: Machine-readable setting name (e.g. 'binning').
        requested: The value asked for.
        offered: The values the camera reports it supports.
    """

    # Hardware this camera does not have is the request's: asking again,
    # unchanged, never finds it.
    title = 'Not Available on This Camera'
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(
        (
            'auto_gain_unsupported',
            'auto_exposure_unsupported',
            'binning_unsupported',
            'black_level_unsupported',
            'high_conversion_gain_unsupported',
            'line_noise_reduction_unsupported',
            'camera_node_unsupported',
        ),
        RefusalCause.REQUEST,
    )

    def __init__(self, setting: str, requested, offered, *, message: str):
        super().__init__(message)
        self.reason = f'{setting}_unsupported'
        self.setting = setting
        self.requested = requested
        self.offered = offered


class CameraNodeNotReadableError(Refusal, Exception):
    """A camera setting asked for by name is a node the camera has that holds no value to read.

    Declined before the value is asked: the camera's node is not a value
    node, so nothing broke and a read of it, as sent, never answers.

    Attributes:
        reason: The kind of node. ``'command'`` -- a command, which is
            executed, never read. ``'category'`` -- a category, which groups
            other nodes. ``'register'`` -- a raw register block, read as
            bytes, not as a value. ``'port'`` -- the port the nodes are read
            through. ``'enum_entry'`` -- one entry of an enumeration; read
            the enumeration for its value. ``'not_readable_now'`` -- a value
            node the camera does not offer for reading in its present state,
            as when another setting disables it; it may answer later.
        name: The node's name, as asked.
        node_map: The map it was asked on.
    """

    title = 'Camera Setting Not Readable'

    _SENTENCES: ClassVar[dict[CameraNodeHasNoValue, str]] = {
        CameraNodeHasNoValue.COMMAND: 'is a command, which is executed, never read',
        CameraNodeHasNoValue.CATEGORY: 'is a category, which groups other nodes',
        CameraNodeHasNoValue.REGISTER: 'is a raw register block, not a value',
        CameraNodeHasNoValue.PORT: 'is the port the nodes are read through',
        CameraNodeHasNoValue.ENUM_ENTRY: (
            'is one entry of an enumeration -- read the enumeration for its value'
        ),
        CameraNodeHasNoValue.NOT_READABLE_NOW: "is not readable in the camera's present state",
    }
    causes: ClassVar[dict[str, RefusalCause | None]] = {
        **dict.fromkeys(_SENTENCES, RefusalCause.REQUEST),
        CameraNodeHasNoValue.NOT_READABLE_NOW: RefusalCause.STATE,
    }

    def __init__(self, name: str, node_map: str, kind: CameraNodeHasNoValue):
        super().__init__(f'The camera setting {name} ({node_map}) {self._SENTENCES[kind]}.')
        self.reason = str(kind)
        self.name = name
        self.node_map = node_map


class FrameDepthError(Fault, Exception):
    """A frame carries a payload value above its declared significant-bits depth.

    The downconvert to 8-bit scales against ``significant_bits`` -- the meaningful
    payload range the frame was captured under. A pixel larger than that range
    means the significant-bits value is wrong for the data, so the frame is
    refused rather than converted, which would turn it white.

    Attributes:
        value: The offending pixel value.
        significant_bits: The declared depth it exceeded.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'frame_depth_exceeded': None}
    title = 'Frame Depth Exceeded'
    person_words = INTERNAL_FAULT_SENTENCE

    def __init__(self, value: int, significant_bits: int):
        super().__init__(
            f'frame value {value} exceeds the declared {significant_bits}-bit depth '
            f'(max {(1 << significant_bits) - 1}); the significant-bits contract is wrong'
        )
        self.value = value
        self.significant_bits = significant_bits


# Where a support report or a logs zip is sent. The one copy: the saved
# report's words and the failed report's words both name it.
SUPPORT_ADDRESS = 'support@etaluma.com'


class SupportReportNotSavedError(Fault, Exception):
    """A support report or a logs zip was not saved.

    A fault, not a refusal: the report ran and something under it failed.
    Chained from that failure, whose words the message carries, so the
    person can say what went wrong when they write to support without the
    report.

    Attributes:
        kind: Which ZIP was not saved.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'support_report_not_saved': None}

    words_for_person = True
    title = 'Support Report Not Saved'

    def __init__(self, kind: 'SupportReportKind', cause: BaseException):
        words = str(cause) or type(cause).__name__
        super().__init__(
            f'The {kind.phrase} was not saved: {words}\n\nPlease contact {SUPPORT_ADDRESS} '
            'directly.'
        )
        self.kind = kind


class AlreadyStartedError(Refusal, RuntimeError):
    """A start a session makes once was asked of a session that has made it.

    A host's one-time call, refused before anything is
    started twice: a second plugin load would register every plugin again,
    and a scope already given to a session would be given another's
    settings. Also a ``RuntimeError``.

    Attributes:
        reason: ``'plugins_loaded'`` -- this session already loaded its
            plugins; it never loads them again. ``'scope_composed'`` -- this scope already belongs to a
            session, with its settings; it is given them once.
            ``'bring_up_ended'`` -- this scope's session has ended its
            bring-up; it is not configured again, and no write is made as
            bring-up's.
    """

    title = 'Already Started'
    causes: ClassVar[dict[str, RefusalCause]] = {
        'plugins_loaded': RefusalCause.REQUEST,
        'scope_composed': RefusalCause.REQUEST,
        'bring_up_ended': RefusalCause.REQUEST,
    }

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class OperationSettleRefusedError(Refusal, RuntimeError):
    """Code holding an operation tried to settle it: to set its result or its exception.

    Only the work behind an operation settles it, so every holder reads the
    outcome the work had. A ``RuntimeError``, as a Future's own refusal of
    a second settle is.

    Attributes:
        reason: ``'settled_by_its_producer'``.
        member: The member that was called.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'settled_by_its_producer': RefusalCause.REQUEST
    }
    title = 'Operation Settle Refused'

    def __init__(self, member: str):
        super().__init__(
            f'{member}: an operation is settled by the work that produced it, not by its holder'
        )
        self.member = member


class OperationWaitExpiredError(Quiet, TimeoutError):
    """A wait on an operation ran out of its ``timeout`` with the operation still going: nothing failed.

    Raised by ``Operation.result`` and ``Operation.exception``, and by a
    ``ProtocolRunner`` ``run_*`` member, whose ``operation`` is then the
    run. A ``TimeoutError``, as a caller's own wait expiring always is, and
    quiet: the operation goes on, to be waited on again or stopped. An operation
    that ended in a ``TimeoutError`` of its own raises that one instead.

    Attributes:
        reason: ``'still_running'``.
        operation: The ``Operation`` waited on, still running when this was raised.
        timeout_s: The wait that ran out, in seconds.
    """

    title = 'Still Going'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'still_running': RefusalCause.STATE}

    def __init__(self, operation, timeout_s: float):
        super().__init__(
            f'The operation was still going when the wait ran out after {_figures(timeout_s)} s; '
            "it goes on, held by this error's operation."
        )
        self.operation = operation
        self.timeout_s = timeout_s


class BlockingCallRefusedError(Refusal, RuntimeError):
    """A blocking call was made on a thread it could end up waiting on.

    Refused before any wait is made, by where the call was made: its
    non-blocking form is the one that thread uses. Still a ``RuntimeError``,
    as it was documented.

    Attributes:
        reason: ``'blocking_on_worker'`` -- made on an executor's worker,
            whose own work it may queue behind. ``'wait_on_ui_thread'`` --
            a wait on the UI thread for an operation not yet done, which
            would hold the window until the operation ends; a done-callback
            is the UI thread's form. ``'wait_on_motion_monitor'`` -- a wait
            in a position or turret listener on the motion monitor's
            thread, which is the thread that ends every move, so it would
            hold them all; a done-callback, or a thread of the program's
            own, is where the wait goes. ``'blocking_inline'`` -- made inside
            the GUI's inline boundary, whose thread draws the window; that
            call is sent to its lane instead. ``'swap_in_delivery'`` --
            a UI dispatcher swap from a callback that dispatcher is
            delivering, which the swap would wait on.
        member: The member that was called.
    """

    title = 'Blocking Call Refused'
    causes: ClassVar[dict[str, RefusalCause]] = {
        'blocking_on_worker': RefusalCause.REQUEST,
        'wait_on_ui_thread': RefusalCause.REQUEST,
        'wait_on_motion_monitor': RefusalCause.REQUEST,
        'blocking_inline': RefusalCause.REQUEST,
        'swap_in_delivery': RefusalCause.REQUEST,
    }

    def __init__(self, reason: str, member: str, *, worker: str | None = None):
        self.reason = reason
        if reason == 'blocking_on_worker':
            words = f'a blocking call from the {worker} worker; use the non-blocking form'
        elif reason == 'wait_on_ui_thread':
            words = (
                'a wait on the UI thread for an operation that has not ended; add a '
                'done-callback instead'
            )
        elif reason == 'wait_on_motion_monitor':
            words = (
                "a wait inside a position or turret listener; chain it from an operation's "
                'done-callback, or hand it to a thread of your own'
            )
        elif reason == 'swap_in_delivery':
            words = (
                'a UI dispatcher swap from a callback it is delivering; swap it from '
                'outside its deliveries'
            )
        else:
            words = 'a blocking dispatch from the inline run_reported; use submit_reported'
        super().__init__(f'{member}: {words}')
        self.reason = reason
        self.member = member


class UiDispatcherNotSetError(Refusal, RuntimeError):
    """A window started the scope without first naming its UI thread.

    ``ScopeSession.start_window_bring_up`` is a window's form of bring-up, and a
    window hands LumaViewPro its UI thread first
    (``ScopeSession.set_ui_dispatcher``). With none named, every callback
    and post would run on a LumaViewPro thread and touch widgets from it,
    so the start is refused on the caller's thread before any thread is
    started. A ``RuntimeError``, as a call made out of its order is.

    Attributes:
        reason: ``'no_ui_dispatcher'``.
        member: The member that was called.
    """

    title = 'No UI Thread Named'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'no_ui_dispatcher': RefusalCause.REQUEST}

    def __init__(self, member: str):
        super().__init__(
            f'{member}: a window names its UI thread before it starts the scope; call '
            'ScopeSession.set_ui_dispatcher first, once for the process'
        )
        self.reason = 'no_ui_dispatcher'
        self.member = member


class ClaimStillLentError(Fault, RuntimeError):
    """A diagnostic's block ended with a run it lent its claim to still live.

    The diagnostic's end waited for the run and the run outlived the wait,
    so the claim stays with the run and is released when the run ends: the
    scope is not free yet. Raised at the block's end when the block ended
    cleanly; reported once when the block raised, so the block's own
    exception is the one its caller receives. Still a ``RuntimeError``, as
    it was documented.

    Attributes:
        timeout_s: How long the end waited for the run.
    """

    words_for_person = True
    title = 'Run Still Holds the Microscope'
    causes: ClassVar[dict[str, RefusalCause | None]] = {'claim_still_lent': None}

    def __init__(self, timeout_s: float):
        super().__init__(
            f'A run the diagnostic started was still running {_figures(timeout_s)} s after the '
            'diagnostic ended. The microscope is released when that run ends.'
        )
        self.timeout_s = timeout_s
