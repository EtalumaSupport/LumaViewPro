# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Driver-layer exception classes (raised from src/_lumascope/drivers/, caught at module/API)."""

import pathlib
from collections.abc import Mapping
from typing import ClassVar

from _lumascope.lib.lumascope_error import INTERNAL_FAULT_SENTENCE, Fault, RefusalCause, _Umbrella
from _lumascope.lib.stage_interlock import INTERLOCK_TITLES


class HardwareError(_Umbrella, Exception):
    """A fault in the hardware (motor, LED, camera).

    ``except HardwareError`` catches every one; the child raised says which
    fault it was, with its own reason and title.
    """


class ConfigReadError(Fault, HardwareError):
    """The board's per-unit config could not be read (no answer, or an
    unparseable payload), or a value in it is not one the field can hold
    (an optics value that is not a number).

    Distinct from a board that answers with an empty or minimal config:
    after a failed read the per-unit values may exist on the board but
    are unavailable, so consumers that would trust "no per-unit value
    present" need to know the difference or they silently serve another
    source's answer for a unit that has its own.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'config_unread': None}
    title = 'Board Config Not Read'

    words_for_person = True


class MotionInterlockError(Fault, HardwareError):
    """The board refused a motion command because a hardware interlock is open.

    Raised by a driver whose board guards motion with its own inputs (a
    lid switch, the stage's power), read on the wire with the command they
    guard. The API turns it into its refusal or its failed home, so it
    carries what the API needs to say which one happened: whether any part
    of the refused command had already moved.

    Attributes:
        reason: ``'stage_unpowered'`` -- the stage has no power. Or
            ``'lid_open'``, the stage's lid is open, or was opened while the
            command moved, as ``HomingFaultError`` explains it for a home.
        moved: Whether anything of the refused command had moved.
    """

    titles: ClassVar[Mapping[str, str]] = INTERLOCK_TITLES
    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(INTERLOCK_TITLES)

    # Its words are the driver's record of the refusal; the person reads the
    # API's refusal, which says which interlock is open.
    words_for_person = False
    person_words = (
        'The microscope would not move because its lid is open or its stage has no '
        "power. Please close the lid and check the stage's power, then try again."
    )

    def __init__(self, reason: str, *, moved: bool):
        super().__init__(f'motion interlock open: {reason} (moved={moved})')
        self.reason = reason
        self.moved = moved


class BoardNoReplyError(Fault, HardwareError):
    """A controller board did not answer a command within its timeout.

    The board may be busy, unpowered or unplugged; the same command may be
    answered when asked again. A motion command that got no answer may or
    may not have been taken, and the raise site's words say which.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'board_no_reply': None}
    title = 'Board Did Not Answer'

    words_for_person = False
    person_words = (
        "A controller board in the microscope did not answer. Please check the microscope's "
        'power and try again; if it still does not answer, restart LumaViewPro.'
    )


class BoardFirmwareStoppedError(BoardNoReplyError):
    """A controller board's firmware is not running: its MicroPython answered.

    A field firmware that ended (a handler that raised, a ``0x03`` that
    reached its loop) leaves MicroPython's traceback and prompt where the
    firmware's reply would be, so the command was not done, or not
    finished. A kind of no reply, so everything that holds a board's state
    unknown when it does not answer holds it unknown here too; told apart
    because no cable or retry brings the firmware back, and on MicroPython
    1.19.1, whose prompt sends nothing, every command after this one goes
    unanswered.

    Attributes:
        written: The lines MicroPython wrote, as read.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'firmware_stopped': None}
    title = 'Board Firmware Stopped'

    words_for_person = False
    person_words = (
        "A controller board's firmware in the microscope stopped running, so what it was "
        'last asked was not done, or not finished. Please restart LumaViewPro, which restarts it.'
    )

    def __init__(self, words: str, *, written: tuple[str, ...]):
        super().__init__(words)
        self.written = written


class BoardReplyUnreadableError(Fault, HardwareError):
    """A controller board answered, and the answer could not be read.

    A reply that is not the number or record asked for, or that answers
    another command, or a line whose check does not hold: the board is
    talking, and what it said cannot be used.

    Attributes:
        in_the_language: Whether what was read shows the board writes the
            5.0 language, though this line could not be read: a board found
            by it is that language's board failing, never another
            firmware's. True for every 5.0 line read whose check held and
            whose words could not be read; False wherever no such line was
            read.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'board_reply_unreadable': None}
    title = 'Board Reply Unreadable'

    words_for_person = False
    person_words = (
        'A controller board in the microscope answered, and LumaViewPro could not read '
        'the answer. Please try again; if it happens again, restart LumaViewPro.'
    )

    def __init__(self, words: str, *, in_the_language: bool = False):
        super().__init__(words)
        self.in_the_language = in_the_language


class BoardReportedError(Fault, HardwareError):
    """A controller board answered that it could not do what it was asked.

    The firmware's own error, a refused status, or a handshake it did not
    complete: the board heard the command and said no.

    Attributes:
        code: The board's own error code where its firmware states one
            (``UNKNOWN_CMD``, ``BAD_PARAM``, ``RANGE``, ``SAFETY``, ``BUSY``,
            ``TIMEOUT``, ``HW_ERROR``, ``NOT_PRESENT``, ``BAD_CHECK`` or
            ``DRIVER_FAULT``); None from a firmware that states none.
        said: What a 5.0 board said after its code, why it refused; ``''``
            when it said no more, and from every other firmware.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'board_reported_error': None}
    title = 'Board Reported an Error'

    words_for_person = False
    person_words = (
        'A controller board in the microscope could not do what it was asked. Please try '
        'again; if it happens again, restart LumaViewPro.'
    )

    def __init__(self, words: str, *, code: str | None = None, said: str = ''):
        super().__init__(words)
        self.code = code
        self.said = said


class MotionNotCompletedError(Fault, HardwareError):
    """A driven motion did not reach its end.

    An axis that did not home, arrive or settle in the time it is given, or
    a home that ended before its phases did. Whether a Stop ended it is the
    API's stop generation to say, never this type.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'motion_not_completed': None}
    title = 'Motion Did Not Complete'

    words_for_person = False
    person_words = (
        'The microscope did not finish a move in the time it was given. Please check that '
        'nothing blocks the stage, then try again.'
    )


class AxesNotHomedError(MotionNotCompletedError):
    """A home of several axes ended short, and the board says which did not home.

    Attributes:
        not_homed: Each axis of the home that did not, with why it ended as
            the board states it; the axes homed with them that are not here
            are homed.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'axes_not_homed': None}
    title = 'Homing Did Not Complete'
    words_for_person = False
    person_words = MotionNotCompletedError.person_words

    def __init__(self, message: str, not_homed: Mapping[str, str]):
        super().__init__(message)
        self.not_homed = dict(not_homed)


class BoardPortFailedError(Fault, HardwareError):
    """The serial port to a controller board failed, or is not open.

    A cable or power state: nothing reached the board.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'board_port_failed': None}
    title = 'Board Connection Failed'

    words_for_person = False
    person_words = (
        'LumaViewPro lost its connection to a controller board in the microscope. Please check '
        "the microscope's USB cable and power, then restart LumaViewPro."
    )


class CameraReadFailedError(Fault, HardwareError):
    """The camera did not answer a read of one of its values, or a probe of one.

    The words carry the SDK's own text, for the log; the person reads its
    type's sentence of what failed and what to do.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_read_failed': None}
    title = 'Camera Read Failed'

    words_for_person = False
    person_words = (
        'The camera did not answer when LumaViewPro read its settings. Please check the '
        "camera's cable; if it happens again, restart LumaViewPro."
    )


class CameraWriteFailedError(Fault, HardwareError):
    """The camera refused or did not take a write of one of its settings.

    The words carry the SDK's own text, for the log; the person reads its
    type's sentence of what failed and what to do.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_write_failed': None}
    title = 'Camera Write Failed'

    words_for_person = False
    person_words = (
        'The camera did not take a change to its settings. Please try again; if it happens '
        "again, check the camera's cable and restart LumaViewPro."
    )


class CameraNoAnswerError(Fault, HardwareError):
    """The camera did not answer a write of one of its settings in time.

    An SDK or USB timeout on the access that decides whether the write
    happened. The camera is still on the bus and may answer the same write
    sent again; whether this one was applied is not known.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_no_answer': None}
    title = 'Camera Did Not Answer'

    words_for_person = False
    person_words = (
        'The camera did not answer in time, so a change to its settings may not have '
        "been made. Please try again; if it happens again, check the camera's cable and "
        'restart LumaViewPro.'
    )


class CameraUsbNotFoundError(Fault, HardwareError):
    """No USB device with the camera's identity was found that its driver can stream from.

    On Windows: none bound to WinUSB, which is what the stream opens.
    The words carry the identity and the system's own text.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_usb_not_found': None}
    title = 'Camera Not Found on USB'

    words_for_person = False
    person_words = (
        'The camera was not found on USB. Please check its USB cable, then restart LumaViewPro.'
    )


class CameraUsbLookupFailedError(Fault, HardwareError):
    """The system's lookup of the camera's USB device itself failed.

    Not an absence: the lookup did not complete, or a property the device's
    driver binding is decided by could not be read, so whether the device
    is there and usable is not known. The words name the call and its error
    code, or the device and each property with why it was unread.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_usb_lookup_failed': None}
    title = 'Camera USB Lookup Failed'

    words_for_person = False
    person_words = (
        'The computer could not look up the camera on USB. Please restart LumaViewPro; if it '
        'happens again, restart the computer.'
    )


class CameraUsbDriverUnusableError(Fault, HardwareError):
    """Windows does not have the camera's USB device running on LumaViewPro's driver.

    Windows binds each of the Lumascope Classic's two USB identities to a
    driver on its own; a device with none, on another package, or on ours
    and not started (a problem code) is refused however it is cabled, so a
    package installed later that takes an identity is caught here and taken
    back by Repair. The words name the device, the driver it is bound to,
    and Windows' problem code.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_usb_driver_unusable': None}
    title = 'Camera Driver Not Usable'

    words_for_person = False
    person_words = (
        'Windows has the camera on a driver LumaViewPro cannot use. Please restart '
        'LumaViewPro, which says how to install its own.'
    )

    def __init__(self, message: str, *, refused_words: str):
        """*refused_words* is each refused device and its driver, as a person reads it."""
        super().__init__(message)
        self.refused_words = refused_words


class CameraUsbOpenFailedError(Fault, HardwareError):
    """The camera was found and could not be opened or set up for streaming.

    A USB camera's or a GigE camera's open alike. The words name the call
    and its error code.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_usb_open_failed': None}
    title = 'Camera Open Failed'

    words_for_person = False
    person_words = (
        'The camera was found and could not be opened. Please close any other program '
        'using it, then restart LumaViewPro.'
    )


class CameraSetupFailedError(Fault, HardwareError):
    """The camera was found and opened, and setting it up failed. The words
    name the step and the library's error.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_setup_failed': None}
    title = 'Camera Setup Failed'

    words_for_person = False
    person_words = (
        'The camera was found and opened, and setting it up failed. Please restart '
        'LumaViewPro, and send a support report if it happens again.'
    )


class CameraStreamStartFailedError(Fault, HardwareError):
    """The stream's own set-up on an opened camera failed. The words carry
    the library's text.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_stream_start_failed': None}
    title = 'Camera Stream Did Not Start'

    words_for_person = False
    person_words = (
        "The camera's stream did not start. Please unplug the camera, plug it back in, then "
        'restart LumaViewPro.'
    )


class CameraStreamStopFailedError(Fault, HardwareError):
    """The stream on an opened camera did not stop when asked: the camera
    may still be acquiring with no frames reaching LumaViewPro. The words
    carry the library's text.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_stream_stop_failed': None}
    title = 'Camera Stream Did Not Stop'

    words_for_person = False
    person_words = (
        "The camera's stream did not stop. Please unplug the camera, plug it back in, then "
        'restart LumaViewPro.'
    )


class CameraFirmwareMissingError(Fault, Exception):
    """The firmware file the camera's driver uploads is not in the installation.

    The installation is at fault, not the hardware or its cable, so this is
    not a ``HardwareError``. The words name each place the driver looked.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_firmware_missing': None}
    title = 'Camera Firmware File Missing'

    words_for_person = False
    person_words = (
        "The camera's firmware file is missing from this installation. Please reinstall "
        'LumaViewPro.'
    )

    def __init__(self, searched):
        super().__init__(f'camera firmware file not found; searched: {", ".join(searched)}')
        self.searched = tuple(searched)


# What each way a board's firmware update can fail says, by its reason: the
# first eight are raised with nothing written to the board, the rest after the
# install has begun. ``{board}`` is the board, ``{detail}`` what failed, in
# the drivers' words.
_UPDATE_FAILED_WORDS: Mapping[str, str] = {
    'no_unit_file': (
        "The {board} board's firmware was not updated: it needs the unit's file the firmware "
        'reads, and {detail}. Nothing was written to the board. Please send a support report to '
        'Etaluma support.'
    ),
    'unit_file_refused': (
        "The {board} board's firmware was not updated: the unit's file prepared for it is not one "
        'the firmware can use ({detail}). Nothing on the board was changed. Please correct the '
        'file, then try again.'
    ),
    'unit_file_not_made': (
        "The {board} board's firmware was not updated: the unit's file the firmware reads could "
        'not be made from the one the board holds ({detail}). Nothing on the board was changed. '
        'Please send a support report to Etaluma support.'
    ),
    'locked': (
        "The {board} board's firmware was not updated: the board is locked against it ({detail}). "
        'Nothing on the board was changed. Please contact the company that supplied the '
        'microscope.'
    ),
    'backup_failed': (
        "The {board} board's firmware was not updated: the board could not be read, or its "
        'files backed up ({detail}). Nothing on the board was changed. Please send a support '
        'report to Etaluma support.'
    ),
    'not_the_board_asked': (
        "The {board} board's firmware was not updated: the board that answered is not the one "
        'the update was asked for ({detail}). Nothing on the board was changed. Please send a '
        'support report to Etaluma support.'
    ),
    'board_holds_a_folder': (
        "The {board} board's firmware was not updated: the board holds a folder, {detail}, which "
        'an update does not back up. Nothing on the board was changed. Please send a support '
        'report to Etaluma support.'
    ),
    'runtime_not_supported': (
        "The {board} board's firmware was not updated: the MicroPython on the board cannot run "
        'this firmware ({detail}). Nothing on the board was changed. Please send a support report '
        'to Etaluma support.'
    ),
    'runtime_not_changed': (
        "The {board} board's update is not finished: MicroPython was copied to a board, and this "
        'one does not run it ({detail}), so another board may have taken the copy. Please '
        'disconnect every other board, then update it again. If that fails too, send a support '
        'report to Etaluma support.'
    ),
    'install_not_begun': (
        "The {board} board's update was begun and is not finished: its firmware could not be "
        'installed ({detail}). Please update it again. If that fails too, send a support report '
        'to Etaluma support.'
    ),
    'install_failed': (
        "The {board} board's firmware was not updated: writing it failed ({detail}). The board "
        'runs no firmware until it is updated again; please update it again. If that fails too, '
        'send a support report to Etaluma support.'
    ),
    'firmware_did_not_start': (
        "The {board} board's new firmware was written but did not start ({detail}). Please send a "
        'support report to Etaluma support.'
    ),
    'firmware_did_not_answer': (
        "The {board} board's new firmware was written but did not answer ({detail}). Please switch "
        'the '
        'microscope off and on, then update the board again.'
    ),
    'not_the_build_installed': (
        "The {board} board's firmware was written, but the board answers as another firmware "
        '({detail}). Please send a support report to Etaluma support.'
    ),
    'calibration_not_taken': (
        "The {board} board's new firmware is running but did not take the board's calibration "
        '({detail}). Please send a support report to Etaluma support.'
    ),
    'drivers_not_ok': (
        "The {board} board's new firmware is running but a motor driver on the board failed its "
        'check ({detail}). Please send a support report to Etaluma support.'
    ),
    'unit_file_not_taken': (
        "The {board} board's new firmware is running but did not take the unit's file "
        '({detail}). Please send a support report to Etaluma support.'
    ),
    'backup_damaged': (
        'The {board} board was not restored: the folder to restore cannot be read, or its files '
        'are not the ones its manifest records ({detail}). Nothing on the board was changed.'
    ),
    'folders_not_restored': (
        'The {board} board was not restored: the folder to restore holds a folder, {detail}, '
        'which a restore does not write. Nothing on the board was changed.'
    ),
    'runtime_differs': (
        'The {board} board was not restored: {detail}. Nothing on the board was changed.'
    ),
    'not_the_firmware_restored': (
        "The {board} board's files were restored, but the board answers as another firmware "
        'than the backup recorded ({detail}).'
    ),
}

# The board an update's words name, by the board its build is for.
BOARD_NAMED: Mapping[str, str] = {'led': 'LED', 'motor': 'motor'}


def backup_words(backup: pathlib.Path | None) -> str:
    """What a failure says of the folder the board's files are kept in."""
    return '' if backup is None else f" The board's files as they were are in {backup}."


class FirmwareUpdateFailedError(Fault, Exception):
    """A board's firmware update, or its restore, failed, at the stage its
    reason names.

    Not a ``HardwareError``: a backup that cannot be written to this
    computer fails it too. The words say whether the board was changed and,
    once its files are backed up, where the backup is.

    Outcomes, the first eight with nothing written to the board:
        ``'no_unit_file'`` -- the unit's file the build reads could not be
            read from the folder named for it, or from the one an unfinished
            update kept it in, or the board holds none.
        ``'unit_file_refused'`` -- the unit's file in the folder named for
            it is not one the board would take.
        ``'unit_file_not_made'`` -- the unit's file could not be made from
            the field one the board holds.
        ``'locked'`` -- the board's own file states an OEM's lock on what
            the update would change.
        ``'backup_failed'`` -- the port could not be opened, the board could
            not be read, or its files could not be read into the backup
            folder.
        ``'not_the_board_asked'`` -- the board on the port does not state
            what the update recorded of it.
        ``'board_holds_a_folder'`` -- the board's root holds a folder, which
            the backup does not take.
        ``'runtime_not_supported'`` -- the board's MicroPython loads another
            .mpy format than the build's.
        ``'runtime_not_changed'`` -- after a MicroPython was copied to a
            motor board, the board on the port runs another than the build
            names; no file was written.
        ``'install_not_begun'`` -- after a motor board's MicroPython was
            replaced, or in finishing an update cut short, the board could
            not be read, its files not kept, or its root holds a folder; no
            file was written.
        ``'install_failed'`` -- a removal or a write failed once the install
            had begun; the board runs no firmware until it is updated again.
        ``'firmware_did_not_start'`` -- after the restart the board is at its
            prompt.
        ``'firmware_did_not_answer'`` -- after the restart no firmware
            answered.
        ``'not_the_build_installed'`` -- the restarted firmware states another
            board or build than the one installed.
        ``'calibration_not_taken'`` -- the board holds a calibration and the
            new firmware states it did not take it.
        ``'drivers_not_ok'`` -- the new firmware states that an axis's motor
            driver failed its check.
        ``'unit_file_not_taken'`` -- the new firmware could not take its axes
            from the unit's file written with it.
        ``'backup_damaged'`` -- a restore's folder cannot be read, or a
            backup's files are not the ones its manifest records; nothing on
            the board changed.
        ``'folders_not_restored'`` -- a restore's folder holds a folder;
            nothing on the board changed.
        ``'runtime_differs'`` -- the board's MicroPython is not the one the
            backup was taken on; nothing on the board changed.
        ``'not_the_firmware_restored'`` -- the restored board answers as
            another firmware than its backup recorded.

    Attributes:
        detail: What failed, in the drivers' words.
        board: The board updated, as its build names it (``led``, ``motor``).
        backup: The folder holding the board's files as they were, or None
            when the update failed before it held them.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_UPDATE_FAILED_WORDS)
    title = 'Board Firmware Not Updated'

    words_for_person = True

    def __init__(self, reason: str, detail: str, *, board: str, backup=None):
        words = _UPDATE_FAILED_WORDS[reason].format(board=BOARD_NAMED[board], detail=detail)
        super().__init__(words + backup_words(backup))
        self.reason = reason
        self.detail = detail
        self.board = board
        self.backup = backup


# What each way a board's trip through its bootloader can fail says, by its
# reason. ``{detail}`` is what was found, in the drivers' words.
_BOOTLOADER_FAILED_WORDS: Mapping[str, str] = {
    'two_bootloader_drives': (
        'Two boards are waiting in their bootloader ({detail}), and a copy cannot tell them '
        'apart. Please disconnect every board but the one to bring up. If one is the LED Pico, '
        'remove its routing jumper.'
    ),
    'two_boards': (
        'Two boards of one kind are connected ({detail}). Please disconnect every board but the '
        'one to work on. Nothing was written to either board.'
    ),
    'another_board_in_its_bootloader': (
        'Another board is waiting in its bootloader beside the motor board ({detail}), and could '
        "take the motor board's image. Please disconnect it. If it is the LED Pico, remove its "
        'routing jumper. Nothing was written to either board.'
    ),
    'drive_not_read': (
        "A drive could not be read in the search for the board's bootloader ({detail}). Please "
        'disconnect any other drive or board, then try again.'
    ),
    'port_held': (
        'The motor board on {detail} could not be opened: another program holds its port. '
        'Please close every other program that may be using it (another LumaViewPro, Thonny, a '
        'serial terminal), then try again. Nothing was written to the board.'
    ),
    'no_bootloader_drive': (
        'No board came up in its bootloader ({detail}). Nothing was copied to a board. Please '
        'switch the microscope off and unplug its USB cable, wait a few seconds, then connect '
        'both again: the board then runs the firmware it holds.'
    ),
    'uf2_not_taken': (
        'The board did not take the firmware image copied to it ({detail}). Please power the board '
        'off and on, then try again.'
    ),
    'drive_did_not_return': (
        'The board did not come back in its bootloader after its erase ({detail}). Please power '
        'the board off and on, then try again.'
    ),
    'board_did_not_return': (
        'The board did not come back on its USB port after its MicroPython was copied to it '
        '({detail}). Please power the board off and on, then try again.'
    ),
    'two_boards_after_the_copy': (
        'Two motor boards are connected ({detail}) after MicroPython was copied to one, and which '
        'took it cannot be told. Please disconnect every board but the one to work on, then try '
        'again.'
    ),
    'another_board_after_the_copy': (
        'MicroPython was copied to a board, and the motor board connected after it is not the one '
        'being updated ({detail}). No firmware was written to it. Please disconnect every other '
        'board, then update the motor board again.'
    ),
    'not_a_uf2': (
        'The file is not a UF2 firmware image ({detail}). Nothing on the board was changed.'
    ),
    'image_for_another_chip': (
        'The image {detail} is not for the RP2040 the board carries. Nothing on the board was '
        'changed.'
    ),
    'runtime_not_the_builds': (
        'The image is not the MicroPython the build was made for: {detail}. Nothing on the '
        'board was changed.'
    ),
    'not_an_erase_image': (
        'The image is not an erase image: {detail}, and copied it would install that '
        'MicroPython in place of erasing the board. Nothing on the board was changed.'
    ),
}


class BoardBootloaderError(Fault, Exception):
    """A board's trip through its bootloader failed, at the step its reason
    names: reaching the bootloader, or a firmware image copied to it.

    Not a ``HardwareError``: a copy to a drive on this computer fails it too.

    Attributes:
        reason: ``'two_bootloader_drives'`` -- more than one board is in its
                bootloader.
            ``'two_boards'`` -- more than one board of the kind sought is listed.
            ``'another_board_in_its_bootloader'`` -- a drive is mounted while
                the motor board lists its port, so the drive is another's.
            ``'drive_not_read'`` -- a mounted drive could not be read to tell
                whether it is a board's bootloader.
            ``'port_held'`` -- the board's port could not be opened.
            ``'no_bootloader_drive'`` -- no board came up in its bootloader in
                the wait's bound.
            ``'uf2_not_taken'`` -- the drive stayed after the copy, whether
                the copy failed or not.
            ``'drive_did_not_return'`` -- an erase image ended and the board
                did not come back in its bootloader.
            ``'board_did_not_return'`` -- a MicroPython image ended and the
                board's port did not come back.
            ``'two_boards_after_the_copy'`` -- a MicroPython image was copied
                and more than one motor board is then listed.
            ``'another_board_after_the_copy'`` -- a MicroPython image was
                copied and the motor board then listed is not the one being
                updated, by its chip's id.
            ``'not_a_uf2'`` -- the image given is not a UF2 file; judged
                before any board is touched.
            ``'image_for_another_chip'`` -- the image holds no block for the
                RP2040.
            ``'runtime_not_the_builds'`` -- the MicroPython image states another
                MicroPython than the build needs, or none.
            ``'not_an_erase_image'`` -- the image given as an erase image
                states a MicroPython.
        detail: What was found, in the drivers' words.
        backup: The folder holding the board's files as they were, or None
            when the step failed with none taken.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = dict.fromkeys(_BOOTLOADER_FAILED_WORDS)
    title = 'Board Firmware Not Updated'

    words_for_person = True

    def __init__(self, reason: str, detail: str, *, backup=None):
        words = _BOOTLOADER_FAILED_WORDS[reason].format(detail=detail)
        super().__init__(words + backup_words(backup))
        self.reason = reason
        self.detail = detail
        self.backup = backup


class CameraRunningLumaViewFirmwareError(Fault, HardwareError):
    """The Lumascope Classic is still running the firmware LumaView loaded into it.

    The FX2 keeps RAM-loaded firmware while it has power, so a scope LumaView
    ran last answers under LumaView's identity (``04B4:1004``), neither its
    bootloader's nor LumaViewPro's firmware's, until it is power-cycled.
    LumaViewPro never drives it: on Windows it is on LumaView's driver, and
    LumaView may still hold it. The message names the device found.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'camera_running_lumaview_firmware': None}
    title = "Classic Running LumaView's Firmware"

    words_for_person = False
    person_words = (
        "The Lumascope Classic is still running LumaView's firmware, which LumaViewPro "
        "cannot use. Please close LumaView if it is open, unplug the microscope's USB cable "
        'and power for a few seconds, plug them back in, then restart LumaViewPro.'
    )


class _PartAbsentError(Fault, HardwareError):
    """A driver was asked for a part it does not have: an axis, a turret, a
    board, an active camera or an SDK node.

    A fault, not a refusal: the API refuses a command for a part the scope
    lacks before the driver is asked (``axis_absent``, ``not_on_this_scope``,
    ``not_connected``), so only a caller below the API reaches this.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {'part_absent': None}
    title = 'Part Not Present'

    words_for_person = False
    person_words = INTERNAL_FAULT_SENTENCE
