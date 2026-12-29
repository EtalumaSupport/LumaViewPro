"""Helpers for resolving install-side resources vs. user data paths."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import math
import os
import pathlib
import shutil
import stat
import uuid
from collections.abc import Iterator
from enum import Enum, StrEnum
from typing import ClassVar

from _lumascope.lib.build_files import build_root, frozen
from _lumascope.modules.exceptions import (
    InstallationFileError,
    PathRefusedError,
    ProtocolRunRefusedError,
    RecordingRefusedError,
    Refusal,
    RefusalCause,
    a_type_named,
)
from _lumascope.lib.lumascope_error import system_words


MAX_COLLISION_SUFFIX = 999


class CaptureLocationError(Refusal, Exception):
    """The capture location cannot hold a new output directory.

    The location's state, not the request: a drive is plugged back in, a
    folder made writable, old captures moved away, and the same capture
    may then succeed.

    Attributes:
        reason: ``'capture_location_unusable'`` -- the location is missing,
            is not a folder, or refused the new directory;
            ``'names_exhausted'`` -- the name and every numbered variant
            are taken.
    """

    causes: ClassVar[dict[str, RefusalCause | None]] = {
        'capture_location_unusable': RefusalCause.STATE,
        'names_exhausted': RefusalCause.STATE,
    }
    titles: ClassVar[dict[str, str]] = {
        'capture_location_unusable': ProtocolRunRefusedError.titles['capture_location_unusable'],
        'names_exhausted': RecordingRefusedError.titles['names_exhausted'],
    }
    same_fact_as = (
        PathRefusedError,
        RecordingRefusedError,
    )

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class At(Enum):
    """What the system says is at a path it let us look at."""

    FILE = 'file'
    FOLDER = 'folder'
    # A device, pipe or socket: there, and neither of the two above.
    OTHER = 'other'
    NOTHING = 'nothing'


# The failed looks that mean nothing is there: the set pathlib ignored up to
# 3.13 (``pathlib._abc._IGNORED_ERRNOS`` and ``_IGNORED_WINERRORS``), kept so
# the shipped interpreter's answer holds on every version; 3.14's pathlib
# answers False for every OSError, so it cannot be asked. The winerrors are
# an empty drive (21), an invalid name (123) and a link to itself (1921).
# EBADF is macOS's ``stat`` failing on some paths.
_NOTHING_THERE = {
    'errno': frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP}),
    'winerror': frozenset({21, 123, 1921}),
}


def what_is_at(path: str | os.PathLike) -> At | OSError:
    """What is at ``path``, links followed, or the system's error when it will not let us look.

    The one place that asks. A look the system refuses for any other reason
    than nothing being there (a folder above it this process may not
    search, a name too long) is answered with that error, never as
    nothing: the read or write that follows refuses it in the system's
    words. A NUL in the path is nothing there, as pathlib has always said.
    """
    try:
        mode = os.stat(path).st_mode
    except OSError as error:
        if any(getattr(error, kind, None) in codes for kind, codes in _NOTHING_THERE.items()):
            return At.NOTHING
        return error
    except ValueError:
        return At.NOTHING
    if stat.S_ISREG(mode):
        return At.FILE
    if stat.S_ISDIR(mode):
        return At.FOLDER
    return At.OTHER


def _inaccessible(location: pathlib.Path) -> CaptureLocationError:
    """The one sentence for a capture location that is not there."""
    return CaptureLocationError(
        'capture_location_unusable',
        f'{location} is not an accessible capture location. '
        'Please check that the save location exists and any external drive is '
        'connected, then try again.',
    )


def require_capture_location(live_folder: str | pathlib.Path) -> pathlib.Path:
    """The live folder as a path, if it is there to capture into.

    A writer creates only its own levels inside the live folder, never the
    folder itself: the settings owner brings it up at startup, so a live
    folder that is missing now is an unplugged drive or a stale path, and
    creating it would put the capture in a new empty directory on whatever
    is mounted there, where the user will not look for it.

    A folder this process cannot list or write into is not there to capture
    into either, nor is one under a folder this process may not search,
    which cannot be looked at: ``is_dir`` raises for it up to Python 3.13
    and answers False from 3.14, and either is refused. ``os.access`` reads
    the permission bits, so a Windows ACL that refuses writing is met at the
    write instead.

    Raises:
        CaptureLocationError: the folder does not exist, is not a folder, or
            cannot be reached, listed or written into.
    """
    folder = pathlib.Path(live_folder)
    try:
        usable = folder.is_dir() and os.access(folder, os.R_OK | os.W_OK | os.X_OK)
    except OSError as exc:
        raise _inaccessible(folder) from exc
    if not usable:
        raise _inaccessible(folder)
    return folder


def existing_file(path: str | os.PathLike, *, given: str | None = None) -> pathlib.Path:
    """``path`` as a path, if a file is there to read.

    Refused only for what the system answers: a path it will not let us
    look at (a folder above it this process may not search) is handed on,
    so the read that follows refuses it in the system's words rather than
    calling a file that may be there missing.

    Args:
        given: The name the caller gave, when it is not ``path`` itself (a
            wire caller's name under the live folder); the refusal names it.

    Raises:
        PathRefusedError: ``'path_not_found'``, nothing is at ``path``;
            ``'not_a_file'``, a folder is.
    """
    path = pathlib.Path(path)
    name = str(path) if given is None else given
    at = what_is_at(path)
    if at is At.FILE or isinstance(at, OSError):
        return path
    if at is At.FOLDER:
        raise PathRefusedError(
            'not_a_file', name, f'{name} is a folder, not a file. Please give the path of a file.'
        )
    raise PathRefusedError(
        'path_not_found',
        name,
        f'There is nothing at {name}. Please give the path of a file that exists.',
    )


def existing_folder(path: str | os.PathLike, *, given: str | None = None) -> pathlib.Path:
    """``path`` as a path, if a folder is there to read.

    Refused only for what the system answers, as ``existing_file``: a path
    it will not let us look at is handed on to the read that follows.

    Args:
        given: The name the caller gave, when it is not ``path`` itself (a
            wire caller's name under the live folder); the refusal names it.

    Raises:
        PathRefusedError: ``'path_not_found'``, nothing is at ``path``;
            ``'not_a_folder'``, a file is.
    """
    path = pathlib.Path(path)
    name = str(path) if given is None else given
    at = what_is_at(path)
    if at is At.FOLDER or isinstance(at, OSError):
        return path
    if at is not At.NOTHING:
        raise PathRefusedError(
            'not_a_folder',
            name,
            f'{name} is a file, not a folder. Please give the path of a folder.',
        )
    raise PathRefusedError(
        'path_not_found',
        name,
        f'There is nothing at {name}. Please give the path of a folder that exists.',
    )


def folder_to_make(path: str | os.PathLike) -> pathlib.Path:
    """``path`` as a path, if it is a folder or can be made one.

    Nothing is made here: the writer makes the folder where it writes, so a
    disk that refuses it, or a level the system will not let us look at, is
    that writer's failure to save, in the system's words.

    Raises:
        PathRefusedError: ``'not_a_folder'``, a file is at
            ``path`` or at a folder above it.
    """
    path = pathlib.Path(path)
    for level in (path, *path.parents):
        at = what_is_at(level)
        if at is At.NOTHING:
            continue
        if at in (At.FILE, At.OTHER):
            raise PathRefusedError(
                'not_a_folder',
                str(path),
                f'{level} is a file, so the folder {path} cannot be made. '
                'Please give the path of a folder.',
            )
        break
    return path


def file_to_write(path: str | os.PathLike, *, extension: str) -> pathlib.Path:
    """``path`` as a path, if a file of the kind ``extension`` names can be written there.

    The name is written as given: a name that does not end in ``extension``
    (in any case) is refused, never given it. A Save As dialog checks the
    name it returns for a file to replace, so a name changed after it would
    replace a file nobody was asked about.

    Its folder is not made here, as ``folder_to_make`` says, and a path the
    system will not let us look at is the writer's to refuse.

    Raises:
        PathRefusedError: ``'not_a_file'``, a folder is at
            ``path``; ``'wrong_extension'``, the name does not end in
            ``extension``; ``'not_a_folder'``, a file is where its folder
            would be.
    """
    path = pathlib.Path(path)
    if what_is_at(path) is At.FOLDER:
        raise PathRefusedError(
            'not_a_file',
            str(path),
            f'{path} is a folder, not a file. Please give the path of a file.',
        )
    if not path.name.lower().endswith(extension.lower()):
        raise PathRefusedError(
            'wrong_extension',
            str(path),
            f'{path.name} does not end in {extension}. Please name the file with it, '
            f'as {path.name}{extension}.',
        )
    folder_to_make(path.parent)
    return path


def write_new_file(path: pathlib.Path, data: bytes) -> None:
    """Write ``data`` as a new file at ``path``, its folders made first.

    Opened exclusively, so a file already there -- one a capture wrote, or
    one made between any check and this write -- is never replaced. A write
    that fails partway leaves no file behind.

    Raises:
        PathRefusedError: ``'file_exists'``, a file is at
            ``path``; ``'not_a_folder'``, a file is where one of its folders
            would be.
        OSError: The folder or the file could not be written.
    """
    folder_to_make(path.parent).mkdir(parents=True, exist_ok=True)
    try:
        with open(path, 'xb') as written:
            written.write(data)
    except FileExistsError as e:
        raise PathRefusedError(
            'file_exists',
            str(path),
            f'{path.name} already exists. Please give a new name.',
        ) from e
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def resolves_inside(root: str | pathlib.Path, path: str | pathlib.Path) -> bool:
    """Whether ``path`` is ``root`` or under it, once every link and ``..`` in both is followed.

    A name built from data -- a record's protocol path, an output named from
    a protocol's steps -- can climb out of the folder it is joined to; the
    text alone cannot tell, so both sides are resolved first.
    """
    return pathlib.Path(path).resolve().is_relative_to(pathlib.Path(root).resolve())


def lies_in(folder: str | pathlib.Path, path: str | pathlib.Path) -> bool:
    """Whether ``path`` is ``folder`` or under it, judged by the file system's identity of the folder, not its spelling.

    For a check that refuses what is inside: ``resolves_inside`` compares
    resolved text, and a case-insensitive file system (macOS, Windows)
    keeps the case a path was typed in, so another spelling of the same
    folder reads as outside it. Here each existing folder on ``path``'s way
    is compared with ``folder`` as the system identifies it; the parts of
    ``path`` not yet made are skipped.

    Raises:
        OSError: ``folder``, or a part of ``path`` that is there, cannot be
            read.
    """
    target = os.stat(folder)
    resolved = pathlib.Path(path).resolve()
    for candidate in (resolved, *resolved.parents):
        try:
            if os.path.samestat(os.stat(candidate), target):
                return True
        except (FileNotFoundError, NotADirectoryError):
            # Not made yet: a new file or folder an upload would create.
            continue
    return False


def allocate_directory(desired: pathlib.Path) -> pathlib.Path:
    """Reserve a new directory at ``desired``, or the next free name after it.

    Output directory names are derived from second-resolution timestamps, so
    two captures started inside the same second ask for the same name. The
    reservation IS the creation: ``mkdir(exist_ok=False)`` fails if the name is
    taken, so two racing callers cannot both win one. Checking first and
    creating after would let the loser silently join -- and a joined directory
    mixes two captures' files under one manifest, with per-capture indices that
    restart, which reads back as a single scrambled capture.

    The plain name is kept when it is free, so ordinary output names never
    carry a suffix.

    Args:
        desired: The directory to create, suffix-free.

    Returns:
        The directory actually created -- ``desired``, or ``desired`` with a
        numeric suffix.

    Raises:
        CaptureLocationError: if the parent does not exist or is not writable,
            or if every candidate name is taken.
    """
    desired = pathlib.Path(desired)
    for candidate in (desired.with_name(name) for name in _numbered(desired.name)):
        try:
            candidate.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        except (FileNotFoundError, NotADirectoryError) as exc:
            # A missing parent means the configured capture location is wrong --
            # an unplugged drive, a stale path from another machine. Creating it
            # would put the capture in a new empty directory on whatever volume
            # happens to be mounted there, where the user will not look for it.
            raise _inaccessible(desired.parent) from exc
        except OSError as exc:
            raise CaptureLocationError(
                'capture_location_unusable',
                f'Could not create {candidate} in the capture location ({system_words(exc)}).',
            ) from exc
        return candidate
    raise CaptureLocationError(
        'names_exhausted',
        f'{desired.name} and its first {MAX_COLLISION_SUFFIX} numbered variants '
        'all exist in the capture location. Please move or remove some captures, or '
        'choose a different save location.',
    )


def move_aside(path: pathlib.Path, suffix: str) -> pathlib.Path:
    """Rename ``path`` to its name plus ``suffix``, or the next free numbered name.

    A name already taken is never replaced, so every copy moved aside before
    is kept.

    Returns:
        Where the file now is.

    Raises:
        OSError: the rename failed, or the name and its first
            MAX_COLLISION_SUFFIX numbered variants all exist.
    """
    for candidate in (path.with_name(name) for name in _numbered(path.name + suffix)):
        if not candidate.exists():
            os.replace(path, candidate)
            return candidate
    raise FileExistsError(
        f'{path.name}{suffix} and its first {MAX_COLLISION_SUFFIX} numbered variants all exist'
    )


@contextlib.contextmanager
def written_whole(target: str | os.PathLike) -> Iterator[pathlib.Path]:
    """Yield a name beside *target* to write to, moved onto *target* once the block ends.

    The one way LVP writes a file whole. A writer opened on the target
    itself leaves a truncated file under the real name when the write stops
    partway (a full disk, a crash), which a later reader takes for the
    file. A block that raises, ``BaseException`` included, leaves the
    target as it was and nothing beside it; a process crash leaves only the
    temporary. Its name is the target's whole name, then 8 hex characters,
    then ``.tmp``:

    - the whole name first, because the support report blanks a stored API
      key in every file whose name begins ``current.json``, and a settings
      temporary left by a power cut is copied into it;
    - unique, because two launches at once seed the same folder, and the
      video writer's picker steps past a taken name, which would leave a
      stale fixed-name temporary to be moved onto the video's name;
    - ``.tmp`` last, so no image or video search takes a leftover for a
      file of its kind. A writer that picks its format from the name is told
      the format instead.

    It is named, not created, since a created file is itself a taken name
    to that picker. Durability is the block's: only a block that fsyncs
    survives a power cut (``write_whole``).

    Raises:
        OSError: the move onto *target* failed; nothing is left beside it.
    """
    target = pathlib.Path(target)
    temporary = target.with_name(f'{target.name}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        yield temporary
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def write_whole(file: str | os.PathLike, data: dict, *, indent: int) -> None:
    """Write ``data`` to ``file`` as JSON: the whole new file, or the old one untouched.

    Flushed to the drive before it takes the name, so a power cut mid-save
    leaves the previous file whole, or no file where there was none. Its
    three writers: the live settings, the user's only copy of their
    configuration, read as UTF-8 by ``settings_init.read_settings_json``;
    a recording's manifest, the only carrier of its color and measured
    rate, which a later video build refuses when it finds one cut short;
    and a board's firmware update request, which says where the files of a
    board cut off part way through its update are kept.
    The text is encoded before the file is opened: ``json.dump``'s
    streaming encoder took about seven times as long on an hour-long
    recording's manifest, written while the recording engine holds the
    lock its frame ingest takes.

    Args:
        file: The file to write.
        data: What it holds.
        indent: The JSON indent its readers and the files already on disk
            use: 4 for the settings, 2 for a manifest and a request.

    Raises:
        OSError: the write or the replace failed; the file is unchanged and
            nothing is left beside it.
    """
    text = json.dumps(data, indent=indent)
    with written_whole(file) as temporary, open(temporary, 'w', encoding='utf-8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def free_stem(folder: pathlib.Path, stem: str, endings: tuple[str, ...]) -> str:
    """The first of *stem*, ``<stem>_001`` ... ``<stem>_999`` with no file
    in *folder* named it plus any of *endings*.

    For outputs written as a set: ``free_stem(folder, 'results', ('.csv',
    '_method.json'))`` answers ``results_001`` once either of the first pair
    is there, so the set's files keep one number, and a number one of them
    already holds is skipped. It checks and does not reserve: a caller that
    can race another for the name must reserve it itself.

    Raises:
        FileExistsError: *stem* and its first MAX_COLLISION_SUFFIX numbered
            variants are all taken.
    """
    for candidate in _numbered(stem):
        if not any((folder / f'{candidate}{ending}').exists() for ending in endings):
            return candidate
    raise FileExistsError(
        f'{stem} and its first {MAX_COLLISION_SUFFIX} numbered variants are all taken in {folder}'
    )


def _numbered(name: str) -> list[str]:
    """*name*, then ``<name>_001`` to ``<name>_999``: the names a collision moves to, in order."""
    return [name] + [f'{name}_{i:03d}' for i in range(1, MAX_COLLISION_SUFFIX + 1)]


def capture_location_problem(parent_dir: pathlib.Path) -> str | None:
    """Say why ``parent_dir`` could not hold a new output directory, or None.

    Answers WITHOUT writing anything, because the caller is a run's
    preparation gate: it promises a refused request leaves nothing on
    disk, so a probe file is not available to it even as a temporary.

    The predicate is ``os.access`` on the nearest EXISTING ancestor,
    because the directory itself is normally absent -- ``ProtocolData``,
    ``Manual/Z-Stacks`` and their siblings are created by the first run
    that needs them, so testing the leaf alone would refuse every run
    into a fresh save location.

    Deliberately weaker than a write: it passes on a full disk, and on
    mounts that report permissions they do not honor. Those reach
    ``allocate_directory`` at commit time and are reported from there,
    as the failed run they are.

    A level the system will not let it look at (one under a folder this
    process may not search) cannot be reached, as ``require_capture_location``
    refuses it, in the system's words.

    Args:
        parent_dir: The directory the run would create its output in.

    Returns:
        A phrase naming the problem, for a caller to put in a sentence,
        or None when nothing about the location says it cannot be used.
    """
    existing = pathlib.Path(parent_dir)
    while (at := what_is_at(existing)) is At.NOTHING:
        parent = existing.parent
        if parent == existing:
            # Walked the whole path without finding anything that exists:
            # an unmounted drive, or a path saved on another machine.
            return f'{existing} does not exist'
        existing = parent
    if isinstance(at, OSError):
        return f'{existing} cannot be reached ({system_words(at)})'
    if at is not At.FOLDER:
        return f'{existing} is a file, not a folder'
    # Entering a directory and creating in it are separate permissions,
    # and a location missing either one cannot take the output.
    if not os.access(existing, os.W_OK | os.X_OK):
        return f'{existing} is not writable'
    return None


# The installer drops this file in the folder it installs; nothing else writes it.
INSTALLED_MARKER = 'marker.lvpinstalled'


class AppRuntime(StrEnum):
    """How this process was launched: the one answer every reader takes.

    ``SOURCE``: a Python interpreter running a checkout or pip install.
    ``BUNDLE``: a PyInstaller build the installer did not install (a build
    run from ``dist``). ``INSTALLED``: a PyInstaller build in the folder the
    installer wrote, which holds its marker.
    """

    SOURCE = 'source'
    BUNDLE = 'bundle'
    INSTALLED = 'installed'

    @property
    def frozen(self) -> bool:
        """Whether the process is a PyInstaller build, installed or not."""
        return self != AppRuntime.SOURCE


def launch_root() -> pathlib.Path:
    """The folder this process was launched from, links not followed.

    The bundle's folder for a PyInstaller build, where the installer drops
    its marker; otherwise the checkout whose ``src/`` the interpreter found
    this module in. The bundle's, not the exe's own: a program the build
    keeps in a folder under it belongs to the same installation, and is
    handed the bundle as ``<its folder>/..``, made plain here. Links are not
    followed: a simulator run from a scratch folder of links into a clone
    keeps its logs and settings in that folder, not the clone's.
    ``_lumascope.lib.build_files.build_root`` follows them, for the build's own files and git.
    """
    if frozen():
        return pathlib.Path(os.path.abspath(build_root()))
    return pathlib.Path(os.path.abspath(__file__)).parents[3]


def app_runtime() -> AppRuntime:
    """How this process was launched, read afresh on each call.

    A marker beside a source checkout does not make it installed: only a
    frozen build is ever installed.
    """
    if not frozen():
        return AppRuntime.SOURCE
    if (launch_root() / INSTALLED_MARKER).exists():
        return AppRuntime.INSTALLED
    return AppRuntime.BUNDLE


def read_version() -> tuple[str, str]:
    """Read version and build timestamp from the build's version.txt -- the one reader of it.

    Returns (version, build_timestamp). Either may be empty string on error.
    Line 1 = version string (path-safe, e.g., "4.0.0-beta2")
    Line 2 = build timestamp (display only, e.g., "2026-03-27 18:52")

    Read as utf-8-sig: a byte-order mark is not whitespace, so ``strip``
    would leave it on line 1. The version names the per-user data folder
    and is stamped into the TIFF Software tag of every saved image, where
    a non-ASCII character raises "TIFF strings must be 7-bit ASCII" and no
    image can be saved at all.
    """
    version_file = build_root() / 'version.txt'
    try:
        lines = version_file.read_text(encoding='utf-8-sig').splitlines()
        version = lines[0].strip() if len(lines) > 0 else ''
        build_timestamp = lines[1].strip() if len(lines) > 1 else ''
        return version, build_timestamp
    except FileNotFoundError:
        return '', ''
    except (OSError, UnicodeDecodeError) as e:
        # Present but unreadable is not the source-tree case above: say so.
        # This runs while the logger module is still being imported, before
        # any handler exists, so the record reaches stderr through logging's
        # last-resort handler.
        logging.getLogger('LVP.modules.path_utils').warning(
            f'version.txt at {version_file} could not be read: {e}'
        )
        return '', ''


def data_folder_name(version: str) -> str:
    """The name of an installed build's per-user data folder, in Documents.

    Named here and placed by ``get_source_root``, which every reader of
    the folder takes it from: the logger, which writes the logs there and
    seeds the shipped data into it (``seed_installed_data_root``), and
    every reader of an installation file.
    """
    return f'LumaViewPro {version}'


def get_source_root(
    installation_path: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Return the writable user data root for the current app session.

    The one derivation of it: an installed build keeps its data in
    Documents, in a folder named for its version (``installed_data_root``);
    any other run keeps it in the folder it was launched from.

    Raises:
        InstallationFileError: an installed build whose ``version.txt`` names
            no version, so its data folder has no name.
    """
    if installation_path is not None:
        return pathlib.Path(installation_path)

    if app_runtime() != AppRuntime.INSTALLED:
        return launch_root()

    installed = installed_data_root()
    if installed is None:
        raise InstallationFileError(build_root() / 'version.txt', 'names no version')
    return installed


def installed_data_root() -> pathlib.Path | None:
    """An installed build's data folder in Documents, which its launch seeds; None for any other run.

    The one derivation of that folder: ``get_source_root`` answers it for
    an installed build, and ``InstallationFileError`` asks it which advice
    fixes a file. Never raises, since the refusal's own words ask it: an
    installed build whose ``version.txt`` names no version has no such
    folder and answers None, which ``get_source_root`` refuses.
    """
    if app_runtime() != AppRuntime.INSTALLED:
        return None
    version, _build_timestamp = read_version()
    if not version:
        return None

    import platformdirs

    documents_dir = pathlib.Path(platformdirs.user_documents_dir())
    return documents_dir / data_folder_name(version)


# The files the build ships under data/ that are the user's to change: their
# plates (the manual's custom-labware page edits labware.json in the data
# folder) and the protocols, the default one the template's protocol path.
# Every other shipped file is the build's own, and an installed build reads
# it from the build (``resolve_data_file``). Its data folder is named for the
# version alone, so a later build of that version finds the earlier one's
# folder: a copy of the build's files there would be the earlier build's.
USER_DATA_FILES = ('labware.json', 'example_protocol.tsv', 'new_default_protocol.tsv')


def seed_installed_data_root() -> None:
    """Copy into an installed build's data folder each of ``USER_DATA_FILES`` it lacks.

    An installed build's data folder is in Documents and starts empty. A
    file already there is the user's and is never overwritten; one the
    folder lacks, at its first launch or after a removal, is copied. Each
    file is copied whole (``written_whole``), so a file at its name is
    always the whole shipped file: a copy that fails leaves nothing, a
    process killed partway leaves only a temporary, which no reader names,
    and the next launch copies it again; two launches at once each move a
    whole copy of the same bytes. Any other run's data root is the folder
    it was launched from, holding the build's own data, and is left as it
    is.

    Raises:
        OSError: a file could not be copied; the files moved before it stay.
    """
    if app_runtime() != AppRuntime.INSTALLED:
        return
    shipped = build_root() / 'data'
    data = get_source_root() / 'data'
    for name in USER_DATA_FILES:
        source = shipped / name
        target = data / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with written_whole(target) as partial:
            shutil.copy2(source, partial)


def get_log_dir(installation_path: str | pathlib.Path | None = None) -> pathlib.Path:
    """The one log folder: ``logs/LVP_Log`` under the data root.

    Every log the app writes goes here, and so does every bench result
    (a probe's verdict, a hardware test's record), so the support zip
    carries them together.
    """
    return get_source_root(installation_path) / 'logs' / 'LVP_Log'


def desktop_folder() -> pathlib.Path:
    """The user's Desktop, where a person expects a support ZIP; the home folder when there is none.

    Through platformdirs, so a localized Desktop ("Schreibtisch" on German
    Windows) is the one found. The one Desktop for every caller that names
    it: the GUI's support report and logs zip.
    """
    import platformdirs

    desktop = pathlib.Path(platformdirs.user_desktop_dir())
    return desktop if desktop.is_dir() else pathlib.Path.home()


def resolve_data_file(
    *parts: str,
    installation_path: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """The file under ``data/`` that a reader of it reads: the one answer.

    The data root's (``get_source_root(installation_path)``), but on an installed
    build: there a file the build ships for its own reading -- every one
    but ``USER_DATA_FILES`` -- is the build's (``build_root()/data``), so
    the build that runs is the build whose template and catalogs are read,
    whatever an earlier build of the version left in the data folder. A
    file the build does not ship (``current.json``, anything the user
    keeps there) is the data folder's. A caller's ``installation_path`` naming a
    folder of its own reads that folder's. The installed folder is
    recognized as the folder it names, however the path is spelled: the
    hosts hand it on as a string.
    """
    root = get_source_root(installation_path)
    installed = installed_data_root()
    shipped = build_root().joinpath('data', *parts)
    if (
        installed is not None
        and parts[0] not in USER_DATA_FILES
        and shipped.exists()
        and root.resolve() == installed.resolve()
    ):
        return shipped
    return root.joinpath('data', *parts)


def _one_value_per_key(pairs: list[tuple[str, object]]) -> dict:
    # json keeps the last of two equal keys and says nothing, so a pasted
    # copy that keeps its name would silently replace the entry it copied.
    contents = {}
    for key, value in pairs:
        if key in contents:
            raise ValueError(f'it holds the key {key!r} twice in one object')
        contents[key] = value
    return contents


def _finite_float(text: str) -> float:
    # A number too large for a float (1e400) parses to inf without ever
    # reaching parse_constant, so finiteness is judged on the value.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'it holds the number {text}, which is not finite')
    return value


def _no_constant(text: str) -> float:
    raise ValueError(f'it holds {text}, which is not a number')


def read_installation_file(path: str | pathlib.Path) -> dict:
    """The JSON object in a file the installation ships, or a refusal naming the file.

    The one reader for these files, so every one of them fails the same
    way: the installation is at fault, not the user's settings, and a
    caller that answered a settings error by falling back to the shipped
    template would replace good settings and still fail on the same file.

    Raises:
        InstallationFileError: the file is missing, unreadable, not JSON,
            holds a key twice in one object, holds a number that is not
            finite (``NaN``, ``Infinity``, ``1e400``), holds a number or
            nesting the parser cannot hold, or holds something other than
            a JSON object.
    """
    try:
        with open(path, encoding='utf-8') as read_file:
            contents = json.load(
                read_file,
                object_pairs_hook=_one_value_per_key,
                parse_float=_finite_float,
                parse_constant=_no_constant,
            )
    except FileNotFoundError as e:
        raise InstallationFileError(path, 'is missing') from e
    except json.JSONDecodeError as e:
        raise InstallationFileError(path, f'is not valid JSON ({e})') from e
    except (OSError, UnicodeDecodeError) as e:
        raise InstallationFileError(path, f'cannot be read ({system_words(e)})') from e
    # The three refusals above, and valid JSON the parser cannot hold: an
    # integer past Python's digit limit, or nesting past the recursion limit.
    except (ValueError, RecursionError) as e:
        raise InstallationFileError(path, f'could not be parsed ({e})') from e
    if not isinstance(contents, dict):
        raise InstallationFileError(path, f'holds {a_type_named(contents)}, not a JSON object')
    return contents
