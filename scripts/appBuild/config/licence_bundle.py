# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which installed distributions a frozen build bundles, read from its files.

The release spec ships each bundled distribution's dist-info folder, with
its licence files. Which distributions those are is read here from the
files the Analysis collected: each source file is matched to the
distribution whose installed file list (its RECORD) holds it. A name-based
match cannot do this: a distribution's top_level.txt need not name the
folders its files ship in (pywin32's names neither ``win32`` nor
``pywin32_system32``), so its files looked like LVP's own and shipped
without a licence.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import sysconfig
from collections.abc import Iterable


def _path_key(path) -> str:
    return os.path.normcase(os.path.realpath(path))


def bundled_distributions(
    source_paths: Iterable[str],
    distributions: Iterable[importlib.metadata.Distribution] | None = None,
    site_packages: Iterable[str] | None = None,
) -> list[str]:
    """Return the sorted names of the distributions that own the bundled files.

    A bundled file inside ``site_packages`` that no distribution claims
    refuses the build, naming the file: its licence cannot be found. A file
    outside them (LVP's own, the interpreter's) is not a distribution's.
    ``distributions`` defaults to the build environment's installed ones,
    ``site_packages`` to its purelib and platlib directories.
    """
    if distributions is None:
        distributions = importlib.metadata.distributions()
    if site_packages is None:
        paths = sysconfig.get_paths()
        site_packages = {paths['purelib'], paths['platlib']}
    roots = [_path_key(root) + os.sep for root in site_packages]

    owner_by_file: dict[str, set[str]] = {}
    for dist in distributions:
        name = dist.metadata['Name']
        for file in dist.files or ():
            owner_by_file.setdefault(_path_key(dist.locate_file(file)), set()).add(name)

    owners: set[str] = set()
    unclaimed: list[str] = []
    for source in source_paths:
        # A namespace package's entry names no file ('-'): nothing to own.
        if not source or not os.path.isfile(source):
            continue
        key = _path_key(source)
        claimed = owner_by_file.get(key)
        if claimed:
            owners |= claimed
        elif any(key.startswith(root) for root in roots):
            unclaimed.append(source)
    if unclaimed:
        raise SystemExit(
            f'FATAL: licence collection: {len(unclaimed)} bundled file(s) in '
            f'site-packages belong to no installed distribution, first '
            f'{unclaimed[0]}; their licence cannot be found.'
        )
    return sorted(owners)


# Where the build interpreter's licence ships, relative to the dist root.
INTERPRETER_LICENCE = os.path.join('docs', 'licenses', 'LICENSE.Python.txt')

# CPython's Windows build writes its LICENSE.txt as the PSF licence followed
# by the Microsoft C runtime's terms (PC/crtlicense.txt), bzip2's, libffi's,
# OpenSSL's, and Tcl's and Tk's licence terms (PCbuild/regen.targets,
# _RegenLicense): the licences of the runtime PyInstaller collects from the
# interpreter, which no wheel's dist-info carries. Each phrase is one the
# section states; the notices' CPython, C runtime and Tcl/Tk rows name this
# file for their texts.
INTERPRETER_LICENCE_SECTIONS = {
    'the PSF licence': 'PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2',
    "the Microsoft C runtime's terms": 'Microsoft Distributable Code',
    "Tcl's and Tk's licence terms": 'Regents of the University of California',
}


def ship_interpreter_licence(dist_root: str, base_prefix: str) -> str:
    """Copy the build interpreter's LICENSE.txt into the dist tree; return where it went.

    Copied whole from the interpreter the build ran on, so the installation
    states that build's runtime, whatever its version bundles. A licence
    file that is missing, or lacks one of ``INTERPRETER_LICENCE_SECTIONS``
    (an interpreter not built as python.org's Windows installer is),
    refuses the build, naming what it lacks.
    """
    source = os.path.join(base_prefix, 'LICENSE.txt')
    if not os.path.isfile(source):
        raise SystemExit(
            f'FATAL: interpreter licence: {source} is missing; the installation '
            f'cannot state the licence of the Python runtime it carries.'
        )
    # Read for its phrases only: the file ships as the bytes it is.
    with open(source, 'rb') as handle:
        words = ' '.join(handle.read().decode('utf-8', errors='replace').split())
    lacking = [name for name, phrase in INTERPRETER_LICENCE_SECTIONS.items() if phrase not in words]
    if lacking:
        raise SystemExit(
            f'FATAL: interpreter licence: {source} lacks {", ".join(lacking)}; build '
            f"with python.org's Windows Python, whose LICENSE.txt carries them."
        )
    target = os.path.join(dist_root, INTERPRETER_LICENCE)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(source, target)
    return target
