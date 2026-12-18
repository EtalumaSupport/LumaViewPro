"""The user manual the Windows release build carries: rendered from the clone, shipped in ``docs/``.

The manual's sources are ``docs/manual/``; its PDF is never committed. The
release spec imports this module and renders the PDF before PyInstaller's
Analysis, so every installer carries the manual of its own commit, and a
build that cannot render it is refused before anything is packed. The
installer's desktop shortcut opens the PDF at ``INSTALLED_PATH`` under the
install folder (``build_exe/wix/Package.wxs``).
"""

from __future__ import annotations

import os
import shutil
import subprocess

# Where ``quarto render`` writes the PDF: Quarto's default output folder for a
# book (``_quarto.yml`` names no ``output-dir``) and the ``output-file`` it names.
RENDERED_PDF = os.path.join('docs', 'manual', '_book', 'LumaViewPro-Manual.pdf')
# The PDF's folder in the frozen tree, beside the API guide the build ships.
BUNDLE_DIR = 'docs'
INSTALLED_PATH = os.path.join(BUNDLE_DIR, os.path.basename(RENDERED_PDF))

_INSTALL_STEPS = 'docs/manual/README.md, "Install Quarto"'


def manual_bundle_entries(source_root: str) -> list[tuple[str, str]]:
    """Render the manual from ``source_root`` and return its datas entry.

    Quarto's version is checked by Quarto itself, from ``_quarto.yml``'s
    ``quarto-required``: another version exits non-zero and is refused here.
    Quarto writes its progress to stderr, so only the exit code is judged.

    Raises:
        SystemExit: Quarto is not on PATH, or the render failed.
    """
    # shutil.which, since Windows' subprocess finds only a .exe by bare name.
    quarto = shutil.which('quarto')
    if quarto is None:
        raise SystemExit(
            f'FATAL: Quarto is not on PATH, so the user manual cannot be rendered '
            f'and the installer would ship without it. Install it: {_INSTALL_STEPS}.'
        )
    result = subprocess.run(
        [quarto, 'render', os.path.join('docs', 'manual'), '--to', 'typst'],
        cwd=source_root,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f'FATAL: the user manual did not render (quarto exit {result.returncode}); '
            f'its own message is above. The installer would ship without it.'
        )
    return [(os.path.join(source_root, RENDERED_PDF), BUNDLE_DIR)]
