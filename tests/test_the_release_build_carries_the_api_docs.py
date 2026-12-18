# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The Windows installation carries every file of the API's examples and guide, each at its own path.

Mac and Linux run from the source tree and have every doc. The Windows
build ships only what the release spec's ``datas`` names, so a file the
spec's patterns missed is a dead link in the installed docs: the plugin
tutorial's ``hello_postproc/`` and the MATLAB examples the guide links
were missing from it. A file is carried when it lands at the path it has
in the repository, so every relative link between the pages resolves.
"""

import ast
import posixpath
import re
from pathlib import PurePosixPath

from tests.ast_seams import REPO_ROOT, tracked_files

SPEC = REPO_ROOT / 'scripts' / 'appBuild' / 'config' / 'lumaviewpro_win_release.spec'
SHIPPED_TREES = ('docs/api_examples', 'docs/guide')


def _spec_datas() -> list[tuple[str, str]]:
    """The spec's literal ``datas`` list; the spec is executed by PyInstaller, not imported."""
    for node in ast.parse(SPEC.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and [getattr(t, 'id', None) for t in node.targets] == [
            'datas'
        ]:
            return ast.literal_eval(node.value)
    raise AssertionError(f'{SPEC} assigns no literal datas list')


def _landing(path: str, source: str, dest: str) -> PurePosixPath | None:
    """Where PyInstaller puts ``path`` for one ``(source, dest)`` entry, or None when the entry does not take it.

    A folder source is copied whole, its tree kept under ``dest``; any
    other source is a file or a glob whose ``*`` stays in one folder, and
    each file it matches lands in ``dest`` by its name.
    """
    file = PurePosixPath(path)
    source_path = PurePosixPath(source)
    if source_path in file.parents:
        return PurePosixPath(dest) / file.relative_to(source_path)
    # The whole path matched, as full_match would, which needs 3.13: match()
    # anchors only at the right, so the same number of parts anchors both ends.
    if len(file.parts) == len(source_path.parts) and file.match(source):
        return PurePosixPath(dest) / file.name
    return None


def test_every_example_and_guide_file_lands_at_its_own_path():
    datas = _spec_datas()
    wrong = []
    for path in tracked_files(SHIPPED_TREES, pattern='**/*'):
        landings = {at for source, dest in datas if (at := _landing(path, source, dest))}
        if landings != {PurePosixPath(path)}:
            wrong.append(f'{path}: lands at {sorted(map(str, landings)) or "nothing"}')
    assert not wrong, 'the Windows build does not carry these at their own paths:\n' + '\n'.join(
        wrong
    )


_LINK = re.compile(r'\]\(([^)\s]+)')


def test_every_file_a_shipped_page_links_is_shipped_at_its_own_path():
    # A page the spec ships whole, by its own entry, can link a page the
    # spec does not name: the changelog the guide and the level table
    # link was missing from the installation.
    datas = _spec_datas()

    def shipped(path: str) -> bool:
        return {at for source, dest in datas if (at := _landing(path, source, dest))} == {
            PurePosixPath(path)
        }

    pages = [
        path
        for path in ['README.md', *tracked_files(('docs',), pattern='**/*.md')]
        if shipped(path)
    ]
    missing = set()
    for page in pages:
        text = (REPO_ROOT / page).read_text(encoding='utf-8')
        for target in _LINK.findall(text):
            target = target.split('#', 1)[0]
            if not target or ':' in target:
                continue
            linked = posixpath.normpath(posixpath.join(posixpath.dirname(page), target))
            if (REPO_ROOT / linked).is_file() and not shipped(linked):
                missing.add(f'{linked}, linked from {page}')
    assert not missing, 'shipped pages link files the Windows build does not carry:\n' + '\n'.join(
        sorted(missing)
    )
