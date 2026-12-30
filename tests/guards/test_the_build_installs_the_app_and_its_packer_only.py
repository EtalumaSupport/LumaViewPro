"""The Windows build's venv is the app's requirements plus the packer, nothing else.

scripts/appBuild/build.ps1 installs requirements-build.txt into the venv
PyInstaller packs from. Anything installed there can be collected into the
installer through a library's optional import (scipy and scikit-image import
pytest inside a function), so the build's hand-written file adds exactly
PyInstaller and its hooks to requirements.in, and is the one hand-written file
that names them. Their exact versions are the build lock's, which the lock
guard (test_the_lock_states_every_pin.py) holds to its .in.
"""

from packaging.requirements import Requirement

from tests.ast_seams import REPO_ROOT, tracked_files

PACKER = {'pyinstaller', 'pyinstaller-hooks-contrib'}


def _requirements(name):
    """Every requirement a hand-written file names, following its -r includes."""
    found = []
    for raw in REPO_ROOT.joinpath(name).read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith('-r '):
            found += _requirements(line[3:].strip())
            continue
        assert not line.startswith('-'), f'{name}: an option this reader does not follow: {line}'
        found.append(Requirement(line))
    return found


def test_the_build_file_adds_exactly_the_packer_to_the_app():
    app = {r.name.lower() for r in _requirements('requirements.in')}
    added = {r.name.lower() for r in _requirements('requirements-build.in')} - app
    assert added == PACKER


def test_no_users_install_and_no_build_has_kivy():
    # The locks, so a package that brings Kivy with it is seen too.
    for name in ('requirements.txt', 'requirements-build.txt'):
        kivy = {pinned for pinned in _requirements(name) if 'kivy' in pinned.name.lower()}
        assert not kivy, f'{name}: {kivy}'
    assert 'kivy' in {pinned.name.lower() for pinned in _requirements('requirements-dev.txt')}


def test_no_other_hand_written_requirements_file_names_the_packer():
    for path in [REPO_ROOT / rel for rel in tracked_files(pattern='requirements*.in')]:
        if path.name == 'requirements-build.in':
            continue
        own = {
            Requirement(line).name.lower()
            for raw in path.read_text().splitlines()
            if (line := raw.split('#', 1)[0].strip()) and not line.startswith('-')
        }
        assert not own & PACKER, path.name
