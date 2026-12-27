# -*- mode: python ; coding: utf-8 -*-

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.join(SPECPATH, 'src'))
_sys.path.insert(0, _os.path.join(SPECPATH, 'scripts', 'appBuild', 'config'))

# Which window this build is, and the engineering plugin's folder when it
# carries one (window_build.py). What belongs to one window alone is under
# its own branch below; everything else is both builds'.
import window_build as _window_build

_window = _window_build.read_window_build(SPECPATH)

if _window.is_qt:
    _kivy_trees = []
    # The qt package, and the plugin when there is one, are found by the
    # collectors below, which import by name before the Analysis runs.
    _sys.path.insert(0, SPECPATH)
    if _window.plugin_folder:
        _sys.path.insert(0, _window.plugin_folder)
else:
    # Kivy's environment, the app's own, set before anything here loads Kivy:
    # PyInstaller's analysis imports Kivy in child processes that inherit it,
    # and without it each writes a log into the build host's hidden ~/.kivy/logs.
    from _lumascope.modules.app_environment import set_kivy_environment

    set_kivy_environment()

    from kivy_deps import sdl2, glew

    _kivy_trees = [Tree(p) for p in (sdl2.dep_bins + glew.dep_bins)]

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

app_name = 'lumaviewpro'
datas = [
    ('data', 'data'),
    # The Python itself ships in the frozen archive. Of the source folders,
    # the app opens exactly two files from disk at run time: the Kivy
    # layout (lumaviewpro.py loads 'ui/lumaviewpro.kv' by path; added below,
    # for the Kivy window alone) and the simulator version pin
    # (src/_lumascope/drivers/sim_wire/backend.py reads it at import, and the session imports the backend to resolve the tier on
    # every simulated start). Loose .py copies beside the archive were
    # never read -- and because PyInstaller puts the app folder on
    # sys.path, a loose copy could satisfy a string-built import the
    # analysis missed and hide the missing hidden import. The gate after
    # COLLECT keeps them out.
    # Beside the backend module, where it is read: the package is collected by
    # its import name, so its destination drops the source tree's src/.
    ('src/_lumascope/drivers/sim_wire/runtime/MICROPYTHON_PIN', '_lumascope/drivers/sim_wire/runtime'),
    # Swagger UI's files, read beside the REST app module, which serves them
    # as /docs, so the interactive reference works with no internet.
    ('src/_lumascope/rest/swagger_ui', '_lumascope/rest/swagger_ui'),
    ('docs/licenses', 'docs/licenses'),
    ('docs/LICENSE', 'docs'),
    ('docs/THIRD_PARTY_NOTICES.md', 'docs'),
    ('docs/CONTRIBUTORS.md', 'docs'),
    # The API's documents, for the reader of an installation: the guide (its hub and its files),
    # the generated reference, the plugin tutorial the guide links to and its level table, and
    # the examples with their REST twins. The app opens none of them. The guide and the
    # examples ship as whole folders, so every file their pages link is installed, whatever
    # its kind or depth (the MATLAB examples, the plugin package).
    ('docs/api-guide.md', 'docs'),
    ('docs/guide', 'docs/guide'),
    ('docs/api-reference.md', 'docs'),
    ('docs/api-changelog.md', 'docs'),
    # At the installation's root, as in the repository: the guide's getting
    # started links its source-install sections.
    ('README.md', '.'),
    ('docs/plugin-tutorial.md', 'docs'),
    ('docs/plugin-api-levels.md', 'docs'),
    ('docs/api_examples', 'docs/api_examples'),
    ('version.txt', '.'),
    ('.git_archival.txt', '.'),
]

# imagecodecs uses lazy submodule imports for each compression
# algorithm (lzw_encode, zlib_encode, etc.). PyInstaller can't follow
# them statically, so the previous {_imcd, _shared}-only hidden-import
# list missed lzw_encode and the bundle crashed on every TIFF write
# with `compression='lzw'`. collect_submodules picks up the full set;
# install-size cost is minor and future tifffile compression options
# just work.
hiddenimports = [
    *collect_submodules('imagecodecs'),
    'skimage.measure',
    'win32timezone',
    # FX2 (LVC) USB driver imports -- pyusb + libusb1 dynamic submodules
    # that PyInstaller can't follow statically.
    'usb',
    'usb.core',
    'usb.util',
    'usb.backend.libusb1',
    'usb1',
    # The public face (src/lumascope/__init__.py): nothing first-party imports
    # it, and a plugin's `from lumascope import PluginSpec` needs it in the app.
    'lumascope',
]

# Settings of the Analysis that differ between the two windows.
if _window.is_qt:
    _runtime_hooks = [
        _os.path.join(
            SPECPATH, 'scripts', 'appBuild', 'config', _window_build.QT_RUNTIME_HOOK + '.py'
        )
    ]
    _collection_mode = {_package: 'py' for _package in _window_build.LOOSE_PACKAGES}
    # The window imports each panel by the name qt/panels/registry.py gives
    # it, which the analysis cannot follow.
    hiddenimports += collect_submodules('qt.panels', on_error='raise')
    if _window.plugin_folder:
        # Nothing first-party imports the plugin: LumaViewPro finds it by its
        # entry point, in the dist-info folder the licence collection ships.
        from _lumascope.modules.plugins import ENGINEERING_PLUGIN as _engineering_plugin

        hiddenimports += collect_submodules(_engineering_plugin, on_error='raise')
        datas += collect_data_files(_engineering_plugin)
else:
    _runtime_hooks = []
    _collection_mode = {}
    datas.append(('ui/lumaviewpro.kv', 'ui'))

# imagecodecs keeps the licence text of each codec library it links in its
# own licenses/ folder, outside its metadata, so the metadata collection
# below does not reach it. The licence gate after COLLECT checks it arrived.
datas += collect_data_files('imagecodecs', includes=['licenses/*'])

# The FX2's firmware hex and the driver's Windows libusb, each where the
# frozen app looks for it; the build is refused without either
# (fx2_bundle.py says where and why).
from fx2_bundle import check_fx2_dist, fx2_bundle_entries
from licence_bundle import bundled_distributions, ship_interpreter_licence

_fx2_datas, binaries = fx2_bundle_entries(SPECPATH)
datas += _fx2_datas

# The user manual, rendered from this clone into docs/, where the installer's
# desktop shortcut opens it; the build is refused when it cannot render
# (manual_bundle.py).
from manual_bundle import manual_bundle_entries

datas += manual_bundle_entries(SPECPATH)

# The build ID lives in its own file, never in version.txt. version.txt
# line 1 names the user's Documents data folder and is stamped into the
# TIFF Software tag of every saved image, so a diagnostic writer sharing
# that file is a path-critical string one encoding default away from
# breaking capture -- which is what 4.0.0-beta29 shipped.
#
# build.ps1 (v3+) writes build_id.txt into the clone before PyInstaller
# runs, so a real build always has one. Running this spec by hand is not
# a build event and legitimately has none; the banner already reports
# "source / dev" for that case, so absence must not fail the spec.
if _os.path.exists('build_id.txt'):
    datas.append(('build_id.txt', '.'))

# Each exe's Windows version resource: company, product and version, from
# the file build.ps1 writes beside build_id.txt; a hand run has none and
# builds exes without one (exe_version_info.py).
from exe_version_info import exe_version_info

# Every ids_peak* package is collected WHOLESALE, never left to inference:
# binary-dependency inference is NON-DETERMINISTIC for secondary DLLs -- one build included
# ids_peak's log4cpp DLL and the next silently dropped it, which on a
# client machine surfaces as a bare "DLL load failed" with no build-time
# signal. collect_all mirrors each wheel's package dir exactly; the
# content census in build.ps1 verifies the result name-by-name.
for _ids_pkg in ('ids_peak', 'ids_peak_ipl'):
    _ids_datas, _ids_binaries, _ids_hidden = collect_all(_ids_pkg)
    datas += _ids_datas
    binaries += _ids_binaries
    hiddenimports += _ids_hidden

a = Analysis(
    [_window.entry],
    pathex=['.', 'src', *([_window.plugin_folder] if _window.plugin_folder else [])],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=_runtime_hooks,
    module_collection_mode=_collection_mode,
    excludes=[
        # Drops the module from the dependency graph, which keeps the
        # bundle smaller. It does NOT quiet the build log: PyInstaller's
        # Kivy hook logs while it runs, before graph exclusion applies.
        #
        # Expect CRITICAL "Spelling: Unable to find any valuable Spelling
        # provider" lines during the build. They are Kivy's, they concern
        # a spell-check provider LVP never imports, and nothing keys on
        # them. Considered silencing them two ways and rejected both:
        # installing pyenchant costs ~2-4 MB shipped to buy one clean log
        # line, and excluding 'enchant' here was tried and had no effect
        # (the hook logs before this list is consulted). Revisit only if a
        # build gate ever keys on CRITICAL lines.
        'kivy.lib.gstplayer',   # Kivy GStreamer video provider — LVP uses Pylon/IDS
    ],
    noarchive=False,
)

# Camera-SDK completeness gate. The dist-folder census in build.ps1 sees
# only the BINARY halves of these packages; the pure-Python wrapper
# modules live in the frozen archive and are invisible on disk -- a
# bundle can carry every DLL yet fail `from ids_peak import ids_peak` at
# runtime. Assert the wrappers made it into the analysis, so a
# camera-blind exe fails HERE instead of on a client machine.
_required_pure_modules = [
    'pypylon.pylon',
    'ids_peak.ids_peak',
    'ids_peak.ids_peak_ipl_extension',
    'ids_peak_ipl',
]
if _window.is_qt:
    # Reached only by its name in the panels' list, so it stands for them all.
    _required_pure_modules.append('qt.panels.motion')
_analyzed = {entry[0] for entry in a.pure}
_missing_pure = [m for m in _required_pure_modules if m not in _analyzed]
if _missing_pure:
    raise SystemExit(
        f'FATAL: modules missing from the frozen bundle: {_missing_pure}. '
        f'The exe would import-fail these at runtime: a camera binding loses its '
        f'camera class silently, a panel stops the window. Check the build venv '
        f'wheels and PyInstaller hooks.'
    )
if _window.is_qt:
    _window_build.check_qt_analysis(_analyzed, [_name for _name, _src, _typecode in a.scripts])

# Every distribution the bundle holds code or data from ships its whole
# dist-info folder, at the app root where copy_metadata puts it: its
# licence files (at the folder's root, or under licenses/ for a PEP 639
# wheel) travel with its binaries, and importlib.metadata finds it at run
# time. The set is read from the Analysis, never listed by hand: each file
# it collected, matched to the distribution that installed it
# (licence_bundle). A folder the Analysis already holds (collect_all's) is
# not added twice.
import importlib.metadata as _metadata

_bundled_dist_names = bundled_distributions(
    _src for _dest, _src, _typecode in (*a.scripts, *a.pure, *a.binaries, *a.datas)
)
_collected_tops = {_dest.replace('\\', '/').split('/')[0] for _dest, _src, _typecode in a.datas}
_bundled_dist_infos = []
for _name in _bundled_dist_names:
    _folders = {
        _f.parts[0] for _f in (_metadata.distribution(_name).files or ())
        if _f.parts[0].endswith('.dist-info')
    }
    if len(_folders) != 1:
        raise SystemExit(
            f'FATAL: licence collection: the bundled distribution {_name} has '
            f'{len(_folders)} dist-info folders in the build venv, not one; its '
            f'licence cannot be collected.'
        )
    _bundled_dist_infos.append((_name, _folders.pop()))
_dist_info_trees = [
    Tree(str(_metadata.distribution(_name).locate_file(_folder)), prefix=_folder)
    for _name, _folder in _bundled_dist_infos
    if _folder not in _collected_tops
]
print(f'Licence collection: {len(_bundled_dist_infos)} bundled distributions, '
      f'{len(_dist_info_trees)} dist-info folders added')

pyz = PYZ(a.pure, a.zipped_data)

splash = Splash(
    'data/icons/etaluma_splash.png',
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(10, 50),
    text_size=12,
    minify_script=True,
    always_on_top=True,
    text_color='black',
    text_default='',
)

exe = EXE(
    pyz,
    splash,
    a.scripts,
    [],
    exclude_binaries=True,
    name=app_name,
    contents_directory='.',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    # Windowed build: no PyInstaller bootloader console window. Without
    # this, every .exe launch opened a black terminal alongside the
    # Kivy SDL2 window, and the lock-loser path's os._exit(1) (after
    # writing "ERROR: ... Exiting." to stderr) left that terminal
    # orphaned showing the last stderr line -- the "extra terminal
    # windows that say 'exiting'" symptom researchers see on startup. LVP
    # log output is file-only (KIVY_NO_CONSOLELOG in
    # app_environment.KIVY_ENVIRONMENT), so a windowed build doesn't lose
    # any production logging.
    console=False,
    # Keep the raw traceback out of the bootloader's crash dialog: a
    # researcher must never see one. The dialog itself stays. An exception
    # escaping the application shows "Unhandled exception in script" with the
    # exception's message, after sys.excepthook has run (once the logger is
    # up, the crash hook, which logs it with its traceback). A SystemExit
    # shows nothing, so a startup failure must escape as the exception it is,
    # never as sys.exit.
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['data\\icons\\icon.ico'],
    version=exe_version_info('.', app_name, '{product}'),
)

# The FX2 driver step (src/_lumascope/modules/fx2_driver_step.py), which Repair and the
# installer's uninstall run elevated: its own small executable, without the
# app's splash, in the same folder so it shares the app's binaries.
driver_step = Analysis(
    ['scripts\\appBuild\\build_exe\\fx2_driver\\lvp_fx2_driver_step.py'],
    pathex=['.', 'src'],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
driver_step_exe = EXE(
    PYZ(driver_step.pure, driver_step.zipped_data),
    driver_step.scripts,
    [],
    exclude_binaries=True,
    name='lvp_fx2_driver_step',
    contents_directory='.',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['data\\icons\\icon.ico'],
    version=exe_version_info('.', 'lvp_fx2_driver_step', '{product} Lumascope Classic driver step'),
)

coll = COLLECT(
    exe,
    splash.binaries,
    a.binaries,
    a.zipfiles,
    a.datas,
    driver_step_exe,
    driver_step.binaries,
    driver_step.datas,
    *_kivy_trees,
    *_dist_info_trees,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=app_name,
)

# CRT policy gate. PyInstaller collects a VC++ runtime from the build
# environment by design, with no version control: one build shipped an
# app-root msvcp140.dll a decade older than its own companions, and
# because an app-local DLL shadows System32 for the whole process, the
# IDS SDK's native module failed DLL init on client machines -- while
# the same machine's System32 copy worked (hardware-isolated: removing
# only that file restored full camera acquisition). Policy: the app
# ships NO msvcp140/concrt140 of its own; the installer chains the
# official VC++ Redistributable so the process resolves them from
# System32 exactly like a source checkout does. vcruntime140*.dll stays
# app-local -- python3xx.dll imports it, the exe cannot start without
# it. This runs post-COLLECT so every collection channel (Analysis,
# Splash, Tree) is covered, and it fails the build outright if a
# forbidden copy survives -- a bad runtime must die here, not on a
# client machine.
_dist_root = _os.path.join(DISTPATH, app_name)
_forbidden_crt = ('msvcp140.dll', 'concrt140.dll')

for _crt_name in _forbidden_crt:
    _crt_path = _os.path.join(_dist_root, _crt_name)
    if _os.path.exists(_crt_path):
        _os.remove(_crt_path)
        print(f'CRT policy: removed app-root {_crt_name}')

_crt_leftover = [
    _n for _n in _os.listdir(_dist_root) if _n.lower() in _forbidden_crt
]
if _crt_leftover:
    raise SystemExit(
        f'FATAL: CRT policy: forbidden runtime DLLs still at the app root '
        f'after removal: {_crt_leftover}'
    )

# vcruntime140.dll and vcruntime140_1.dll are one matched set -- the
# second is a separate library carrying the newer C++ exception
# handler, not an older copy of the first, so neither can be dropped.
# PyInstaller resolves each name independently through the DLL search
# order, so the two halves can arrive from different hosts: one build
# took vcruntime140.dll from System32 and vcruntime140_1.dll from the
# Python install directory, nine minor versions apart. That is the
# msvcp140 failure above wearing a different filename -- an app-root
# runtime out of step with its companions, shadowing System32 for the
# whole process -- and the max-version check downstream cannot see it,
# because it compares the newest bundled file against the redistributable
# and never compares the pair to each other. These two cannot be deleted
# the way msvcp140 was, so they are instead taken from one source: the
# System32 set that the chained redistributable installs. Sourcing beats
# checking here -- it makes a split pair unconstructible rather than
# merely detectable.
import shutil as _shutil

_system32 = _os.path.join(_os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
for _vc_name in ('vcruntime140.dll', 'vcruntime140_1.dll'):
    _vc_src = _os.path.join(_system32, _vc_name)
    if not _os.path.exists(_vc_src):
        raise SystemExit(
            f'FATAL: CRT policy: {_vc_name} not found in {_system32}. The '
            f'app-local VC runtime is sourced there so the shipped set '
            f'matches the runtime the installer chains. Install the VC++ '
            f'Redistributable on the build host before building.'
        )
    _shutil.copy2(_vc_src, _os.path.join(_dist_root, _vc_name))
    print(f'CRT policy: sourced app-root {_vc_name} from System32')

if not _os.path.exists(_os.path.join(_dist_root, 'vcruntime140.dll')):
    raise SystemExit(
        'FATAL: CRT policy: vcruntime140.dll missing at the app root -- '
        'python3xx.dll imports it; the frozen exe cannot start. Check the '
        'build environment before shipping.'
    )

# Inventory every VC-family DLL that ships, so the build transcript
# records the exact runtime set and build.ps1 can enforce that the
# chained redistributable is at least as new as anything bundled.
import re as _re
_vc_family = _re.compile(
    r'^(concrt|msvcp|msvcr|ucrtbase|vcomp|vcruntime)[a-z0-9_\-]*\.dll$', _re.IGNORECASE
)
print('CRT inventory (dist tree):')
for _dirpath, _dirnames, _filenames in _os.walk(_dist_root):
    for _fname in _filenames:
        if _vc_family.match(_fname):
            print('  ' + _os.path.relpath(
                _os.path.join(_dirpath, _fname), _dist_root))

# Source-folder gate. The files named here are what the app opens from
# disk; every module under the source folders below runs from the frozen
# archive. A loose .py under those folders at the app root means a
# datas entry grew back, and would let a string-built import the analysis
# missed resolve from disk instead of failing the build.
_opened_from_disk = [
    _os.path.join('_lumascope', 'drivers', 'sim_wire', 'runtime', 'MICROPYTHON_PIN'),
]
if not _window.is_qt:
    _opened_from_disk.append(_os.path.join('ui', 'lumaviewpro.kv'))
for _rel in _opened_from_disk:
    if not _os.path.exists(_os.path.join(_dist_root, _rel)):
        raise SystemExit(
            f'FATAL: source-folder gate: {_rel} is missing from the dist tree; '
            f'the app opens it from disk at run time.'
        )
_loose_py = [
    _os.path.relpath(_os.path.join(_dirpath, _fname), _dist_root)
    for _folder in ('_lumascope', 'lumascope', 'ui', 'qt', 'etaluma_engineering')
    for _dirpath, _dirnames, _filenames in _os.walk(_os.path.join(_dist_root, _folder))
    for _fname in _filenames
    if _fname.endswith('.py')
]
if _loose_py:
    raise SystemExit(
        f'FATAL: source-folder gate: {len(_loose_py)} loose .py file(s) under the app root, '
        f'first {_loose_py[0]}; the Python ships only in the frozen archive.'
    )

# Licence gate. The installation carries the licence texts its wheels ship:
# every bundled distribution's dist-info folder (collected above, before
# PYZ) and imagecodecs' licenses/ folder (collected as data). Every such
# file in the build venv must be in the dist tree at the same relative
# path, so a collection that drops one fails the build rather than
# shipping without it.
_licence_sources = []
for _name, _folder in _bundled_dist_infos:
    for _f in _metadata.distribution(_name).files or ():
        _parts = _f.parts
        if _parts[0] == _folder or (
                _name == 'imagecodecs' and _parts[:2] == ('imagecodecs', 'licenses')):
            _licence_sources.append(_os.path.join(*_parts))
if not any(_rel.startswith(_os.path.join('imagecodecs', 'licenses')) for _rel in _licence_sources):
    raise SystemExit(
        'FATAL: licence gate: the build venv lists no imagecodecs licenses/ '
        'files; the gate cannot check the codec licences.'
    )
_licence_missing = [
    _rel for _rel in _licence_sources
    if not _os.path.exists(_os.path.join(_dist_root, _rel))
]
if _licence_missing:
    raise SystemExit(
        f'FATAL: licence gate: {len(_licence_missing)} licence file(s) the bundled '
        f'wheels ship are missing from the dist tree, first {_licence_missing[0]}.'
    )
print(f'Licence gate: {len(_licence_sources)} dist-info and codec licence files of '
      f'{len(_bundled_dist_infos)} distributions present in the dist tree')

# The interpreter's licence: the runtime PyInstaller collects from it
# (python3xx.dll, the standard library, Tcl/Tk) and the C runtime it links
# have no dist-info, so their licence texts come from the build
# interpreter's own LICENSE.txt, copied whole (licence_bundle).
print(f'Interpreter licence: {ship_interpreter_licence(_dist_root, _sys.base_prefix)}')

check_fx2_dist(_dist_root, SPECPATH)

# The window's own gates (window_build.py): the plugin in the engineering
# build alone, and PySide6's Python as files a person can replace.
_window_build.check_plugin(_dist_root, _analyzed, engineering=_window.plugin_folder is not None)
if _window.is_qt:
    _window_build.check_pyside_is_loose(_dist_root, _analyzed)
print(f'Window: {_window.entry}, plugin: {_window.plugin_folder or "none"}')
