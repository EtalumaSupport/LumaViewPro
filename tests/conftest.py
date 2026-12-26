# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Pytest configuration for LumaViewPro tests.

Conftest is loaded by pytest before any test module is collected, so the
mock installation here happens before any test file's imports. Test files
can therefore import driver modules at module level without each one
re-installing its own MagicMock deps.

Hardware-test opt-in flags
--------------------------
    --run-hardware        firmware/serial board hardware (legacy flag)
    --run-ids-hardware    real IDS Peak SDK + connected camera
    --run-pylon-hardware  real Pylon SDK + connected camera

When a hardware flag is set, the corresponding SDK is NOT mocked so the
real module loads. Hardware tests are gated by markers (`ids_hardware`,
`pylon_hardware`) -- see `pytest_collection_modifyitems` below.
"""

import faulthandler
import functools
import gc
import json
import logging
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import psutil
import pytest

from _lumascope.drivers import host_clock
from _lumascope.modules.app_environment import set_kivy_environment

# The suite's Kivy starts in the GUI's environment: no ~/.kivy/logs, no
# command line read, its WARNING level. A test may import Kivy before
# anything of the app's runs, so it is set here, first.
set_kivy_environment()

# ---------------------------------------------------------------------------
# Path setup -- the checkout's root for `tests.` and `ui.`. Its src/ is first
# already (pytest's pythonpath), and every process the suite starts inherits
# it through PYTHONPATH, so a child runs this checkout's API whatever
# lumascope.pth the interpreter holds.
# ---------------------------------------------------------------------------
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _CHECKOUT)
os.environ['PYTHONPATH'] = os.pathsep.join(
    [os.path.join(_CHECKOUT, 'src'), *filter(None, [os.environ.get('PYTHONPATH')])]
)

# Typed pypylon stand-in (real handler bases + exception types). Needs the
# repo-root path insert above.
from tests import ids_peak_stub as _ids_peak_stub
from tests import pypylon_stub as _pypylon_stub
from tests import host_power_stub as _host_power_stub
from tests import usb_stub as _usb_stub
from tests.stand_in import StandIn
from tests.bench_results import bench_results_dir
from tests.scope_fakes import build_scope, construct_scope
from _lumascope.drivers.sim_wire.backend import runtime_platform

# pytester for the tests of the suite's own plugins; suite_order hands the
# files holding a slow test out first, push_set says what a plain run in a
# development tree leaves out (their docstrings).
pytest_plugins = ('pytester', 'tests.suite_order', 'tests.push_set')


# ---------------------------------------------------------------------------
# Hardware-flag detection (must run before mock install)
# ---------------------------------------------------------------------------
# pytest_addoption hasn't been called yet at conftest import time, so we
# sniff sys.argv directly. Tolerant of `--flag` and `--flag=1` forms.
def _flag_in_argv(name):
    return any(a == name or a.startswith(f'{name}=') for a in sys.argv)


_HARDWARE_FLAG_MOCKS = {
    '--run-ids-hardware': [
        'ids_peak',
        'ids_peak.ids_peak',
        'ids_peak.ids_peak_ipl_extension',
        'ids_peak_ipl',
    ],
    '--run-pylon-hardware': [
        'pypylon',
        'pypylon.pylon',
        'pypylon.genicam',
    ],
    '--run-fx2-hardware': [
        'usb',
        'usb.core',
        'usb.util',
        'usb1',
    ],
}
_skip_mocks = set()
for _flag, _mods in _HARDWARE_FLAG_MOCKS.items():
    if _flag_in_argv(_flag):
        _skip_mocks.update(_mods)

# A run with any hardware flag is a bench run. It runs on the real logger, as
# it runs on the real SDK, so every log it writes, its driver log and its
# results file go to the one log folder, which the support zip carries. Any
# other run is the simulator suite, whose writes stay in temporary folders.
_BENCH_FLAGS = (
    '--run-hardware',
    '--run-ids-hardware',
    '--run-pylon-hardware',
    '--run-fx2-hardware',
    '--run-tmcm6110-hardware',
)
BENCH_RUN = any(_flag_in_argv(f) for f in _BENCH_FLAGS)
if BENCH_RUN:
    _skip_mocks.add('_lumascope.lvp_logger')

# The simulator suite's log folder: empty, the process's own, laid out as an
# installation's (``logs/LVP_Log``) because the support report carries the
# folder above it; removed when the process ends.
_RUN_LOGS = tempfile.TemporaryDirectory(prefix='lvp-suite-logs-')
_RUN_LOG_FOLDER = Path(_RUN_LOGS.name) / 'logs' / 'LVP_Log'
_RUN_LOG_FOLDER.mkdir(parents=True)

# The checkout's own logs/ holds what a person or a bench run put there (its
# log history, a characterization series): the simulator suite reads none of
# it and writes none of it, so a run that changed it fails, naming the files.
# Listed when this conftest loads, before any test or worker starts; the
# controller compares at the session's end.
CHECKOUT_LOGS_BANNER = 'CHECKOUT LOGS WRITTEN'
_CHECKOUT_LOGS = Path(_CHECKOUT) / 'logs'


def _checkout_logs_listing() -> dict[str, tuple[int, int]]:
    listing = {}
    for root, _dirs, files in os.walk(_CHECKOUT_LOGS):
        for name in files:
            path = os.path.join(root, name)
            try:
                stat = os.stat(path)
            except FileNotFoundError:
                continue
            listing[os.path.relpath(path, _CHECKOUT_LOGS)] = (stat.st_size, stat.st_mtime_ns)
    return listing


_CHECKOUT_LOGS_AT_START = _checkout_logs_listing()

# Each test whose run changed the listing, so the failure names its writers:
# a worker re-lists after each of its tests and ships what it saw. A child of
# another worker's test can land inside this one's window, so a name is a
# candidate; the writer is among them.
_checkout_logs_last = {'listing': _CHECKOUT_LOGS_AT_START}
_checkout_log_writers: list[str] = []


def _note_a_checkout_log_writer(nodeid: str) -> None:
    now = _checkout_logs_listing()
    if now != _checkout_logs_last['listing']:
        _checkout_log_writers.append(nodeid)
        _checkout_logs_last['listing'] = now


def _checkout_logs_changed() -> list[str]:
    now = _checkout_logs_listing()
    return sorted(
        name
        for name in _CHECKOUT_LOGS_AT_START.keys() | now.keys()
        if _CHECKOUT_LOGS_AT_START.get(name) != now.get(name)
    )


# ---------------------------------------------------------------------------
# Centralized mock installation
# ---------------------------------------------------------------------------
# Test files used to duplicate this block at module level. Now they don't
# have to -- conftest installs the union before any test is collected.
# Idempotent (uses setdefault) so files that still call install_mock_deps()
# are no-ops.


def install_mock_deps():
    """Install MagicMock stand-ins for the layers a test never has: the GUI
    (kivy), the camera SDKs, the USB bus, the network client (requests) and
    the user directories (platformdirs).

    Never a library the test runner itself reads: pytest-xdist takes its
    auto worker count from psutil.cpu_count(), and a mock there builds zero
    workers (tests/guards/test_psutil_is_real.py).

    Idempotent. Skips SDK mocks when the corresponding --run-*-hardware
    flag is set, so the real SDK can load.
    """
    deps = {
        # General heavy deps
        'platformdirs': StandIn(),
        'requests': StandIn(),
        'requests.structures': StandIn(),
        'kivy': StandIn(),
        'kivy.clock': StandIn(),
        # EventLoop.status must read as a RUNNING loop: the pre-mainloop
        # popup detector fires on 'idle', and a bare MagicMock attribute
        # would compare unequal to every real value and false-negative --
        # or, gated the other way, mark every headless popup pre-mainloop.
        'kivy.base': StandIn(EventLoop=StandIn(status='started')),
        'kivy.app': StandIn(),
        # FX2 / libusb -- skipped when --run-fx2-hardware is set. A typed
        # stub: the driver tells a timeout from a removal by these
        # libraries' exception classes.
        'usb': _usb_stub.usb,
        'usb.core': _usb_stub.core,
        'usb.util': _usb_stub.util,
        'usb1': _usb_stub.usb1,
        # Camera SDKs -- skipped when their --run-*-hardware flag is set.
        # pypylon gets a typed stub (real subclassable handler bases +
        # exception types) instead of a blanket MagicMock so the driver's
        # ImageHandler / _CameraRemovalHandler classes can be instantiated
        # and their callbacks driven directly in unit tests.
        'pypylon': _pypylon_stub.pypylon,
        'pypylon.pylon': _pypylon_stub.pylon,
        'pypylon.genicam': _pypylon_stub.genicam,
        # IDS peak gets typed node and exception classes, which the driver
        # tells a node and a failure by; the rest stays a MagicMock.
        'ids_peak': _ids_peak_stub.package,
        'ids_peak.ids_peak': _ids_peak_stub.ids_peak,
        'ids_peak.ids_peak_ipl_extension': StandIn(),
        'ids_peak_ipl': StandIn(),
    }
    for name, mock_mod in deps.items():
        if name in _skip_mocks:
            continue
        sys.modules.setdefault(name, mock_mod)

    _install_kivy_uix_stubs()
    # The host's sleep request: a test never holds the computer awake, and
    # every host answers alike.
    _host_power_stub.install()

    # The simulator suite runs the real logger with its files declined, so no
    # session opens the log folder, and what production saves beside the logs
    # (a diagnostics run's results) goes to the run's own empty log folder: a
    # simulated result is never the instrument's, and a support report the
    # suite makes carries that folder, never the checkout's logs. A bench run
    # keeps its files and its folder.
    if not BENCH_RUN:
        import _lumascope.lvp_logger

        _lumascope.lvp_logger.log_dir = str(_RUN_LOG_FOLDER)
        _lumascope.lvp_logger.configure_logging(log_files=False)


class StubWidget:
    """Subclassable stand-in for every kivy.uix base a ui/ module inherits.

    A bare MagicMock cannot be subclassed, so widget modules would only
    import if some earlier test file had installed a real stub module --
    an import-order dependence that made whole test files pass or fail
    depending on which file ran first. Registering real ModuleType stubs
    here, before collection, removes the ordering.
    """

    def __init__(self, **kwargs):
        pass


def _install_kivy_uix_stubs():
    """Register stubs for every kivy submodule production code imports.

    The top-level `kivy` mock is not a package, so importing any
    UNregistered `kivy.x` submodule raises ModuleNotFoundError; the set
    below covers every `from kivy.<x>` in ui/, src/_lumascope/modules/, plugins/ and
    lumaviewpro.py. setdefault, like the MagicMock deps above: a test
    file that installs its own richer stub for one of these names keeps
    it.
    """
    for name in (
        'kivy.animation',
        'kivy.core',
        'kivy.core.image',
        'kivy.core.text',
        'kivy.core.window',
        'kivy.factory',
        'kivy.graphics',
        'kivy.graphics.opengl',
        'kivy.graphics.texture',
        'kivy.input',
        'kivy.lang',
        'kivy.lang.builder',
        'kivy.metrics',
        'kivy.properties',
        'kivy.uix',
    ):
        sys.modules.setdefault(name, StandIn())

    # One name per `from kivy.uix.<mod> import <Base>` in ui/ (ui/walk.py
    # included), src/_lumascope/modules/, plugins/, lumaviewpro.py -- keep in sync with that
    # import set.
    bases = {
        'accordion': ('Accordion', 'AccordionItem'),
        'behaviors': ('ButtonBehavior',),
        'boxlayout': ('BoxLayout',),
        'button': ('Button',),
        'dropdown': ('DropDown',),
        'floatlayout': ('FloatLayout',),
        'image': ('Image',),
        'label': ('Label',),
        'modalview': ('ModalView',),
        'popup': ('Popup',),
        'progressbar': ('ProgressBar',),
        'scatter': ('Scatter',),
        'scrollview': ('ScrollView',),
        'slider': ('Slider',),
        'spinner': ('Spinner', 'SpinnerOption'),
        'textinput': ('TextInput',),
        'togglebutton': ('ToggleButton',),
        'widget': ('Widget',),
    }
    for mod_name, class_names in bases.items():
        full_name = f'kivy.uix.{mod_name}'
        mod = ModuleType(full_name)
        for class_name in class_names:
            setattr(mod, class_name, StubWidget)
        sys.modules.setdefault(full_name, mod)

    # ui/walk.py drives the window with Kivy's test touch; the class is a
    # stand-in here like every other Kivy name, so the real driver module
    # imports and a test patches the one member it asks.
    tests_pkg = ModuleType('kivy.tests')
    common = ModuleType('kivy.tests.common')
    common.UnitTestTouch = StubWidget
    sys.modules.setdefault('kivy.tests', tests_pkg)
    sys.modules.setdefault('kivy.tests.common', common)


# Run at conftest import time -- before any test file is collected.
install_mock_deps()

# A bench run owns its process's logging, as LumaViewPro does: importing the
# real logger configures nothing, so the run starts it, before any test.
if BENCH_RUN:
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()


def _install_host_absent_production_modules():
    """A production module this host cannot import gets an importable shell.

    ``src/_lumascope/drivers/windows_usb.py`` imports ``ctypes.WinDLL`` at module scope, so on
    macOS and Linux the import raises; ``src/_lumascope/drivers/fx2driver.py`` reaches it
    only on Windows. A test of the Windows transport patches what the
    transport asks for, ``device_bindings``, on the module, the same call on
    every host; here the module exists to be
    patched, and to name what the USB census imports from it on Windows
    (``usb_devices``, ``hub_port``, ``present_devices``) for the guards
    that resolve those imports. The guard
    ``tests/guards/test_no_test_installs_a_module_stand_in.py`` keeps this
    the one place.
    """
    try:
        import _lumascope.drivers.windows_usb
    except ImportError:
        import _lumascope.drivers

        shell = ModuleType('_lumascope.drivers.windows_usb')
        shell.device_bindings = None
        shell.usb_devices = None
        shell.hub_port = None
        shell.present_devices = None
        sys.modules.setdefault('_lumascope.drivers.windows_usb', shell)
        # The dotted form of monkeypatch.setattr walks the package's attributes.
        _lumascope.drivers.windows_usb = sys.modules['_lumascope.drivers.windows_usb']


_install_host_absent_production_modules()


# ---------------------------------------------------------------------------
# A real serial port is unreachable from a test
# ---------------------------------------------------------------------------
# Unless --run-hardware is set, enumeration finds nothing and the open
# raises, and the TOUCH fails the test at its end (why the touch, not the
# raise, and how a child process refuses for itself: tests/serial_refusal.py).
from tests.serial_refusal import SERIAL_REFUSAL_BANNER
from tests.serial_refusal import touches as _serial_touches

if not _flag_in_argv('--run-hardware'):
    from tests import serial_refusal

    serial_refusal.install()


# A real scope takes its installation's instance lock, on the port that
# installation's settings name. One built on the checkout's installation, or
# on a copy of its data/, takes the port a LumaViewPro, a REST server or a
# bench script on this machine holds: the shipped template's, or the
# checkout's own current.json's. The test then fails whenever one runs and
# passes when none does. Unless --run-hardware is set, such a take fails the
# test at its end, by name, whether or not the port was free; a test's real
# scope is built on `installation_of_its_own()`, whose port is 0.
SHIPPED_LOCK_BANNER = 'SHIPPED INSTANCE-LOCK PORT TAKEN'
_shipped_lock_takes: list[int] = []


def _install_shipped_lock_recorder():
    import _lumascope.modules.lumascope_api._lumascope as lumascope_module
    from _lumascope.modules.app_config import get_lvp_lock_port
    from _lumascope.modules.path_utils import get_source_root

    checkout = get_source_root()
    shipped = json.loads((checkout / 'data' / 'settings.json').read_text(encoding='utf-8'))
    template = shipped['lvp_lock_port']
    held_here = {template, get_lvp_lock_port(checkout)} - {0}
    real_take = lumascope_module.take_scope_lock

    @functools.wraps(real_take)
    def recorded_take(installation_path):
        port = get_lvp_lock_port(installation_path)
        if port in held_here:
            _shipped_lock_takes.append(port)
        return real_take(installation_path)

    lumascope_module.take_scope_lock = recorded_take


if not _flag_in_argv('--run-hardware'):
    _install_shipped_lock_recorder()


def _shipped_lock_failure(item, call) -> str | None:
    if not _shipped_lock_takes:
        return None
    ports = sorted(set(_shipped_lock_takes))
    _shipped_lock_takes.clear()
    return (
        f'{SHIPPED_LOCK_BANNER}: {item.nodeid} built a real scope on port(s) {ports} during '
        f'{call.when}, the port a LumaViewPro or a bench session on this machine holds, so '
        'it fails whenever one runs. Build it on '
        'tests.settings_fixtures.installation_of_its_own(), whose port is 0.'
    )


def _serial_failure(item, call) -> str | None:
    if not _serial_touches:
        return None
    touches = list(_serial_touches)
    _serial_touches.clear()
    kind, detail = touches[0]
    return (
        f'{SERIAL_REFUSAL_BANNER}: {item.nodeid} reached the real serial layer during '
        f'{call.when} ({len(touches)} touch(es); first: {kind} {detail}). Build the scope '
        'with simulate=True or a simulated driver, or give a bare SerialBoard a port; '
        'a real port is opened only under --run-hardware.'
    )


# The checkout's data/ is an installation a person runs LumaViewPro from: its
# current.json is their live configuration. A test that writes there leaves
# the next launch on the test's settings, a live folder in a temporary
# directory pytest deletes among them. Every write into it, an open for
# writing or a rename onto it, fails the test that made it, by name; a test
# that needs an installation builds `installation_of_its_own()`. Subprocesses
# are not watched.
CHECKOUT_WRITE_BANNER = 'CHECKOUT INSTALLATION WRITTEN'
_checkout_writes: list[str] = []


def _install_checkout_write_recorder():
    from _lumascope.modules.path_utils import get_source_root

    data = os.path.realpath(get_source_root() / 'data') + os.sep

    def recorded(event, args):
        if event == 'open':
            path, mode = args[0], args[1]
            if not isinstance(mode, str) or not set(mode) & set('wax+'):
                return
        elif event == 'os.rename':
            path = args[1]
        else:
            return
        if isinstance(path, int):
            return
        if os.path.realpath(os.fsdecode(path)).startswith(data):
            _checkout_writes.append(f'{event} {os.fsdecode(path)}')

    sys.addaudithook(recorded)


_install_checkout_write_recorder()


def _checkout_write_failure(item, call) -> str | None:
    if not _checkout_writes:
        return None
    writes = sorted(set(_checkout_writes))
    _checkout_writes.clear()
    return (
        f"{CHECKOUT_WRITE_BANNER}: {item.nodeid} wrote into the checkout's data/ during "
        f'{call.when}: {writes}. That folder is the installation a person runs LumaViewPro '
        'from; build one for the test with tests.settings_fixtures.installation_of_its_own().'
    )


# The full (generation-2) collections run since the current test started,
# each (start, end) on the scope's steady clock, the clock a capture's
# give-up line states its wait on: a failed test's report lists them, so a
# red that waited on the simulator shows whether a collection paused the
# feed inside its wait. Cleared at each test's start.
GC_SECTION = 'full garbage collections'
_gen2_collections: list[tuple[int, int]] = []
_gen2_started = {'at_ns': None}


def _record_gen2(phase, info):
    if info['generation'] != 2:
        return
    if phase == 'start':
        _gen2_started['at_ns'] = host_clock.steady_ns()
    elif _gen2_started['at_ns'] is not None:
        _gen2_collections.append((_gen2_started['at_ns'], host_clock.steady_ns()))
        _gen2_started['at_ns'] = None


gc.callbacks.append(_record_gen2)


def _gen2_section() -> str:
    if not _gen2_collections:
        return 'none during this test'
    return '\n'.join(
        f'at steady {start / 1e9:.3f}s, {(end - start) / 1e6:.1f} ms'
        for start, end in _gen2_collections
    )


# Who registered each listener on the notification centre: the test running
# then, the thread and the call. A failed test's report lists every listener
# registered when it failed, and those it registered and took off, so a
# listener a test never asked for -- one left by an earlier test, or one
# something the test started registered -- is named by who put it there.
# The centre's own methods run unchanged; this only watches them.
LISTENERS_SECTION = 'notification listeners'


class _ListenerRecord:
    def __init__(self, callback, min_severity):
        self.callback = callback
        self.min_severity = min_severity
        self.registered_in = os.environ.get('PYTEST_CURRENT_TEST', 'between tests')
        self.thread = threading.current_thread().name
        # The frames above the watcher, the registering call last, without
        # pytest's own, which every test's stack shares.
        self.stack = [
            frame
            for frame in traceback.extract_stack()[:-2]
            if not any(part in frame.filename for part in ('/_pytest/', '/pluggy/'))
        ]
        self.removed_in = None

    def describe(self) -> str:
        name = getattr(self.callback, '__qualname__', repr(self.callback))
        module = getattr(self.callback, '__module__', '?')
        severity = getattr(self.min_severity, 'name', self.min_severity)
        lines = [
            f'{name} ({module}), at {severity}',
            f'  registered in {self.registered_in}, thread {self.thread}',
        ]
        if self.removed_in is not None:
            lines.append(f'  removed in {self.removed_in}')
        lines += [
            '  ' + line for line in ''.join(traceback.format_list(self.stack[-15:])).splitlines()
        ]
        return '\n'.join(lines)


_listener_records: list[_ListenerRecord] = []


def _watch_listener_registrations() -> None:
    from _lumascope.modules.notification_center import Severity, notifications

    add, remove = notifications.add_listener, notifications.remove_listener

    def _registered(callback) -> bool:
        return any(cb == callback for _, cb in notifications._listeners)

    @functools.wraps(add)
    def watched_add(callback, min_severity=Severity.WARNING):
        # Kept: what is on the centre, and what this test took off; a
        # listener the centre no longer holds has nothing left to explain.
        now = os.environ.get('PYTEST_CURRENT_TEST')
        _listener_records[:] = [
            r
            for r in _listener_records
            if (r.removed_in is None and _registered(r.callback))
            or (r.removed_in is not None and r.removed_in == now)
        ]
        _listener_records.append(_ListenerRecord(callback, min_severity))
        return add(callback, min_severity)

    @functools.wraps(remove)
    def watched_remove(callback):
        now = os.environ.get('PYTEST_CURRENT_TEST', 'between tests')
        for record in _listener_records:
            if record.removed_in is None and record.callback == callback:
                record.removed_in = now
        return remove(callback)

    notifications.add_listener = watched_add
    notifications.remove_listener = watched_remove


_watch_listener_registrations()


@pytest.fixture(autouse=True)
def _a_test_leaves_no_listener(request):
    """A test that leaves a listener on the notification centre fails, naming it.

    The centre is one process-wide object: a listener left behind hears every
    later test's posts in the worker, and the red lands in whichever test
    meets it. Autouse at function scope, so it is set up after every
    wider-scoped fixture and torn down after the test's own: what it compares
    is what the test and its own fixtures added and did not take off.
    """
    from _lumascope.modules.notification_center import notifications

    before = [callback for _, callback in notifications._listeners]
    yield
    left = [
        callback
        for _, callback in list(notifications._listeners)
        if not any(callback == b for b in before)
    ]
    if left:
        named = '\n\n'.join(
            next(
                (r.describe() for r in reversed(_listener_records) if r.callback == callback),
                f'{getattr(callback, "__qualname__", repr(callback))}: no record',
            )
            for callback in left
        )
        pytest.fail(
            f'{request.node.nodeid} left {len(left)} listener'
            f'{"" if len(left) == 1 else "s"} on the notification centre; '
            f'remove each one it registers:\n{named}',
            pytrace=False,
        )


def _listeners_section(nodeid: str) -> str:
    from _lumascope.modules.notification_center import notifications

    on_the_centre = []
    for severity, callback in list(notifications._listeners):
        record = next(
            (
                r
                for r in reversed(_listener_records)
                if r.removed_in is None and r.callback == callback
            ),
            None,
        )
        on_the_centre.append(
            record.describe()
            if record is not None
            else f'{getattr(callback, "__qualname__", repr(callback))}, at {severity.name}: no record'
        )
    taken_off = [
        r.describe()
        for r in _listener_records
        if r.removed_in is not None and r.removed_in.startswith(f'{nodeid} ')
    ]
    parts = [f'on the centre when the test failed: {len(on_the_centre)}', *on_the_centre]
    if taken_off:
        parts += [f'registered and taken off during the test: {len(taken_off)}', *taken_off]
    return '\n'.join(parts)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    failures = [
        f
        for f in (
            _serial_failure(item, call),
            _shipped_lock_failure(item, call),
            _checkout_write_failure(item, call),
        )
        if f
    ]
    if failures:
        report.outcome = 'failed'
        report.longrepr = '\n\n'.join(failures)
    if report.failed:
        report.sections.append((GC_SECTION, _gen2_section()))
        report.sections.append((LISTENERS_SECTION, _listeners_section(report.nodeid)))
        _write_failure_file(item, report, call)


# Every failed test phase leaves one file holding its whole report -- the
# failure, every log line production wrote during the test (pyproject's
# log_level keeps DEBUG), stdout and stderr -- whatever --tb or -q the run
# printed, so a red that passes on its rerun is read from what it left
# instead of chased. One folder per run, named by the controller and handed
# to each xdist worker; CI uploads it.
FAILURE_FILES_BANNER = 'failure files'


_FAILURE_RUN = pytest.StashKey[tuple[Path, str]]()


def _failure_run(config) -> tuple[Path, str]:
    """The run's failure folder and the commit it ran, the controller's on a worker.

    Named here, the first time it is asked for, and kept for the run: the
    Firmware repo's conftests take ``pytest_runtest_makereport`` from this
    one by name without its ``pytest_configure``, so what the hook needs is
    made by the hook's own path.
    """
    workerinput = getattr(config, 'workerinput', None)
    if workerinput is not None and 'lvp_failure_dir' in workerinput:
        return Path(workerinput['lvp_failure_dir']), workerinput['lvp_failure_commit']
    if _FAILURE_RUN not in config.stash:
        named = time.strftime('%Y%m%d-%H%M%S')
        config.stash[_FAILURE_RUN] = (
            Path(config.rootpath) / 'build' / 'test_failures' / f'{named}-{os.getpid()}',
            _head_commit(Path(config.rootpath)),
        )
    return config.stash[_FAILURE_RUN]


def _write_failure_file(item, report, call) -> None:
    """The whole traceback from the test's own file down, whatever the run's
    --tb, else the report's own words for a failure this conftest made of a
    passing phase."""
    config = item.config
    folder, commit = _failure_run(config)
    if call.excinfo is not None:
        excinfo = pytest.ExceptionInfo.from_exception(call.excinfo.value)
        excinfo.traceback = excinfo.traceback.cut(path=item.path)
        failure = str(excinfo.getrepr(style='long'))
    else:
        failure = report.longreprtext
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', report.nodeid)[:180]
    worker = getattr(config, 'workerinput', {}).get('workerid', 'main')
    parts = [
        f'{report.nodeid} failed in {report.when}',
        f'worker {worker}, {report.duration:.3f} s, commit {commit}',
        '',
        failure,
    ]
    parts += [f'\n----- {title} -----\n{content}' for title, content in report.sections]
    (folder / f'{name}__{report.when}.txt').write_text('\n'.join(parts), encoding='utf-8')


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """The controller hands each xdist worker the run's failure folder.

    An xdist hook: optional, so a run without xdist loads this conftest.
    """
    folder, commit = _failure_run(node.config)
    node.workerinput['lvp_failure_dir'] = str(folder)
    node.workerinput['lvp_failure_commit'] = commit


def _head_commit(root: Path) -> str:
    """The checkout's HEAD, or what kept it unread: the files name the run they came from.

    A bench host can run a copy of the tree with no git installed; that host's
    failure files say so, and its run goes on.
    """
    try:
        answer = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=root, capture_output=True, text=True
        )
    except FileNotFoundError:
        return 'unread (no git on this host)'
    return answer.stdout.strip() if answer.returncode == 0 else f'unread ({answer.stderr.strip()})'


@pytest.fixture(autouse=True)
def _fresh_notification_dedup():
    """Each test starts with the notification centre's show-once memory empty.

    The centre is one process-wide object, and it drops a repeat of the same
    (category, title) inside its dedup window. Two tests that each end in the
    same notice then pass alone and fail together: the second test's listener
    sees nothing because the first test's notice is still remembered. A module
    nobody has imported yet holds no memory, so it is not imported here.
    """
    center = sys.modules.get('_lumascope.modules.notification_center')
    if center is not None:
        center.notifications._dedup.clear()
    yield


@pytest.fixture(autouse=True)
def _environment_not_yet_logged():
    """Each test starts in a process that has not logged its environment line.

    ``log_environment_once`` logs once a process, so the first test to run a
    startup motion would take the one line and a later test that asks for
    it would see none, passing alone and failing in the suite.
    """
    helpers = sys.modules.get('_lumascope.modules.config_helpers')
    if helpers is not None:
        helpers._environment_logged = False
    yield


class CentrePosts(list):
    """The notifications the centre posted during one test, in order.

    ``threads[i]`` names the thread that posted ``self[i]``, so a post that
    arrives from a worker after the test's own events can be told apart.
    """

    def __init__(self):
        super().__init__()
        self.threads = []
        self._posted = threading.Condition()

    def heard(self, notification):
        with self._posted:
            self.threads.append(threading.current_thread().name)
            self.append(notification)
            self._posted.notify_all()

    def wait_for(self, heard, timeout: float) -> bool:
        """Whether a post ``heard(post)`` is true of arrives within ``timeout`` seconds.

        What waits for an outcome a done-callback reports: the operation's
        ``result()`` returns before its settling thread hands its callbacks, so
        a waiter on the operation can look before the report is posted.
        """
        with self._posted:
            return self._posted.wait_for(lambda: any(heard(post) for post in self), timeout)

    def clear(self):
        super().clear()
        self.threads.clear()


@pytest.fixture
def centre_posts():
    """Every post the notification centre makes during the test, as a client sees it.

    A listener on the real singleton at DEBUG, the way the GUI's popup bridge
    and REST's outcome subscription observe it, so a post is seen whichever
    internal path made it and whichever module bound the centre at import. A
    test that replaced a posting method instead watched one door; when the
    reporter posted through another, a "nothing posted" assertion passed with
    nothing watching. The listener only appends: an assertion raised inside a
    listener is swallowed by the centre's listener guard.
    """
    from _lumascope.modules.notification_center import Severity, notifications

    posts = CentrePosts()
    notifications.add_listener(posts.heard, min_severity=Severity.DEBUG)
    yield posts
    notifications.remove_listener(posts.heard)


@pytest.fixture
def post_processing():
    """The session's builds on a real lane of their own, for a test with no Session."""
    from tests.post_processing_lane import a_post_processing_api

    with a_post_processing_api() as api:
        yield api


@pytest.fixture
def a_host_in_this_process(monkeypatch):
    """A host's ``main()`` run inside the test process takes none of the process's logging or crash hooks.

    A stand-in by design: a host owns its process, so its ``main()`` starts
    the program's logging, the crash hooks with it; the test process is the
    suite's, whose logging is declined once at its start, so the real start
    is refused there and the real hooks would outlive the test.
    """
    import _lumascope.lvp_logger

    monkeypatch.setattr(_lumascope.lvp_logger, 'start_program_logging', lambda: None)


@pytest.fixture
def unattended_run():
    """The real centre judges the test's posts as an unattended run's, closed at teardown."""
    from _lumascope.modules.notification_center import notifications

    notifications.open_run_scope(attended=False)
    yield
    notifications.close_run_scope()


@pytest.fixture(autouse=True)
def _no_refused_edit_outlives_its_test():
    """Each test starts with no refused edit on record for the input being handled.

    The boundary remembers the frame of the last refused request, and a
    button pressed in that frame does not act. Kivy's frame count does not
    advance under the suite, so one test's refused edit would be "this
    input" for every later test on the worker. Not imported here when no
    test has.
    """
    helpers = sys.modules.get('_lumascope.modules.gui_request')
    if helpers is not None:
        helpers._unanswered_frame = None
    yield


@pytest.fixture(autouse=True)
def _the_hosts_memory_is_no_tests_input():
    """Each test reads the PC's memory as ample unless it states its own reading.

    A recording skips frames while its backlog waits and the PC's memory is
    under the margin, so a test that builds a backlog would otherwise pass or
    fail by how much memory the other workers on the host hold. A stand-in by
    design: the host's memory is not the simulator's. A test of the skip
    replaces it with its own reading, through ``monkeypatch``, which undoes it
    before this restores the reader.

    Set and restored here, not through ``monkeypatch``: an autouse fixture
    that takes it sets ``monkeypatch`` up before every test's own fixtures, so
    it is torn down after them, and a session fixture's shutdown would then
    run with the test's patches still in place.
    """
    from _lumascope.modules import video_recording

    ample = video_recording.MemoryHeadroom(
        physical_available_bytes=64 << 30, commit_headroom_bytes=64 << 30
    )
    reader = video_recording.read_memory_headroom
    video_recording.read_memory_headroom = lambda: ample
    try:
        yield
    finally:
        video_recording.read_memory_headroom = reader


@pytest.fixture(autouse=True, scope='session')
def _no_test_reads_the_host_it_runs_on():
    """Every session's startup reading reads a PC with room to spare, never the one the test runs on.

    The development Mac's save drive is under the notice's free-space line,
    so a real read would tell the notice at every test's startup motion.
    Session-scoped, so a scope a module- or session-scoped fixture brings up
    reads it too: a function-scoped one was set up after those fixtures,
    whose sessions read the real PC. A test of the reading replaces
    ``read_host`` itself, through its own ``monkeypatch``, which puts this
    stand-in back; the real reader returns when the test session ends.
    Not through ``monkeypatch`` here: an autouse fixture that takes it sets
    it up before every other fixture of the test, so its undo would come
    after their teardown, and a test's own patches would outlive the
    teardown of the scope they stand in for.
    """
    from _lumascope.modules import host_resources

    real = host_resources.read_host
    host_resources.read_host = a_roomy_host
    yield
    host_resources.read_host = real


@pytest.fixture(autouse=True, scope='session')
def _no_test_reads_windows_update_on_the_host_it_runs_on():
    """Every session reads Windows Update as a PC with nothing that can stop a run, never the one the test runs on.

    On a Windows host a real read would tell the notice at every test's
    startup motion and full protocol run. Swapped and restored by hand for
    the reason ``_no_test_reads_the_host_it_runs_on`` gives; a test of the
    read replaces ``read_windows_update`` through its own ``monkeypatch``.
    """
    from _lumascope.modules import windows_update

    real = windows_update.read_windows_update
    windows_update.read_windows_update = a_pc_windows_update_cannot_reach
    yield
    windows_update.read_windows_update = real


def a_pc_windows_update_cannot_reach(**_ignored):
    """A Windows PC offline, with no restart waiting and no policy set."""
    from _lumascope.modules.windows_update import WindowsUpdateFacts

    return WindowsUpdateFacts(
        restart_waiting=False,
        internet=False,
        network=False,
        update_server=None,
        drivers_excluded=False,
    )


def a_roomy_host(save_folder, *, read_gpus):
    """A PC inside every line of the startup reading: 16 GB available, 500 GB free, nothing else running, one GPU."""
    from collections import namedtuple

    from _lumascope.modules import host_resources

    cpu_times = namedtuple('cpu_times', 'user system idle')(0.0, 0.0, 0.0)
    return host_resources.HostSnapshot(
        at_s=0.0,
        cpu_times=cpu_times,
        processes={},
        unread_processes=0,
        cores=8,
        ram_available_bytes=16 * 2**30,
        disk_free_bytes=None if save_folder is None else 500 * 2**30,
        gpus=(
            host_resources.GpuAdapter(
                'Intel(R) UHD Graphics 630', 0x8086, host_resources.GpuHybridType.NEITHER
            ),
        )
        if read_gpus
        else None,
        read_s=0.0,
    )


@pytest.fixture(scope='module', autouse=True)
def _no_log_setting_outlives_its_module():
    """Each module ends with the log settings as it found them.

    A module-scoped session is built before its first test's own snapshot
    (below) is taken, so that snapshot holds the session's level and puts
    it back after every test: the level outlived the module and reached
    whatever the worker ran next. Set up before the module's own fixtures
    and torn down after them, and after ``_stop_what_a_module_built``
    below, this one's snapshot is the module's start.
    """
    yield from _log_settings_put_back()


@pytest.fixture(autouse=True)
def _no_log_setting_outlives_its_test():
    """Each test ends with the log settings as it found them."""
    yield from _log_settings_put_back()


def _log_settings_put_back():
    """Read the log settings, yield, then put them back as read.

    A session puts its settings' level on the 'LVP' logger and turns the
    score log on or off, process-wide; left in place, what a red's captured log holds would depend on what ran before it on
    the worker. The session's level, the log windows and the
    trace logs it sets (``_lumascope.lib.log_helpers``) are put back the same way.
    """
    from _lumascope.lib import log_helpers

    loggers = [logging.getLogger('LVP')]
    levels = [lg.level for lg in loggers]
    trace_files = dict(log_helpers._trace_files)
    windows = dict(log_helpers._windows)
    session_level = log_helpers._session_level
    autofocus = sys.modules.get('_lumascope.modules.autofocus_functions')
    score_log = autofocus._enable_af_score_logging if autofocus is not None else False
    yield
    log_helpers._trace_files.clear()
    log_helpers._trace_files.update(trace_files)
    log_helpers._windows.clear()
    log_helpers._windows.update(windows)
    log_helpers._session_level = session_level
    for lg, level in zip(loggers, levels, strict=True):
        lg.setLevel(level)
    autofocus = sys.modules.get('_lumascope.modules.autofocus_functions')
    if autofocus is not None:
        autofocus.enable_af_score_logging(enable=score_log)


@pytest.fixture(autouse=True)
def _disconnect_the_scopes_a_test_built():
    """Each scope a test built through `build_scope` is disconnected when the test ends.

    A scope runs threads of its own until it is disconnected, so a suite of
    tests that each leave one behind accumulates them in every worker; the
    lanes `give_stub_lanes` gave a stub are shut the same way. A
    module-scoped fixture's scope was built before this mark and is stopped
    at the module's end (`_stop_what_a_module_built`), when the test asks for
    it as an argument: fetched inside the test with `request.getfixturevalue`,
    it is built after the mark, and this test's end shuts it down under the
    module's later tests.
    """
    from tests.scope_fakes import tear_down_since, teardown_mark

    mark = teardown_mark()
    yield
    tear_down_since(mark)


@pytest.fixture(scope='module', autouse=True)
def _stop_what_a_module_built():
    """What a module-scoped fixture built is stopped, and let go of, when the module ends.

    A test's own mark is taken after its module's fixtures are built, so the
    test's end leaves their scopes and sessions queued. Each queued stop
    holds what it stops, so a queue nobody ran kept every module fixture's
    session alive for the rest of the worker's run. This fixture is torn
    down after the module's own fixtures, so a fixture that stopped its
    scope sees a second stop, a no-op, and one that did not has it stopped.
    """
    from tests.scope_fakes import tear_down_since, teardown_mark

    mark = teardown_mark()
    yield
    tear_down_since(mark)


@pytest.fixture(scope='session', autouse=True)
def _every_simulated_camera_is_disconnected_by_its_test():
    """Every simulated camera, however a test built it, is disconnected when that test ends.

    A grabbing simulated camera free-runs on its own thread until it is
    disconnected. Hundreds of tests construct one directly, so the teardown
    is attached to the construction itself rather than to each site; a
    camera built by a module-scoped fixture before the test began is
    disconnected at the module's end, as a scope is.
    """
    from _lumascope.drivers.simulated_camera import SimulatedCamera
    from tests.scope_fakes import disconnect_when_the_test_ends

    built = SimulatedCamera.__init__

    @functools.wraps(built)
    def built_and_queued(self, *args, **kwargs):
        built(self, *args, **kwargs)
        disconnect_when_the_test_ends(self)

    with patch.object(SimulatedCamera, '__init__', built_and_queued):
        yield


@pytest.fixture(scope='session', autouse=True)
def _the_fixtures_live_folders_are_temporary(tmp_path_factory):
    """A settings dict ``complete_settings`` builds with no live folder named gets a fresh temporary one.

    The template's live folder is relative to the installation, and a
    session's door brings the folder up where it is, so a hand-built dict
    that named none would have the door create ``capture`` under the
    checkout, once per test.
    """
    from tests import settings_fixtures

    settings_fixtures.LIVE_FOLDER_ROOT = tmp_path_factory.mktemp('live_folders')
    yield
    settings_fixtures.LIVE_FOLDER_ROOT = None


@pytest.fixture(scope='session', autouse=True)
def _every_session_is_shut_down_by_its_test():
    """Every session, however a test built it, is shut down when that test ends.

    See `tests.scope_fakes.shut_down_when_the_test_ends`. Attached to the
    construction for the reason the simulated camera's is; a session built by
    a module-scoped fixture before the test began is shut down at the
    module's end.
    """
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import shut_down_when_the_test_ends

    built = ScopeSession.__init__

    @functools.wraps(built)
    def built_and_queued(self, *args, **kwargs):
        built(self, *args, **kwargs)
        shut_down_when_the_test_ends(self)

    with patch.object(ScopeSession, '__init__', built_and_queued):
        yield


@pytest.fixture(autouse=True)
def _no_test_leaves_the_popups_muted():
    """A test that ends with the notification centre judging posts for a run fails.

    Starting a run opens the centre's process-wide run scope and only that
    run's cleanup closes it. A test that leaves a run live leaves it open,
    and every later test on the worker finds its notices muted or counted
    as already shown -- a failure far from its cause. It is reported here,
    on the test that left it, and closed so the next test starts clean.
    """
    yield
    center = sys.modules.get('_lumascope.modules.notification_center')
    if center is not None and center.notifications._run_scope is not None:
        center.notifications.close_run_scope()
        pytest.fail('the test left a run live: the notification centre still judges posts as its')


@pytest.fixture
def no_hardware(monkeypatch):
    """The registries answer as a machine with no scope does: null boards, no camera."""
    from _lumascope.drivers.registry import DriverFallback, _NoLiveDriverError
    from _lumascope.modules.lumascope_api import _lumascope
    from tests.scope_fakes import stand_in_null_boards

    stand_in_null_boards(monkeypatch.setattr)

    def no_camera(name='auto', **kw):
        if kw.get('simulate'):
            return real_create(name, **kw)
        raise _NoLiveDriverError('camera', DriverFallback('not_detected', ()))

    real_create = _lumascope.camera_registry.create
    monkeypatch.setattr(_lumascope.camera_registry, 'create', no_camera)


@pytest.fixture
def no_hardware_scope(no_hardware):
    """A real scope on a machine with no scope: null boards, no camera, no session's settings.

    On an installation of its own, since a real scope takes its installation's lock.
    """
    from tests.settings_fixtures import installation_of_its_own

    instance = construct_scope(installation_path=installation_of_its_own())
    try:
        yield instance
    finally:
        instance.disconnect()


# ---------------------------------------------------------------------------
# Memory cap
# ---------------------------------------------------------------------------
# A test that loops or accumulates when a run it expects to start is refused
# can grow one xdist worker past the machine's RAM while its state stays R
# and its output stays quiet; three such workers reached about 114 GB on a
# 48 GB machine before a person killed them, and the run that followed
# reported a tainted result as if it were one. macOS refuses every rlimit
# form (RLIMIT_AS and RLIMIT_DATA raise, `ulimit -v` fails), so the cap is
# a watchdog: every pytest process, controller or worker, polls its own
# resident size once a second and, over the cap, writes the running test
# and every thread's stack, then exits with a status nothing reads as
# success. 5 GiB: a normal worker measures about 75 MB.
MEMORY_CAP_BYTES = 5 * 1024**3
MEMORY_CAP_EXIT_STATUS = 3
MEMORY_CAP_BANNER = 'MEMORY CAP EXCEEDED'
# Bound at import so a test that swaps psutil in sys.modules cannot blind
# the watchdog.
_MEMCAP_PROCESS = psutil.Process()
_memcap_running = {'nodeid': None}


def _memcap_watch(cap_bytes, report_dir, capman):
    while True:
        time.sleep(1.0)
        rss = _MEMCAP_PROCESS.memory_info().rss
        if rss > cap_bytes:
            _memcap_fail(rss, cap_bytes, report_dir, capman)


def _memcap_fail(rss, cap_bytes, report_dir, capman):
    line = (
        f'{MEMORY_CAP_BANNER}: pid {os.getpid()} resident {rss / 2**30:.2f} GiB, '
        f'cap {cap_bytes / 2**30:.2f} GiB, while running {_memcap_running["nodeid"]}'
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f'memcap_{os.getpid()}.txt'
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(line + '\n\n')
        faulthandler.dump_traceback(file=fh, all_threads=True)
    # pytest's fd capture owns stderr during a test; the write goes to the
    # real one or it is lost with the process.
    if capman is not None:
        with capman.global_and_fixture_disabled():
            sys.stderr.write(f'\n{line}\nthread stacks: {path}\n')
            sys.stderr.flush()
    else:
        sys.stderr.write(f'\n{line}\nthread stacks: {path}\n')
        sys.stderr.flush()
    os._exit(MEMORY_CAP_EXIT_STATUS)


def _memcap_reports_since(report_dir, started):
    if not report_dir.is_dir():
        return []
    return sorted(
        path for path in report_dir.glob('memcap_*.txt') if path.stat().st_mtime >= started
    )


def pytest_runtest_logstart(nodeid, location):
    _memcap_running['nodeid'] = nodeid
    _serial_touches.clear()
    _gen2_collections.clear()


def pytest_runtest_logfinish(nodeid, location):
    _memcap_running['nodeid'] = None
    if not BENCH_RUN:
        _note_a_checkout_log_writer(nodeid)


# ---------------------------------------------------------------------------
# Pytest hooks
# ---------------------------------------------------------------------------


def pytest_addoption(parser):
    """Register hardware-test opt-in flags."""

    def _safe(*args, **kwargs):
        try:
            parser.addoption(*args, **kwargs)
        except (ValueError, Exception):
            pass  # already registered by another plugin/conftest

    _safe(
        '--run-hardware',
        action='store_true',
        default=False,
        help='Run hardware serial tests (firmware boards via SerialBoard)',
    )
    _safe(
        '--run-ids-hardware',
        action='store_true',
        default=False,
        help='Run IDS Peak hardware tests (real SDK + connected camera)',
    )
    _safe(
        '--run-pylon-hardware',
        action='store_true',
        default=False,
        help='Run Pylon hardware tests (real SDK + connected camera)',
    )
    _safe(
        '--run-fx2-hardware',
        action='store_true',
        default=False,
        help='Run FX2 hardware tests (pyusb/libusb1 + connected LS620/LS560)',
    )
    _safe(
        '--run-tmcm6110-hardware',
        action='store_true',
        default=False,
        help="Run TMCM-6110 hardware tests (the LS720's stage controller on USB)",
    )
    _safe(
        '--run-timing-sensitive',
        action='store_true',
        default=False,
        help='Run wall-clock timing-sensitive tests (can be flaky under load)',
    )
    _safe(
        '--memory-cap-bytes',
        type=int,
        default=MEMORY_CAP_BYTES,
        help='Resident-memory cap per pytest process (controller and each xdist '
        'worker); over it the process writes the running test and every '
        f"thread's stack to build/memcap_<pid>.txt and exits {MEMORY_CAP_EXIT_STATUS}. "
        'Lower it by hand to see the cap fire.',
    )
    _safe(
        '--driver-log',
        action='store_true',
        default=False,
        help='Route the (normally mocked) driver loggers to a REAL DEBUG log '
        'file + stdout, so a test run records the driver internals (poll / '
        'DeviceLost / wedge classification / grab detail) instead of discarding '
        'them into the MagicMock. Works on any test; essential for diagnosing a '
        '--run-ids-hardware bench-test failure.',
    )


def pytest_configure(config):
    """Register custom markers used by hardware tests."""
    config.addinivalue_line(
        'markers',
        'ids_hardware: requires real IDS Peak SDK + connected camera '
        '(only runs with --run-ids-hardware)',
    )
    config.addinivalue_line(
        'markers',
        'pylon_hardware: requires real Pylon SDK + connected camera '
        '(only runs with --run-pylon-hardware)',
    )
    config.addinivalue_line(
        'markers',
        'fx2_hardware: requires pyusb/libusb1 + connected FX2 scope '
        '(only runs with --run-fx2-hardware)',
    )
    config.addinivalue_line(
        'markers',
        "tmcm6110_hardware: requires the LS720's TMCM-6110 on USB "
        '(only runs with --run-tmcm6110-hardware)',
    )
    config.addinivalue_line(
        'markers',
        'timing_sensitive: measures wall-clock timing and can be flaky '
        'under CI/load (only runs with --run-timing-sensitive)',
    )
    config.addinivalue_line(
        'markers',
        'needs_display: opens a real Kivy or Tk window, so a plain run in a '
        'development tree leaves it out (tests/push_set.py); skipped on a Linux '
        'host with no display, but on CI, which has a virtual one, it fails',
    )
    config.addinivalue_line(
        'markers',
        'firmware_tier: runs the firmware-backed simulator (skipped on a '
        'platform with no MicroPython runtime)',
    )

    if config.getoption('--driver-log', default=False):
        _enable_driver_logging(config)

    config._memcap_started = time.time()
    config._memcap_report_dir = Path(config.rootpath) / 'build'
    threading.Thread(
        target=_memcap_watch,
        args=(
            config.getoption('--memory-cap-bytes'),
            config._memcap_report_dir,
            config.pluginmanager.getplugin('capturemanager'),
        ),
        name='memory-cap',
        daemon=True,
    ).start()


# The lanes the driver log keeps besides LumaViewPro's main logger, 'LVP': the
# camera's (src/_lumascope/lib/log_helpers) and the protocol's.
_DRIVER_LOG_LANES = ('LVP.camera', 'LVP.protocol')


def _driver_loggers():
    """'LVP', and each driver log lane whose records do not reach it.

    A lane propagates to 'LVP' in the simulator suite (its log files
    declined) and not in a bench run (the files started, each lane kept out
    of the main log): a handler on 'LVP' and on a lane that propagates to it
    would write each of the lane's lines twice, and one on 'LVP' alone would
    miss a lane that does not. Both starts run at this conftest's import,
    before ``pytest_configure`` reads this.
    """
    lanes = [logging.getLogger(name) for name in _DRIVER_LOG_LANES]
    return [logging.getLogger('LVP')] + [lane for lane in lanes if not lane.propagate]


def _enable_driver_logging(config):
    """Write the drivers' loggers, at DEBUG, to a timestamped file + stdout.

    The suite's loggers go to each test's captured log, at the level the
    test's session set; a --run-ids-hardware bench test needs the driver's
    whole narrative at DEBUG, in a file kept with the run. A logger is found
    by its name, so the handlers go on 'LVP' and the lanes that do not reach
    it (``_driver_loggers``), whoever imported them first. The bench tests
    that read this build a driver, not a session, so no session's level lowers them.
    Off by default (flag-gated).
    """
    import time

    from _lumascope.modules.log_stamp import make_formatter

    # In the one log folder, beside the bench run's results file, so the
    # support zip carries the driver's narrative with the run it explains.
    log_path = str(bench_results_dir() / f'driver_test_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
    file_handler = logging.FileHandler(log_path, mode='w')
    file_handler.setFormatter(make_formatter('%(levelname)s %(message)s'))
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter('[driver] %(message)s'))
    loggers = _driver_loggers()
    for driver_logger in loggers:
        driver_logger.setLevel(logging.DEBUG)
        driver_logger.addHandler(file_handler)
        driver_logger.addHandler(stream_handler)

    config._driver_log_path = log_path
    config._driver_log_handlers = (file_handler, stream_handler)
    config._driver_loggers = loggers
    print(f'\n[--driver-log] driver logging -> {log_path}')


def pytest_unconfigure(config):
    """Close the --driver-log handlers and restate the file path."""
    handlers = getattr(config, '_driver_log_handlers', None)
    if not handlers:
        return
    for handler in handlers:
        handler.close()
        for driver_logger in config._driver_loggers:
            driver_logger.removeHandler(handler)
    print(f'\n[--driver-log] driver log written to {config._driver_log_path}')


_bench_reports = []


# Each xdist worker's tests in the order it began them, kept by the controller
# from the reports it receives, so a worker that dies names what ran before
# it: a crash in C (a segfault, an abort) is often another test's damage, and
# the worker that took it can report nothing itself.
_worker_tests: dict[str, list[str]] = {}


def pytest_runtest_logreport(report):
    """The controller keeps each worker's order of tests; a bench run keeps each test's
    outcome and what it printed, for its results file."""
    worker = getattr(report, 'node', None)
    if worker is not None and report.when == 'setup':
        _worker_tests.setdefault(worker.gateway.id, []).append(report.nodeid)
    if not BENCH_RUN:
        return
    if report.when != 'call' and report.passed:
        return
    _bench_reports.append(
        {
            'test': report.nodeid,
            'phase': report.when,
            'outcome': report.outcome,
            'seconds': round(report.duration, 3),
            'failure': str(report.longrepr) if report.failed else None,
            'stdout': report.capstdout,
            'stderr': report.capstderr,
        }
    )


def _write_bench_results(exitstatus):
    """One file per bench run in the log folder: what ran, on which build, and each result.

    Output printed with ``-s`` goes to the console, not here: a bench run
    is run without it so its figures reach the file.
    """
    import datetime
    import json

    import _lumascope.lvp_logger

    stamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')
    path = bench_results_dir() / f'pytest_{stamp}_results.json'
    path.write_text(
        json.dumps(
            {
                'command': sys.argv,
                'exit_status': int(exitstatus),
                'lvp_version': _lumascope.lvp_logger.version,
                'lvp_commit': _lumascope.lvp_logger.git_revision(),
                'log_folder': _lumascope.lvp_logger.log_dir,
                'results': _bench_reports,
            },
            indent=2,
        )
    )
    print(f'\nBENCH RESULTS: {path}', flush=True)


def pytest_sessionfinish(session, exitstatus):
    """A worker ships its ratchet observations to the controller (tests/ratchets.py);
    a bench run leaves its results file in the log folder; the simulator suite
    fails if it changed the checkout's logs."""
    workeroutput = getattr(session.config, 'workeroutput', None)
    if workeroutput is not None:
        from tests import ratchets

        workeroutput['ratchets'] = ratchets.ship()
        workeroutput['checkout_log_writers'] = _checkout_log_writers
    elif BENCH_RUN:
        _write_bench_results(exitstatus)
    else:
        changed = _checkout_logs_changed()
        if changed:
            print(
                f'\n{CHECKOUT_LOGS_BANNER}: the run changed {len(changed)} file(s) in '
                f'{_CHECKOUT_LOGS}: {changed[:20]}, during {sorted(set(_checkout_log_writers))}. '
                'A child the suite starts runs from '
                'tests.bench_results.linked_checkout() with launched_from() as its environment.',
                flush=True,
            )
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(crashitem, report, sched):
    """A worker that died leaves a failure file naming every test it ran, in order, up to the one it died in.

    An xdist hook: optional, so a run without xdist loads this conftest.
    """
    worker = report.node.gateway.id
    folder, commit = _failure_run(report.node.config)
    folder.mkdir(parents=True, exist_ok=True)
    ran = _worker_tests.get(worker, [])
    if not ran or ran[-1] != crashitem:
        ran = [*ran, crashitem]
    lines = [
        f'worker {worker} died while running {crashitem}, commit {commit}',
        f'the {len(ran)} tests it began, in order, the last the one it died in:',
        '',
        *ran,
    ]
    (folder / f'worker_{worker}_crashed.txt').write_text('\n'.join(lines), encoding='utf-8')


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """The controller takes each worker's ratchet observations, and the tests it saw
    change the checkout's logs, as the worker leaves.

    An xdist hook: optional, so a run without xdist loads this conftest.
    """
    from tests import ratchets

    workeroutput = getattr(node, 'workeroutput', {})
    ratchets.take(workeroutput.get('ratchets', ()))
    _checkout_log_writers.extend(workeroutput.get('checkout_log_writers', ()))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Name the interpreter the run used, and announce every ratchet count a
    test observed, beside its pin.

    A test can pass on one supported Python and fail on the other, and
    `-q` drops pytest's own platform header, so the log states it here.
    The ratchet tests fail on a wrong count; this prints the numbers
    whether or not they failed, so every pytest log carries the progress
    of each migration. Observations: tests/ratchets.py.
    """
    from tests import ratchets

    terminalreporter.line(f'interpreter: Python {platform.python_version()} at {sys.executable}')

    failures, _ = _failure_run(config)
    if failures.is_dir():
        terminalreporter.section(FAILURE_FILES_BANNER, sep='!', red=True)
        terminalreporter.line(
            f'{len(list(failures.glob("*.txt")))} failed phase(s), each with its whole log: {failures}'
        )

    # A worker the cap killed is reported by xdist as a crash; this names the
    # cap and the test so the log cannot read as an ordinary failure.
    reports = _memcap_reports_since(config._memcap_report_dir, config._memcap_started)
    if reports:
        terminalreporter.section(MEMORY_CAP_BANNER, sep='!', red=True)
        for path in reports:
            with open(path, encoding='utf-8') as fh:
                terminalreporter.line(fh.readline().rstrip())
            terminalreporter.line(f'thread stacks: {path}')

    lines = ratchets.summary_lines()
    if not lines:
        return
    terminalreporter.section('ratchets: current count beside its pin (falling is progress)')
    for line in lines:
        terminalreporter.line(line)


def pytest_collection_modifyitems(config, items):
    """Skip hardware-marked tests unless the matching opt-in flag is set,
    window tests on a Linux host with no display, and firmware-tier tests on a
    platform the simulator's runtime is not built for."""
    gates = [
        ('ids_hardware', '--run-ids-hardware'),
        ('pylon_hardware', '--run-pylon-hardware'),
        ('fx2_hardware', '--run-fx2-hardware'),
        ('tmcm6110_hardware', '--run-tmcm6110-hardware'),
        ('timing_sensitive', '--run-timing-sensitive'),
    ]
    for marker, flag in gates:
        if config.getoption(flag, default=False):
            continue
        skip = pytest.mark.skip(reason=f'needs {flag}')
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)
    # On CI a missing display is a failure: no other host is sure to run these.
    on_ci = bool(os.environ.get('CI'))
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY') and not on_ci:
        skip = pytest.mark.skip(reason='needs a display, and this Linux host has none')
        for item in items:
            if 'needs_display' in item.keywords:
                item.add_marker(skip)
    if runtime_platform() is None:
        skip = pytest.mark.skip(
            reason=f'no simulator runtime for {sys.platform}/{platform.machine()}'
        )
        for item in items:
            if 'firmware_tier' in item.keywords:
                item.add_marker(skip)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _fast_sim_scope(*, bound: bool):
    """A simulated LS850 in fast timing mode, streaming; ``bound`` to the
    template's settings first, as a session binds the scope it brings up."""
    from tests.scope_fakes import bind_settings_like_a_session

    s = build_scope(simulate=True, sim_model='LS850')
    if bound:
        bind_settings_like_a_session(s)
    s._led_driver.set_timing_mode('fast')
    s._motion_driver.set_timing_mode('fast')
    s._camera_driver.set_timing_mode('fast')
    s.imaging.enable_streaming()
    return s


@pytest.fixture
def file_lane():
    """A started FILE lane, as a session's, for a test that builds what writes on it without a session."""
    from _lumascope.modules.executor_registry import session_lane_closed
    from _lumascope.modules.sequential_io_executor import SequentialIOExecutor

    lane = SequentialIOExecutor(closed_answer=session_lane_closed, name='TEST_FILE')
    lane.start()
    yield lane
    lane.shutdown(wait=True)


@pytest.fixture
def sim_scope():
    """Lumascope with simulated hardware in fast timing mode.

    An LS850: the LS850T without the turret. Its users select an objective
    directly, which only a scope with no turret can do -- on a turret scope
    the objective is the slot's assignment. Bound to the template's
    settings, as a session binds the scope it brings up; a test names its
    own plate or objective with ``bind_settings_like_a_session``.
    """
    s = _fast_sim_scope(bound=True)
    yield s
    s.imaging.disable_streaming()
    s.disconnect()


@pytest.fixture
def sim_scope_a_session_composes():
    """``sim_scope`` with no settings bound: for a test that composes a
    ``ScopeSession`` around it, which binds its scope once itself."""
    s = _fast_sim_scope(bound=False)
    yield s
    s.imaging.disable_streaming()
    s.disconnect()


@pytest.fixture
def pacific_time(monkeypatch):
    """The host's local zone set to one with a fall-back hour, then restored.

    Los Angeles: 2026-11-01 01:00 to 02:00 happens twice, daylight time
    (-07:00) and then standard time (-08:00).
    """
    if not hasattr(time, 'tzset'):
        # Windows sets no process zone from TZ; the code these tests pin has
        # no platform branch, so the POSIX hosts pin it for every host.
        pytest.skip('the local zone cannot be set in-process on this platform')
    monkeypatch.setenv('TZ', 'America/Los_Angeles')
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture
def sim_camera(sim_scope):
    """(the camera API, the simulated camera under it) of ``sim_scope``.

    For a test that reads the camera's own state or wraps one of its
    members; a fault the camera meets is injected through
    ``sim_scope.simulation``.
    """
    return sim_scope.camera, sim_scope._camera_driver


@pytest.fixture
def sim_session(request, tmp_path):
    """A session on the simulator over the shipped template, its live folder temporary.

    Unhomed, as a scope comes up. A test names other settings by
    parametrizing it indirectly with their overrides
    (``@pytest.mark.parametrize('sim_session', [{'microscope': 'LS620'}], indirect=True)``);
    ``gui_ctx`` takes the same session.
    """
    from _lumascope.modules.scope_session import ScopeSession
    from tests.settings_fixtures import complete_settings

    overrides = getattr(request, 'param', {})
    session = ScopeSession.create(
        complete_settings(live_folder=str(tmp_path), **overrides), simulate=True
    )
    yield session
    session.shutdown()


@pytest.fixture
def sim_session_on_its_own_installation(tmp_path):
    """A session on the simulator on an installation of its own, ``tmp_path / 'installation'``.

    For what reads the session's installation folders (its ``data/``, its
    logs): the repo's own ``data/`` and ``logs/`` are not in them. Its live
    folder is ``tmp_path / 'live'``.
    """
    from _lumascope.modules.scope_session import ScopeSession
    from tests.installation_fixtures import write_installation
    from tests.settings_fixtures import complete_settings

    root = write_installation(tmp_path / 'installation')
    live = tmp_path / 'live'
    live.mkdir()
    session = ScopeSession.create(
        complete_settings(live_folder=str(live)), simulate=True, installation_path=str(root)
    )
    yield session
    session.shutdown()


@pytest.fixture
def gui_ctx(sim_session, monkeypatch):
    """The GUI's app context over ``sim_session``, built as the GUI host builds it.

    The widget fields start empty: the Kivy tree never runs here, so a test
    hands in the panels its subject reads (``gui_ctx.motion_settings = ...``).
    The main widget answers the scope, as the host's does.
    """
    from types import SimpleNamespace

    import _lumascope.modules.app_context as app_context

    ctx = app_context.AppContext.over_session(
        sim_session, lumaview=SimpleNamespace(scope=sim_session.scope)
    )
    monkeypatch.setattr(app_context, 'ctx', ctx)
    return ctx


@pytest.fixture(scope='module')
def sim_turreted_session(tmp_path_factory):
    """A homed LS850T session on the simulator, with the shipped template's plate and stage offset.

    The template's 96-well plate and its 5500/4000 um stage offset give the
    plate frame its reachable band, and the turret carries the test
    objectives. Module-scoped: a refusal leaves nothing behind, and a test
    that moves an axis reads where it landed in the same test, so the
    tests of one module share one bring-up. A test that needs other
    settings builds its own session.
    """
    from _lumascope.modules.scope_session import ScopeSession
    from tests.scope_fakes import TEST_TURRET_OBJECTIVES, home_sim_scope
    from tests.settings_fixtures import complete_settings

    settings = complete_settings(
        microscope='LS850T',
        turret_objectives=dict(TEST_TURRET_OBJECTIVES),
        live_folder=str(tmp_path_factory.mktemp('turreted')),
    )
    session = ScopeSession.create(settings, simulate=True)
    home_sim_scope(session.scope)
    yield session
    session.shutdown()


@pytest.fixture
def scale_capabilities():
    """The optics of a scope that reports a known image scale.

    ``common_utils.get_pixel_size`` / ``get_field_of_view`` take the scope's
    capabilities as an argument; production has no hardcoded fallback, so a
    test that needs a real scale (scale bar, tiling, field-of-view readout)
    hands in optics that report one. The values match Etaluma's Classic optics
    so geometry assertions written against the previous default stay valid.
    The LED cap is the EL-0940 firmware's, because a Protocol built from
    capabilities carries it into validate_steps. The axes are a stage
    scope's, since a protocol built from capabilities records a position
    only on the axes the scope has.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        sensor_pitch_um=2.0, lens_focal_length_mm=47.8, max_led_ma=1000, axes=('X', 'Y', 'Z')
    )


@pytest.fixture
def mounts(monkeypatch):
    """The mounted volumes the bootloader driver lists, as the list of
    folders this returns; each call to the listing reads it then, so a
    test changes it as a board would (a folder, or a callable answering
    one or None)."""
    from collections import namedtuple

    from _lumascope.drivers import bootloader

    partition = namedtuple('partition', 'device mountpoint fstype opts')
    listed: list = []

    def disk_partitions(all=False):
        return [
            partition('disk', str(folder), 'msdos', '')
            for folder in (f() if callable(f) else f for f in listed)
            if folder is not None
        ]

    monkeypatch.setattr(bootloader.psutil, 'disk_partitions', disk_partitions)
    # Each bound a test waits out to its failure is shortened; BOOTLOADER_S
    # keeps its own, since every test that reaches it ends with the drive
    # the board's MicroPython leaves, a process the bound would race.
    for bound in ('BY_HAND_S', 'LEAVE_S', 'RETURN_S'):
        monkeypatch.setattr(bootloader, bound, 1.0)
    monkeypatch.setattr(bootloader, '_POLL_S', 0.01)
    return listed


@pytest.fixture
def file_ports(monkeypatch):
    """The test ports of ``tests/board_file_ports``, reachable by name
    through pyserial for this test: the table of what stands behind each
    name, emptied after it."""
    import serial
    import serial.tools.list_ports as list_ports

    from _lumascope.drivers import board_files
    from tests import board_file_ports
    from tests.board_file_ports import protocol_mpy

    monkeypatch.setattr(
        serial,
        'protocol_handler_packages',
        [*serial.protocol_handler_packages, board_file_ports.PACKAGE],
    )
    # On Windows mpremote lists the ports as it opens one; the listing has
    # nothing to say about a test port, and the suite counts a real listing
    # as a touch of the bench.
    monkeypatch.setattr(list_ports, 'comports', lambda *args, **kwargs: [])
    # The windows the session reads an answer for, shortened: a scripted
    # board has answered before the write returns.
    monkeypatch.setattr(board_files, 'INFO_WINDOW_S', 0.05)
    monkeypatch.setattr(board_files, 'OPENING_ASK_S', 0.1)
    yield board_file_ports.boards
    protocol_mpy.end_boards_left_running()
    board_file_ports.boards.clear()
