# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A camera driver raises a failed read, and lets it through the writes that make it.

The base ``Camera`` getters' contract: a value the camera gave, the getter's
not-connected answer, or ``CameraReadFailedError`` where the read fails,
the SDK's words carried and the camera kept. Pylon's getters are walked in
``test_pylon_getter_transient_reads.py``; IDS's are here.

A setter that meets that raise -- the config guard's grab-state read at its
entry -- lets it out as itself, with nothing
written, so the API refuses the write as one not sent rather than the
camera's refusal or a write it did not answer (a gain selector read in the
write's own body is the write's no-answer). And the base keeps the frame
window when a read failed before anything was sent.

The SDK stand-ins are the suite's ``pypylon`` and ``ids_peak`` modules,
whose exception classes are the vendors'.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ids_peak import ids_peak

from _lumascope.drivers.camera import Camera, FrameWindow
from _lumascope.drivers.exceptions import (
    CameraNoAnswerError,
    CameraReadFailedError,
    CameraStreamStartFailedError,
    CameraWriteFailedError,
)
from _lumascope.drivers.simulated_camera import SimulatedCamera
from tests.camera_fakes import bare_ids_camera, bare_pylon_camera

# getter: its answer when the camera is not connected
_IDS_NOT_CONNECTED = {
    'get_gain': -1,
    'get_exposure_t': -1,
    'get_binning_size': 1,
    'get_pixel_format': None,
    'get_supported_pixel_formats': (),
    'get_max_frame_size': {},
    'get_acquired_aoi': None,
    '_frame_grid': None,
}


def test_every_ids_getter_raises_a_failed_read_with_the_sdks_words_and_keeps_the_camera():
    offenders = []
    for unanswered in (
        ids_peak.Exception('node read failed'),
        ids_peak.TimeoutException('GC_ERR_TIMEOUT: node read failed'),
    ):
        for getter in _IDS_NOT_CONNECTED:
            cam = bare_ids_camera()
            cam._sensor_max = None
            cam.remote_nodemap.FindNode.side_effect = unanswered
            cam.remote_nodemap.HasNode.side_effect = unanswered
            try:
                answer = getattr(cam, getter)()
            except CameraReadFailedError as e:
                if 'node read failed' not in str(e):
                    offenders.append(f"{getter}: dropped the SDK's words: {e}")
            else:
                offenders.append(f'{getter} ({type(unanswered).__name__}): answered {answer!r}')
            if cam._mark_disconnected.called:
                offenders.append(f'{getter}: marked the camera removed')
    assert not offenders, '\n'.join(offenders)


def test_every_ids_getter_answers_its_not_connected_value_and_asks_the_sdk_nothing():
    offenders = []
    for getter, expected in _IDS_NOT_CONNECTED.items():
        cam = bare_ids_camera()
        cam.active = None
        answer = getattr(cam, getter)()
        if answer != expected:
            offenders.append(f'{getter}: {answer!r}, not {expected!r}')
        if cam.remote_nodemap.FindNode.called:
            offenders.append(f'{getter}: asked the SDK')
    assert not offenders, '\n'.join(offenders)


def test_an_ids_gain_factor_no_camera_holds_raises_not_zero_db():
    cam = bare_ids_camera()
    cam.remote_nodemap.FindNode.return_value.Value.return_value = 0.0
    with pytest.raises(CameraReadFailedError, match=r'factor of 0\.0'):
        cam.get_gain()


def test_an_ids_frame_grid_lets_a_defect_of_ours_out_as_itself():
    cam = bare_ids_camera()
    cam.remote_nodemap.FindNode.return_value.Maximum.return_value = 1000
    cam.remote_nodemap.FindNode.return_value.Minimum.return_value = 0
    # A TypeError inside the grid's node reads is not the SDK's exception, so
    # the read's catch must let it out as itself.
    cam.remote_nodemap.FindNode.return_value.Increment.side_effect = TypeError('scripted defect')
    with pytest.raises(TypeError, match='scripted defect'):
        cam._frame_grid()


# --- the setters let the guard's read through ------------------------------------------


def _guard_read_fails(cam) -> CameraReadFailedError:
    """The config guard's grab-state read raises, its words a timeout's."""
    failed = CameraReadFailedError('The camera did not answer a read of IsGrabbing: timeout')

    def is_grabbing():
        raise failed

    cam.is_grabbing = is_grabbing
    return failed


def _pylon_format_write(cam):
    cam.active.PixelFormat.GetSymbolics.return_value = ('Mono8', 'Mono12')
    cam.active.PixelFormat.GetValue.return_value = 'Mono12'
    return cam.set_pixel_format('Mono8'), (cam.active.PixelFormat.SetValue,)


def _pylon_binning_write(cam):
    return cam._set_hardware_binning(2), (
        cam.active.BinningVertical.SetValue,
        cam.active.BinningHorizontal.SetValue,
    )


def _pylon_conversion_gain_write(cam):
    return cam.set_conversion_gain_mode('High'), (cam.active.BslConversionGainMode.SetValue,)


def _pylon_line_noise_write(cam):
    return cam.set_line_noise_reduction(True), (cam.active.BslLineNoiseReductionEnable.SetValue,)


def _pylon_window_write(cam):
    plan = SimpleNamespace(acq_width=640, acq_height=480)
    return cam._set_hardware_window(plan), (cam.active.Width.SetValue, cam.active.Height.SetValue)


def _ids_window_write(cam):
    plan = SimpleNamespace(acq_width=640, acq_height=480, offset_x=0, offset_y=0)
    return cam._set_hardware_window(plan), (cam.remote_nodemap.FindNode.return_value.SetValue,)


def _ids_format_write(cam):
    cam._pixel_format_cache = 'Mono12'
    node = cam.remote_nodemap.FindNode.return_value
    node.AvailableEntries.return_value = [
        SimpleNamespace(SymbolicValue=lambda name=name: name) for name in ('Mono8', 'Mono12')
    ]
    entry = node.SetCurrentEntry
    return cam.set_pixel_format('Mono8'), (entry,)


def _ids_binning_write(cam):
    return cam._set_hardware_binning(2), (cam.remote_nodemap.FindNode.return_value.SetValue,)


def _ids_conversion_gain_write(cam):
    node = ids_peak.BooleanNode(False)
    node.SetValue = MagicMock()
    cam.remote_nodemap.FindNode.return_value = node
    # A body with the mode: a bare one lacks the node.
    has = cam.remote_nodemap.HasNode.side_effect
    cam.remote_nodemap.HasNode.side_effect = lambda name: name == 'HighConversionGain' or has(name)
    return cam.set_conversion_gain_mode('High'), (node.SetValue,)


_PYLON_SETTERS = {
    'set_pixel_format': _pylon_format_write,
    '_set_hardware_binning': _pylon_binning_write,
    'set_conversion_gain_mode': _pylon_conversion_gain_write,
    'set_line_noise_reduction': _pylon_line_noise_write,
    '_set_hardware_window': _pylon_window_write,
}

_IDS_SETTERS = {
    '_set_hardware_window': _ids_window_write,
    'set_pixel_format': _ids_format_write,
    '_set_hardware_binning': _ids_binning_write,
    'set_conversion_gain_mode': _ids_conversion_gain_write,
}


def test_every_setter_lets_its_guards_failed_read_out_as_itself_with_nothing_written():
    offenders = []
    for driver, setters, make in (
        ('pylon', _PYLON_SETTERS, bare_pylon_camera),
        ('ids', _IDS_SETTERS, bare_ids_camera),
    ):
        for name, write in setters.items():
            cam = make()
            failed = _guard_read_fails(cam)
            written = ()
            try:
                answer, written = write(cam)
            except CameraReadFailedError as e:
                if e is not failed:
                    offenders.append(f'{driver} {name}: raised another read failure: {e}')
            except Exception as e:
                offenders.append(f'{driver} {name}: raised {type(e).__name__}: {e}')
            else:
                offenders.append(f'{driver} {name}: answered {answer!r}')
            for node in written:
                if node.called:
                    offenders.append(f'{driver} {name}: wrote after the read failed')
    assert not offenders, '\n'.join(offenders)


def test_an_ids_gain_write_whose_selector_read_is_unanswered_raises_it_with_nothing_written():
    """The selector is read inside the write's own body, so its timeout is the
    write's no-answer, which the API sends once more."""
    cam = bare_ids_camera()
    cam._gain_selector = None
    cam.remote_nodemap.HasNode.side_effect = ids_peak.TimeoutException('GC_ERR_TIMEOUT')

    with pytest.raises(CameraNoAnswerError, match='GainSelector'):
        cam.gain(6.0)
    cam.remote_nodemap.FindNode.return_value.SetValue.assert_not_called()
    cam.remote_nodemap.FindNode.return_value.SetCurrentEntry.assert_not_called()


# --- the grab state -------------------------------------------------------------------


def test_each_driver_raises_a_grab_state_read_the_sdk_did_not_answer_and_keeps_the_camera():
    """A grab-state read the SDK did not answer raises ``CameraReadFailedError``
    with the SDK's words, and the camera is kept. Pylon folded it to
    ``False``, which every caller read as "not streaming"; IDS let the SDK's
    own type out."""
    from pypylon import genicam

    pylon = bare_pylon_camera()
    pylon.active.IsGrabbing.side_effect = genicam.TimeoutException('usb stalled')
    ids = bare_ids_camera()
    ids.data_stream.IsGrabbing.side_effect = ids_peak.TimeoutException('GC_ERR_TIMEOUT')
    for cam, words in ((pylon, 'usb stalled'), (ids, 'GC_ERR_TIMEOUT')):
        with pytest.raises(CameraReadFailedError, match=words):
            cam.is_grabbing()
        cam._mark_disconnected.assert_not_called()


def test_a_camera_declared_removed_answers_not_grabbing_and_asks_the_driver_nothing():
    """The base reads the removal latch before the driver is asked, so a
    camera gone before its teardown answers ``False`` on every driver, its
    handle still held, and no read is made of a camera that cannot answer.
    The simulator answered ``True`` in that window, so ``read_streaming`` and
    ``status`` said streaming for a pulled camera on the simulated scope
    alone."""
    pylon = bare_pylon_camera()
    ids = bare_ids_camera()
    sim = SimulatedCamera()
    sim.start_grabbing()
    try:
        for cam, sdk_read in (
            (pylon, pylon.active.IsGrabbing),
            (ids, ids.data_stream.IsGrabbing),
            (sim, None),
        ):
            if sdk_read is not None:
                sdk_read.side_effect = AssertionError('a removed camera was asked')
            # The base's latch, as a removal callback sets it before the teardown.
            Camera._mark_disconnected(cam)
            assert cam.active, f'{type(cam).__name__}: precondition: the handle is still held'
            assert cam.is_grabbing() is False, type(cam).__name__
            if sdk_read is not None:
                sdk_read.assert_not_called()
    finally:
        sim._stop_acquisition()


def _ids_restart_read_fails(cam):
    """The guard's entry reads the camera grabbing; the restart's read after the write fails.

    Every read after those two answers not grabbing, as the rolled-back start
    leaves it, so the teardown's own read meets an answer.
    """
    cam.data_stream.IsGrabbing.side_effect = itertools.chain(
        [True, ids_peak.TimeoutException('GC_ERR_TIMEOUT')], itertools.repeat(False)
    )
    # A stand-in by design: the subject is the restart after the write, not the stop before it.
    cam._stop_grabbing = MagicMock()
    cam._rollback_failed_start = MagicMock()


def test_an_ids_write_whose_restart_cannot_read_the_grab_state_took_and_the_start_rolls_back(
    caplog,
):
    """The guard's exit restarts the grab after the write, and IDS's start
    reads the grab state inside its own ``try``: a read failing there is the
    start's failure, logged and rolled back. The write that took is told
    applied, every value sent, and the grab is still wanted, so the stall
    watch reports the dark view rather than the write being told it failed."""
    offenders = []
    for name, write in _IDS_SETTERS.items():
        cam = bare_ids_camera()
        _ids_restart_read_fails(cam)
        caplog.clear()
        try:
            _answer, written = write(cam)
        except Exception as e:
            offenders.append(f'{name}: the write was told {type(e).__name__}: {e}')
            continue
        if not all(node.called for node in written):
            offenders.append(f'{name}: not every value was sent')
        if not cam.grab_wanted:
            offenders.append(f'{name}: the grab is no longer wanted')
        if cam._rollback_failed_start.call_count != 1:
            offenders.append(f'{name}: rolled back {cam._rollback_failed_start.call_count} times')
        if not [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and 'rolling back' in r.getMessage()
            and 'GC_ERR_TIMEOUT' in r.getMessage()
        ]:
            offenders.append(f'{name}: no WARNING naming the read')
    assert not offenders, '\n'.join(offenders)


def test_an_ids_format_write_whose_restart_cannot_read_the_grab_state_holds_the_new_format():
    cam = bare_ids_camera()
    _ids_restart_read_fails(cam)
    _ids_format_write(cam)
    assert cam._pixel_format_cache == 'Mono8'


# --- the base keeps the window a failed read leaves ------------------------------------


def _camera_with_a_window() -> tuple[SimulatedCamera, FrameWindow]:
    cam = SimulatedCamera()
    cam.set_frame_size(800, 600)
    return cam, cam._frame_window


def test_a_frame_size_write_whose_guard_read_fails_keeps_the_window_held_before():
    cam, window = _camera_with_a_window()
    _guard_read_fails(cam)
    with pytest.raises(CameraReadFailedError):
        cam.set_frame_size(400, 300)
    assert cam._frame_window == window


def test_a_binning_write_whose_guard_read_fails_leaves_the_window_untouched():
    cam, window = _camera_with_a_window()
    _guard_read_fails(cam)
    with pytest.raises(CameraReadFailedError):
        cam.set_binning_size(2)
    assert cam._frame_window == window


def test_a_frame_size_write_that_fails_otherwise_drops_the_window():
    """A pin of the base's answer to a write that may have half-landed,
    unchanged beside the failed read's."""
    cam, _window = _camera_with_a_window()
    cam._set_hardware_window = MagicMock(side_effect=RuntimeError('half-written'))
    with pytest.raises(RuntimeError):
        cam.set_frame_size(400, 300)
    assert cam._frame_window is None


def test_a_lookup_that_fails_after_a_setters_first_write_is_a_write_failure():
    """A setter's later lookup that fails is the write's failure, not a read's:
    its first write landed, so the base must not keep a window the camera may
    no longer acquire, as it does for a read that failed before any write."""
    from pypylon import genicam

    cam = bare_pylon_camera()
    cam._frame_window = FrameWindow(1000, 1000, (0, 0, 1000, 1000))
    cam.active.BinningVertical.GetValue.return_value = 1
    nodemap = cam.active.GetNodeMap.return_value
    offered = nodemap.GetNode.side_effect

    def lookup(name):
        # The getter's read before the write finds it; the write's lookup does not.
        if name == 'BinningHorizontal' and cam.active.BinningVertical.SetValue.called:
            raise genicam.RuntimeException('lookup lost')
        return offered(name)

    nodemap.GetNode.side_effect = lookup

    with pytest.raises(CameraWriteFailedError, match='BinningHorizontal was not written'):
        cam.set_binning_size(2)
    cam.active.BinningVertical.SetValue.assert_called_once_with(2)
    assert cam._frame_window is None


def test_a_pylon_grab_start_reads_no_format_and_starts_its_poller(caplog):
    """The started grab's depth line reads the format the driver holds: a log
    line asks the camera nothing, so a format read never fails a grab that
    started or leaves it without its stats poller."""
    from pypylon import genicam

    cam = bare_pylon_camera()
    cam._grab_strategy_name = 'LatestImageOnly'
    cam._log_stream_grabber_status = MagicMock()
    cam._start_stats_poller = MagicMock()
    cam.active.PixelFormat.GetValue.side_effect = genicam.TimeoutException('usb stalled')

    cam._start_grabbing()

    cam.active.StartGrabbing.assert_called_once()
    cam.active.PixelFormat.GetValue.assert_not_called()
    cam._start_stats_poller.assert_called_once()
    assert not [r for r in caplog.records if 'FAILED' in r.getMessage()]


def _startable_pylon_camera():
    # a stand-in by design: no simulated camera runs pyloncamera.py, and the
    # subject is what the driver's start does with what the SDK answers.
    cam = bare_pylon_camera()
    cam._log_stream_grabber_status = MagicMock()
    cam._start_stats_poller = MagicMock()
    return cam


def test_a_pylon_start_whose_grab_state_read_fails_raises_and_starts_nothing():
    """A grab-state read that fails is not "not grabbing": the start raises
    ``CameraStreamStartFailedError`` with the SDK's words and starts nothing."""
    from pypylon import genicam

    cam = _startable_pylon_camera()
    cam.active.IsGrabbing.side_effect = genicam.TimeoutException('usb stalled')

    with pytest.raises(CameraStreamStartFailedError, match='usb stalled') as raised:
        cam.start_grabbing()

    assert isinstance(raised.value.__cause__, CameraReadFailedError)
    cam.active.StartGrabbing.assert_not_called()
    assert not cam.grab_wanted


def test_a_pylon_start_the_sdk_refuses_raises_with_the_sdks_words():
    """``StartGrabbing`` raising fails the start: ``CameraStreamStartFailedError``
    with the SDK's exception chained, the grab no longer wanted."""
    from pypylon import genicam

    cam = _startable_pylon_camera()
    refusal = genicam.RuntimeException('Grabbing could not be started')
    cam.active.StartGrabbing.side_effect = refusal

    with pytest.raises(CameraStreamStartFailedError, match='could not be started') as raised:
        cam.start_grabbing()

    assert raised.value.__cause__ is refusal
    assert not cam.grab_wanted


# --- Pylon against Basler's camera emulator ---------------------------------------

_EMULATOR_GETTERS = """
import json, logging, sys
sys.path.insert(0, 'src')
logging.disable(logging.CRITICAL)
try:
    import pypylon  # noqa: F401
except ImportError:
    print(json.dumps({'sdk': False})); sys.exit(0)
from _lumascope.drivers.pyloncamera import PylonCamera
getters = json.loads(sys.argv[1])

def answers(cam):
    out = {}
    for name in getters:
        try:
            out[name] = repr(getattr(cam, name)())
        except Exception as e:
            out[name] = f'raised {type(e).__name__}: {e}'
    return out

cam = PylonCamera()
if not cam.active and not cam.connect():
    print(json.dumps({'sdk': True, 'connected': False})); sys.exit(0)
try:
    connected = answers(cam)
finally:
    cam.disconnect()
gone = answers(cam)
print(json.dumps({'sdk': True, 'connected': True, 'connected_answers': connected, 'gone': gone}))
"""


def test_the_pylon_getters_answer_basler_emulators_values_and_not_connected_after():
    """The production driver against Basler's emulator (``PYLON_CAMEMU``), in a
    child process since the suite's stand-in replaces pypylon here:
    connected, each getter answers a value; disconnected, each answers its
    not-connected value and raises nothing. A pin: the SDK's own answers,
    which the stubs above stand in for, unchanged by the raise."""
    getters = list(_NOT_CONNECTED_PYLON)
    repo = pathlib.Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, '-I', '-c', _EMULATOR_GETTERS, json.dumps(getters)],
        cwd=str(repo),
        env={**os.environ, 'PYLON_CAMEMU': '1'},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    answer = json.loads(done.stdout.strip().splitlines()[-1])
    if not answer['sdk']:
        pytest.skip('pypylon is not installed on this host')
    if not answer['connected']:
        pytest.skip("pypylon's camera emulator did not open on this host")

    connected = answer['connected_answers']
    assert {g: a for g, a in connected.items() if a.startswith('raised')} == {}
    assert all(connected[g] != repr(v) for g, v in _NOT_CONNECTED_PYLON.items()), connected
    assert answer['gone'] == {g: repr(v) for g, v in _NOT_CONNECTED_PYLON.items()}


# getter: its answer when the camera is not connected
_NOT_CONNECTED_PYLON = {
    'get_gain': -1,
    'get_exposure_t': -1,
    'get_pixel_format': None,
    'get_supported_pixel_formats': (),
    'get_max_frame_size': {},
    'get_frame_size': None,
}
