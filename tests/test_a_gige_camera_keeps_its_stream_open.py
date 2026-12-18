# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A Basler GigE camera is set at connect to keep its stream open on the socket driver.

pypylon 26.10 starts the GigE stream grabber at ``FirewallTraversalInterval``
0, where 26.4.1 and pylon Viewer ran it at 10000 ms; on Windows without
Basler's matching GigE filter driver (every LumaViewPro install) a dart GigE
was lost within seconds of its grab at 0 and streamed at 10000 (#727).
``init_camera_config`` writes it as one of its steps, so a camera that lacks
the node (every USB camera) writes nothing, and one that refuses it comes up
with the rest applied and the step named in ``config_not_applied``, which
bring-up tells once (``tests/test_a_camera_config_step_not_taken_is_reported.py``).

A stand-in by design: the simulator has no pylon stream grabber (a simulator
gap), so the GigE body's stream node map is the SDK stand-in's
(``tests/pypylon_stub.py``); Basler's emulator, which lacks the node, is
connected in ``tests/test_a_pylon_node_the_camera_lacks.py``.
"""

from pypylon import genicam

from tests.camera_fakes import init_configurable_pylon_camera
from tests.pypylon_stub import NodeMap

STEP = 'the GigE firewall traversal interval'


def _camera_whose_stream_map_holds(nodes):
    cam = init_configurable_pylon_camera()
    cam.active.GetStreamGrabberNodeMap.return_value = NodeMap(nodes)
    return cam


def test_a_gige_camera_is_set_to_keep_its_stream_open():
    node = genicam.IInteger(0, unit='ms', writable=True)
    cam = _camera_whose_stream_map_holds({'FirewallTraversalInterval': node})

    cam.init_camera_config()

    assert node.GetValue() == 10000
    assert cam.config_not_applied == ()


def test_a_camera_without_the_node_writes_nothing_and_names_nothing():
    cam = _camera_whose_stream_map_holds({})

    cam.init_camera_config()

    assert cam.config_not_applied == ()


def test_a_refused_write_is_named_and_the_camera_comes_up_with_the_rest():
    refused = genicam.IInteger(genicam.AccessException('Node is not writable'), unit='ms')
    cam = _camera_whose_stream_map_holds({'FirewallTraversalInterval': refused})

    cam.init_camera_config()

    assert cam.config_not_applied == (STEP,)
    cam.exposure_t.assert_called_once_with(exposure_ms=10)
    cam.set_frame_size.assert_called_once_with(w=1900, h=1900)
    cam._mark_disconnected.assert_not_called()
