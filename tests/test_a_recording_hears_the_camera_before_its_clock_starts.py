# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A recording keeps a frame that arrives while it is still starting.

A recording, manual or a run's video step, keeps every frame started from its
own start on. One that arrives after the recording read its start, and before
the start call has finished, is among them: a host paused there for as long as
a short video step lasts would otherwise leave the step no frame at all, and
count none of them lost.

Each test holds the recording's start at the moment it reads its clock, as a
pause of the host there does, until the simulated camera has delivered a
frame, then reads the recording's manifest for that frame.
"""

import json
import threading

from _lumascope.drivers import host_clock
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules.manual_recording import ManualRecordingController
from tests.disk_fakes import PLENTY_MB, free_space_is
from tests.protocol_drives import a_claim_its_scope_asks
from tests.scope_fakes import bind_settings_like_a_session
from tests.settings_fixtures import complete_settings
from tests.video_engine_harness import ManualFireScheduler
from tests.video_step_drives import record_first_frame

PAUSE_NS = 200_000_000


class _PausedAtItsStart:
    """A recording's steady clock, whose first read is followed by a pause.

    The first read, the recording's start, answers ``PAUSE_NS`` before it was
    asked, so a frame arriving then started after it, and returns once the
    camera has delivered one.
    """

    def __init__(self, scope):
        self._arrived = threading.Condition()
        self._newest = None
        self.frame_in_the_pause = None
        scope.imaging.add_frame_listener(self._on_frame, name='test_delivered')

    def _on_frame(self, frame):
        with self._arrived:
            self._newest = frame.chunks['FrameID']
            self._arrived.notify_all()

    def wait_for_frames(self, count, timeout=10.0):
        with self._arrived:
            last = (self._newest or 0) + count
            return self._arrived.wait_for(lambda: (self._newest or 0) >= last, timeout)

    def __call__(self):
        if self.frame_in_the_pause is None:
            # A frame whose delivery the recording already holds until it has
            # started is the pause's own, and no later one comes: the wait then
            # ends at its bound, and that frame is the newest.
            start = host_clock.steady_ns() - PAUSE_NS
            self.wait_for_frames(1, timeout=1.0)
            self.frame_in_the_pause = self._newest
            return start
        return host_clock.steady_ns()


def _kept_frames(folder):
    (path,) = folder.rglob('*manifest.json')
    return [frame['chunks']['FrameID'] for frame in json.loads(path.read_text())['frame_index']]


def test_a_video_step_keeps_a_frame_that_arrives_as_it_starts(sim_scope, tmp_path, monkeypatch):
    clock = _PausedAtItsStart(sim_scope)

    record_first_frame(sim_scope, tmp_path, monkeypatch, steady_clock=clock)

    assert clock.frame_in_the_pause in _kept_frames(tmp_path)


def test_a_manual_recording_keeps_a_frame_that_arrives_as_it_starts(
    sim_scope, tmp_path, monkeypatch, post_processing
):
    # The disk probe would report this machine's free space.
    free_space_is(monkeypatch, PLENTY_MB)
    bind_settings_like_a_session(sim_scope, objective_id='4x Oly')
    clock = _PausedAtItsStart(sim_scope)
    controller = ManualRecordingController(
        on_saved=lambda folder: None,
        scope=sim_scope,
        settings_snapshot=lambda: complete_settings(
            live_folder=str(tmp_path),
            video_recording_format='frames',
            video={'max_fps': 0, 'max_duration_s': 60, 'timestamp_overlay': False},
        ),
        shown_channel=lambda: 'BF',
        channel_colors=release_colors,
        activity_claim=a_claim_its_scope_asks(sim_scope),
        scheduler=ManualFireScheduler(),
        post_processing=post_processing,
        steady_clock=clock,
    )

    operation = controller.start()
    # Frames are delivered one at a time, so the pause's frame has been
    # offered to the recording once a later one arrives.
    assert clock.wait_for_frames(2), 'the camera stopped delivering'
    operation.stop()
    operation.result(timeout=30)

    assert clock.frame_in_the_pause in _kept_frames(controller.recording_dir)
