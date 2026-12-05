# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The window follows the settings store: a change announced is redrawn, and a redraw writes nothing.

With REST served beside it, a client's write left the window showing the
old value. The listener bridge now takes the Session's ``SettingsChanged``,
gathers a frame's paths, and on the UI thread runs each redraw the
changed paths route to (``ui.listener_bridge.SHOWN_SETTINGS``), once per
frame however many paths it gathered.

A redraw writes nothing back. Six widgets' handlers ran when a redraw set
them to the stored value and wrote it again -- the image mode and the
binning re-drove the camera, the labware, the z-stack position, the JPG
quality and the video format each wrote the setting -- and under a client's
control session each write would be refused and shown to the operator as a
refusal of a change they never made. Each now takes the stored value as no
pick; the z-stack position and the video format are rows of the setting
controls table, whose show is pinned in test_a_setting_control_is_one_row.py.

Kivy is stubbed in the test process: each handler is driven on a stand-in
shaped like its panel, against a simulated session holding a client's
control session.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

import _lumascope.modules.app_context as _app_ctx
import ui.microscope_settings as microscope_settings
from _lumascope.modules import ui_queue
from _lumascope.modules.image_mode import LIVE_OUTPUT_FORMATS
from _lumascope.modules.scope_session import ScopeSession, SettingsChanged
from tests.settings_fixtures import complete_settings
from ui.listener_bridge import UIListenerBridge
from ui.microscope_settings import MicroscopeSettings
from ui.protocol_settings import ProtocolSettings
from ui.setting_controls import OUTPUT_FORMAT_LABELS, RECORDING_FORMAT_LABELS


@pytest.fixture
def session(tmp_path):
    live = tmp_path / 'live'
    live.mkdir()
    s = ScopeSession.create(complete_settings(live_folder=str(live)), simulate=True)
    yield s
    s.shutdown()


@pytest.fixture
def held(session, monkeypatch, centre_posts):
    """A client holds the scope; every write the window makes would be refused and shown."""
    session.take_control('client')
    stored = []
    session.add_settings_listener(stored.append)
    dispatched = []
    # a stand-in by design: catches a camera write that must not be sent;
    # sent, it would be refused on the lane and reported there.
    monkeypatch.setattr(
        microscope_settings, 'submit_reported', lambda *args, **kwargs: dispatched.append(args)
    )
    redrawn = []
    # a stand-in by design: Kivy is stubbed in the test process; the subject is the handler
    monkeypatch.setattr(
        _app_ctx,
        'ctx',
        SimpleNamespace(
            session=session,
            settings=session.settings,
            scope=session.scope,
            update_settings=session.update_settings,
            initializing=False,
            camera_executor=None,
            stage=SimpleNamespace(full_redraw=lambda: redrawn.append('stage')),
        ),
    )
    yield SimpleNamespace(stored=stored, dispatched=dispatched, posts=centre_posts)
    session.remove_settings_listener(stored.append)


def _box(text):
    return SimpleNamespace(text=text, values=[])


def test_each_widget_a_redraw_sets_to_the_stored_value_writes_nothing(session, held):
    settings = session.settings
    panel = SimpleNamespace(
        ids={
            'image_mode_spinner': _box(
                microscope_settings.IMAGE_MODE_LABELS[settings['image_mode']]
            ),
            'binning_spinner': _box(settings['binning']['size']),
            'jpg_quality_value_label': _box(''),
        },
        _redraw_image_mode=lambda: None,
        _redraw_framing=lambda: None,
    )
    MicroscopeSettings.select_image_mode(panel)
    MicroscopeSettings.select_binning_size(panel)
    MicroscopeSettings.update_jpg_quality(panel, settings['jpg_quality'])
    ProtocolSettings.select_labware(
        SimpleNamespace(
            ids={'labware_spinner': _box(settings['protocol']['labware'])}, _protocol=None
        )
    )

    assert held.stored == []
    assert held.dispatched == []
    assert [p.title for p in held.posts] == []


class _CaptureSettings(MicroscopeSettings):
    """The real panel, holding only its capture-settings rows."""

    def __init__(self):
        # a stand-in by design: Kivy is stubbed in the test process; the subject is the handlers
        self.ids = {
            'live_image_output_format_spinner': _spinner('LIVE_IMAGE_OUTPUT_FORMAT'),
            'sequenced_image_output_format_spinner': _spinner('SEQUENCED_IMAGE_OUTPUT_FORMAT'),
            'jpg_quality_slider': SimpleNamespace(value=None),
            'jpg_quality_value_label': _box(''),
            'video_recording_format_spinner': _spinner('VIDEO_RECORDING_FORMAT'),
            'enable_scale_bar_btn': SimpleNamespace(state=''),
            'show_tooltips_btn': SimpleNamespace(state=''),
        }

    def _refresh_jpg_depth_hint(self):
        pass


def _spinner(log_name):
    return SimpleNamespace(text='', values=[], log_name=log_name)


def test_a_refused_capture_setting_pick_shows_the_stored_value_again(session, held):
    """Each capture-settings control a client's control session refuses goes back to the store."""
    settings = session.settings
    panel = _CaptureSettings()
    panel.show_capture_settings()
    shown = {
        name: (getattr(widget, 'state', None), getattr(widget, 'text', None))
        for name, widget in panel.ids.items()
    }
    shown_quality = panel.ids['jpg_quality_slider'].value
    ids = panel.ids

    ids['live_image_output_format_spinner'].text = next(
        label
        for fmt, label in OUTPUT_FORMAT_LABELS.items()
        if fmt in LIVE_OUTPUT_FORMATS and fmt != settings['image_output_format']['live']
    )
    panel.pick_control('live_image_output_format_spinner')
    ids['sequenced_image_output_format_spinner'].text = next(
        label
        for fmt, label in OUTPUT_FORMAT_LABELS.items()
        if fmt != settings['image_output_format']['sequenced']
    )
    panel.pick_control('sequenced_image_output_format_spinner')
    panel.update_jpg_quality(settings['jpg_quality'] - 5)
    ids['video_recording_format_spinner'].text = next(
        label
        for fmt, label in RECORDING_FORMAT_LABELS.items()
        if fmt != settings['video_recording_format']
    )
    panel.pick_control('video_recording_format_spinner')
    ids['enable_scale_bar_btn'].state = 'normal' if settings['scale_bar']['enabled'] else 'down'
    panel.update_scale_bar_state()

    assert held.stored == []
    assert len(held.posts) == 5, [p.title for p in held.posts]
    assert {
        name: (getattr(widget, 'state', None), getattr(widget, 'text', None))
        for name, widget in panel.ids.items()
    } == shown
    assert panel.ids['jpg_quality_slider'].value == shown_quality


class _Frame:
    """The UI thread's next frame, run when the test says: what was scheduled meanwhile."""

    def __init__(self):
        self.scheduled = []
        self.thread = threading.current_thread()

    def schedule(self, func, timeout):
        self.scheduled.append(func)

    def run_all(self):
        scheduled, self.scheduled = self.scheduled, []
        for func in scheduled:
            func(0)


def test_a_frames_changes_are_redrawn_once_each_on_the_ui_thread():
    """Every path routed, each redraw run once for the frame, whatever the burst."""
    ui = _Frame()
    drawn = []

    class _Layer:
        def __init__(self, layer):
            self.channel = layer

        def sync_widgets_from_settings(self):
            drawn.append(f'layer {self.channel}')

    # a stand-in by design: Kivy is stubbed in the test process; the subject is the routing
    ctx = SimpleNamespace(
        ready=True,
        settings={'live_view_fps': 12, 'show_tooltips': True},
        image_settings=SimpleNamespace(channel_control_lookup=lambda channel: _Layer(channel)),
        motion_settings=SimpleNamespace(
            ids={
                'microscope_settings_id': SimpleNamespace(
                    show_capture_settings=lambda: drawn.append('capture'),
                    advanced_settings_shown=lambda: None,
                ),
                'verticalcontrol_id': SimpleNamespace(
                    ids={'zstack_id': SimpleNamespace(show_settings=lambda: drawn.append('zstack'))}
                ),
            }
        ),
    )
    bridge = UIListenerBridge(scope=None, ctx=ctx, stage=None)
    ScopeSession.set_ui_dispatcher(ui_queue.UiDispatcher(schedule=ui.schedule, thread=ui.thread))
    try:
        bridge._on_settings_changed(SettingsChanged(('BF.gain_db', 'jpg_quality')))
        bridge._on_settings_changed(
            SettingsChanged(('BF.exposure_ms', 'zstack.range', 'scale_bar.enabled'))
        )
        assert drawn == []
        ui.run_all()
    finally:
        ScopeSession.set_ui_dispatcher(None)

    assert sorted(drawn) == ['capture', 'layer BF', 'zstack']


def test_a_redraw_leaves_a_slider_mid_drag_and_follows_one_at_rest():
    """A slider under the finger keeps the finger's value; one at rest takes the redraw.

    A box being typed in is CommitInput's to hold (tests/test_a_box_commits_an_edit.py).
    """
    from ui.ui_helpers import show_on_slider

    dragged = SimpleNamespace(value=10.0, user_interacting=True)
    at_rest = SimpleNamespace(value=10.0, user_interacting=False)
    for slider in (dragged, at_rest):
        show_on_slider(slider, 20.0)

    assert (dragged.value, at_rest.value) == (10.0, 20.0)
