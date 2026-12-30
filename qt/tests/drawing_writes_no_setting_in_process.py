# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Drawing the window's controls writes no setting: a person's settings change only when the person changes them.

A person who looks at each channel, runs a protocol whose steps differ from
the live settings, or opens the panels with stored choices other than each
list's first, finds every stored setting as it was. The stored numbers are
ones no slider position stands for, so a control that wrote back what it
draws would change them.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_drawing_')
testing.enter(_INSTALLATION)

import threading  # noqa: E402

import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)


def _off_the_sliders(place: int) -> dict[str, float]:
    """What the channel at ``place`` stores: each off its slider's step, and each other than the next channel's."""
    return {
        'illumination_ma': 17.25 + place,
        'gain_db': 3.137 + place,
        'exposure_ms': 4.5678 + place,
        'video_duration_s': 12.34 + place,
    }


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def off_the_sliders(session):
    """Every channel of the scope storing numbers its sliders cannot stand at; the channels."""
    _app, session = session
    channels = [record.key_name for record in session.scope.channel_identity.channels]
    for place, channel in enumerate(channels):
        session.set_channel_settings(channel, **_off_the_sliders(place))
    return channels


def _settle(app, session) -> None:
    """Return once every write a redraw could have asked for has been answered and drawn."""
    from _lumascope.modules import gui_request

    drain_redraws(app)
    for lane in (session.executor_bundle.worker_pool, session.camera_executor, session.io_executor):
        answered = threading.Event()
        gui_request.submit_reported(lambda: None, answered.set, 'A_SETTLE', lane=lane)
        pump_until(app, answered.is_set)
    drain_redraws(app)


def _changed(before: dict, after: dict, path: str = '') -> dict:
    """Each stored setting that differs, by its path: what it was and what it is."""
    changed = {}
    for key in before.keys() | after.keys():
        was, now, name = before.get(key), after.get(key), f'{path}{key}'
        if isinstance(was, dict) and isinstance(now, dict):
            changed |= _changed(was, now, f'{name}.')
        elif was != now:
            changed[name] = (was, now)
    return changed


def _named(panel, name: str):
    """The panel's one control of that name (``qt.control_names``)."""
    from PySide6.QtWidgets import QWidget

    (control,) = [w for w in panel.findChildren(QWidget) if w.accessibleIdentifier() == name]
    return control


def test_showing_each_channel_writes_no_setting(session, off_the_sliders):
    app, session = session
    from qt.panels.illumination import IlluminationPanel

    on_auto_gain = next(c for c in off_the_sliders if c != session.shown_channel.channel)
    session.set_channel_settings(on_auto_gain, auto_gain=True)
    before = session.settings_snapshot
    panel = IlluminationPanel(panel_context(session))
    try:
        _settle(app, session)
        first = session.shown_channel.channel
        for channel in [c for c in off_the_sliders if c != first] + [first]:
            bar = _named(panel, f'CHANNEL_{channel}')
            bar.click()
            pump_until(app, lambda c=channel: session.shown_channel.channel == c)
            _settle(app, session)
            assert bar.isChecked(), f'the panel did not open {channel}'
            stored = session.channel_settings(channel).video_duration_s
            assert _named(panel, 'VIDEO_DURATION').text() == f'{stored:.1f}'
            assert _named(panel, 'AUTO_GAIN').isChecked() == (channel == on_auto_gain)

        assert _changed(before, session.settings_snapshot) == {}
    finally:
        session.set_channel_settings(on_auto_gain, auto_gain=False)
        panel.close_panel()
        drain_redraws(app)


def test_a_run_drawing_its_steps_writes_no_setting(session, off_the_sliders):
    """Each step holds other values than its channel stores, and each is drawn before the run goes on.

    A camera or LED value written while a run holds the scope is refused and
    told, so a drawing that asked for one would show the person a refusal
    they did not cause: nothing is told either.
    """
    app, session = session
    from _lumascope.modules.acquire_mode import AcquireMode
    from qt.panels.illumination import IlluminationPanel
    from qt.panels.protocol import ProtocolPanel

    shown_first = session.shown_channel.channel
    stepped = [c for c in off_the_sliders if c != shown_first][:2]
    for channel in stepped:
        session.set_channel_settings(
            channel, acquire=AcquireMode.IMAGE, illumination_ma=40, gain_db=6, exposure_ms=9
        )
    session.add_step(session.shown_protocol)
    assert [step.channel for step in session.shown_protocol.step_records] == stepped
    for channel in stepped:
        place = off_the_sliders.index(channel)
        session.set_channel_settings(channel, acquire=None, **_off_the_sliders(place))

    channels = IlluminationPanel(panel_context(session))
    protocol = ProtocolPanel(panel_context(session))
    bars = {channel: _named(channels, f'CHANNEL_{channel}') for channel in off_the_sliders}
    drawn = {channel: threading.Event() for channel in off_the_sliders}
    waited: list[tuple[str, bool]] = []
    told: list = []

    def hold_until_drawn(shown) -> None:
        # Told on the run's thread, after the panel's own listener: the run waits here for the panel.
        waited.append((shown.channel, drawn[shown.channel].wait(20)))

    def look() -> None:
        for channel, bar in bars.items():
            if bar.isChecked():
                drawn[channel].set()

    try:
        _settle(app, session)
        before = session.settings_snapshot
        session.add_shown_channel_listener(hold_until_drawn)
        session.add_outcome_listener(told.append)

        _named(protocol.runs, 'RUN_SCAN').click()

        def ended() -> bool:
            look()
            run = protocol.runs.run('scan')
            return run is not None and run.done()

        pump_until(app, ended, 60)
        _settle(app, session)

        assert str(protocol.runs.run('scan').result().status) == 'completed'
        assert [(c, True) for c in stepped] == waited[:2], waited
        assert _changed(before, session.settings_snapshot) == {}
        assert [n.detail for n in told if n.shown] == []
    finally:
        session.remove_outcome_listener(told.append)
        session.remove_shown_channel_listener(hold_until_drawn)
        channels.close_panel()
        protocol.close_panel()
        drain_redraws(app)


def test_filling_the_pickers_writes_no_setting(session):
    """Each stored choice is its picker's last, so a pick made by the filling, at the first, would change it.

    Every write is heard, not only what is stored at the end: a filling that
    wrote its first choice and then the stored one would put the camera, the
    plate and the file through a choice nobody made.
    """
    app, session = session
    from PySide6.QtWidgets import QComboBox

    from _lumascope.modules.binning import binning_size_str_to_int
    from _lumascope.modules.image_mode import available_modes
    from qt.panels.motion_zstack import ZStack
    from qt.panels.protocol import ProtocolPanel
    from qt.panels.settings import MicroscopeSettingsPanel

    for path in (
        'image_output_format.live',
        'image_output_format.run',
        'video_recording_format',
        'tiling_overlap_pct',
        'zstack.position',
    ):
        session.set_setting(path, list(session.setting_range(path).choices)[-1])
    session.select_labware(session.scope.all_labware[-1].id)
    camera = session.scope.camera
    camera.set_binning(session.scope.capabilities.camera_binning_sizes[-1])
    camera.set_image_mode(available_modes()[-1])
    _settle(app, session)
    before = session.settings_snapshot
    written: list[str] = []

    def hear(changed) -> None:
        written.extend(changed.paths)

    session.add_settings_listener(hear)
    assert binning_size_str_to_int(before['binning']['size']) > 1

    window = box_window()
    context = panel_context(session)
    microscope = MicroscopeSettingsPanel(context)
    protocol = ProtocolPanel(context)
    zstack = ZStack(context)
    for panel in (microscope, protocol, zstack):
        panel.setParent(window)
    try:
        microscope.redraw()
        zstack.redraw()
        microscope.open_advanced_settings()
        _settle(app, session)

        pickers = {
            name: _named(window, name)
            for name in (
                'LIVE_IMAGE_OUTPUT_FORMAT',
                'SEQUENCED_IMAGE_OUTPUT_FORMAT',
                'VIDEO_RECORDING_FORMAT',
                'BINNING',
                'IMAGE_MODE',
                'TILING_OVERLAP',
                'LABWARE',
                'ZSTACK_REFERENCE_POSITION',
            )
        }
        assert all(isinstance(picker, QComboBox) for picker in pickers.values())
        shown = {name: (p.currentIndex(), p.count() - 1) for name, p in pickers.items()}
        assert written == []
        assert _changed(before, session.settings_snapshot) == {}
        assert all(index == last > 0 for index, last in shown.values()), shown
    finally:
        session.remove_settings_listener(hear)
        microscope.close_panel()
        protocol.close_panel()
        zstack.close_section()
        drain_redraws(app)
