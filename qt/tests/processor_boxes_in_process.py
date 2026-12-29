# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A plugin's post-processor drawn by the Qt window: a box in Post Processing, whose button runs it on a folder with the values typed.

Over a simulated session with three plugins loaded through its own
discovery: one describing a post-processor with a control of each kind, one
describing another under a built-in tool's title, and one registered as a
plain callable, which has no box. The panel decides nothing: a press hands
the values to ``start_processor``, whose refusal and stop are told by the
boundary, once.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_processor_boxes_')
testing.enter(_INSTALLATION)

import concurrent.futures  # noqa: E402
import threading  # noqa: E402
import types  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLineEdit,
    QPushButton,
)

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)
from qt.tests.progress_popup_watch import open_popup  # noqa: E402

_PLUGIN = 'qt_box_check'
_SAME_TITLE = 'qt_box_same_title'
_PLAIN = 'qt_box_plain'
_WAIT_S = 30


class _Process:
    """The post-processor: records the values it was handed and writes a file; held, it goes on until its stop is asked."""

    def __init__(self) -> None:
        self.seen: list[dict] = []
        self.hold = False
        self.wrote = threading.Event()

    def __call__(self, inputs):
        from lumascope import ProcessorResult

        self.seen.append(dict(inputs.values))
        (inputs.output_folder / 'made.txt').write_text('made', encoding='utf-8')
        self.wrote.set()
        pause = threading.Event()
        for _ in range(_WAIT_S * 100):
            if not self.hold or inputs.is_stopping:
                break
            pause.wait(0.01)
        return ProcessorResult(success=True, message='Made one file.')


_PROCESS = _Process()


def _modules() -> list[types.ModuleType]:
    from lumascope import (
        Check,
        Choice,
        NumberField,
        PluginSpec,
        PostProcessor,
        ProcessorResult,
        TextField,
    )

    registered = {
        _PLUGIN: PostProcessor(
            'Box Check',
            _PROCESS,
            (
                Choice('mode', 'Mode', ('fast', 'slow'), 'slow'),
                NumberField('floor', 'Floor', default=2.5),
                NumberField('most', 'Most', integer=True),
                TextField('note', 'Note'),
                Check('deep', 'Subfolders'),
            ),
            button='Check Folder...',
        ),
        _SAME_TITLE: PostProcessor('Stitch', _PROCESS),
        _PLAIN: lambda input_dir, manifest, output_dir: ProcessorResult(success=True),
    }
    modules = []
    for name, processor in registered.items():
        module = types.ModuleType(name)
        module.spec = PluginSpec(
            name=name, version='1.0.0', requires_lvp_version='>=4.0.0', description=name
        )
        module.register = lambda ctx, spec=module.spec, processor=processor: (
            ctx.plugins.post_processing.register(spec, processor)
        )
        module.unregister = lambda ctx: None
        modules.append(module)
    return modules


class _EntryPoint:
    def __init__(self, module) -> None:
        self.name = module.spec.name
        self._module = module

    def load(self):
        return self._module


@pytest.fixture(scope='module')
def started():
    from _lumascope.modules.plugins import PluginsToLoad

    with started_session(_INSTALLATION) as (app, session):
        # Built before the discovery is patched: the API's first import reads
        # the entry points too, which the patch would answer.
        entry_points = [_EntryPoint(module) for module in _modules()]
        with patch('importlib.metadata.entry_points', return_value=entry_points):
            session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)
        yield app, session


@pytest.fixture
def panel(started):
    from qt.panels.post_processing import PostProcessingPanel

    app, session = started
    _PROCESS.__init__()
    drawn = PostProcessingPanel(panel_context(session))
    window = box_window(drawn)
    yield drawn
    drawn.close_panel()
    drain_redraws(app)
    window.close()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    # A stand-in by design: the folder question is the platform's own dialog,
    # which no in-process check can answer.
    monkeypatch.setattr(
        QFileDialog, 'getExistingDirectory', staticmethod(lambda *a, **k: str(tmp_path))
    )
    return tmp_path


@pytest.fixture
def told():
    """What the boundary reports of the box's requests, as the window's popup bridge hears it."""
    from _lumascope.modules.notification_center import Severity, notifications

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)
    yield lambda: [
        (n.category, n.reason)
        for n in heard
        if n.category.startswith(f'UI:PLUGIN_PROCESSOR:{_PLUGIN}')
    ]
    notifications.remove_listener(heard.append)


def _fields(box) -> list[QLineEdit]:
    """The floor, the most and the note, in the order described."""
    return box.findChildren(QLineEdit)


def _press(box) -> None:
    box.findChild(QPushButton).click()


def _ended(app, session) -> None:
    pump_until(app, lambda: open_popup() is None and not session.post_processing.work())


def test_each_described_post_processor_has_a_box_after_the_tools(panel):
    """A title a built-in tool has too hides neither; a plain callable has no box."""
    assert list(panel.plugin_boxes) == [_PLUGIN, _SAME_TITLE]
    drawn = [panel.layout().itemAt(i).widget() for i in range(panel.layout().count())]
    titles = [box.title() for box in drawn if box is not None]
    assert titles[-3:] == ['Object Analysis', 'Box Check', 'Stitch']
    assert titles.count('Stitch') == 2


def test_a_press_runs_it_on_the_folder_with_the_values_as_they_stand(started, panel, folder, told):
    app, session = started
    box = panel.plugin_boxes[_PLUGIN]
    _press(box)
    _ended(app, session)

    floor, most, note = _fields(box)
    floor.setText('7.5')
    most.setText('3')
    note.setText('second')
    box.findChild(QComboBox).setCurrentText('fast')
    box.findChild(QCheckBox).click()
    _press(box)
    _ended(app, session)

    assert _PROCESS.seen == [
        {'mode': 'slow', 'floor': 2.5, 'most': None, 'note': '', 'deep': False},
        {'mode': 'fast', 'floor': 7.5, 'most': 3, 'note': 'second', 'deep': True},
    ]
    assert len(list(folder.rglob('made.txt'))) == 2
    assert told() == []


def test_an_emptied_box_that_needs_a_number_is_refused_and_nothing_is_made(
    started, panel, folder, told
):
    app, session = started
    box = panel.plugin_boxes[_PLUGIN]
    _fields(box)[0].clear()
    _press(box)
    pump_until(app, told)
    _ended(app, session)
    assert told() == [(f'UI:PLUGIN_PROCESSOR:{_PLUGIN}', 'not_a_number')]
    assert _PROCESS.seen == []
    assert list(folder.iterdir()) == []


def test_the_popups_stop_ends_it_told_once_as_stopped(started, panel, folder, told):
    app, session = started
    _PROCESS.hold = True
    _press(panel.plugin_boxes[_PLUGIN])
    pump_until(app, _PROCESS.wrote.is_set)
    open_popup().findChild(QPushButton).click()
    _ended(app, session)
    assert told() == [(f'UI:PLUGIN_PROCESSOR:{_PLUGIN}', 'stopped')]
    assert len(list(folder.rglob('made.txt'))) == 1


def test_the_boxes_are_grayed_while_a_recording_holds_the_controls(started, panel):
    app, session = started
    boxes = list(panel.plugin_boxes.values())
    pump_until(app, lambda: all(box.isEnabled() for box in boxes))
    # The start and the stop wait on the encoder and the disk, off the UI
    # thread as the Record button sends them.
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        pool.submit(session.manual_recording.start).result(timeout=_WAIT_S)
        try:
            pump_until(app, lambda: not any(box.isEnabled() for box in boxes))
        finally:
            pool.submit(session.manual_recording.stop).result(timeout=60)
    pump_until(app, lambda: all(box.isEnabled() for box in boxes), 60)
