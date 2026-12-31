# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every control of the window has a name, and no two share one (``qt.control_names``).

The window is the real one (``qt.main_window.MainWindow``), fitted over a
simulated session and shown as it is while the scope comes up, its image not
drawn, so it needs no OpenGL. It is read with and without a turret, on the
LS720, whose XY stage its owner calibrates, in engineering mode, with a plugin that describes a
panel and a post-processor sharing a key, and with each part built on
demand opened: Advanced Settings, Object Analysis, Object Plotting, the
objective question.

What is read is every widget a person presses, types in or picks from. Qt's
own parts are left out by where they sit (inside a control) or by the names
Qt gives them, never by class, since some are of the same class as controls
of the window's own; a section's header, which Qt names and a person
presses, is read. A box's and a notice's buttons are pressed by their words.

The module enters an installation at import, so it runs in a pytest
process of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_control_names_')
testing.enter(_INSTALLATION)

import collections  # noqa: E402
import json  # noqa: E402
import types  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QApplication,
    QComboBox,
    QDialogButtonBox,
    QLineEdit,
    QWidget,
)

from qt.notice_strip import NoticeLine  # noqa: E402
from qt.range_slider import RangeSlider  # noqa: E402
from qt.tests.in_process import drain_redraws, pump_until  # noqa: E402

_PLUGIN = 'qt_names_check'
_CONTROLS = (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QComboBox,
    QLineEdit,
    RangeSlider,
)
_SECTION_HEADER = 'qt_toolbox_toolboxbutton'
_SCROLL_BAR_HOLDERS = ('qt_scrollarea_hcontainer', 'qt_scrollarea_vcontainer')


@pytest.fixture(scope='module', autouse=True)
def _folder_removed():
    yield
    _INSTALLATION.remove()


def _set_model(model: str) -> None:
    """Make the installation's scope ``model``, as a fresh installation of it is."""
    fresh = testing.make_installation(microscope=model)
    try:
        settings = json.loads((fresh.root / 'data' / 'settings.json').read_text())
    finally:
        fresh.remove()
    settings['live_folder'] = str(_INSTALLATION.live_folder)
    data = _INSTALLATION.root / 'data'
    (data / 'settings.json').write_text(json.dumps(settings, indent=2))
    (data / 'current.json').unlink(missing_ok=True)


def _load_plugin(session) -> None:
    """A plugin loaded through the session's own discovery: a panel and a post-processor, one key in both."""
    from lumascope import Check, Choice, Folded, NumberField, Panel, PostProcessor, RunButton, Tab
    from _lumascope.modules.plugins import PluginSpec, PluginsToLoad

    module = types.ModuleType(_PLUGIN)
    module.spec = PluginSpec(
        name=_PLUGIN, version='1.0.0', requires_lvp_version='>=4.0.0', description=_PLUGIN
    )
    controls = (
        Choice('mode', 'Mode', ('fast', 'slow'), 'slow'),
        Folded('More', (NumberField('gap', 'Gap'), Check('dark', 'Dark'))),
        RunButton('go', 'Go', lambda inputs: None),
    )
    panel = Panel('Names Check', (Tab('Main', controls),))
    processor = PostProcessor(
        'Names Check', lambda inputs: None, (Choice('mode', 'Mode', ('fast', 'slow'), 'slow'),)
    )

    def register(ctx) -> None:
        ctx.plugins.panels.register(module.spec, panel)
        ctx.plugins.post_processing.register(module.spec, processor)

    module.register = register
    module.unregister = lambda ctx: None
    entry = types.SimpleNamespace(name=_PLUGIN, load=lambda: module)
    with patch('importlib.metadata.entry_points', return_value=[entry]):
        session._load_plugins(PluginsToLoad.ALL_BUT_ENGINEERING)


def _is_qts_own_part(control: QWidget) -> bool:
    if control.objectName() == _SECTION_HEADER:
        return False
    if control.objectName().startswith('qt_'):
        return True
    above = control.parentWidget()
    if above is not None and above.objectName() in _SCROLL_BAR_HOLDERS:
        return True
    while above is not None:
        if isinstance(above, _CONTROLS):
            return True
        above = above.parentWidget()
    return False


def _pressed_by_its_words(control: QWidget) -> bool:
    from qt import modality

    parent = control.parentWidget()
    if isinstance(parent, NoticeLine):
        return True
    box = modality.held_by()
    return isinstance(parent, QDialogButtonBox) and box is not None and box.isAncestorOf(control)


def _read(window, session, app) -> tuple[list[str], list[str]]:
    """The names every widget under ``window`` carries, and the controls that carry none, each part built on demand open."""
    names: dict[int, str] = {}
    unnamed: dict[int, str] = {}
    kept = []

    def read() -> None:
        for widget in window.findChildren(QWidget):
            # Kept, so no widget's id is another's once a box has gone.
            kept.append(widget)
            name = widget.accessibleIdentifier()
            if name:
                names[id(widget)] = name
            elif (
                isinstance(widget, _CONTROLS)
                and not _is_qts_own_part(widget)
                and not _pressed_by_its_words(widget)
            ):
                words = widget.text() if isinstance(widget, (QAbstractButton, QLineEdit)) else ''
                unnamed[id(widget)] = (
                    f'{type(widget).__name__} {words!r} in {type(widget.parentWidget()).__name__}'
                )

    from qt import modality

    panels = {panel.title: panel for panel in window.panels}
    settings, processing = panels['Microscope Settings'], panels['Post Processing']
    settings.open_advanced_settings()
    read()
    settings._advanced.close()
    for opened in (processing.open_cell_count, processing.open_graphing):
        dialog = opened()
        read()
        dialog.close()
    window.objective.ask_to_assign()
    pump_until(app, lambda: modality.held_by() is not None)
    read()
    modality.held_by().reject()
    return list(names.values()), list(unnamed.values())


# parametrize-justified: each model is a session and a window of its own.
@pytest.mark.parametrize('model', ['LS850', 'LS850T', 'LS720'])
def test_every_control_has_a_name_and_no_two_share_one(model):
    from _lumascope.modules.scope_session import ScopeSession
    from _lumascope.rest.served import ServedBeside

    from qt.dispatch import install_ui_dispatcher
    from qt.main_window import MainWindow

    app = QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])
    _set_model(model)
    with testing.isolated_session(_INSTALLATION) as session:
        assert session.scope.capabilities.has_turret == (model == 'LS850T')
        _load_plugin(session)
        install_ui_dispatcher()
        window = MainWindow('names', lambda: None)
        window.show()
        try:
            with patch.object(type(session), 'engineering_mode', True):
                for _piece in window.fit(session, ServedBeside(lambda session: None)):
                    pass
                names, unnamed = _read(window, session, app)
        finally:
            window.release()
            window.allow_close()
            window.close()
            drain_redraws(app)
            ScopeSession.set_ui_dispatcher(None)
    assert not unnamed, '\n'.join(unnamed)
    assert [name for name, count in collections.Counter(names).items() if count > 1] == []
    # The XY calibration's steps and its two buttons are the LS720's alone.
    calibration = {'CALIBRATE_XY', 'CLEAR_XY_CALIBRATION', 'CALIBRATE_XY_STEPS'}
    assert calibration & set(names) == (calibration if model == 'LS720' else set())
    # What the reading would miss without a word: a part it did not open.
    opened = {
        'ADVANCED_SETTINGS',
        'CELL_COUNT_CONTROLS',
        'TRENDLINE',
        'OBJECTIVE_CHOICE',
        'PROTOCOL_DISABLE_IMAGE_SAVING',
        f'{_PLUGIN}.mode',
        f'{_PLUGIN}.PROCESSOR.mode',
    }
    assert opened <= set(names)
