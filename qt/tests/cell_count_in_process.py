# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Object Analysis reads and counts its preview off the window's thread, and its buttons come back at every end.

Pins ``qt.panels.post_processing_cell_count.CellCountPanel`` over a
simulated session and the real count: a press returns while the count it
asked for is still going, the worker pool a run's Stop is sent through is
free meanwhile, and the three buttons that ask for a count are gray until
it ends, by an answer or by a refusal.

The module enters an installation at import, so it runs in a pytest process
of its own, started by ``test_in_process_checks``.
"""

import qt.testing as testing  # before the API's first import, so its logs go to the installation

_INSTALLATION = testing.make_installation(prefix='lvp_qt_cell_count_')
testing.enter(_INSTALLATION)

import dataclasses  # noqa: E402
import threading  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from qt.tests.in_process import (  # noqa: E402
    box_window,
    drain_redraws,
    panel_context,
    pump_until,
    started_session,
)

_ASKING = ('Load Image', 'Apply Method to Preview', 'Load Method')


@pytest.fixture(scope='module')
def session():
    with started_session(_INSTALLATION) as started:
        yield started


@pytest.fixture
def image_file(tmp_path):
    """An 8-bit image of two dark objects on a bright field, stating no channel and no scale."""
    field = np.full((96, 128), 230, dtype=np.uint8)
    cv2.circle(field, (32, 48), 12, 20, -1)
    cv2.circle(field, (90, 48), 16, 20, -1)
    path = tmp_path / 'objects.tif'
    assert cv2.imwrite(str(path), field)
    return path


@pytest.fixture
def panel(session):
    app, session = session
    from qt.panels.post_processing_cell_count import CellCountPanel

    made = CellCountPanel(panel_context(session))
    box_window(made)
    yield made
    made.close_panel()
    drain_redraws(app)


def _asking_buttons(panel) -> list:
    """The three buttons that ask for a count, found by their words before any press."""
    from PySide6.QtWidgets import QPushButton

    by_words = {b.text(): b for b in panel.findChildren(QPushButton)}
    return [by_words[words] for words in _ASKING]


class _HeldCount:
    """The count's search for outlines, which every count makes, held at its start until ``let_go``, so a check acts while a count is going."""

    def __init__(self, real) -> None:
        self._real = real
        self.reached = threading.Event()
        self.let_go = threading.Event()
        self.ended = threading.Event()

    def __call__(self, *args, **kwargs):
        self.reached.set()
        # Bounded, so a press that runs the count on the window's thread fails the check and does not hang it.
        self.let_go.wait(15)
        try:
            return self._real(*args, **kwargs)
        finally:
            self.ended.set()


def test_a_press_returns_while_its_count_is_going(session, panel, image_file, monkeypatch):
    app, session = session
    from _lumascope.modules import gui_request
    from qt.fitted_image import qimage_of

    post = session.post_processing
    source = post.read_cell_count_image(image_file)
    plain = qimage_of(source.pixels)
    outlined = qimage_of(post.preview_cell_count(source, panel.method).image)
    assert outlined != plain
    buttons = _asking_buttons(panel)
    apply = buttons[1]
    app.processEvents()
    width = apply.width()
    real = cv2.findContours

    def press_and_look(press, shown_meanwhile) -> None:
        held = _HeldCount(real)
        monkeypatch.setattr(cv2, 'findContours', held)
        try:
            press()
            pump_until(app, held.reached.is_set)
            assert not held.ended.is_set(), 'the press held the window until its count ended'
            assert not any(b.isEnabled() for b in buttons)
            assert apply.text() == 'Counting...'
            app.processEvents()
            assert apply.width() == width
            assert panel.preview.image == shown_meanwhile
            # The way a run's Stop goes.
            sent = threading.Event()
            gui_request.submit_reported(
                sent.set, None, 'A_STOPS_WAY', lane=session.executor_bundle.worker_pool
            )
            assert sent.wait(5), 'the count held the worker pool'
            assert not held.ended.is_set()
        finally:
            held.let_go.set()
        pump_until(app, lambda: all(b.isEnabled() for b in buttons))
        assert apply.text() == 'Apply Method to Preview'
        assert panel.preview.image == outlined

    # The image is shown as it is read, before it is counted.
    press_and_look(lambda: panel.load_image(image_file), plain)
    press_and_look(apply.click, outlined)


def test_a_refused_count_gives_the_buttons_back(session, panel, image_file, tmp_path):
    """An area filter on an image that states no scale: the image is shown, the refusal told once."""
    app, session = session
    from _lumascope.modules.cell_count_method import FilterBounds
    from _lumascope.modules.notification_center import Severity, notifications
    from qt.fitted_image import qimage_of

    post = session.post_processing
    method = post.default_cell_count_method
    bounded = dataclasses.replace(
        method,
        filters=dataclasses.replace(method.filters, area_um2=FilterBounds(min=5, max=None)),
    )
    method_file = tmp_path / 'bounded.json'
    post.save_cell_count_method(bounded, method_file)
    buttons = _asking_buttons(panel)

    def back() -> bool:
        return all(b.isEnabled() for b in buttons)

    panel.load_method(method_file)
    pump_until(app, lambda: back() and panel.method == bounded)

    heard = []
    notifications.add_listener(heard.append, min_severity=Severity.DEBUG)
    try:
        panel.load_image(image_file)
        pump_until(app, lambda: heard and back())
        drain_redraws(app)
    finally:
        notifications.remove_listener(heard.append)
    assert [n.reason for n in heard] == ['no_scale']
    assert panel.preview.image == qimage_of(post.read_cell_count_image(image_file).pixels)
