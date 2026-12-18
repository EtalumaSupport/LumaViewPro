# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The camera row's STOP is Kivy's stop sign: a red octagon, flat side up, a white edge inside it.

Pins ``qt.panels.capture.StopSign``'s drawing against Kivy's
(``ui/lumaviewpro.kv``, the STOP's ``canvas.before``): an 8-sided fill
over its 40 px square with its vertices on the inscribed circle from 22.5
degrees, so its flat top is 1.5 px below the square's top and its
diagonal sides 18.5 px from the centre, where a circle reaches 20; the
fill is Kivy's red, its darker red while pressed, its grey while there is
nothing to stop; a white octagon 2 px inside it. Read from the drawn
pixels where an octagon and a circle differ. No session: the offscreen
platform draws the button.
"""

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from qt.panels.capture import StopSign

LIT = QColor('#d91a1a')
PRESSED = QColor('#990d0d')
GREY = QColor('#737373')
WHITE = QColor('#ffffff')

# Outside the octagon, inside a circle over the same square: the top
# centre, and a point on the 45-degree line 19.1 px from the centre.
OUTSIDE_THE_SIGN = ((20, 0), (33, 6))
CORNERS = ((0, 0), (39, 0), (0, 39), (39, 39))
# Inside the white edge, clear of the text: above it and below it.
INSIDE = ((20, 8), (20, 32))
# The white edge's flat top: 16.6 px above the centre.
ON_THE_EDGE = ((20, 3),)


@pytest.fixture
def app():
    return QApplication.instance() or QApplication(['test', '-platform', 'offscreen'])


def _is(found: QColor, expected: QColor) -> bool:
    return found.alpha() > 230 and all(
        abs(a - b) <= 16 for a, b in zip(found.getRgb()[:3], expected.getRgb()[:3], strict=True)
    )


def _misdrawn(stop, fill: QColor) -> list[str]:
    image = stop.grab().toImage()
    found = []
    for x, y in OUTSIDE_THE_SIGN + CORNERS:
        if _is(image.pixelColor(x, y), fill):
            found.append(f'({x}, {y}) is the fill, outside the octagon')
    for x, y in INSIDE:
        if not _is(image.pixelColor(x, y), fill):
            found.append(f'({x}, {y}) is {image.pixelColor(x, y).name()}, not {fill.name()}')
    for x, y in ON_THE_EDGE:
        if not _is(image.pixelColor(x, y), WHITE):
            found.append(f'({x}, {y}) is {image.pixelColor(x, y).name()}, not the white edge')
    return found


def test_stop_is_an_octagon_in_each_state(app):
    stop = StopSign()
    misdrawn = {}
    misdrawn['lit'] = _misdrawn(stop, LIT)
    stop.setDown(True)
    misdrawn['pressed'] = _misdrawn(stop, PRESSED)
    stop.setDown(False)
    stop.setEnabled(False)
    misdrawn['grey'] = _misdrawn(stop, GREY)
    assert misdrawn == {'lit': [], 'pressed': [], 'grey': []}
