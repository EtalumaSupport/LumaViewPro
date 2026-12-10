"""The direction of a mouse-wheel tick, the one reading every wheel-driven control shares."""

from kivy.core.window import Window

# Kivy names its wheel tokens for the document, not the finger: 'scrolldown'
# is the roll that drags a document's content toward its top (Kivy's own
# ScrollView refuses 'scrolldown' once scroll_y >= 1); which way the finger
# goes for it is the OS's scroll-direction setting, as in every other app.
# That roll raises a value, moves the objective up and zooms in.
_ROLLED = {'scrolldown': 1, 'scrollup': -1}

# macOS turns a wheel's roll sideways while Shift is held, so the same roll
# arrives as 'scrollright' (SDL negates Cocoa's deltaX; Kivy names a
# negative x 'right'). Counted only under Shift: a trackpad scroll that
# drifts sideways also arrives as left or right, and read without Shift it
# would move a control by the drift, not the scroll.
_ROLLED_UNDER_SHIFT = {'scrollright': 1, 'scrollleft': -1}


def shift_held() -> bool:
    """Whether a Shift key is down, read from the window's live modifier state."""
    return bool({'shift', 'rshift'} & set(Window.modifiers))


def wheel_direction(touch) -> int | None:
    """+1 for the roll that raises a value (Kivy's 'scrolldown'), -1 for the other, None for any other touch."""
    if 'button' not in touch.profile:
        return None
    if touch.button in _ROLLED:
        return _ROLLED[touch.button]
    if touch.button in _ROLLED_UNDER_SHIFT and shift_held():
        return _ROLLED_UNDER_SHIFT[touch.button]
    return None
