"""Regression for #684: the JPG-quality control in Microscope Settings.

Two reported defects:

  1. The quality slider rendered larger than every other slider in the app
     because it omitted the standard cursor / track styling that the sibling
     ModSlider controls all carry. The fix gives it the same cursor_image +
     value_track_width + value_track so it matches.
  2. The quality row was always present (merely disabled) when the live format
     was not JPG, wasting space in an already-crowded panel. The fix collapses
     the row's height and hides it unless a stored format, live or run, is
     JPG.

Both fixes live in lumaviewpro.kv as declarative bindings: the row binds to
the panel's ``jpg_quality_shown``, which the panel sets from the stored formats
(pinned in tests/test_microscope_settings.py), never to a selector's shown
text, and no Python writes the row's own properties. Kivy is not importable in the test
env (the widget tree cannot be rendered here), so this pins the fix with a
source-text structural lock -- the same approach the repo uses for kv-only
changes. If a future edit drops a binding or re-introduces the imperative
toggle, these assertions fail.
"""

import pathlib

# pin-justified: kv is declarative source with no headless seam; the kv
# text is the contract.
_UI = pathlib.Path(__file__).resolve().parents[1] / 'ui'
_KV = (_UI / 'lumaviewpro.kv').read_text()
_MS = (_UI / 'microscope_settings.py').read_text()


def _jpg_row_block() -> str:
    start = _KV.index('id: jpg_quality_row')
    # The row block spans its own properties plus the slider and value label;
    # a generous window covers all three without reaching the next sibling.
    return _KV[start : start + 1400]


def test_row_visibility_binds_to_the_stored_formats():
    block = _jpg_row_block()
    # Part 2: height, opacity and disabled follow the panel's read of the
    # stored formats; a selector's shown text is not the store.
    assert "height: '30dp' if root.jpg_quality_shown else 0" in block
    assert 'opacity: 1 if root.jpg_quality_shown else 0' in block
    assert 'disabled: not root.jpg_quality_shown' in block
    assert '_output_format_spinner.text' not in block


def test_slider_matches_sibling_styling():
    block = _jpg_row_block()
    # Part 1: the styling that makes it match every other ModSlider.
    assert 'cursor_image:' in block
    assert 'value_track_width:' in block
    assert 'value_track:' in block


def test_no_python_toggles_the_row_imperatively():
    # Single source: the kv owns the row's visibility and disabled state; the
    # panel must not also write them (a second, conflicting source).
    assert "ids['jpg_quality_row']" not in _MS
    assert "ids['jpg_quality_slider'].disabled" not in _MS


def test_the_quality_slider_spans_the_values_the_store_accepts():
    """Every position of the slider is a quality the store accepts, and every
    quality it accepts has a position: the range is JPG_QUALITY_RANGE, in
    whole-number steps, so the left end is never a refused value."""
    block = _jpg_row_block()
    slider = block[block.index('id: jpg_quality_slider') :]
    assert '#:import JPG_QUALITY_RANGE _lumascope.modules.settings_paths.JPG_QUALITY_RANGE' in _KV
    assert 'min: JPG_QUALITY_RANGE[0]' in slider
    assert 'max: JPG_QUALITY_RANGE[1]' in slider
    assert 'step: 1\n' in slider
