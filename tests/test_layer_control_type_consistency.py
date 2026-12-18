# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A stim slider's write stores the same type as its text field's: an int.

Bug
---
`stim_pulse_count_slider` / `stim_pulse_width_slider` previously wrote Kivy's
raw `float` slider value to settings[layer]['stim_config'][...]. The
corresponding text handlers (`stim_pulse_count_text`, `stim_pulse_width_text`)
cast via `_validate_and_apply_text_input(..., cast=int)`.

Dragging slider stored `float`; clicking out of text stored `int`. Firmware
STIM expects integers for both fields (pulse_count is a discrete count,
pulse_width is integer milliseconds per V31_COMMAND_REFERENCE + FW4.0
stim_pulse_train), so the paths diverged silently.

Test approach
-------------
Kivy's BoxLayout is MagicMock'd in the test env, which means
`class ChannelControl(BoxLayout)` produces a MagicMock at class-body time and
its real method bodies are unreachable via attribute lookup. To test the
actual method bodies we parse `ui/channel_control.py` with `ast`, extract the
two handler FunctionDef nodes, and exec them into a clean namespace with the
globals the methods need (numpy, logger, gui_logger, _app_ctx stub). The
resulting plain functions can then be called against a SimpleNamespace "self".

Covers both slider handlers and the cross-path invariant:
    for any mix of slider + text writes, settings stays `int`.
"""

from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.settings_fixtures import (
    channel_settings_writer,
    channel_stimulation_writer,
    settings_writer,
)
from tests.stock_channels import LED0


REPO = pathlib.Path(__file__).parent.parent
LAYER_CONTROL_SRC = REPO / 'ui' / 'channel_control.py'


# ---------------------------------------------------------------------------
# Extract bare functions from the ChannelControl class source
# ---------------------------------------------------------------------------


def _extract_method_source(source: str, class_name: str, method_name: str) -> str:
    """Return the source text of a method body as a top-level function."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and child.name == method_name:
                    return ast.unparse(child)
    raise AssertionError(f'{class_name}.{method_name} not found in source')


def _compile_handler(method_name: str, extra_globals: dict):
    """Compile a ChannelControl method into a standalone callable.

    The method's body is unparsed (no decorator, no class indentation) and
    exec'd into a namespace holding the module-scope names it uses: numpy,
    logger, gui_logger, and _app_ctx.
    """
    src = LAYER_CONTROL_SRC.read_text()
    fn_src = _extract_method_source(src, 'ChannelControl', method_name)
    ns = {
        'np': np,
        **extra_globals,
    }
    exec(compile(fn_src, f'<channel_control::{method_name}>', 'exec'), ns)
    return ns[method_name]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _make_slider_mock(value: float, minv: float = 0.0, maxv: float = 1000.0) -> MagicMock:
    m = MagicMock()
    m.value = value
    m.min = minv
    m.max = maxv
    m.disabled = False
    return m


def _make_text_mock(text: str) -> MagicMock:
    m = MagicMock()
    m.text = text
    return m


def _make_fake_self(layer: str) -> SimpleNamespace:
    fake = SimpleNamespace()
    fake.channel = layer
    fake._initializing = False
    fake.ids = {}
    fake.apply_settings = MagicMock()
    fake.apply_gain_slider = MagicMock()
    fake.apply_exp_slider = MagicMock()
    fake.apply_ill_slider = MagicMock()
    return fake


# ---------------------------------------------------------------------------
# Compiled handlers (fixture-scoped so parse happens once)
# ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def handler_globals():
    """Globals the extracted handlers need at call time."""
    app_ctx_stub = SimpleNamespace(ctx=SimpleNamespace(settings={}))
    return {
        'logger': MagicMock(),
        'gui_logger': MagicMock(),
        '_app_ctx': app_ctx_stub,
    }


@pytest.fixture
def settings(handler_globals):
    """Reset the shared settings dict each test, via the stub app_ctx."""
    s = {
        LED0: {
            'stim_config': {
                'pulse_count': 5,
                'pulse_width': 10,
                'frequency': 1.0,
            },
        },
    }
    handler_globals['_app_ctx'].ctx.settings = s
    handler_globals['_app_ctx'].ctx.set_setting = settings_writer(s)
    handler_globals['_app_ctx'].ctx.session = SimpleNamespace(
        set_channel_settings=channel_settings_writer(s),
        set_channel_stimulation=channel_stimulation_writer(s),
    )
    return s


@pytest.fixture(scope='module')
def pulse_count_handler(handler_globals):
    return _compile_handler('stim_pulse_count_slider', handler_globals)


@pytest.fixture(scope='module')
def pulse_width_handler(handler_globals):
    return _compile_handler('stim_pulse_width_slider', handler_globals)


# ---------------------------------------------------------------------------
# pulse_count -- slider path
# ---------------------------------------------------------------------------


class TestPulseCountSliderWritesInt:
    """Slider path must cast to int, matching the text path's cast=int."""

    # Within the writer's 1..300: a slider never delivers a value past its own range.
    @pytest.mark.parametrize('slider_val', [7.5, 10.3, 1.9, 42.0, 299.999])
    def test_slider_stores_int_type(self, settings, pulse_count_handler, slider_val):
        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_count_slider'] = _make_slider_mock(slider_val)

        pulse_count_handler(fake)

        stored = settings[LED0]['stim_pulse_count']
        assert type(stored) is int, (
            f'slider wrote {type(stored).__name__} ({stored!r}); '
            f'expected int. Float would desync from text-path cast=int.'
        )
        assert stored == int(slider_val)


class TestPulseWidthSliderWritesInt:
    # Within the writer's 5..25 ms: a slider never delivers a value past its own range.
    @pytest.mark.parametrize('slider_val', [7.5, 10.3, 5.9, 12.0, 24.999])
    def test_slider_stores_int_type(self, settings, pulse_width_handler, slider_val):
        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_width_slider'] = _make_slider_mock(slider_val)

        pulse_width_handler(fake)

        stored = settings[LED0]['stim_pulse_width_ms']
        assert type(stored) is int
        assert stored == int(slider_val)


# ---------------------------------------------------------------------------
# Cross-path consistency: slider then text (and vice versa) must leave int
# ---------------------------------------------------------------------------


class TestCrossPathConsistency:
    """After any mix of slider and text updates, settings value stays int.

    The text path goes through `_validate_and_apply_text_input` which already
    has `cast=int` wiring (see channel_control.py lines 119+127). Stubbing it
    here would only re-test our stub, so we model the text path's final
    settings write in-line -- the thing under test is that the slider path
    does not later clobber the int with a float.
    """

    def test_slider_then_simulated_text(self, settings, pulse_count_handler):
        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_count_slider'] = _make_slider_mock(7.9)

        pulse_count_handler(fake)
        assert type(settings[LED0]['stim_pulse_count']) is int

        # Simulate the text path's final write (cast=int, see
        # _validate_and_apply_text_input lines 119+127 in channel_control.py)
        settings[LED0]['stim_pulse_count'] = int(float('12'))
        assert type(settings[LED0]['stim_pulse_count']) is int

    def test_simulated_text_then_slider(self, settings, pulse_width_handler):
        # Text path first (simulated cast=int write)
        settings[LED0]['stim_pulse_width_ms'] = int(float('15'))
        assert type(settings[LED0]['stim_pulse_width_ms']) is int

        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_width_slider'] = _make_slider_mock(22.7)
        pulse_width_handler(fake)
        assert type(settings[LED0]['stim_pulse_width_ms']) is int
        assert settings[LED0]['stim_pulse_width_ms'] == 22


# ---------------------------------------------------------------------------
# A stimulation setting has no hardware half: the handler shows nothing again
# ---------------------------------------------------------------------------


class TestAStimulationWriteShowsNothingAgain:
    def test_pulse_count_writes_and_shows_nothing(self, settings, pulse_count_handler):
        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_count_slider'] = _make_slider_mock(3.0)
        pulse_count_handler(fake)
        fake.apply_settings.assert_not_called()

    def test_pulse_width_writes_and_shows_nothing(self, settings, pulse_width_handler):
        fake = _make_fake_self(LED0)
        fake.ids['stim_pulse_width_slider'] = _make_slider_mock(12.0)
        pulse_width_handler(fake)
        fake.apply_settings.assert_not_called()
