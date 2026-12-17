"""Regression for #693: JPG output for protocol (sequenced) capture.

Two parts, matching the fix:

  1. JPG is offered as a Sequenced Image Format, and a single shared
     JPG-quality control covers both Live and Sequenced capture (one
     jpg_quality setting, not two): the row stands while either stored
     format is JPG, pinned in tests/test_microscope_settings.py.
  2. The chosen jpg_quality is threaded through the image-capture config so
     the protocol writer hands it to save_image (pure functions, tested on
     the real path).
"""

from _lumascope.modules import config_helpers
from tests.settings_fixtures import complete_settings
from _lumascope.modules.image_mode import OutputFormat

# --- Part 1: UI offers JPG for sequenced + one shared quality control -------


def test_sequenced_format_offers_jpg():
    # The sequenced spinner's choices are its row's in the setting controls
    # table, shown by the panel's show rather than repeated in the kv.
    from ui.setting_controls import MICROSCOPE_SETTINGS

    (row,) = [r for r in MICROSCOPE_SETTINGS if r.path == 'image_output_format.run']
    assert OutputFormat.JPG in row.choices
    assert row.label(OutputFormat.JPG) == 'JPG'


# --- Part 2: jpg_quality threads through the capture config ------------------


def test_settings_config_reads_jpg_quality():
    cfg = config_helpers.get_image_capture_config_from_settings(
        complete_settings(image_output_format={'live': 'JPG', 'sequenced': 'JPG'}, jpg_quality=40)
    )
    assert cfg.jpg_quality == 40
