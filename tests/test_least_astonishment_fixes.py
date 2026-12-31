# Copyright Etaluma, Inc.
"""Regression tests for the 2026-05-14 least-astonishment cluster.

Three sites where user-visible text contradicted what the user could see on
screen:

1. Futures metrics log line used A/P/L letters that read as
   Active/Pending/Leaked; the actual fields are alloc/pop/live (monotonic
   counters). Rule 20: log line is ambiguous from two interpretations.
2. Post-processing empty-result popup said "No images found" in folders
   that visibly contained images; the structural cause was "no usable image
   groups for this operation" and the message is now PostFunction-specific.
3. Folder picker (tkinter askdirectory / osascript "choose folder") showed
   "no items match your search" in folders containing only image files;
   replaced with a Kivy popup that shows files too.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestFuturesMetricsFormat:
    """The metric line names its fields rather than abbreviating to A/P/L."""

    def test_old_abbreviated_format_not_present(self):
        src = (REPO_ROOT / 'src/_lumascope/modules' / 'config_helpers.py').read_text()
        # The old format invited Active/Pending/Leaked misread; must not
        # come back in any form.
        assert '=A{' not in src
        assert '/P{' not in src
        assert '/L{' not in src


class TestPostProcessingEmptyResultMessages:
    """Empty-result popups name the missing capture dimension per PostFunction."""

    def test_multi_frame_requirement_covers_each_post_function(self):
        from _lumascope.modules.common_utils import PostFunction
        from _lumascope.modules.protocol_post_processor import _MULTI_FRAME_REQUIREMENT

        assert PostFunction.VIDEO in _MULTI_FRAME_REQUIREMENT
        assert 'time point' in _MULTI_FRAME_REQUIREMENT[PostFunction.VIDEO]

        assert PostFunction.ZPROJECT in _MULTI_FRAME_REQUIREMENT
        assert 'Z-slice' in _MULTI_FRAME_REQUIREMENT[PostFunction.ZPROJECT]

        assert PostFunction.COMPOSITE in _MULTI_FRAME_REQUIREMENT
        assert 'channel' in _MULTI_FRAME_REQUIREMENT[PostFunction.COMPOSITE]

        assert PostFunction.STITCHED in _MULTI_FRAME_REQUIREMENT
        assert 'tile' in _MULTI_FRAME_REQUIREMENT[PostFunction.STITCHED]

    def test_composite_no_channels_message_specific(self):
        # pin-justified: the user-facing message wording is the contract.
        src = (REPO_ROOT / 'src/_lumascope/modules' / 'composite_generation.py').read_text()
        assert 'no channel images' in src
        # The old generic wording must not survive a future merge.
        assert 'Composite Generation Error: No images found"' not in src

    def test_generic_no_images_found_wording_removed(self):
        # The bare "'No images found'" return message was the L1 reader's
        # complaint -- the folder had images, but the message said
        # otherwise. It should not be a literal string anywhere in the
        # post-processing files anymore.
        for rel in (
            'src/_lumascope/modules/protocol_post_processor.py',
            'src/_lumascope/modules/protocol_post_processing_helper.py',
        ):
            src = (REPO_ROOT / rel).read_text()
            assert "'No images found'" not in src, rel
            assert "'No images found in selected folder'" not in src, rel
