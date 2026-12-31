# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Regression tests for blank-step-name preservation on rename.

Bug
---
Repro: blank labware -> add a custom step -> click into its (blanked)
name field -> click Change (or just blur the field). The auto-assigned
custom#### name is wiped to '' so the step falls back to the default
name; two added steps then collide on the same default and the saved
protocol TSV carries no names for them.

Root cause
----------
An auto-named custom step blanks step_name_input.text so the default
name shows as a hint placeholder, not editable text. Two paths persist
that field into the protocol:
  - modify_step_ex      (the Change button)
  - step_name_validation (on_commit: an edit left, or Enter)
modify_step_ex already preserved the existing name when the field was
blank; step_name_validation did not -- it wrote the empty string
straight to Protocol.modify_name, wiping the name on blur, before the
Change path even ran.

Fix
---
Both paths route the field text through
common_utils.resolve_step_rename, which returns None for a blank field
("no rename intended"). On None, step_name_validation skips the write
and modify_step_ex passes label=None to Protocol.modify_step, which
keeps the step's existing Label and auto/user flag. A non-blank entry
is the user's rename and passes through as typed; the protocol cleans it,
or refuses one with nothing left to keep.

Test approach
-------------
resolve_step_rename is a pure support function (raw text; no Kivy /
ctx), so its behavior is exercised directly at
runtime. The call sites named above were the Kivy window's.
"""

from __future__ import annotations


class TestResolveStepRename:
    """Runtime behavior of the shared blank-field rename policy."""

    @staticmethod
    def _resolve(raw: str):
        from _lumascope.modules.common_utils import resolve_step_rename

        return resolve_step_rename(raw)

    def test_empty_field_means_no_rename(self):
        assert self._resolve('') is None

    def test_whitespace_only_field_means_no_rename(self):
        assert self._resolve('   ') is None

    def test_real_name_passes_through_as_typed(self):
        # The protocol is the one cleaner of a name.
        assert self._resolve('  My Step  ') == '  My Step  '

    def test_a_name_of_only_invalid_characters_is_a_rename(self):
        # Not blank, so not "keep the name": the protocol refuses it, and
        # the person who typed it is told why.
        assert self._resolve('!!!') == '!!!'
