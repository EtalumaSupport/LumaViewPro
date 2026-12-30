# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The stored period and duration are the default a new protocol starts from; no panel writes or shows them.

A panel's fields show its protocol's own schedule, and an edit goes to the
Session's ``set_protocol_schedule``.
"""

import re

from tests.ast_seams import REPO_ROOT, tracked_files


class TestTheStoredScheduleHasTwoWriters:
    """The stored default is written by the user's file and by set_setting, nothing else."""

    WRITE = re.compile(r"\[\s*['\"](period_minutes|duration_hours)['\"]\s*\]\s*=(?!=)")

    def test_no_gui_or_module_writes_a_stored_period_or_duration(self):
        writers = []
        for path in [
            *[REPO_ROOT / rel for rel in tracked_files(('ui', 'src/_lumascope/modules'))],
            REPO_ROOT / 'lumaviewpro.py',
        ]:
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if 'protocol' in line and self.WRITE.search(line):
                    writers.append(f'{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}')
        assert writers == []

    def test_the_instrument_sees_a_write(self):
        assert self.WRITE.search("settings['protocol']['period_minutes'] = raw_period")

    # A read of the stored schedule in the GUI is a second store for what the
    # fields show: they show the protocol's.
    READ = re.compile(
        r"\[\s*['\"]protocol['\"]\s*\]\s*\[\s*['\"](period_minutes|duration_hours)['\"]\s*\]"
    )

    def test_no_gui_code_reads_the_stored_period_or_duration(self):
        readers = []
        for path in [REPO_ROOT / rel for rel in tracked_files(('ui',))]:
            for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
                if self.READ.search(line):
                    readers.append(f'{path.relative_to(REPO_ROOT)}:{number}: {line.strip()}')
        assert readers == []

    def test_the_instrument_sees_a_read(self):
        assert self.READ.search("str(settings['protocol']['period_minutes'])")
