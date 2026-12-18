# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every setter answers what its read answers.

A member marked ``@api(sets='<read>')`` is served over REST as ``PUT`` on
its read's URL, and the wire answers the read after the write. In Python
the setter's own return is the answer, so a setter typed to return None
leaves an in-process caller without what a wire client is told. Each
setter is declared to return its read's type, None dropped where the write
makes it known (``set_binning`` answers an ``int``; ``binning`` reads
``int | None``), and returns its read after the write
(``tests/test_a_setter_answers_its_read.py``).

Answers are compared by ``wire_encoding.kinds``, as the routes pair a
setter with its read. A static read of the marks and their wire forms: no
session.
"""

from __future__ import annotations

from _lumascope.modules import wire_encoding
from _lumascope.modules.api_surface import sets_of
from _lumascope.modules.wire_encoding import NONE_KIND, kinds
from tests.marked_set import marked_set


def test_every_setter_is_declared_to_answer_its_reads_type():
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    owners = {
        entry.owner
        for entry in marked_set(classes).values()
        if not entry.field and sets_of(entry.value) is not None
    }
    checked, differ = [], []
    for owner in sorted(owners, key=lambda c: c.__name__):
        by_name = {m.name: m for m in wire_encoding.wire_members(owner, classes, aliases)}
        for setter in by_name.values():
            if setter.sets is None:
                continue
            where = f'{owner.__name__}.{setter.name}'
            checked.append(where)
            answers, reads = kinds(setter.returns), kinds(by_name[setter.sets].returns)
            if not answers <= reads or answers - {NONE_KIND} != reads - {NONE_KIND}:
                differ.append(
                    f'{where} answers {sorted(n for _, n, _ in answers)}; '
                    f'{setter.sets} reads {sorted(n for _, n, _ in reads)}'
                )
    # The walk reaches the setters it is about, so an empty answer is the
    # declarations', not an empty walk's.
    assert {'CameraAPI.set_binning', 'ScopeSession.set_setting'} <= set(checked), checked
    assert differ == [], "declare each setter to return its read's type:\n" + '\n'.join(differ)
