# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Which fans the unit has has one answer: ``capabilities.fans``.

It is decided once, from the 5.0 motor driver's record of the board's
``FAN`` answer at connect (``fans_at_connect``), in ``scope_capabilities``.
A second reader deciding from that record, or a live ``read_fans`` asked to
decide, would answer otherwise exactly when the board refused at connect.
The motion API reads the record only for the board's own words, the cause
of a refusal it has already decided by the capability. This walk over every
production module refuses a ``fans`` read off anything but the capabilities,
and a ``fans_at_connect`` read anywhere but those two modules and the
drivers that keep it.
"""

from __future__ import annotations

import ast

from tests.ast_seams import Words, iter_package_modules, production_modules

_CAPABILITIES = Words({'capabilities', 'caps'})
# The owner itself, whose members derive from its own answer.
_OWNER = 'src/_lumascope/modules/scope_capabilities.py'
_RECORD_READERS = frozenset(
    {
        'src/_lumascope/modules/scope_capabilities.py',
        'src/_lumascope/modules/lumascope_api/motion.py',
        'src/_lumascope/drivers/el0940_motorboard.py',
        'src/_lumascope/drivers/protocols.py',
    }
)


def _all_production_modules():
    yield from production_modules()
    yield from iter_package_modules(('src/_lumascope/drivers', 'tools', 'src/_lumascope/rest'))


def _receiver(node: ast.Attribute) -> str | None:
    receiver = node.value
    return receiver.attr if isinstance(receiver, ast.Attribute) else getattr(receiver, 'id', None)


def test_no_module_but_the_capabilities_answers_which_fans_the_unit_has():
    found = [
        f'{rel_path}:{node.lineno}: {ast.unparse(node)}'
        for rel_path, tree in _all_production_modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and (
            (
                node.attr == 'fans'
                and _receiver(node) not in _CAPABILITIES
                and not (rel_path == _OWNER and _receiver(node) == 'self')
            )
            or (node.attr == 'fans_at_connect' and rel_path not in _RECORD_READERS)
        )
    ]
    assert not found, (
        'which fans the unit has read off something other than the scope '
        'capabilities; ask `capabilities.fans`:\n' + '\n'.join(found)
    )
