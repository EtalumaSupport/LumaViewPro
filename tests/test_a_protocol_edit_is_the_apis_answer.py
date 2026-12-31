# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The panel's adoption of a loaded protocol draws it and writes nothing."""

import ast

from tests.ast_seams import find_def


def test_the_adoption_only_draws():
    """Every write a Load makes is the Session's (``open_protocol``); the
    adoption that follows draws the panel and writes nothing a failure
    partway through it could leave half-done."""
    src = ast.unparse(find_def('qt/panels/protocol.py', '_adopt', class_name='ProtocolPanel'))

    for write in ('session.', 'set_protocol_filepath', 'select_labware(', 'set_setting'):
        assert write not in src, f'the adoption calls {write!r}'
