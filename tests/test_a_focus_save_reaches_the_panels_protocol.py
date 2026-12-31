# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The application context holds no protocol: the Protocol panel is its one holder.

Apply Focus once read the protocol from a context field that no longer
existed; the read defaulted to "no protocol loaded", so it changed no step
and did not say so.
"""

from __future__ import annotations


from _lumascope.modules.app_context import AppContext


def test_the_application_context_has_no_protocol_of_its_own():
    # The panel is the protocol's one holder; a second field here is how the
    # two came to disagree.
    assert 'protocol' not in AppContext.__dataclass_fields__
    assert not hasattr(AppContext(), 'protocol')
