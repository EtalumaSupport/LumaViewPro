"""The MagicMock a module stand-in is built from (``tests/conftest.py install_mock_deps``).

A stand-in lives for the whole worker, so a test that patches one of its
attributes must leave it as it found it. pytest 9.2's monkeypatch reads the
old value from the target's ``__dict__``, and a MagicMock keeps the
attributes it makes on first read outside it, so the undo deletes the
attribute, and a deleted MagicMock attribute raises AttributeError for every
later test on the worker. A ``StandIn`` answers a deletion by forgetting the
attribute, so the next read makes it afresh, as it was before the patch.
"""

from unittest.mock import MagicMock


class StandIn(MagicMock):
    """A MagicMock whose deleted attribute is made afresh on its next read."""

    def __delattr__(self, name):
        super().__delattr__(name)
        self._mock_children.pop(name, None)
