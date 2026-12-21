# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""Who is calling the API on this thread: the GUI, a REST client, or code in the process.

The host stamps it where its calls enter -- the GUI on its own threads, the
REST server on each call's thread -- and nothing else writes it. A caller
never passes it, so it cannot claim to be another. A thread nobody stamped
is an in-process caller: a script, the SDK, a plugin.

It is read on the calling thread, where a run's provenance is fixed (the
run's ``prepare``) and where a stop runs, so it need not cross a lane.
"""

from __future__ import annotations

import contextlib
import enum
import threading
from collections.abc import Iterator

_stamp = threading.local()


class Caller(enum.StrEnum):
    """Who made a call.

    Attributes:
        GUI: LumaViewPro's window.
        REST: A REST client.
        API: Code in the same process: a script, a plugin, or LumaViewPro's
            own work, as when a run's ending stops the stage.
    """

    GUI = 'gui'
    REST = 'rest'
    API = 'api'

    @property
    def words(self) -> str:
        """The caller as a sentence names it: 'LumaViewPro', 'a REST client', 'code in this process'.

        An unstamped thread is any code in the process -- a script, the SDK,
        a plugin, or the engine's own thread, as when a run's teardown halts
        its stage -- so its words claim no more than that.
        """
        return _WORDS[self]


_WORDS = {
    Caller.GUI: 'LumaViewPro',
    Caller.REST: 'a REST client',
    Caller.API: 'code in this process',
}


def current_caller() -> Caller:
    """The caller this thread acts for; ``Caller.API`` where no host stamped it."""
    return getattr(_stamp, 'caller', Caller.API)


@contextlib.contextmanager
def calling(caller: Caller) -> Iterator[None]:
    """Act for *caller* on this thread for the length of a ``with`` block; nests."""
    previous = current_caller()
    _stamp.caller = caller
    try:
        yield
    finally:
        _stamp.caller = previous
