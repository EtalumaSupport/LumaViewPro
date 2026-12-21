# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A retried request runs once: the first answers of requests sent with ``Idempotency-Key``.

A client that lost the answer to a POST -- a dropped connection, a timeout
-- cannot tell whether the call ran. Sent again with the same
``Idempotency-Key``, it runs nothing and is answered what the first request
was answered. A key is held from the moment its first request is admitted,
so a retry that arrives while the first still runs waits for that answer.

The answers are held apart from jobs: a request's answer is what a retry
is owed, and a 200 is no job. They are held for ``KEY_AGE``, at most
``KEY_LIMIT`` of them. A key records the address that sent it; when the
keys are full, the address holding the most lets go its oldest first, so a
client that keys every request lets go its own keys, never another
client's answer. A key is still one key whoever sends it again: a retry
from another connection or address is answered the first answer.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import datetime
import hashlib
import json
from collections.abc import Awaitable, Callable

import fastapi

from _lumascope.modules import wall_time
from _lumascope.modules.exceptions import ServerRefusedError

KEY_LIMIT = 10_000
KEY_AGE = datetime.timedelta(hours=24)
# Headers each answer makes for itself, which a replay does not repeat.
_OWN_HEADERS = frozenset({'content-length', 'x-request-id'})


@dataclasses.dataclass(frozen=True)
class Recorded:
    """An answer as its request was given it, to be given again.

    Attributes:
        status: The HTTP status.
        body: The body, byte for byte.
        headers: The headers the answer carried, but those each answer makes.
    """

    status: int
    body: bytes
    headers: dict[str, str]

    @classmethod
    def of(cls, response: fastapi.Response) -> Recorded:
        """The answer *response* is."""
        headers = {k: v for k, v in response.headers.items() if k.lower() not in _OWN_HEADERS}
        return cls(response.status_code, bytes(response.body), headers)

    def replayed(self) -> fastapi.Response:
        """The answer again, marked as a replay."""
        return fastapi.Response(
            self.body,
            status_code=self.status,
            headers={**self.headers, 'Idempotent-Replayed': 'true'},
        )


def digest(member: str, body: dict[str, object]) -> str:
    """What a request asks, whatever order its body's keys came in."""
    asked = json.dumps({'member': member, 'body': body}, sort_keys=True, default=str)
    return hashlib.sha256(asked.encode()).hexdigest()


@dataclasses.dataclass
class _Held:
    digest: str
    # The first request's answer, or what it raised instead of answering.
    answer: asyncio.Future[Recorded | BaseException]
    claimed: datetime.datetime
    # The address the first request came from; None when the server was not told it.
    client: str | None


class IdempotencyKeys:
    """The keys clients have sent, each with its first request's answer.

    Used on the server's loop only, where every request is admitted.
    """

    def __init__(self) -> None:
        self._held: collections.OrderedDict[str, _Held] = collections.OrderedDict()
        self._held_by: collections.Counter[str | None] = collections.Counter()

    def claim(
        self, key: str, asked: str, client: str | None
    ) -> tuple[bool, asyncio.Future[Recorded | BaseException]]:
        """Claim *key* for a request asking *asked* (its ``digest``), sent from *client*'s address.

        Returns:
            Whether the key is this request's -- it runs, and settles the
            future with its answer -- and the future the first request's
            answer settles.

        Raises:
            ServerRefusedError: ``idempotency_key_reused``, the key was sent
                with another member or body.
        """
        self._let_go_aged()
        held = self._held.get(key)
        if held is not None:
            if held.digest != asked:
                raise ServerRefusedError(
                    'idempotency_key_reused',
                    f'Idempotency-Key {key!r} was sent with another request: '
                    'a key names one request, sent again only to retry it.',
                )
            return False, held.answer
        held = _Held(asked, asyncio.get_running_loop().create_future(), wall_time.now(), client)
        self._held[key] = held
        self._held_by[client] += 1
        self._let_go_past_the_limit()
        return True, held.answer

    async def answer(
        self,
        key: str,
        asked: str,
        client: str | None,
        respond: Callable[[], Awaitable[fastapi.Response]],
    ) -> fastapi.Response:
        """Answer a request sent with *key* asking *asked* (its ``digest``) from *client*'s address: run it once, and give its retries its answer.

        The request whose claim the key is runs *respond*. A retry that
        arrives while it runs waits for its answer, and one that arrives
        after is given it again, marked replayed; what it raised is raised
        to its retries. A first request let go before it answered leaves
        the key free, and the retry waiting on it runs.

        Raises:
            ServerRefusedError: ``idempotency_key_reused``, the key was sent
                with another member or body.
        """
        while True:
            mine, first = self.claim(key, asked, client)
            if mine:
                break
            try:
                recorded = await asyncio.shield(first)
            except asyncio.CancelledError:
                if first.cancelled():
                    # The first request was let go before it answered: this one runs.
                    continue
                raise
            if isinstance(recorded, BaseException):
                raise recorded
            return recorded.replayed()
        try:
            response = await respond()
        except Exception as e:
            self.forget(key, first)
            first.set_result(e)
            raise
        except BaseException:
            self.forget(key, first)
            first.cancel()
            raise
        first.set_result(Recorded.of(response))
        return response

    def forget(self, key: str, answer: asyncio.Future[Recorded | BaseException]) -> None:
        """Let *key* go: its first request ended without an answer, so a retry runs it."""
        if self._held.get(key) is not None and self._held[key].answer is answer:
            self._let_go(key)

    def _let_go(self, key: str) -> None:
        client = self._held.pop(key).client
        self._held_by[client] -= 1
        if not self._held_by[client]:
            del self._held_by[client]

    def _let_go_aged(self) -> None:
        oldest = wall_time.now() - KEY_AGE
        while self._held:
            key, held = next(iter(self._held.items()))
            if held.claimed >= oldest:
                return
            self._let_go(key)

    def _let_go_past_the_limit(self) -> None:
        """Past ``KEY_LIMIT``, let go the oldest key of the address holding the most."""
        while len(self._held) > KEY_LIMIT:
            most = max(self._held_by.values())
            self._let_go(next(k for k, h in self._held.items() if self._held_by[h.client] == most))
