# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The event stream: everything the scope tells a listener, on one ``text/event-stream``.

``GET /api/v1/events``. The events are the listener members the API marks
with their record (``@api(event=Record)``), each named for its member
(``add_position_listener`` is ``position``), and the run events
(``RunEvents``), which the server hears by filling each run member's
``events`` itself. An event's ``data`` is its record, wire-encoded, keys its
field names; a run event adds ``run``, ``{"job": <id>}``, the job of the run
that sent it.
The frame events are not the stream's: the camera's frames are the live
view's, and a run's captured frames are not sent.

Each event's data is described in the OpenAPI description by a component
of its own (``published``), since what is sent is not quite its record:
the fields only, without a live object, with ``run`` on a run event.

The first event is ``status``, the ``Status`` record, with the current
``id:``; ``id:`` is a sequence number. A client that reconnects with
``Last-Event-ID`` is sent what it missed from a bounded buffer, or, once the
buffer has moved past it, ``reset`` and then ``status``. A comment is sent
every ``KEEPALIVE_S`` so a quiet stream is not taken for a dead one. When
the server closes, the last event is ``closing`` and the stream ends.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import functools
import inspect
import json
import threading
import types
import typing
from collections.abc import AsyncIterator, Callable, Mapping

import pydantic

from _lumascope.lib.real_numbers import whole_number_in
from _lumascope.modules import api_surface, wire_encoding
from _lumascope.modules.notification_center import Notification, OutcomeKind
from _lumascope.modules.run_events import RunEvents
from _lumascope.modules.scope_session import ScopeSession, Status
from _lumascope.modules.sequential_io_executor import IOTask, SequentialIOExecutor
from _lumascope.rest import problems, routes
from _lumascope.rest.jobs import Job

# The events a client missed that a reconnect is resent: about a minute of
# a homing stage's position events, the busiest source.
BUFFER = 1024
# Seconds between comments on a quiet stream.
KEEPALIVE_S = 15.0
# How soon a client whose stream dropped should reconnect, sent as ``retry:``.
RECONNECT_MS = 1000
# The events the stream does not send, one per frame, and what carries each
# to a REST client instead: the camera's frames are the live view's; a run's
# captured frames reach it only as the run's files.
_OFF_THE_STREAM = {'frame': 'live view', 'frame_captured': 'files'}
# The outcome ids already sent, kept so a muted outcome shown later is not sent twice.
_OUTCOMES_KEPT = 4096


@dataclasses.dataclass(frozen=True)
class _Event:
    seq: int
    name: str
    data: str


class EventStream:
    """The events the server has heard, numbered, and the clients reading them.

    Heard on whatever thread sends them; numbered and kept on the server's
    loop, so the order a client reads is the order they reach the loop. A
    ``job_ended`` is read on a thread first, and a ``status`` on the
    stream's reader, so either can reach the loop after an event heard
    later: one job's end can overtake another's.
    """

    def __init__(
        self,
        session: ScopeSession,
        encode: Callable[[object], object],
        handed_out: frozenset[type],
    ) -> None:
        """Make a stream that hears nothing until ``open``.

        Args:
            session: The session whose events it carries.
            encode: A value's wire form: the server's encoder.
            handed_out: The live objects' classes, which an event leaves out.
        """
        self._session = session
        self._encode = encode
        self._handed_out = handed_out
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._buffer: collections.deque[_Event] = collections.deque(maxlen=BUFFER)
        self._seq = 0
        # Set when an event is appended, then replaced: a reader waits on the one it saw.
        self._wake: asyncio.Event | None = None
        self._outcomes: collections.OrderedDict[int, None] = collections.OrderedDict()
        self._removals: list[Callable[[], None]] = []
        # The id of the ``closing`` event, once the server has finished the stream.
        self._closing_seq: int | None = None
        # Each job's end being read off the loop, until it is sent.
        self._ending: set[asyncio.Task[None]] = set()
        # Asks the session the reads an event's arguments do not carry, one
        # at a time in the order the events were heard; None until ``open``.
        self._reader: SequentialIOExecutor | None = None

    def open(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start hearing every listener member's events, on *loop*."""
        self._loop = loop
        self._wake = asyncio.Event()
        # Not a lane: it serves no device, and a read it makes asks the
        # camera's driver, never a lane. No claim is wired to it, so it runs
        # every read whatever holds the scope, and a raised read is reported
        # by the executor, once, as every background task's is.
        self._reader = SequentialIOExecutor(
            name='EVENT_STREAM_READS',
            lane=False,
            closed_answer=lambda member: problems.session_closing(),
        )
        self._reader.start()
        for owner, member_name, name, record in _listened(self._session):
            listener = self._listener(name, record)
            getattr(owner, member_name)(listener)
            remove = getattr(owner, f'remove_{name}_listener', None)
            if remove is not None:
                self._removals.append(lambda remove=remove, listener=listener: remove(listener))

    def close(self) -> None:
        """Stop hearing: a listener still called sends nothing."""
        with self._lock:
            self._loop = None
        for remove in self._removals:
            remove()
        self._removals.clear()
        if self._reader is not None:
            self._reader.shutdown(wait=False)

    def finish(self) -> None:
        """Send ``closing`` to every reader, and end each read: the server is closing.

        Called on the server's loop. A read begun afterwards is sent
        ``closing`` and ends.
        """
        self._append('closing', '{}')
        self._closing_seq = self._seq

    def job_ended(self, job: Job) -> None:
        """Send ``job_ended`` with *job* as it ended. Called on any thread: the one that ended it.

        Handed to the loop as ``send`` hands an event, and to no one once
        the stream has closed.
        """
        with self._lock:
            if self._loop is None:
                return
            self._loop.call_soon_threadsafe(self._send_job_ended, job)

    def _send_job_ended(self, job: Job) -> None:
        # On the loop. The job is read on a thread: a run's job reads the
        # run's progress under the run's own lock.

        async def send() -> None:
            view = await asyncio.to_thread(job.view)
            if self._loop is not None:
                self._append('job_ended', json.dumps(view, allow_nan=False))

        task = asyncio.ensure_future(send())
        self._ending.add(task)
        task.add_done_callback(self._ending.discard)

    def run_events(self) -> RunTag:
        """The handlers a run call's ``events`` is filled with, tagged once its run is known."""
        return RunTag(self)

    def _listener(self, name: str, record: type) -> Callable[..., None]:
        if record is Notification:

            def heard_outcome(notification: Notification) -> None:
                # A refusal or fault that answered a call is its asker's, who
                # had it as the call's answer; a notice is a fact about the
                # scope that no answer carries, so every client hears it.
                answered = notification.solicited and notification.kind != OutcomeKind.NOTICE
                if answered or not self._first(notification.outcome_id):
                    return
                self.send(name, notification)

            return heard_outcome

        if record is Status:

            def heard_edge() -> None:
                # Read at the edge on the thread that announced it, but for
                # the camera's answer, which is asked on the stream's reader:
                # a grab stop holds the camera SDK (measured on the Basler),
                # and the announcing thread must not wait on it. One reader
                # keeps the events in the order they were heard.
                reader = self._reader
                if reader is not None:
                    complete = self._session.status_at_edge()
                    reader.put(IOTask(self._send_completed, args=(name, complete)))

            return heard_edge

        def heard(*args: object) -> None:
            self.send(name, self._record(record, args))

        return heard

    def _send_completed(self, name: str, complete: Callable[[], object]) -> None:
        """Complete the edge's status and send it as event *name*."""
        self.send(name, complete())

    def _first(self, outcome_id: int) -> bool:
        with self._lock:
            if outcome_id in self._outcomes:
                return False
            self._outcomes[outcome_id] = None
            if len(self._outcomes) > _OUTCOMES_KEPT:
                self._outcomes.popitem(last=False)
            return True

    def _record(self, record: type, args: tuple[object, ...]) -> object:
        """The event's record, built from its callback's arguments as the API declares."""
        if len(args) == 1 and isinstance(args[0], record):
            return args[0]
        return record(*args)

    def send(self, name: str, record: object, **added: object) -> None:
        """Send *record* as event *name*, with *added* beside its fields.

        A field that can hold a live object is left out, whatever it holds
        this time, as ``published`` describes it: a run executes a copy of
        its protocol, which no client holds, and ``run`` names the run.
        """
        fields = {f: getattr(record, f) for f in _sent_fields(type(record), self._handed_out)}
        data = json.dumps({**self._encode(fields), **added}, allow_nan=False)
        with self._lock:
            if self._loop is None:
                return
            self._loop.call_soon_threadsafe(self._append, name, data)

    def _append(self, name: str, data: str) -> None:
        if self._closing_seq is not None:
            # A stream ends at ``closing``; nothing after it can be read.
            return
        self._seq += 1
        self._buffer.append(_Event(self._seq, name, data))
        self._wake.set()
        self._wake = asyncio.Event()

    async def held(self, after: int | None) -> dict[str, object]:
        """What a poll after event *after* is answered: the events held since, and the id to ask after next.

        The same events a stream resumed from *after* is sent: with no
        *after*, ``status``; once the buffer has moved past it, ``reset`` and
        ``status``; once the server has closed, ending with ``closing``.
        Called on the server's loop, where the events are kept.
        """
        closed = self._closing_seq is not None
        if closed and (after is None or after >= self._closing_seq or not self._holds_after(after)):
            events = [_Event(self._closing_seq, 'closing', '{}')]
        elif after is None or not self._holds_after(after):
            seq = self._seq
            status = await asyncio.to_thread(lambda: self._session.status)
            events = [_Event(seq, 'reset', '{}')] if after is not None else []
            events.append(_Event(seq, 'status', json.dumps(self._encode(status), allow_nan=False)))
        else:
            events = [e for e in self._buffer if e.seq > after]
        return {
            'events': [{'id': e.seq, 'event': e.name, 'data': json.loads(e.data)} for e in events],
            'next': events[-1].seq if events else after,
        }

    async def read(self, last_event_id: str | None) -> AsyncIterator[str]:
        """The stream one client reads, from where *last_event_id* left it."""
        # Its own field ahead of the first event's: it is that event's block.
        yield f'retry: {RECONNECT_MS}\n'
        sent = _resume_from(last_event_id)
        resumed_past_closing = (
            sent is not None and self._closing_seq is not None and sent >= self._closing_seq
        )
        if sent is None or resumed_past_closing or not self._holds_after(sent):
            if self._closing_seq is not None:
                yield _frame('closing', '{}', self._closing_seq)
                return
            if sent is not None:
                yield _frame('reset', '{}', self._seq)
            sent = self._seq
            status = await asyncio.to_thread(lambda: self._session.status)
            yield _frame('status', json.dumps(self._encode(status), allow_nan=False), sent)
        while True:
            missed = [e for e in self._buffer if e.seq > sent]
            if missed and missed[0].seq > sent + 1:
                # The buffer moved past this client while it read slowly.
                if self._closing_seq is not None:
                    yield _frame('closing', '{}', self._closing_seq)
                    return
                yield _frame('reset', '{}', self._seq)
                sent = self._seq
                status = await asyncio.to_thread(lambda: self._session.status)
                yield _frame('status', json.dumps(self._encode(status), allow_nan=False), sent)
                continue
            for event in missed:
                yield _frame(event.name, event.data, event.seq)
                sent = event.seq
                if event.seq == self._closing_seq:
                    return
            if missed:
                continue
            try:
                await asyncio.wait_for(self._wake.wait(), KEEPALIVE_S)
            except TimeoutError:
                yield ': keepalive\n\n'

    def _holds_after(self, seq: int) -> bool:
        """Whether every event after *seq* is still buffered."""
        if seq > self._seq:
            return False
        return seq == self._seq or (bool(self._buffer) and self._buffer[0].seq <= seq + 1)


class RunTag:
    """A run call's event handlers: each event names the run once the call has handed it out.

    A run's first events can come before the call that started it returns,
    since the run is dispatched before its job is handed back; they are
    held, in order, until ``settle`` names the run, then sent ahead of any
    later one.
    """

    def __init__(self, stream: EventStream) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._held: list[tuple[str, object]] | None = []
        self._run: object = None

    def events(self) -> RunEvents:
        """The ``RunEvents`` that send each event but the frame events."""
        handlers = {name: self._handler(name, record) for name, record in _run_events().items()}
        return RunEvents(**handlers)

    def _handler(self, name: str, record: type) -> Callable[..., None]:
        def heard(*args: object) -> None:
            built = self._stream._record(record, args)
            with self._lock:
                if self._held is not None:
                    self._held.append((name, built))
                    return
                self._stream.send(name, built, run=self._run)

        return heard

    def settle(self, run: object) -> None:
        """Name the run, ``{"job"}``, or None when the call handed out none; send what was held."""
        with self._lock:
            self._run = run
            held, self._held = self._held or [], None
            for name, built in held:
                self._stream.send(name, built, run=run)


def _frame(name: str, data: str, seq: int) -> str:
    return f'id: {seq}\nevent: {name}\ndata: {data}\n\n'


def _resume_from(last_event_id: str | None) -> int | None:
    if last_event_id is None:
        return None
    seq = whole_number_in(last_event_id.strip())
    return -1 if seq is None else seq


def _fields(record: type) -> tuple[str, ...]:
    published = api_surface.fields_of(record)
    if published:
        return published
    return tuple(f.name for f in dataclasses.fields(record))


# Kept per record class: reading the declared types costs about 1.4 ms, on
# the sending thread of every event, and a class's fields never change.
@functools.cache
def _sent_fields(
    record: type, handed_out: frozenset[type]
) -> Mapping[str, tuple[wire_encoding.Outbound, ...]]:
    """Each field of *record* an event carries, with its wire alternatives: each whose declared type cannot hold a live object."""
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    found = {}
    for f in _fields(record):
        alternatives = wire_encoding.outbound(wire_encoding.field_text(record, f), classes, aliases)
        if not any(a.form == wire_encoding.HANDLE and a.cls in handed_out for a in alternatives):
            found[f] = alternatives
    return types.MappingProxyType(found)


def _event_name(member_name: str) -> str:
    return member_name.removeprefix('add_').removesuffix('_listener')


def _run_events() -> dict[str, type]:
    """Each run event the stream sends, by name, with its record."""
    found = {}
    for field in dataclasses.fields(RunEvents):
        record = api_surface.field_event(RunEvents, field.name)
        if record is not None and field.name not in _OFF_THE_STREAM:
            found[field.name] = record
    return found


def _listened(session: ScopeSession) -> list[tuple[object, str, str, type]]:
    """``(owner, listener member, event name, record)`` for each event a listener member sends on the stream."""
    return [
        (owner, member_name, _event_name(member_name), record)
        for owner in _owners(session)
        for member_name, record in _listeners(type(owner))
        if _event_name(member_name) not in _OFF_THE_STREAM
    ]


def records(session: ScopeSession) -> dict[str, type]:
    """Each event the stream sends *session*'s client, by name, with its record: what ``open`` hears, and a run's."""
    found = {name: record for _owner, _member, name, record in _listened(session)}
    return {**found, **_run_events()}


# The events the stream sends of its own, which no listener member delivers,
# and what each says. The reference's Events table names them beside the
# members' events, so every event the stream sends has its row.
STREAM_EVENTS: typing.Final[dict[str, str]] = {
    'job_ended': (
        "A job, as `GET /api/v1/jobs/<id>` read it as it ended: a run's `files` as it "
        'stood then, which can still read `running`.'
    ),
    'reset': "The buffer has moved past a reconnecting reader's `Last-Event-ID`; `status` follows.",
    'closing': 'The server is closing; the read ends.',
}


def published(
    session: ScopeSession, handed_out: frozenset[type]
) -> dict[str, type[pydantic.BaseModel]]:
    """Each event the stream sends, by name, with the model its data is described by.

    ``status`` is the ``Status`` record, sent whole. Every other event is a
    model of its own, named for it: its record's fields as ``send`` sends
    them, a field that can hold a live object left out, and ``run`` added
    to a run event. ``job_ended`` is the job, as ``GET /api/v1/jobs/<id>`` read
    it as it ended; ``reset`` and ``closing`` carry nothing.
    """
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    status = wire_encoding.annotation_text(ScopeSession.status.fget.__annotations__['return'])
    found: dict[str, type[pydantic.BaseModel]] = {
        'status': routes.answer_type(wire_encoding.outbound(status, classes, aliases))
    }
    run_events = _run_events()
    for name, record in sorted(records(session).items()):
        fields = {
            f: (
                routes.answer_type(alternatives),
                pydantic.Field(description=routes.field_words(record, f)),
            )
            for f, alternatives in _sent_fields(record, handed_out).items()
        }
        if name in run_events:
            fields['run'] = (
                routes.RunJob | None,
                pydantic.Field(
                    description='The run this event is of, by the job its call handed out; '
                    'None when the call handed out none.'
                ),
            )
        found[name] = _event_model(name, **fields)
    found['job_ended'] = routes.Job
    found['reset'] = _event_model('reset')
    found['closing'] = _event_model('closing')
    return found


def held_model(published: dict[str, type[pydantic.BaseModel]]) -> type[pydantic.BaseModel]:
    """The model a poll of the held events is described by: each event's data one of *published*."""
    data = typing.Union[tuple(published.values())]  # noqa: UP007
    event = pydantic.create_model(
        'HeldEvent',
        __config__=routes.ANSWER_CONFIG,
        __doc__='An event, as the stream sends it: its id, its name and its data.',
        id=(int, ...),
        event=(str, ...),
        data=(data, ...),
    )
    return pydantic.create_model(
        'HeldEvents',
        __config__=routes.ANSWER_CONFIG,
        __doc__='The events held after the id asked, and the id to ask after next.',
        events=(list[event], ...),
        next=(int, ...),
    )


def _event_model(name: str, /, **fields: object) -> type[pydantic.BaseModel]:
    camel = ''.join(part.title() for part in name.split('_'))
    return pydantic.create_model(
        f'{camel}Event',
        __config__=routes.ANSWER_CONFIG,
        __doc__=f'The data of a `{name}` event.',
        **fields,
    )


def described(events: dict[str, type[pydantic.BaseModel]]) -> str:
    """The stream's answer as the OpenAPI description says it: each event's name and data's component."""
    lines = [f'- `{name}`: `#/components/schemas/{m.__name__}`' for name, m in events.items()]
    return (
        'Each event is `id:`, `event:` (its name) and `data:` (JSON). '
        "Each event's data:\n\n" + '\n'.join(lines)
    )


def _owners(session: ScopeSession) -> list[object]:
    """The session and each object its marked reads lead to, the API's sub-objects."""
    found: list[object] = []
    pending: list[object] = [session]
    while pending:
        owner = pending.pop()
        if owner is None or any(owner is seen for seen in found):
            continue
        found.append(owner)
        for name in _sub_object_reads(type(owner)):
            pending.append(getattr(owner, name))
    return found


def _sub_object_reads(cls: type) -> list[str]:
    classes = wire_encoding.project_classes()
    aliases = wire_encoding.project_aliases()
    return [m.name for m in wire_encoding.wire_members(cls, classes, aliases) if m.segment]


def _listeners(cls: type) -> list[tuple[str, type]]:
    """Each listener member of *cls* that declares its event's record."""
    found = []
    for name, member in inspect.getmembers(cls):
        record = api_surface.event_of(member)
        if record is not None:
            found.append((name, record))
    return found
