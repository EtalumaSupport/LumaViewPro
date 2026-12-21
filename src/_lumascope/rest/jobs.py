# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Anything slow is a job, for every call alike.

A call runs on a thread of its own; its route waits what the client said
it will wait (``Prefer: wait=<seconds>``, RFC 7240; 2 s when it says
nothing, at most 60 s). A call still running then is answered
``202 Accepted`` with the job's address, and the client reads the job --
``GET /api/v1/jobs/<id>``, itself waiting by ``Prefer: wait`` -- for the
answer the call would have given. A running call a member hands back (an
``Operation``) is a job too.

A job is ``{id, member, status, requested, ended, progress}`` and, once it
has ended, ``result`` or ``error``: ``status`` goes ``running`` ->
``completed`` | ``failed`` | ``stopped``, ``progress`` is how far it has got
-- the member's own report, or the operation's ``progress()`` -- and
``error`` is the problem the call ended in. ``stopped`` is a call a stop
ended (``Answer.stopped``), its ``result`` or ``error`` kept as it ended.
Reading a job is 200 whatever its status: the read succeeded. A run's job
also names ``files``, the job of its operation's ``files``: the run's job
ends as the run lets go of the scope, and its files' job once its images
are on disk. ``POST /api/v1/jobs/<id>/stop`` is its operation's stop, which
only asks, and answers the job, ``202`` while it runs and ``200`` once it
has ended; a call adopted as a job holds no operation and cannot be
stopped there. ``DELETE`` only forgets, and only an ended job. A finished
job is kept until a client forgets it, or until a new job finds it past
the count or age bound; an operation named again is its job held again.

A job's end is the registry's record, set by the thread that ends the job;
an event loop is handed only the wake of a client waiting on it, which
waits only while its loop runs. A job that ends after every loop it was
read on has closed tells no one, and is read ended by the next client of
the same application.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import datetime
import threading
import time
import weakref
from collections.abc import Callable

from _lumascope.lib.real_numbers import whole_number_in
from _lumascope.modules import wall_time
from _lumascope.modules.caller import Caller, calling
from _lumascope.modules.exceptions import ServerRefusedError
from _lumascope.modules.operation import Operation
from _lumascope.rest import problems
from _lumascope.rest.problems import Answer

# What a client that says nothing waits, and the most any client waits.
WAIT_DEFAULT_S = 2.0
WAIT_CAP_S = 60.0
# Seconds a client told a call is still running waits before reading again.
RETRY_AFTER_S = 1
# The most calls running at once: a call past it is refused before it runs.
LIVE_LIMIT = 256
# The most file uploads at once: each is held whole while it is read, so
# four at the upload ceiling bound what uploads hold.
UPLOAD_PLACES = 4
# Finished jobs are kept until forgotten, up to this many and this old.
FINISHED_LIMIT = 1000
FINISHED_AGE = datetime.timedelta(hours=24)


@dataclasses.dataclass(frozen=True)
class Wait:
    """How long a client will wait, and the preference it said so by.

    Attributes:
        seconds: The wait applied.
        applied: The preference the wait came from, which the answer
            acknowledges (``Preference-Applied``); None when the client named
            none.
    """

    seconds: float
    applied: str | None

    @classmethod
    def of(cls, prefer: str | None) -> Wait:
        """The wait a ``Prefer`` header asks for; a preference not understood is ignored (RFC 7240).

        ``respond-async`` asks for the answer as soon as it can be given, a
        wait of none, and wins over a ``wait`` beside it.
        """
        asked: Wait | None = None
        for token in (prefer or '').split(','):
            # A preference's own parameters follow ';', and its value may be quoted.
            name, _, value = token.split(';')[0].strip().partition('=')
            name = name.strip().lower()
            value = value.strip().strip('"')
            if name == 'respond-async':
                return cls(0.0, 'respond-async')
            whole = whole_number_in(value)
            if name == 'wait' and whole is not None and asked is None:
                # Cut before converting: a long whole number has no float.
                seconds = float(min(whole, WAIT_CAP_S))
                asked = cls(seconds, f'wait={int(seconds)}')
        return asked or cls(WAIT_DEFAULT_S, None)

    def headers(self) -> dict[str, str]:
        """The ``Preference-Applied`` header, when the client asked."""
        return {'Preference-Applied': self.applied} if self.applied else {}


class Progress:
    """How far a call has got, as its member last said: the server's ``ProgressCallback``."""

    def __init__(self) -> None:
        self._last: dict[str, object] | None = None

    def __call__(self, percent: float, detail: str | None = None) -> None:
        # One assignment: a reader on another thread sees the old or the new.
        self._last = {'progress_pct': float(percent), 'detail': detail}

    @property
    def last(self) -> dict[str, object] | None:
        """``{"progress_pct", "detail"}``, or None before the member has said anything."""
        return self._last


class Job:
    """A call running on a thread of its own, and the answer it ends in; listed, with an id, once a client is told it is still running.

    Attributes:
        operation: The running call a member handed back, whose stop the
            job's stop asks; None for a call adopted as a job, which holds
            none.
    """

    def __init__(
        self,
        member: str,
        requested: datetime.datetime,
        progress: Callable[[], object],
        operation: Operation | None,
        files: Callable[[], object] | None = None,
    ) -> None:
        # Given when the registry lists the job; a call answered inside its
        # client's wait is never listed.
        self.id: str | None = None
        self.member = member
        self.requested = requested
        # The registry's record of the job's end and of who waits for it,
        # each written under the registry's lock.
        self._answer: Answer | None = None
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = set()
        self._listed = False
        self._progress = progress
        self.operation = operation
        # Names the job of the operation's files, for an operation that has them.
        self._files = files

    @property
    def finished(self) -> bool:
        """Whether the call has ended."""
        return self._answer is not None

    @property
    def ended(self) -> datetime.datetime | None:
        """When the call ended, as its answer says; None while it runs."""
        answer = self._answer
        return None if answer is None else answer.ended

    def view(self) -> dict[str, object]:
        """The job as a client reads it, its progress read now.

        An operation's progress is read under its own locks (a run's under
        the run's), so a caller on the event loop reads a job that holds
        one through a thread.
        """
        # Read once: the job may end while its view is built.
        answer = self._answer
        if answer is None:
            status = 'running'
        elif answer.stopped:
            status = 'stopped'
        else:
            status = 'failed' if answer.is_problem else 'completed'
        view = {
            'id': self.id,
            'member': self.member,
            'status': status,
            'requested': self.requested.isoformat(),
            'ended': None if answer is None else answer.ended.isoformat(),
            'progress': self._progress(),
        }
        if self._files is not None:
            view['files'] = self._files()
        if answer is not None:
            view['error' if answer.is_problem else 'result'] = answer.body
        return view


@dataclasses.dataclass(frozen=True)
class _LetGo:
    """An ended job the registry let go of, as it was: listed again as the same job when its operation is named again.

    Holds nothing that reaches the operation, so the registry's weak map
    lets go of the operation once nothing else holds it.
    """

    id: str
    member: str
    requested: datetime.datetime
    answer: Answer


async def on_a_thread_of_its_own[T](work: Callable[[], T], name: str) -> T:
    """What *work* returns, run on a thread started for it alone; what it raises, raised.

    Never on the loop's default pool, which every preview and live-view
    encode in flight fills: a job's stop and the server's close must not
    wait behind them. A route cancelled while *work* runs leaves it running.
    """
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'rest {name}')
    try:
        return await asyncio.get_running_loop().run_in_executor(pool, work)
    finally:
        pool.shutdown(wait=False)


def _woken(woken: asyncio.Future[None]) -> None:
    # On the waiter's loop: its wait may have ended on its own meanwhile.
    if not woken.done():
        woken.set_result(None)


class UploadPlace:
    """An upload's live call and its place among ``UPLOAD_PLACES``, taken together before its body is read.

    Taken before the read, so the live limit counts the upload while its
    body arrives and a refusal comes before the client sends it. Given back
    once: by the route, on every exit before its write runs
    (``give_back``), or, once handed to ``JobRegistry.run``, when the
    write's thread ends.
    """

    def __init__(self, end: Callable[[], None]) -> None:
        self._end = end
        self._route_holds = True

    def give_back(self) -> None:
        """Give the place and its live call back, unless ``run`` has taken them. Called on the server's loop."""
        if self._route_holds:
            self._route_holds = False
            self._end()

    def _taken_by_run(self) -> Callable[[], None]:
        """Hand the place to ``run``: the route's ``give_back`` then does nothing, and *run* ends it."""
        self._route_holds = False
        return self._end


class JobRegistry:
    """The calls running on their own threads, and the jobs clients were told of."""

    def __init__(self, *, ended: Callable[[Job], None]) -> None:
        """Make a registry that holds no job yet.

        Args:
            ended: Told each listed job once it has ended, on the thread
                that ended it (or on ``adopt``'s, for a job that ended
                before it was listed), with the registry's lock let go.
        """
        self._ended = ended
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        # The job each running call a member handed back is, so one running
        # call is one job whichever answer or event names it: the job while
        # it is listed, its _LetGo once let go. A let-go entry never holds
        # the Job, which holds its operation: a weak key its own value holds
        # is never let go, and the server would keep every operation.
        self._of_future: weakref.WeakKeyDictionary[Operation, Job | _LetGo] = (
            weakref.WeakKeyDictionary()
        )
        self._next = 1
        self._live_calls = 0
        self._uploads = 0
        # The calls' threads, each until it has ended, so the server's close can join them.
        self._threads: set[threading.Thread] = set()

    def admit(self, *, returns_job: bool) -> None:
        """Refuse a call while the live limit is held, before it runs.

        A call whose answer can carry a running call counts the running jobs
        too: refused after it ran, its job would be lost.

        Raises:
            ServerRefusedError: ``overloaded``, with ``Retry-After``.
        """
        with self._lock:
            running = sum(1 for j in self._jobs.values() if not j.finished)
            full = self._live_calls >= LIVE_LIMIT or (returns_job and running >= LIVE_LIMIT)
        if full:
            raise problems.overloaded(
                f'{LIVE_LIMIT} calls are running: ask again when one has ended.', RETRY_AFTER_S
            )

    def take_upload(self) -> UploadPlace:
        """An upload's live call and one of ``UPLOAD_PLACES``, held from now, before its body is read.

        Raises:
            ServerRefusedError: ``overloaded``, with ``Retry-After``: the
                live limit is held, or every upload place is.
        """
        with self._lock:
            if self._live_calls >= LIVE_LIMIT:
                detail = f'{LIVE_LIMIT} calls are running: ask again when one has ended.'
            elif self._uploads >= UPLOAD_PLACES:
                detail = f'{UPLOAD_PLACES} uploads are being read: ask again when one has ended.'
            else:
                self._live_calls += 1
                self._uploads += 1
                return UploadPlace(self._end_upload)
        raise problems.overloaded(detail, RETRY_AFTER_S)

    def _end_upload(self) -> None:
        with self._lock:
            self._live_calls -= 1
            self._uploads -= 1

    def _end_call(self) -> None:
        with self._lock:
            self._live_calls -= 1

    def run(
        self,
        work: Callable[[], Answer],
        name: str,
        request_id: str,
        *,
        member: str,
        requested: datetime.datetime,
        progress: Progress | None,
        place: UploadPlace | None = None,
    ) -> Job:
        """Start *work* on a thread of its own; the job it ends, not yet listed.

        *work* answers rather than raises, so whoever reads its answer --
        the route through ``answer``, or a job read later -- reads the same
        one. *member*, *requested* and *progress* are what the job says once
        ``adopt`` lists it. A call is counted live until its thread ends; an
        upload's *place*, taken before its read, is that count, and ``run``
        owns it from here.
        """
        job = Job(member, requested, lambda: progress.last if progress else None, None)
        if place is None:
            with self._lock:
                self._live_calls += 1
            end = self._end_call
        else:
            end = place._taken_by_run()

        def run() -> None:
            try:
                # Every member a REST call reaches runs on this thread, so a
                # run it starts or a stop it makes records a REST client.
                with calling(Caller.REST):
                    answer = work()
            except BaseException as e:
                # A SystemExit on this thread ends the call, not the server: the
                # request is answered as the fault it is rather than left waiting.
                fault = RuntimeError(f'{name} ended with {type(e).__name__}')
                fault.__cause__ = e
                answer = problems.answered_by_member(fault, request_id)
            finally:
                end()
                with self._lock:
                    self._threads.discard(threading.current_thread())
            self._end(job, answer)

        thread = threading.Thread(target=run, name=f'rest {name}')
        with self._lock:
            self._threads.add(thread)
        try:
            thread.start()
        except BaseException:
            end()
            with self._lock:
                self._threads.discard(thread)
            raise
        return job

    def _end(self, job: Job, answer: Answer) -> None:
        """Record *job*'s end, on the thread that ended it; wake who waits, and tell who is told.

        A waiter is registered only while its loop runs (``answer``), so its
        wake never meets a closed loop. ``ended`` is told after the lock is
        let go: it reads the job's view, and a run's view names its files'
        job through ``of_future``, which takes the lock.
        """
        with self._lock:
            if job._answer is not None:
                return
            job._answer = answer
            for loop, woken in job._waiters:
                loop.call_soon_threadsafe(_woken, woken)
            listed = job._listed
        if listed:
            self._ended(job)

    async def answer(
        self,
        job: Job,
        timeout_s: float | None = None,
        also: asyncio.Future[None] | None = None,
    ) -> Answer | None:
        """*job*'s answer once it has ended, waiting up to *timeout_s* (None: until it ends) or until *also* settles; None if it has not.

        On the server's loop. The waiter is registered on the job while it
        waits and removed, on this loop, however the wait ends -- a loop's
        owner cancels its tasks before it closes it -- so whoever ends the
        job hands only to a loop that runs.
        """
        loop = asyncio.get_running_loop()
        woken: asyncio.Future[None] = loop.create_future()
        waiter = (loop, woken)
        with self._lock:
            if job._answer is not None:
                return job._answer
            job._waiters.add(waiter)
        try:
            await asyncio.wait(
                {woken} if also is None else {woken, also},
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            with self._lock:
                job._waiters.discard(waiter)
        return job._answer

    def join(self, timeout_s: float) -> list[str]:
        """Wait up to *timeout_s* for every call's thread to end; the names of those still running."""
        deadline = time.monotonic() + timeout_s
        with self._lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        return [t.name for t in threads if t.is_alive()]

    def adopt(self, job: Job) -> Job:
        """List a call ``run`` started that outlived the client's wait, as a job.

        A call that ended meanwhile is told ended here, since its end found
        it unlisted.
        """
        with self._lock:
            self._list_locked(job)
            ended = job._answer is not None
        if ended:
            self._ended(job)
        return job

    def of_future(
        self,
        future: Operation,
        *,
        member: str,
        answer: Callable[[Operation], Answer],
        progress: Callable[[], object],
        files: Callable[[], object] | None = None,
    ) -> dict[str, object]:
        """The job a running call a member handed back is, in its wire form.

        ``answer`` turns the finished operation into its answer, on the
        thread that finished it; ``progress`` reads its ``progress()`` in
        wire form; ``files``, for an operation with files, names their job
        in wire form. The same operation is the same job, however many times
        it is named, and from however many threads at once: a run's files
        are named each time its job is read. A job a client forgot, or the
        bounds let go, is held again when its operation is named again (the
        last run's, read after it ended), so the id it answers can be read.
        """
        with self._lock:
            known = self._of_future.get(future)
            if isinstance(known, _LetGo):
                job = Job(known.member, known.requested, progress, future, files)
                job.id = known.id
                job._answer = known.answer
                job._listed = True
                # Not pruned: ended, and maybe the oldest, it would be let go
                # by its own listing, or by its files' job's, the id it
                # answers read as not held. The next new job's listing prunes it.
                self._jobs[job.id] = job
            elif known is None:
                job = Job(member, wall_time.now(), progress, future, files)
                self._list_locked(job)
            if not isinstance(known, Job):
                self._of_future[future] = job
        if isinstance(known, Job):
            return known.view()
        if isinstance(known, _LetGo):
            # Ended, and told so, when it was first listed.
            return job.view()

        def finished(done: Operation) -> None:
            self._end(job, answer(done))

        if future.done():
            # Ended here, before its view is read: an operation's callbacks run
            # on its callback thread, so a job read from one would still say
            # running when it is answered.
            finished(future)
        else:
            future.add_done_callback(finished)
        return job.view()

    def _list_locked(self, job: Job) -> None:
        job.id = str(self._next)
        self._next += 1
        job._listed = True
        self._jobs[job.id] = job
        self._prune()

    def _let_go_locked(self, job: Job) -> None:
        """Unlist an ended *job*; its operation, while anything else holds it, keeps the job as it was."""
        del self._jobs[job.id]
        if job.operation is not None:
            self._of_future[job.operation] = _LetGo(job.id, job.member, job.requested, job._answer)

    def _prune(self) -> None:
        finished = sorted(
            (j for j in self._jobs.values() if j.finished),
            key=lambda j: j.ended,
        )
        oldest = wall_time.now() - FINISHED_AGE
        excess = len(finished) - FINISHED_LIMIT
        for i, job in enumerate(finished):
            if i < excess or job.ended < oldest:
                self._let_go_locked(job)

    def get(self, job_id: str) -> Job:
        """The job with id *job_id*.

        Raises:
            ServerRefusedError: ``not_found``.
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise problems.not_found(f'No job {job_id} is held.')
        return job

    def operation(self, job_id: str, loc: tuple[str, ...]) -> Operation:
        """The operation the job with id *job_id* is, sent by a client as the argument at *loc*.

        Raises:
            ServerRefusedError: ``invalid_request``, its ``errors`` naming
                the argument: no job *job_id* is held, or the job is a call
                held as a job when it outlived its wait, which is no
                operation.
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise problems.not_held(loc, f'No job {job_id} is held.')
        if job.operation is None:
            raise problems.not_held(
                loc,
                f'Job {job_id} is a call held as a job when it outlived its wait: it is no '
                'operation.',
            )
        return job.operation

    def stop(self, job_id: str) -> Job:
        """Ask the job's operation to stop; the job, whether or not it has ended.

        Blocks while the stop is sent. The operation ends on its own, as the
        stop leaves it; a stop asked once its operation's work has ended, or
        of an operation with no stop (a still), does nothing, and an ended
        job is kept with its answer.

        Raises:
            ServerRefusedError: ``not_found``; ``not_stoppable`` (409), the
                job is a call adopted as one, which holds no operation to
                stop.
            Exception: what the operation's stop raised -- a refusal of the
                stop (a home on a board that cannot stop one).
        """
        job = self.get(job_id)
        if job.operation is None:
            raise ServerRefusedError(
                'not_stoppable',
                f'Job {job_id} is a call held as a job when it outlived its wait: it '
                'holds no operation to stop.',
            )
        with calling(Caller.REST):
            job.operation.stop()
        return job

    def delete(self, job_id: str, *, as_a_write: Callable[[Callable[[], None]], None]) -> None:
        """Forget an ended job.

        Args:
            job_id: The job's id.
            as_a_write: Runs the forget as the server's writes run, so a
                client outside a held control session cannot take another's
                result.

        Raises:
            ServerRefusedError: ``not_found``; ``job_running`` (409), the job
                has not ended: its stop is ``stop``, and it is forgotten once
                it has ended.
            Exception: what ``as_a_write`` raised, the job kept -- a
                ``ControlSessionRefusedError``.
        """
        job = self.get(job_id)
        if not job.finished:
            raise ServerRefusedError(
                'job_running',
                f'Job {job_id} is running: stop it with POST /api/v1/jobs/{job_id}/stop, '
                'and forget it once it has ended.',
            )

        def forget() -> None:
            with self._lock:
                # The bounds may have let it go since it was read.
                if self._jobs.get(job_id) is job:
                    self._let_go_locked(job)

        as_a_write(forget)

    def listing(self) -> list[dict[str, object]]:
        """Every job held, newest first."""
        with self._lock:
            jobs = list(self._jobs.values())
        return [j.view() for j in sorted(jobs, key=lambda j: int(j.id), reverse=True)]
