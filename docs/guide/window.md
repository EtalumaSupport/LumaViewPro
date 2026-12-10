# A window on the scope

A program with a window drives LumaViewPro through the API a script uses,
from Python, in its own process. What differs is the threads. A window has
one UI thread, which has to stay free, and LumaViewPro calls back on threads of
its own. This page states what a window keeps, in any toolkit: Tk, Qt, wx,
or a web page served from Python. The order of bring-up and the close, each
step's window form beside a script's, is
[Bringing a session up](concepts.md#bringing-a-session-up). The example
[`window/window.py`](../api_examples/window/window.py) keeps every rule here,
in tkinter, on the simulator; [its README](../api_examples/README.md) says how
to run it.

## The prompt

To build a window with an AI assistant, give it this section, this page and
the example, and nothing else of LumaViewPro's. To build one yourself, it is the
checklist.

```text
Build a window on an Etaluma microscope with LumaViewPro's Python API, in
<toolkit>, on the simulator (ScopeSession.start_create(..., simulate=True)).
Keep every rule below; the page docs/guide/window.md says why, and
docs/api_examples/window/window.py keeps each one in tkinter.

1. Import only from `lumascope`.
2. Before any session, set how LumaViewPro reaches the UI thread:
   ScopeSession.set_ui_dispatcher(UiDispatcher(schedule=..., thread=<the UI
   thread>)). LumaViewPro calls schedule(func, 0) from any thread; it must run
   func(0) once on the UI thread, never inside the call to schedule, and
   never raise. A toolkit with a thread-safe post posts func: wx.CallAfter,
   or in Qt a signal of a QObject made on the UI thread, connected with
   Qt.QueuedConnection (the default connection runs func at once when
   schedule is called on the UI thread). One with none (Tk) stores func and
   calls it from a timer on the UI thread.
3. Bring the scope up with ScopeSession.start_create(settings,
   installation_path=..., outcome_listener=..., on_progress=...). Never call
   create on the UI thread. Its Operation settles with the session; its
   add_done_callback runs on LumaViewPro's callback thread, so hand the
   session to the UI thread from there. On the simulator pass no
   settings_file: given the installation's own, a simulated session saves
   its objective and settings into it, and the real scope starts from them.
4. Then session.start_startup_motion(). A move before it is refused, since
   the position is unknown, and until its Operation is done it holds the
   scope: a move or a capture is refused.
5. When session.objective_question is not None, ask the person and send the
   answer, session.confirm_objective(...), as a request (rule 6). Never
   disable a control on your own reading of the scope: a control is live
   once the session exists, and a still asked before the answer, or a move
   while the startup motion runs, is refused, and the refusal is shown
   (rule 7).
6. Send every action a person asks for through
   session.start_request(call, label=..., redraw=...). redraw runs on the UI
   thread once call has returned; a call to a start_ member returns at once
   with that work's Operation, and its add_done_callback says when the work
   has ended. Never call a member that waits on the UI thread, and never
   wrap a call in try/except to show what it raised.
7. Show what the outcome listener is handed when its `shown` is True (its
   heading and detail), on the UI thread. Show nothing you caught yourself.
8. Live view: scope.imaging.add_frame_listener(fn) delivers each frame on the
   camera's thread, which has 24 ms for every listener. Call
   scope.imaging.display_pixels(frame, max_width=...) there, keep the newest,
   and draw it on the UI thread from a timer.
9. Hand the toolkit's hook for an uncaught raise (Tk's
   report_callback_exception, Qt's sys.excepthook) to
   ScopeSession.report_uncaught(raised). Before the startup motion has ended,
   such a raise is a start that failed: end the window.
10. Stop a run through its Operation's stop(), which only asks and may be
    called on the UI thread.
11. Close: remove the frame listener, then
    session.start_request(session.shutdown, label=..., redraw=<destroy the
    window>), and show session.live_work while it runs. Closed before the
    session has reached the UI thread: call the bring-up Operation's stop()
    if it is still running, and close the session, if it settles with one,
    where its answer arrives.
```

## The UI thread stays free

Bring-up takes seconds on a real scope, and the startup motion takes more. A
window that waits for either on its UI thread freezes. So on the UI thread
every member that waits for the scope is refused (`'wait_on_ui_thread'`):
among them `create`, `startup_motion`, `save_still`, every waiting move and
`home`, `go_to_bookmark`, a protocol runner's `run_` members, and
`Operation.result()` and `Operation.exception()` before the operation is
done. A window takes each step in its starting form.
`shutdown` is not refused there: it would hold the window for as long as the
session has work to finish, which is why a window closes through a request.

`session.start_request` is a window's one door for what a person asks. It runs
each request on the session's one ordered worker, in the order they were made,
and reports what the request raises, or what the work it started settles with,
under `UI:<label>`. Its `redraw` runs once on the UI thread after the call
has returned, whatever the outcome. A call that starts work (a `start_`
member) returns at once with that work's `Operation`, so its `redraw` runs
while the work goes on; the `Operation`'s `add_done_callback` is the sign the
work has ended, as the example's scan shows.

## What arrives on which thread

Most of what LumaViewPro calls back with arrives on a thread of its own, and
such a callback hands its work to the UI thread before it touches a widget.
The table's last row is what LumaViewPro hands to the UI thread itself.

| Callback | Thread |
|---|---|
| The outcome listener (`create`'s `outcome_listener=`, `session.add_outcome_listener`) | The thread that reported the outcome |
| `on_progress` of `start_create` | The bring-up thread |
| A frame listener (`scope.imaging.add_frame_listener`) | The camera's thread |
| A position listener (`scope.motion.add_position_listener`) | The thread that moved the axis |
| `Operation.add_done_callback` | LumaViewPro's one callback thread |
| `start_request`'s `redraw`; run events given `on_ui_thread=True`; the lanes' completions | The UI thread, through the dispatcher |

## What the window shows

The window shows what its outcome listener is handed, and nothing it caught
itself. Every refusal and failure is reported once, by LumaViewPro, and the
listener hears it with `shown` saying whether to show it: one muted when it
happened (during an unattended run, or the close) arrives with `shown` False.
A quiet outcome, such as a move a later move replaced, is never delivered. The
words are the API's own: each outcome's heading (its title, led by
`Warning:` or `Caution:` at those levels) and detail, which name
LumaViewPro as the program to restart when a part has to be opened afresh.

## The close

A window closes the session before it closes itself. The close is a request,
`session.start_request(session.shutdown, label=...)`, so it runs after the
person's earlier requests, in order. While it runs, the window goes on taking
deliveries and shows what the session is still finishing:
`session.live_work`, read from any thread, lists it, and its `lifecycle` is
`CLOSING`. The request's `redraw` is the sign the close has returned; the
window is destroyed then. While the close runs, no outcome is shown: a
failure of work the close cut off, or a disconnect that failed, goes to the
log and the support bundle, not to a closing window.

A close asked while the scope is still coming up calls the bring-up
`Operation`'s `stop()`. Bring-up ends at its next step, tearing down what it
had started, and the operation settles with
`concurrent.futures.CancelledError`; a stop after its
last step changes nothing, and the operation settles with the session, which
the window then closes as above. Until the operation's answer has reached the
UI thread, the window does not know whether there is a session, even once the
operation is done: a close in that moment leaves the closing to the code that
takes the answer, which closes the session or, with none, the window.
