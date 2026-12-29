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

To build a window with an AI assistant, give it this section, this page, the
example and [the API reference](../api-reference.md), where every member's
arguments, return and refusals are. Do not give it LumaViewPro's own GUI
(`qt/`, `lumaviewpro_qt.py`, `ui/`, `lumaviewpro.py`): it is written on
internal names your program cannot use. To build one yourself, the prompt is the checklist.

```text
Build a window on an Etaluma microscope with LumaViewPro's Python API, in
<toolkit>, on the simulator (ScopeSession.start_window_bring_up(..., simulate=True)).
Keep every rule below; the page docs/guide/window.md says why, and
docs/api_examples/window/window.py keeps each one in tkinter. Look up every
member you use in docs/api-reference.md, with its arguments and what it
refuses; never guess a name, and never hard-code a range the API answers.

1. Import only from `lumascope`. session.scope is the scope: scope.motion,
   scope.imaging and the rest hang off it.
2. Before any session, set how LumaViewPro reaches the UI thread:
   ScopeSession.set_ui_dispatcher(UiDispatcher(schedule=..., thread=<the UI
   thread>)). LumaViewPro calls schedule(func, 0) from any thread; it must run
   func(0) once on the UI thread, never inside the call to schedule, and
   never raise. A toolkit with a thread-safe post posts func: wx.CallAfter,
   or in Qt a signal of a QObject made on the UI thread, connected with
   Qt.QueuedConnection (the default connection runs func at once when
   schedule is called on the UI thread). One with none (Tk) stores func and
   calls it from a timer on the UI thread. A web page served from Python:
   the server's event-loop thread is the UI thread, and schedule is
   loop.call_soon_threadsafe. The dispatcher is all you write for the UI
   thread: hand every callback's work to it with ScopeSession.post_to_ui(fn)
   for an event, or ScopeSession.post_state_to_ui((<owner>, <name>), fn) for
   a state (a position, a live frame, a progress line), of which only the
   newest runs. Write no queue, mailbox or timer of your own for it.
3. Bring the scope up with ScopeSession.start_window_bring_up(
   installation_path=<installation>, outcome_listener=..., on_progress=...),
   <installation> being the LumaViewPro source folder. Pass no settings and
   no settings_file: it reads the installation's own settings on its
   bring-up thread, and saves them to the installation's file on a real
   scope, to none on the simulator. It is refused until rule 2's
   dispatcher is set. Never call create on the UI thread. Its Operation
   settles with the session, or with what stopped bring-up, which the
   outcome listener has already heard; its add_done_callback runs on
   LumaViewPro's callback thread, so hand the session to the UI thread from
   there, with ScopeSession.post_to_ui. When
   session.bring_up_record.settings_set_aside is not None, the user's
   settings file could not be used and the scope runs on the shipped
   defaults, saving nothing: ask the person to keep the defaults
   (session.retire_set_aside_settings, as a request, rule 6, which moves
   the file aside) or to quit and repair it.
4. Then session.start_startup_motion(). A move before it is refused, since
   the position is unknown, and until its Operation is done it holds the
   scope: a move or a capture is refused.
5. Subscribe with session.add_objective_question_listener before the startup
   motion. When it tells a question, ask the person and send the answer,
   session.confirm_objective(objective_id, slot=question.turret_slot), as a
   request (rule 6); when it tells None, close any box you have open, since
   an answer sent then would be refused or stale. It tells the startup
   motion's answer once at the motion's end, and each change after, so the
   window never works out when to read session.objective_question. Never
   disable a control on your own reading of the scope: a control is live
   once the session exists, and a still asked
   before the answer, or a move while the startup motion runs, is refused,
   and the refusal is shown (rule 7). To gray controls while the scope is
   busy, show session.controls_lock, re-read when
   session.add_status_listener calls.
6. Send every action a person asks for through
   session.start_request(call, label=..., redraw=...). redraw runs on the UI
   thread once call has returned; a call to a start_ member returns at once
   with that work's Operation, and its add_done_callback says when the work
   has ended. call must return that Operation: LumaViewPro then reports how
   the work ends under your label, where a call that returns nothing is
   reported at its return alone, and a failure of the work it started
   reaches no one. Inside call a short waiting form is fine; long work is
   a `start_` form, returned. On the UI thread call directly only reads
   the reference says raise nothing, adding or removing a listener the API
   cannot refuse, and an Operation's stop(); everything else goes through
   start_request, a read that refuses too
   (session.current_slot_objective_question, refused while the turret is
   between slots). Never call a member
   that waits, on the UI thread, and never wrap a call in try/except to show
   what it raised.
7. Show what the outcome listener is handed when its `shown` is True (its
   heading and detail), on the UI thread, holding the window until it is read
   when its `interrupts` is True. Show nothing you caught yourself.
8. Live view: scope.imaging.add_frame_listener(fn) delivers each frame on the
   camera's thread, which gives each listener 24 ms; one that overruns it, or
   raises, 30 frames running is removed and reported (`'handler_over_budget'`,
   `'handler_raised'`). Call
   scope.imaging.display_pixels(frame, max_width=...) there and post the
   pixels' draw as a state, ScopeSession.post_state_to_ui((<owner>, 'live
   view'), fn): the UI thread draws only the newest frame. Light the shown
   channel, session.light_shown_channel(True), as a request: unlit, every
   frame is dark.
9. Hand the toolkit's hook for an uncaught raise (Tk's
   report_callback_exception, Qt's sys.excepthook) to
   ScopeSession.report_uncaught(raised). Before the startup motion has ended,
   such a raise is a start that failed: end the window.
10. Stop what a request started through the request's Operation's stop(),
    which only asks and may be called on the UI thread: it reaches the
    Operation the call returns, even while the call is still running.
11. Close: remove the frame listener and the objective question listener, then
    session.start_request(session.shutdown, label=..., redraw=<destroy the
    window>), and show session.live_work while it runs. Closed before the
    session has reached the UI thread: call the bring-up Operation's stop()
    if it is still running, and close the session, if it settles with one,
    where its answer arrives.
```

## The UI thread stays free

Bring-up takes seconds on a real scope, and the startup motion takes more. A
window that waits for either on its UI thread freezes. So on the UI thread,
once the dispatcher (rule 2) has named it, every member that waits for the
scope is refused (`'wait_on_ui_thread'`):
among them `create`, `startup_motion`, `save_still`, every waiting move and
`home`, `go_to_bookmark`, a protocol runner's `run_` members, and
`Operation.result()` and `Operation.exception()` before the operation is
done. A window takes each step through its `start_` form, which returns at
once with an [`Operation`](python.md#operations). A window that has named
no UI thread is refused at its start instead: `start_window_bring_up` with no
dispatcher set raises `UiDispatcherNotSetError` (`'no_ui_dispatcher'`),
which the outcome listener has heard, before any thread starts.
`shutdown` is not refused there: it would hold the window for as long as the
session has work to finish, which is why a window closes through a request.
Not every member that touches the hardware is refused: one that is not a
waiting form, such as `session.light_shown_channel` or `session.capture_still`, still waits its turn on
its [lane](concepts.md#the-lanes), and called on the UI thread holds it
meanwhile. That is why everything but a read, a listener and a `stop()`
goes through a request.

`session.start_request` is the one way a window sends what a person asks. It
runs each request on the session's one ordered worker, in the order they
were made, and reports what the request raises, or what the work it started
settles with, under `UI:<label>`. The work is followed only when `call`
returns its `Operation`: a call written as a block that starts a still and
returns nothing has the still's refusal (`'objective_not_confirmed'`, say)
reported to no one, and a person presses Save and sees nothing. Its `redraw`
runs once on the UI thread after the call has returned, whatever the
outcome. A call that starts work (a `start_` form) returns at once with
that work's `Operation`, so its `redraw` runs while the work goes on; the
`Operation`'s `add_done_callback` is the sign the work has ended, as the
example's still and scan show. The request's own result is that
`Operation`: a still's files are `request.result().result()`, read once
both are done. Every later request waits for the one running, the close
included, so long work inside `call` holds the window's requests too.

## What arrives on which thread

Most of what LumaViewPro calls back with arrives on a thread of its own, and
such a callback hands its work to the UI thread before it touches a widget.
The table's last row is what LumaViewPro hands to the UI thread itself.

| Callback | Thread |
|---|---|
| The outcome listener (`create`'s `outcome_listener=`, `session.add_outcome_listener`) | The thread that reported the outcome |
| `on_progress` of `start_window_bring_up` | The bring-up thread |
| A frame listener (`scope.imaging.add_frame_listener`) | The camera's thread |
| A position listener (`scope.motion.add_position_listener`) | The thread that moved the axis |
| The objective question listener (`session.add_objective_question_listener`) | The session's own worker for it |
| A status listener (`session.add_status_listener`) | Once on the thread that adds it, then the thread that changed the run state |
| `Operation.add_done_callback` | LumaViewPro's one callback thread |
| `start_request`'s `redraw`; a run's events given `RunEvents(on_ui_thread=True)`; the completions of calls on the [lanes](concepts.md#the-lanes) | The UI thread, through the dispatcher |

A callback in the rows above it hands its work on through LumaViewPro's own
queue to the UI thread, the one the last row arrives by, so what the window
posts keeps its order with what LumaViewPro delivers there:
`ScopeSession.post_to_ui(func)` for an event (an operation that ended, an
outcome heard), which runs `func()` once, after everything posted before it;
`ScopeSession.post_state_to_ui((owner, name), func)` for a state (a
position, a live frame, a progress bar), which keeps one entry per key, so a
UI thread held up holds only the newest. Both may be called from any thread.
A request's own end is its `redraw`; the posts are for everything else.

The dispatcher (rule 2) is how LumaViewPro reaches the UI thread for that
last row, so it is set before any session. Its `schedule` never runs `func`
inside the call: LumaViewPro may call it while the code that posted is
still running, and a `redraw` run there would see the request it belongs to
not yet returned. And it never raises: a raise stops delivery to that
dispatcher, every callback kept in order, until `set_ui_dispatcher` is
called again, and is reported once.

## What the window shows

The window shows what its outcome listener is handed, and nothing it caught
itself. Every refusal and failure is reported once, by LumaViewPro, and the
listener hears it with `shown` saying whether to show it: one muted when it
happened (during an unattended run, or the close) arrives with `shown` False.
A quiet outcome, such as a move a later move replaced, is never delivered. The
words are the API's own: each outcome's heading (its title, led by
`Warning:` or `Caution:` at those levels) and detail, which name
LumaViewPro as the program to restart when a part has to be opened afresh.
Whether one holds the window until it is read is the API's answer too, the
outcome's `interrupts`: a fault, a refusal, a warning, an offer and an
unclassified report do; a caution or a plain notice is shown without
holding anything.

A raise in the window's own code, inside a toolkit callback, goes to the
toolkit's hook, not to LumaViewPro (rule 9): handed to
`ScopeSession.report_uncaught`, it is logged and reported like any other
outcome, so the listener hears it. Before the startup motion has ended, the
window is half built, and such a raise ends it as a start that failed.

A healthy first run shows notices that are not faults. "This PC May Slow
LumaViewPro" (`'low_system_resources'`) names what the host is short of,
often the free space on a development machine. On Windows, and on Linux
until its runtime is built ([The simulator](simulator.md)), the simulator
runs only its fast tier, said once as "Simulator on the Fast Tier"
(`'simulator_tier_fallback'`): moves and homes end at once, except on a
Classic, which is simulated the same on every tier, so a scan may end before
its Stop is pressed.

The window's controls read their state from the session, never from a copy
of their own. `session.something_to_stop` says whether
`scope.motion.stop_motion` has anything to stop now, the read a STOP button
lights on. `session.add_shown_channel_listener` tells the `ShownChannel` each
time the shown channel moves, or the session lights or darkens it (over REST
the stream's `shown_channel` event). `session.channel_sliders(channel)`
answers where a channel's gain, exposure, illumination and video-duration
sliders start and stop, their steps, and how far one key or wheel press
moves each (`nudge`); `session.channel_colors` the color each channel is shown and
written in. `session.clamped_channels` names the channels whose stored gain,
exposure or current the attached hardware cannot reach, so the window can
show the stored value beside the one applied.

The live picture `display_pixels` answers carries no scale bar. A window that
shows one draws it from `scope.imaging.pixels_with_scale_bar(frame)`, which
answers the frame's pixels at their own depth with the bar a capture of that
frame would carry, and the frame's own pixels while the bar is off; it is an
array, not a `Frame`, so it is not passed on to `display_pixels`: a window
that draws it shrinks it and scales its `frame.significant_bits` bits to 0 to
255 itself. `scope.imaging.histogram` is the
newest frame's histogram (`FrameHistogram`: `counts`, 128 bins over the 8-bit
values, and the `frame_seq` of the frame binned), None with no frame: a
histogram widget draws these counts, never bins a frame itself.
`scope.imaging.frame_measures()` is that frame's numbers (`FrameMeasures`: its
`statistics`, an `ImageStatistics` of the same 8-bit values, and its
`frame_seq`), None with no frame; `frame_measures(focus_score=True)` adds the
`focus_score` autofocus would give it, None when its center shows nothing to
focus on. A Run or Scan
button hands its start `protocol.copy_for_run()`, taken at the press: the
start runs on a worker, so the run runs what was shown when pressed, and the
person's protocol stays theirs to edit.

## On a real scope

The same program drives a real scope with `simulate=False`, the default.
LumaViewPro must be closed: one scope takes one session, and a second is
refused (`ScopeInUseError`, [One session per
scope](concepts.md#one-session-per-scope)). Bring-up can come up with a part missing, the
camera say, and tells why; what the scope lacks is refused when asked for,
and `scope.unconnected_parts` lists it. What the person sets is saved to
the installation's own file, as LumaViewPro saves it (rule 3); a
`settings_file` passed without `settings` is refused (`'needs_settings'`).
`start_window_bring_up`'s `drawing_gpu`, as `create`'s, is for a window that
draws with OpenGL, and is left out otherwise.

## The close

A window closes the session before it closes itself. The close is a request,
`session.start_request(session.shutdown, label=...)`, so it runs after the
person's earlier requests, in order. A window that asks first shows
`session.live_work.exit_warning`: what is under way and what exiting does to
each piece of it, empty when nothing is. While it runs, the window goes on taking
deliveries and shows what the session is still finishing:
`session.live_work.listed`, read from any thread, has each piece of work once,
its `text` the words to show, and `live_work.lifecycle` is `CLOSING`. The request's `redraw` is the sign the close has returned; the
window is destroyed then. The frame and objective question listeners are
removed first (rule 11), so nothing is handed to a window that is going. While the close runs, no outcome is shown: a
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
