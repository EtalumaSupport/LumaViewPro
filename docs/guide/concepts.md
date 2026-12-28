# Concepts

What every task uses: the words the guide uses, the architecture's detail, outcomes, bringing a session up, who may act, state and settings, and units.

## Words this guide uses

Each word is used throughout the guide in the sense given here; the link is
where it is explained in full.

- **activity** -- work that holds the scope for its length: a run, an
  autofocus, a recording, a diagnostic or a home
  ([The holders](#the-holders)).
- **arm** -- continuous auto-gain with what it aims for: `set_auto_gain`
  arms it, and it stands until it is turned off or locked
  ([Camera](light-and-camera.md#camera)).
- **bring-up** -- what `ScopeSession.create` does: it connects the scope and
  configures it from the stored settings, moving nothing
  ([Bringing a session up](#bringing-a-session-up)).
- **chained** -- an outcome chained from another was raised because of it: in
  Python the first is its `__cause__`.
- **Classic** -- a Lumascope Classic, the FX2 models LS460, LS560, LS620 and
  LS720, one USB device for camera and LEDs
  ([Supported Lumascopes](../api-guide.md#supported-lumascopes)).
- **committed** -- said of a run or a recording that has passed every refusal
  and taken the scope. One refused before that changed nothing: "nothing is
  committed".
- **control session** -- a client's claim to be the scope's only writer
  ([The control session](#the-control-session)).
- **diagnostic** -- work that drives the hardware directly to measure it, inside
  `with session.diagnostic_claim():`: a characterization, or the support
  report's hardware steps ([The holders](#the-holders)).
- **door** -- a way into the API that every call of its kind passes, with
  refusals of its own: the argument check, a lane, a guarded write, a build's
  admission. The reference names a member's beside its marks (`lane_call`,
  `guarded_write`, ...) ([Refusals every member shares](#refusals-every-member-shares)).
- **handle** -- over REST, the name of a live object such as a protocol,
  `{"handle": "1", "type": "Protocol"}` ([Handles](rest.md#handles)).
- **held** -- work **holds the scope** for its length, as its **holder**
  ([The holders](#the-holders)); the camera **holds a channel** when it runs
  on that channel's stored settings, the frame's `held_channel`
  ([Frames and captures](captures-and-files.md#frames-and-captures)).
- **held read** -- a camera property that answers what the camera last took or
  reported, without asking it ([Camera](light-and-camera.md#camera)).
- **host** -- a program that brings a session up: LumaViewPro, the REST server,
  or your own ([Bringing a session up](#bringing-a-session-up)).
- **in-process** -- said of a member with no route, for a Python caller in the
  same process ([Routes](rest.md#routes)).
- **installation** and **source folder** -- the folder that holds `data/` and
  `logs/`; for a program run from source, the source folder
  ([The installation](#the-installation)).
- **lane** -- a thread that runs one kind of command, one at a time, in the
  order the commands arrived: the IO lane (the LEDs), the motion lane, the
  camera lane, the file lane, the post-processing lane and the diagnostics lane
  ([The lanes](#the-lanes)).
- **Layer Settings** -- a protocol file's block of each channel's settings,
  which `session.apply_channel_settings(protocol)` puts into the session's
  ([The protocol file](runs.md#the-protocol-file)).
- **level** and **edge** -- a level listener is called once with the state when
  added, then on each change; an edge listener hears only the changes
  ([Events and listeners](python.md#events-and-listeners)).
- **live folder** -- the folder captures are saved under, the `live_folder`
  setting; every path over REST is a name in it ([Routes](rest.md#routes)).
- **operation**, **running call** and **job** -- an `Operation`, what every
  `start_` member returns ([Operations](python.md#operations)); the reference
  also calls it a running call, and REST a job ([Jobs](rest.md#jobs)).
- **outcome** -- every end of a call but a returned value: a `LumascopeError`
  of one kind, carrying a `reason` ([Outcomes](#outcomes)). A run's end is
  returned, not raised: its operation's `result()` is a `RunOutcome`, whose
  `status` says how it ended; only a run refused before it starts raises
  ([Runs](runs.md)).
- **position to keep** -- a position read while its axes are still, for work
  that acts on it later
  ([A position to keep is read at rest](motion.md#a-position-to-keep-is-read-at-rest)).
- **raw write** -- a camera or LED setter called directly, not through a
  channel's stored settings ([Camera](light-and-camera.md#camera)).
- **reported** -- said of an outcome delivered to the outcome listeners rather
  than raised; over REST an `outcome` event
  ([Hearing outcomes](python.md#hearing-outcomes)).
- **shown channel** -- the one channel the session shows, as LumaViewPro's
  window does; a still is named for it
  ([Illumination](light-and-camera.md#illumination)).
- **source** of a change -- what a capture waits out after it, an LED, a gain,
  a move and the rest, each with its own count of frames
  ([Frames and captures](captures-and-files.md#frames-and-captures)).
- **`start_` form** and **waiting form** -- most work has two members.
  `start_x` starts it and returns its `Operation` (over REST, its job)
  without waiting for it to end; the bare name `x` does the same work and returns when it has
  ended, in-process only. A protocol runner's waiting forms are named `run_x`
  ([Operations](python.md#operations)).
- **startup motion** -- every axis homed, then the turret moved to slot 1
  (`session.startup_motion`), run by LumaViewPro and the REST server,
  and by neither `build_server` nor `build_app` ([Bringing a session up](#bringing-a-session-up)).
- **support report** -- what Etaluma support asks for,
  `session.make_support_report(output_dir=...)`: a ZIP of the boards' and
  camera's answers, the data and the logs ([Logging](python.md#logging)).
- **wire form** -- how a REST client reaches what an in-process member does: a
  listener is an event, a call that waits its `start_` form, read as a job
  ([Routes](rest.md#routes)). "Over REST" is what crosses between a REST server
  and its client.

## Architecture

The layers, the session and the scope's areas are the API guide's
[architecture at a glance](../api-guide.md#the-architecture-at-a-glance);
this is their detail.

### The lanes

Each lane is one thread, one per board. The IO lane runs every LED command,
the MOTION lane every motion command and the CAMERA lane every camera command,
each one at a time, in the order it arrived from every caller: your script,
the window, a REST client. A command waits until the hardware has it, so
calling the API from several threads is safe. Commands for different boards
do not wait on each other: an LED write answers at once while the turret
turns. The session adds a FILE lane for
saving images, a post-processing lane for builds, a diagnostics lane for the
startup motion, a support report and a logs ZIP, a worker pool, and the thread
that runs protocols.

### What is API

Everything published is imported from one module,
`lumascope` (`from lumascope import ScopeSession`), and the
[reference](../api-reference.md) lists every member and field of it. Anything
under `_lumascope` is internal and may change in any release. A member marked
*in-process* has no route; its REST form is in [Routes](rest.md#routes).

A setting for the whole process, not for one session, has two homes, and
this release keeps both. The logging, the file record and the outcome of an
exception are module functions of `lumascope` (`configure_logging`, `read_file_record`,
`outcome_of`). The UI thread's dispatch and the user's settings file are
static members of `ScopeSession` (`set_ui_dispatcher`, `post_to_ui`,
`post_state_to_ui`, `report_uncaught`, `load_user_settings`,
`user_settings_file`), called on the class, not on a session.

A waiting form waits for its work to end, with no bound of its own: its
bound is the `start_` form's `Operation`, `start_x(...).result(timeout=...)`.
The six `ProtocolRunner.run_*` members alone also take `timeout_s`, which
raises `OperationWaitExpiredError` (`'still_running'`) as `result(timeout=)`
does, the run going on. `MotionAPI.wait_until_finished_moving` waits for
motion it did not start, so it has no `Operation`. It bounds its wait at
`timeout_s`, 120 s unless you pass another, and when that runs out it raises
`MoveWaitExpiredError` (`'still_moving'`). Both are `TimeoutError`s: the wait
ran out, and the work goes on.

## Outcomes

Everything the API does ends in a return or an outcome, and every outcome is an
exception class under `LumascopeError`. An outcome
raised to you is yours to report; the API has not shown or logged it as a
failure on your behalf. An outcome nobody asked for -- a camera stream that
stalls, a run's file writer that stops -- reaches the outcome listeners
([Hearing outcomes](python.md#hearing-outcomes)).

### Kinds

Each outcome class is of one kind:

| Kind | Means |
|---|---|
| refusal | Nothing was done: the request was wrong, or the scope's state did not allow it. |
| fault | Something broke while it was being done. |
| notice | Nothing failed and nothing was refused, but you should know: a value set at the hardware's limit, a move someone stopped. |
| quiet | An expected answer that needs no report: a wait that ran out. |

In Python each kind is a base class to catch (`Refusal`, `Fault`, `Notice`,
`Quiet`); over REST it is the problem's `kind`.

A notice also has a level, `notice_level` (`NoticeLevel`): `warning` when its
case can lose a run or its data, or leaves the scope unable to do what it is
asked until someone acts; `caution` when it may slow or degrade the work;
`none` when it only reports. A display heads a notice `Warning: <title>` or
`Caution: <title>` at those levels, and with the title alone otherwise; that
string is a notification's `heading`, in Python and on REST's `outcome` event.

### Reasons and causes

Every outcome carries a `reason`, the code your
program branches on. Every refusal and quiet outcome carries a `cause`:
whether the same request could succeed later. So does a notice that ends
your call, such as a stopped move; a notice that is only reported has none.

```python
from lumascope import PositionOutOfRangeError, RefusalCause

try:
    scope.motion.move_z(1_000_000)          # far beyond Z's travel
except PositionOutOfRangeError as refused:
    assert refused.cause is RefusalCause.REQUEST
    print(refused.reason, '--', refused)    # the reason, then the words a person reads
```

| Cause | Means | Retry? |
|---|---|---|
| `RefusalCause.STATE` | The scope's state refused it: a run is live, an axis is not homed. | Yes, once the state has changed. |
| `RefusalCause.REQUEST` | The request cannot succeed as sent: a bad argument, hardware this scope lacks. | No; change the request. |
| `RefusalCause.RESTART` | Nothing succeeds until the application restarts: a part is disconnected, the session is closing. | No. |

Over REST a problem carries the cause as `cause`, its value (`state`,
`request`, `restart`), and it decides the status, `409`, `422` or `503`; a
fault is `500` ([Problems](rest.md#problems)).

### `Raises:` is the contract

Each member's docstring lists what it may raise,
by class and reason; a member that raises nothing says `Nothing.`. The reference
shows each member's list, and for a route the REST status of each reason. Every
outcome class, with each reason's cause and status, is under
[Outcomes in the reference](../api-reference.md#outcomes).

### Refusals every member shares

Two refusals are made where every member is
entered, so no member lists them:

- An argument of another type than the member declares is refused
  `ArgumentTypeRefusedError` (`'wrong_argument_type'`).
- A value outside a closed set -- an axis name, an image mode, an output
  format -- is refused `ArgumentRefusedError` (`'not_offered'`), its `offered`
  listing what is.

A number that is not finite -- NaN or an infinity -- is refused by the member
that takes it, `ArgumentRefusedError` (`'not_a_number'`; a setting written by
path, `SettingRefusedError` with the same reason), and its `Raises:` lists it.
A number setting written by path with something that is not a number at all,
a word say, is refused `'not_a_number'` too.
Over REST a number that is not finite is refused before the member runs
(`'invalid_request'`). A number outside its fixed rule is `'out_of_range'` at
either door, with `limits`, its `min` and `max`, when the rule includes both its ends. A rule with
one end, or an end the value must be past (`auto_gain.target_fraction.fluorescence`,
above 0 and at most 1), leaves `limits` null: the rule is in the `detail`'s
words, and an argument's refusal also says it in `takes`.

```python raises=ArgumentTypeRefusedError:wrong_argument_type
scope.motion.move_z('5000')                 # a str where a float is declared
```

```python
from lumascope import ArgumentRefusedError

try:
    scope.motion.axis_limits('W')       # no axis W
except ArgumentRefusedError as refused:
    assert (refused.reason, refused.offered) == ('not_offered', ('X', 'Y', 'Z', 'T'))
```

```python raises=ArgumentRefusedError:not_a_number
scope.motion.move_z(float('nan'))           # refused by move_z itself
```

### Remedies

An outcome that LumaViewPro can answer itself, on your say-so,
carries that action as `remedy`: its name (`RemedyName`:
`recover_file_writer`, `repair_camera_driver`) and the words of the offer.
An outcome whose answer is your own call, such as a home before a move
(`'position_unknown'`), has `remedy` None, and its words say what to do. Take a remedy through
`session.apply_remedy(outcome.remedy.name)`, the one door to every remedy and the
one place its name becomes an action. The remedy still decides whether it
applies now. It answers a `RemedyAnswer`, the remedy's own answer in its own
field: `images_given_up` for `recover_file_writer`, `usb_bindings` for
`repair_camera_driver`.

An exception you caught carries the same facts. `lumascope.outcome_of(raised)`
returns the `Outcome` the API reports for it, the one a listener would be
told: its `kind`, `title`, `notice_level`, `reason`, `remedy` and
`shown_words`, the words a person reads. It takes any exception, one the API
does not declare included, and raises nothing. So a caught outcome is
answered as a heard one is: when its `remedy` is not None, through
`session.apply_remedy(lumascope.outcome_of(raised).remedy.name)`.

## Bringing a session up

Every host brings a scope up, and closes it, in one order: LumaViewPro at
launch, the REST server as it starts, and a script as
[Bringing a session up in Python](python.md#bringing-a-session-up-in-python)
shows. A script waits for each step on its own thread. A program with a
window keeps its UI thread free, so it takes each step in its `start_` form
and is told on the UI thread when the step ends. On that thread every member
that waits for the scope is refused (`'wait_on_ui_thread'`); `shutdown` is
not, and would hold the window ([The UI thread stays
free](window.md#the-ui-thread-stays-free)).

| Step | A script | A window |
|---|---|---|
| How a callback reaches the UI thread | Nothing to set: a callback runs on the thread that made it. | `ScopeSession.set_ui_dispatcher`, once for the process, before any session; then the window's own callbacks hand their work on with `ScopeSession.post_to_ui` or, for a state, `post_state_to_ui`. |
| Bring the scope up | `ScopeSession.create`, which returns the session. | `ScopeSession.start_window_bring_up`, a window's own bring-up, which returns at once with an `Operation` that settles with the session, or with what stopped bring-up, which the listener has heard; what it knows at the call (no dispatcher set) it raises there, heard first. `create` is refused on the UI thread once the dispatcher is set. |
| The user's settings | `ScopeSession.load_user_settings(root)`, handed to `create`; a file it cannot use is refused, since a script has nobody to ask. | Left out of `start_window_bring_up`, which reads them on the bring-up thread: a file it cannot use is set aside untouched and the scope comes up on the shipped defaults, saving nothing (`bring_up_record.settings_set_aside`) until the person answers. |
| Hear what it reports | `create(outcome_listener=...)`, heard from before the scope is built, so bring-up's own outcomes reach it. A raise from `create` is reported to it before it reaches the caller. | The same keyword to `start_window_bring_up`. The listener is called on the thread that reported, and hands each outcome to the UI thread before it touches a widget. |
| Load plugins (a host that has them) | `session.load_plugins()`, once, after `create` and before the startup motion: the motion's end starts the session's metrics at the cadence read then, so a plugin that sets it is loaded first. | The same call, on the UI thread once bring-up has settled with the session, before `start_startup_motion()`. |
| The startup motion | `session.startup_motion()`. | `session.start_startup_motion()`, its `Operation`'s done callback the sign it has ended. |
| The objective question | `session.objective_question`, answered with `session.confirm_objective`. | `session.add_objective_question_listener`, added before the startup motion: each question told is put to the person, the answer sent as a request, and a None told closes any box open. |
| Work | Each member called, or started and its `Operation` waited for. | Each of the person's requests through `session.start_request`, which runs it on the session's one ordered worker and reports what it raises, so the window shows the outcome from its listener. |
| The close | `session.shutdown()`, in a `finally`. | `session.start_request(session.shutdown, label=...)`, after the person's earlier requests. The window shows `session.live_work.listed` while the close runs, and is destroyed once the request ends. |

What each step does:

1. `ScopeSession.create` connects the scope and configures it -- the stored
   objective, plate, frame, binning and image mode applied -- with the camera
   streaming. It moves nothing.
2. `session.startup_motion()` runs the startup motion: every axis
   homed, then the turret moved to slot 1, then, on the simulator, Z moved to
   the simulated sample's plane. A real scope is left with Z where its
   board's home ends it (on the LS850, 4000 µm), not at the sample's focus:
   focus before a still ([Motion](motion.md)). `start_startup_motion()`
   starts it and returns its [`Operation`](python.md#operations) without
   waiting. The home holds the scope ([The holders](#the-holders)); a logs
   zip or support report started meanwhile (`start_make_logs_zip`,
   `start_make_support_report`) shares its lane, and waits for the motion to
   end. Until an
   axis is homed, a move and a run are refused `'position_unknown'`
   ([Homing is required](motion.md#homing-is-required)).
3. A new install does not yet know which objective is mounted. Until its
   question is answered (below), everything that needs the objective's scale
   or step is refused `ObjectiveUnknownError` (`'objective_not_confirmed'`, or
   `'slot_unassigned'` on a scope with a turret):
   a saved still, a recording, a run, a jog and its step, and a center-on.
4. A home that fails is not raised: it is reported as an outcome
   ([Hearing outcomes](python.md#hearing-outcomes); over REST an `outcome`
   event), and the motion ends there, without the turret move. Read
   `scope.motion.axes_without_position` before you trust a position.
5. `session.shutdown()` finishes what the session is doing, then turns the
   LEDs off, stops motion and disconnects
   ([Shutting down](python.md#shutting-down)). On a UI thread it would hold
   the window for as long as `live_work` lists anything, which is why a window
   sends it as a request.

LumaViewPro and the REST server (`python -m lumascope.rest`) run the startup
motion before a client's first call, and still serve after a failed home, so a
client can home again.

### The plate, the objective and the model

- **The catalogs.** The installation's plates and objectives are
  `scope.all_labware` and `scope.all_objectives`, in the order they are
  offered. Each record carries the `id` `select_labware` or `select_objective`
  takes. `scope.labware` and `scope.objective` look one up by it, and
  `scope.labware` also takes a name a plate has retired. A name the catalog
  does not hold is refused `CatalogNameRefusedError`, whose `offered` lists the
  names it does hold.
- **The plate** is chosen by `select_labware`, which returns the plate
  selected.
- **The objective** is chosen by `select_objective`
  ([The turret](motion.md#the-turret)). On a scope with a turret, it is the
  assignment of the slot in the light path, set by `assign_turret_objective`.
  `session.objective_id` raises `ObjectiveUnknownError` while the objective in
  the light path is unknown, its reason saying why (`'slot_unassigned'` while
  the slot holds none).
- **The objective question.** Where nobody has said which objective is in the
  light path, the session asks rather than guesses. `objective_question`
  answers the question owed, or None while none can be asked (a run or a
  control session holds the scope, the turret is between slots), and
  `confirm_objective` answers it. A window follows it with
  `add_objective_question_listener` (`objective_question` on the event
  stream), told the startup motion's answer at its end and each change of the
  answer after, whatever caused it.
  `current_slot_objective_question` always answers, proposing the objective the
  scope already knows once one is confirmed, so a script that confirms
  whatever is asked needs no branch. On a
  turret scope, binding a slot with `assign_turret_objective` is the same
  answer.
- **The pixel size and field of view** follow from the objective and the
  camera, and refuse with the same cause while either is unknown. A display
  reads both as a state: `runtime_state.optics_status` answers the objective
  and the field of view, each its value or the refusal that says why it is
  unknown, raised to no one. It follows them with
  `runtime_state.add_optics_listener` (`optics` on the event stream), told
  the answer now when it is added and each change whatever caused it -- a
  turret move, an assignment, a selection, a binning or a frame edit -- so it
  needs to know none of the causes and reads nothing first.

Some scopes report their model and some do not. For one that does not,
`select_model` stores the model it is brought up as next time. The running
model never changes: a model that is not the running one is reported as
`'scope_model_deferred'`, waiting for the next start. A scope whose board names
its model (`scope.channel_identity.model_named_by_board`) runs as the board's
model at every start. So `select_model` there is refused
(`SettingRefusedError`, `'model_named_by_board'`), and nothing is stored.
`session.selected_model` is the stored model, `scope.channel_identity.model` the
running one, and `session.model_at_next_start` the model the next start runs
as while it differs from the running one, else None.

```python model=LS850T
# On a simulated LS850T:
print([plate.id for plate in scope.all_labware])        # every plate offered
print(scope.labware('384 well microplate').columns)     # 24
print(session.select_labware('384 well microplate'))    # the plate selected, as labware_id reads it
question = session.objective_question
if question is not None:                                # which objective is in slot 1?
    # On a real scope, name the objective mounted: one of question.choices.
    session.confirm_objective(question.proposed, slot=question.turret_slot)
print(session.objective_id, scope.runtime_state.pixel_size_um)
```

### One session per scope

A real scope is opened by one session at a time:
while LumaViewPro, a REST server or another script drives the microscope, or
another real scope is open in the same process, `create(..., simulate=False)`
is refused `ScopeInUseError` (`'scope_in_use'`) with nothing opened; its
`held_by` names the other program holding the scope, its process id and
command line, when one is found. A
simulated scope takes no such lock. LumaViewPro and the REST server also run
one at a time on a computer, simulated or not: a second one says another is
already running and does not start; its log names the port, the system's
error and the program holding it
([Serving it](rest.md#serving-it) has the lock's port).

A computer drives one Lumascope: each board is the first of its kind the
computer lists on USB, the camera too, and no member chooses among several.

## Who may act

### The control session

A client that must not be interfered with -- a plate
reader running a long experiment, an integration that owns the scope -- takes
the control session. Its routes are [The control session](rest.md#the-control-session).

- **While it is held**, only work in it writes to the scope: every other
  caller's command, setting, file, run, recording, home or diagnostic is
  refused `ControlSessionRefusedError` (`'control_session_held'`), naming the
  session. Turning the LEDs off is a write, not a stop: `leds_off()` from
  outside it is refused.
- **What passes.** A stop is never refused and needs no session; in Python it
  is made outside the block. The display preferences stay open to everyone
  (the GUI's own: `show_tooltips`, `show_step_locations`, `live_view_fps`,
  `capture_shown_s`, `focus_score_enabled`,
  `preview_host_downscale`; written by path, they change nothing but
  LumaViewPro's window). Making a protocol (`create_empty_protocol`,
  `new_protocol`) writes nothing to the scope, so it passes; editing one,
  running one and, over REST, forgetting its handle are writes, refused. A
  client outside the session holds the handles it made until the session
  ends.
- **Renewal.** Any call in it renews it. A holder that waits longer between
  calls renews it with no other call, `session.renew_control(control_session_id)`,
  refused `control_session_ended` once the session has ended.
- **Ending.** `end_control` ends it, and stops a run or recording taken in it.
  It also ends when its holder goes silent: once 180 s pass with no call in it
  and nothing it started still running (a move, a run, a recording), the next
  caller it would refuse ends it instead.
- **An ended session.** Work naming a session that has ended, or was never
  issued, is refused `'control_session_ended'`: `acting_in_control` and
  `end_control` with its id.
- **Taking it back.** The person at the scope can take it back without the id
  (`take_back_control`, in-process only).

```python
taken = session.take_control('plate reader')          # the id goes to the taker alone
control_session_id = taken.control_session_id
with session.acting_in_control(control_session_id):
    scope.motion.move_z(100)                          # work in the session
print(session.control)                                # who holds it, and since when
```

The `with` block covers the thread that entered it, and the lane work its
calls hand on. A thread your program starts inside it, and an operation's
done-callback, are outside the session: their writes are refused
`'control_session_held'`, the session's own holder's included. A thread of
yours that writes enters its own `acting_in_control(control_session_id)`.

```python raises=ControlSessionRefusedError:control_session_held
scope.motion.move_z(200)                    # outside the session: refused while it is held
```

```python
ended = session.end_control(control_session_id)     # ends it, and stops a run or recording taken in it; answers the ControlSession that was held
assert session.control is None
```

`take_control` itself is refused, `ControlSessionRefusedError`, while anything
of anyone else's is under way, the work still finishing named in its own words:

| Under way | Reason |
|---|---|
| another control session | `'control_session_held'` |
| work holding the scope; a run still ending; a recording closing its file | `'scope_held'`, naming it |
| a setting or a file being written | `'write_in_flight'` |
| a finished run's images or video | `'files_writing'`; `'files_writing_stalled'`, with the writer's recovery |
| a build | `'post_processing_running'` |

### The holders

A run, an autofocus, a recording, a diagnostic and a home each
hold the scope for their length. A command that would change what one is doing
is refused `HardwareCommandRefusedError` (`'scope_held'`), its
`holder` naming the work and, for a run, `holder_trigger` the host that started
it (`gui`, `rest` or `api`; None for any other holder). A recording refuses only
what would falsify its frames: the frame size, the binning, the image mode,
the turret, a light of an LED that is dark or at 0 mA, or the shown channel.
It leaves gain, exposure, focus and a lit LED's current open. What holds the scope now is `session.live_work`
(`session.live_work.has(WorkKind.HOME)` asks after one kind of work) and
`session.held_by_other()`, and `session.status` answers it with the rest of the
scope's state (`GET /api/v1/status`, the read a client makes first).

A diagnostic holds the scope with `session.diagnostic_claim()`, in-process,
for the length of a `with` block. The one run that runs inside it is an
autofocus handed the block's claim, `start_autofocus(channel, claim=claim)`.
Its outcomes are muted, as an unattended run's are, and the focus it finds
is saved nowhere.

```python tier=realistic
# On the simulator's realistic tier, where a home takes seconds:
homing = scope.motion.start_home()
```

```python raises=HardwareCommandRefusedError:scope_held
scope.motion.move_z(100.0)                  # refused while the home holds the scope: holder home
```

```python
homing.result(timeout=120)
```

### Parts a scope does not have

A command for hardware the scope lacks is
refused before anything moves, lights or is written. Its `missing`
(a `MissingPart`) names the part, in Python and in the REST problem body:
its `part` (a `Part`), with the `axis`, `channel` or `address` that says
which where the part is one of several. A missing Ex589 LED is
`{"part": "channel_led", "channel": "Ex589", "axis": null, "address": null}`.

| Reason | Means |
|---|---|
| `'axis_absent'` | The scope has no such motion part: an axis, the turret, or no motors at all on a manual model. |
| `'not_on_this_scope'` | The scope has no such part: an LED or a channel. |
| `'not_connected'` | A board the model has (a `Board`: the motor controller, the LED controller, the camera) is not connected: it never came up, or its cable was pulled. A board is also a `Part`, by the same value. |

```python raises=HardwareCommandRefusedError:axis_absent
scope.motion.move_turret(2)                 # this scope has no turret: axis_absent
```

### A lost part stays lost

Nothing reconnects a part during a session. A part that is not connected is
named by `scope.unconnected_parts` until LumaViewPro restarts. So
`'not_connected'` is a restart refusal (REST 503). A run that loses a part ends
when it next commands that part: `'camera_disconnected'` when the camera alone
is gone (a recording ends the same way), `'hardware_disconnected'` for any
other board or several. A run refused `'not_connected'` and a run that ends either way name
their boards as data, in `unconnected_parts` on the `ProtocolRunRefusedError`
and on the run's `RunOutcome`: `["led"]` over REST.

A loss is told when work meets it: the operation running ends, and the next
command to the part is refused. A part lost while nothing runs is told to no
outcome listener. A long-lived client reads `scope.unconnected_parts` to learn of it
before its next command.

### Diagnostics

A support or integration script reads what the scope is built from through
`scope.diagnostics`, each read changing nothing. `led_info` and `motor_info`
answer each board's firmware and identity, as the board reported it when it
connected, with each field None when unknown, and all of them with no board
connected.
`read_camera_link()` reads the camera's link live, and
`read_camera_temperatures_degc()` each of its sensors by the camera's own
name; both answer None with no camera connected. `read_usb_census()` lists
every device of a Lumascope's vendors on the host's USB bus, with its driver
and speed.

## State and settings

### The installation

The installation is the folder that holds `data/`, the settings and the
catalogs, and `logs/`. A setting that is installation-only is edited only in
its `data/current.json`, with LumaViewPro and the REST server closed.

- **An installed LumaViewPro** keeps its installation in your Documents
  folder, named for its version: `Documents\LumaViewPro <version>\`. Its
  settings are `data\current.json`, its logs `logs\LVP_Log\`, its captures
  `capture\`. Each version starts its own folder from the shipped settings,
  REST off. To keep your settings, copy the earlier version's
  `data\current.json` into the new folder with LumaViewPro closed; its
  `live_folder`, stored whole, still names the earlier folder's `capture\`.
- **A program run from source** has the source folder, the one holding
  `lumaviewpro_qt.py`, as its installation
  ([Where it runs](python.md#where-it-runs)).

### Settings by path

A setting is named by its dotted path into the settings
-- `video.max_fps`, `zstack.range_um` -- and read and written through the
session. A write is judged before it is stored: a value outside its range is
refused, and the refusal names the path and the range. A value past a limit of
the attached hardware is set at that limit and reported instead
([Intent and what was delivered](#intent-and-what-was-delivered)).

```python
session.set_setting('video.max_fps', 30)
assert session.setting('video.max_fps') == 30
print(session.setting('video'))         # a whole block, as a dict
```

### A channel's settings

A channel's settings are one record,
[`ChannelSettings`](../api-reference.md#ChannelSettings).
`session.channel_settings(channel)` reads them all.
`session.set_channel_settings(channel, ...)` writes any of them, judged whole:
every field named is stored, or none. It answers the record as stored. A
field left out is left as it is; None is a value (`acquire=None` stops the
channel acquiring). A control the channel does not offer reads None, and a
write of it is refused `'not_offered'`: transmitted light (BF, PC, DF) offers
no Sum (`frames_summed`) and no False Color, luminescence no auto-gain.

A write to the shown channel's gain, exposure or current is on the camera and
its LED when it returns, whichever member makes it: this one,
`apply_channel_settings` with a protocol's Layer Settings, or a step visited.
A write to a channel not shown is only stored, and is used the next time that
channel is shown or captured. While a run or a diagnostic holds the scope, a
write is only stored, and the shown channel's settings go to the camera and its
LED when the run or diagnostic ends. While a home holds the scope, a write that
would change the shown channel's camera or LED is refused. Through this member
or `apply_channel_settings`, the camera and LED take the shown channel's write
before it is stored. If either refuses it, the value is not stored: the write
raises (`CameraSettingFailedError` for the camera), and the channel keeps the
value it had.

```python
bf = session.set_channel_settings('BF', illumination_ma=5, gain_db=2.0)
assert session.channel_settings('BF') == bf
```

```python raises=SettingRefusedError:out_of_range
session.set_setting('video.max_fps', 300)    # out_of_range: at most 200
```

A control drawing a setting reads what it takes first, from the rule the
write judges by: `setting_range(path)` answers its `limits`, the ends a write
takes (None for a setting with no closed range of numbers), and its
`choices`, the values a picker offers (a closed set's members, or the values
LumaViewPro offers for a number, any other within the limits still written).

```python
fps = session.setting_range('video.max_fps')
assert (fps.limits.min, fps.limits.max) == (0, 200)
assert session.setting_range('image_output_format.live').choices == ('TIFF', 'OME-TIFF', 'JPG')
```

A setting that a member owns is written only through that member, since the
member also applies it: `binning` is the camera's (`scope.camera.set_binning`),
`microscope` the session's `select_model`. Writing it by path is refused
`SettingRefusedError`, reading it `ArgumentRefusedError`, both `'has_member'`,
`member` naming the member to call; the reference's
[Settings](../api-reference.md#settings) table names each setting's read. A
member's read is the setting's one answer, in the member's own shape:
`frame.native_width` is read through `scope.camera.frame_size`, which
answers the size after binning. A setting only the host changes
(`live_folder`, `protocol.filepath`, `motion.acceleration_max_pct`) reads by
path, and its write is refused `'host_only'`. A setting only the installation's
settings file sets (`rest_api.enabled`, `debug_mode`) reads by path, and its
write is refused `'installation_only'`. The reasons a path write is refused
-- `'has_member'`, `'host_only'`, `'installation_only'`, `'not_a_setting'`,
`'block'`, `'not_a_number'`, `'wrong_kind'`, `'out_of_range'`, `'not_offered'` -- are
[`SettingRefusedError`'s](../api-reference.md#SettingRefusedError).

```python raises=SettingRefusedError:has_member
session.set_setting('binning', 2)       # has_member: scope.camera.set_binning
```

A listener hears every accepted write, with the paths it changed:

```python
changed = []
session.add_settings_listener(changed.append)
session.set_setting('video.max_fps', 60)
assert ('video.max_fps',) in [c.paths for c in changed]
session.remove_settings_listener(changed.append)
```

A channel's fields are heard under their `ChannelSettings` names:
`frames_summed` as `<channel>.frames_summed`, `focus_z_um` as
`<channel>.focus_z_um`. The reference's
[Settings table](../api-reference.md#settings) lists every path.

### Intent and what was delivered

A setting keeps the value asked for, even
when the hardware delivers less; the member that drives the hardware answers
what it delivered. An LED board drives in steps -- whole milliamps on the
EL-0940's field firmware, tenths on its 5.0 firmware, about 3.29 mA on the FX2
models -- so `led_on` answers the current it
commanded, the nearest step. A camera snaps or quantizes a gain or an exposure, so
`set_gain_db` and `set_exposure_ms` answer the value now in effect. A stored
gain or exposure outside the camera's range stays stored. What the camera would
be given for it is `scope.camera.applied_gain_db_for(gain)`,
`applied_exposure_ms_for(exposure)` and `applied_auto_gain_for(...)`.
Bring-up reports a stored value it clamped (`'channel_setting_clamped'`). A gain,
exposure or black level asked of the camera directly outside its range is set
at the range's end, and the call reports it (`'value_clamped'`).

A channel's gain, exposure or current written past the camera's range or the
LED board's maximum, or a sum above 100, is stored at the limit. It is reported
the same way, once for the write. The program's own signal is the answer: the
record stored, at the limit. The `'value_clamped'` notice is for a person, and
over REST it arrives only as an `outcome` event, never in the answer. A run's step past one runs at the limit, and
its images and run folder record the value used. The protocol keeps what it
says, and the run reports the steps once when it starts.

```python
assert scope.illumination.led_on('BF', 10.37) == 10.0      # the board's step
scope.illumination.leds_off()
applied = scope.camera.applied_gain_db_for(999.0)
assert applied.clamped and applied.applied_db == scope.camera.setting_limits.max_gain_db
```

### What the settings hold, and what they do not

`session.settings_snapshot`, a property,
answers a copy of every setting, for work that must not see a write made while
it runs (in-process; a REST client reads a setting by its path). Positions, the lit LED and the camera's live values are not settings:
each is read from its owner.

## Units and coordinate frames

An argument's or field's unit is the last part of its name: `z_um`,
`exposure_ms`, `gain_db`, `illumination_ma`, `period_s`, `arrived_ns`. A time
whose name says no unit, a `timeout`, is seconds. A setting path follows the
same rule: `zstack.range_um`, `protocol.period_minutes`.

### Two frames

The stage moves in **stage micrometers**, each axis measured
from where it homes; X and Y count from the stage's bottom-right, so a larger
stage X is further left on the plate. Z counts up from the bottom of its
travel. A plate is addressed in **plate
millimeters**, X and Y from the plate's top-left corner. The two are related by
the plate's geometry and the **stage offset**, where the plate sits on the
stage.

```python
print(session.labware_id)                                   # the plate selected
print(scope.runtime_state.stage_offset)               # where it sits on the stage
plate = scope.runtime_state.stage_to_plate(60000.0, 40000.0)   # stage um -> plate mm
stage = scope.runtime_state.plate_to_stage(plate.x_mm, plate.y_mm)
assert round(stage.x_um) == 60000 and round(stage.y_um) == 40000
```

Both conversions use the selected plate and the live offset unless you name
another (`labware_id=`, `stage_offset=`). A conversion is not a range check: a
position off the stage's travel converts, and the move to it is refused. A protocol carries its own plate, and
its steps' X and Y are in plate millimeters on that plate; a run keeps the
offset it started with.

Moving X and Y in plate terms is motion.md's
[Moving in plate terms](motion.md#moving-in-plate-terms).
