# Python

What a Python caller in the same process uses and a REST client does not:
bringing a session up, logging, hearing bring-up and outcomes, live frames,
events and listeners, and operations. A still as an image,
`session.capture_still`, is [A still](captures-and-files.md#a-still).

## Bringing a session up in Python

### Where it runs

The API is the `lumascope` package in LumaViewPro's
source, not published to PyPI; the installed app keeps it inside its program file, where no other
Python reaches it. Get the source and run its install script, as
[Getting started](getting-started.md) walks it
(Python 3.12 or 3.13): the script makes `lumascope` importable by the Python
it installed into, and that Python runs your program. On macOS and Linux the
script installs into `venv/` in the source folder, so run your program with
`venv/bin/python`; on Windows into `venv\`, so run it with
`venv\Scripts\python`. A Python it did not
install into fails at the import, `ModuleNotFoundError: No module named
'lumascope'`. A Python older than 3.12 is refused at the import before
anything else loads, `PythonBelowFloorError` (a plain `Exception` the import
itself raises, not a `LumascopeError`, so caught as `Exception` around the
import: nothing can be imported from a package that refused to), whose words
name the version running and the one needed. A Python whose installed packages are not the ones
`requirements.txt` pins is refused at the import, `'packages_not_as_pinned'`.
The refusal names each package, the version installed, the version pinned and
the install script. When that Python can install into itself, it also gives the
pip line that fixes it. Re-run the install script after a pull. Your own
packages install into the same Python (`venv/bin/python -m pip install ...`);
one that moves a pinned package to another version makes the import refuse,
so a program that needs its own environment drives the scope over
[REST](rest.md) instead. The source folder, the one
holding `lumaviewpro_qt.py` and `data/`, is your program's installation
(`root` below), and the shipped live folder `./capture` is under it. The logs are under the
source folder `lumascope` is imported from ([Logging](#logging)).

### Settings

A LumaViewPro installation keeps the user's configuration in
`data/current.json`, the live file, and ships `data/settings.json`, the template
a new key's value comes from. `ScopeSession.load_user_settings` reads the user's
configuration as LumaViewPro does: the live file, checked against the template,
repaired, and completed with keys newer releases added. Where LumaViewPro would
fall back to the template and ask, it refuses: a `current.json` it cannot use is
`SettingsFileError`, and a folder that is no installation `ArgumentRefusedError`
(`'not_an_installation'`).
A source folder that LumaViewPro has never run in has no `current.json`: the
template is read instead, and the first saved write creates the file.
Each call reads the files afresh, so the dict it answers is yours. A plugin
inside a running LumaViewPro reads the session's settings with
`session.setting(path)`. Settings are an argument of `create`, never read
behind your back.

```python bringup
from lumascope import ScopeSession

root = '.'                                   # the LumaViewPro source folder, which holds data/; here, the working folder
settings = ScopeSession.load_user_settings(root)
session = ScopeSession.create(
    settings,
    installation_path=root,                  # the installation the scope is built from
    simulate=True,                           # False (the default) opens the real hardware
)
session.startup_motion()                     # the startup motion: home, then the turret
scope = session.scope
assert not scope.motion.axes_without_position  # a failed home is reported, not raised
question = session.objective_question      # a new install: which objective is mounted?
if question is not None:                     # until answered, a saved still and a run are refused
    # On a real scope, name the objective mounted: one of question.choices.
    session.confirm_objective(question.proposed, slot=question.turret_slot)
```

The order every host keeps, bring-up to close, with a window's form of each
step beside a script's, is [Bringing a session up](concepts.md#bringing-a-session-up).

`root` is `'.'` here, so the program runs from the source folder, as the
examples do. A script kept elsewhere names the source folder in full
(`root = '/home/me/LumaViewPro'`, or `r'C:\Users\me\LumaViewPro'`
on Windows). `create` may leave `installation_path` out: None is
the checkout `lumascope` is imported from, whatever folder the program runs
in.

`create`'s other keywords are
[its reference's](../api-reference.md#ScopeSession.create).
`startup_motion(skip_motion=True)` runs no startup motion at all.

### What `create` reads from the settings

The session holds its own copy of
the dict you pass: `create` changes nothing in it, and a write into it afterwards
changes no setting; `session.set_setting(path, value)` does. The copy is
completed from the template, and each of its values is judged as a write of it
would be: a value outside its range is refused (`SettingRefusedError`, naming
the path), never clamped. When the motor board names its model, the scope
runs as the board's model at every start. `settings['microscope']` is left as
it was saved (`session.selected_model`), for a scope that does not report its
own ([Bringing a session up](concepts.md#bringing-a-session-up)).
`settings['simulator_tier']` picks the simulator's fidelity
([The simulator](simulator.md#the-simulator)).

### Saving

Given `settings_file`, the session saves every accepted write
itself, within a second and at shutdown, once the scope is up. While the
settings are provisional (`session.bring_up_record.settings_set_aside` is
not None), or when the scope found no hardware at bring-up, writes are kept
unsaved; while provisional the session says so once
(a notice, `'settings_provisional'`), and with no hardware it
logs it. Without `settings_file` nothing is saved, which is what a test or a one-off script usually wants. Pass it,
`settings_file=ScopeSession.user_settings_file(root)`, only when your
program's writes should become LumaViewPro's stored settings: a simulated
session given it saves what it confirmed, a simulated objective among them,
into the installation's own `current.json`.

A script that should leave nothing in the source folder also names its own
live folder and opens no log file. Its captures go to the `live_folder` in
the settings handed to `create` (the shipped one is `./capture`, under the
source folder). Its logs go nowhere once it calls
`lumascope.configure_logging(log_files=False)` before its first session
call ([Logging](#logging)):

```python
import lumascope
from lumascope import ScopeSession

lumascope.configure_logging(log_files=False)        # before any session call: no log file
session = ScopeSession.create(
    {'live_folder': '/tmp/my_run'},                     # stills and runs go here
    installation_path='.',
    simulate=True,
)
```

The settings handed to `create` need hold only what the script changes; the
rest come from the shipped template. Add `'simulator_tier': 'fast'` for a
simulated scope that takes no time, and `simulated_scope=SimulatedScope(model='LS850T')`
for a model other than the settings' ([The simulator](simulator.md)). End the
script with `session.shutdown()` in a `finally`, as
[Shutting down](#shutting-down) says.

### The host reading

When the session's first startup motion ends, it reads the PC once: memory
available, free space on the save drive, and each other program's share of the
CPU since `create`. On Windows it also reads the PC's GPUs, each typed as
Windows types it: integrated or discrete on a PC with one of each, the discrete
one being the GPU Windows names High performance. A host whose window draws
hands `create` the GPU it draws on (`drawing_gpu`). The reading is
`host_reading`, and `status` carries it. A `'low_system_resources'` notice is reported
then, once, when memory is under 4 GB, free space under 50 GB, another program
over 30% of the machine, or the window draws on the integrated GPU beside a
discrete one. A busy development machine meets it often; a test that hears
outcomes leaves it out by its `reason`.

### Logging

Importing the API configures no logging: your `basicConfig()`,
the root logger and your own records stay yours. The session's first call
(`load_user_settings` or `create`) starts LumaViewPro's log folder,
`logs/LVP_Log` under the source folder `lumascope` is imported from, whatever
`root` names, so a script's logs reach the support report without a line of setup.
LumaViewPro logs everything under one logger, `LVP`, and
the files hang off it. Its main-log records also reach your logging as any
library's do, so a handler on `LVP` captures them. Its level is the setting
`logging.default.level` (shipped `INFO`). `create` applies it, and so does
every write of a `logging.` setting, so a `setLevel` on `LVP` made before
`create` is replaced and one made after may be. To quiet it, set `logging.default.level` (a level's name,
such as `WARNING`) in the settings handed to `create`. Seven trace areas under it write
their own files and do not reach your handlers: `LVP.serial`, `LVP.camera`,
`LVP.api`, `LVP.protocol`, `LVP.autofocus`, `LVP.metrics` and
`LVP.gui_interactions`. Call
`lumascope.configure_logging(log_files=False)` before the first session call to
open no file at all, or `lumascope.configure_logging()` to start the folder before
it. Logging is configured once per process: a call asking for another logging
than the process already has is refused (`LoggingConfigurationRefusedError`,
`'logging_configured_otherwise'`), and changes nothing.

**The support report.** What Etaluma support asks for is
`session.make_support_report(output_dir=...)`: a ZIP of the boards', motors'
and camera's answers, the data folder and the logs, written into `output_dir`.
It takes minutes, and its hardware steps and disk speed test hold the scope as
a diagnostic does; while a run, a recording or anything else holds the scope it
is refused (`DiagnosticRefusedError`, `'scope_held'`, or
`ControlSessionRefusedError`), and nothing is written.
`session.support_report_moves_the_stage` says beforehand whether a report
homes and moves this scope's stage, so a client asks for the stage to
be cleared only then.
`session.make_logs_zip(output_dir=...)` zips the logs, the data folder and the
settings alone, touching no hardware and holding nothing. Each answers a
[`SupportReportSaved`](../api-reference.md#SupportReportSaved), the ZIP's
`path`. Over REST each is its `start_` form, a job, and `output_dir` is a name
in the live folder; the ZIP is downloaded from `GET /api/v1/files/<name>`.
The `start_` forms share one lane with each other and with the startup motion:
one started during the startup motion, or during the other, waits for it to
end.

### Hearing bring-up

Bring-up has happened by the time `create` returns. What
it found -- a camera not found, a stored value replaced, a part missing -- is
reported as outcomes. To hear them, pass your listener to `create`
(`outcome_listener=`). A client that comes later reads the record instead
(each part's `up` and `expected`, False for a part the model does not have,
such as a manual scope's motor board; and `missing`, the parts this scope
should have and lacks). The record's
`substitutions` and `settings_set_aside` name what bring-up replaced:

```python
record = session.bring_up_record
for part in record.parts:
    print(part.board, 'up' if part.up else 'not up')
assert record.missing == ()                # the simulator has every part
```

### A record as a dict

Every record the API answers -- the bring-up record,
`session.status`, a still's record -- has [`to_dict()`](../api-reference.md#to_dict): its fields as a dict, a
nested record a dict, an enum value its string, a sequence a list. A path, a
handle and a running call stay the objects they are, and a key keeps its type:
`session.status.to_dict()['axis_positions']` is keyed by `StageAxis`. So the dict is not
JSON, and `json.dumps` of one holding a path raises; a caller that wants JSON
reads the record over REST. `to_dict()` is for a caller that takes a dict and
not a record, such as MATLAB's `struct()`:

```python
facts = record.to_dict()
assert facts['missing'] == []
print([part['board'] for part in facts['parts']])
```

### Hearing it come up

Bring-up takes a few seconds on hardware. To say what
it is doing while it runs, such as a progress bar or a status line, pass
`on_progress=`, the same callback the support report takes. It is called
before each step, on the thread that called `create`. It is given the
percentage of the steps already done (0, 25, 50, 75) and the step's words (`Connecting the Motor Controller`,
`Connecting the LED Controller`, `Connecting the Camera`, `Configuring the scope`).
A window brings its session up with `ScopeSession.start_window_bring_up` instead, and
`on_progress` is then called on the bring-up thread
([A window on the scope](window.md)).

### Shutting down

Call `session.shutdown()` at the end of every program, in a `finally`. A
process that exits normally without it still turns the LEDs off, stops motion
and disconnects (a process that is killed runs none of it), but waits for no file still being written and, with
`settings_file`, loses a setting written in its last second.

`session.shutdown()` first finishes what the session is doing:
it stops a live run, recording or plugin's run, then waits for their files and any
post-processing to be written. Each item of `session.live_work.work` says what
the close does to it, `at_close`: a run's images whose drive has stopped
answering are given up on, and a plugin's processing of a finished protocol that
has not begun is skipped. Then it turns the LEDs off, stops motion and
disconnects the scope. From its first step, new work that would take the scope
-- a run, a recording, a home, a diagnostic -- is refused `SessionClosingError`
(`'session_closing'`). Once it has closed, every command is refused
`'scope_disconnected'`. It waits for the work's files with no time limit.
`discard_pending_video()` drops the video frames still queued, so a close stuck
behind a slow disk can end. A second call during the close waits for it.

```python
from lumascope import SessionLifecycle

session.shutdown()
assert session.live_work.lifecycle == SessionLifecycle.CLOSED
```

## Hearing outcomes

Every outcome the API reports rather than raises is delivered to every
outcome listener in the process, as a
[`Notification`](../api-reference.md#Notification). That includes an outcome
nobody asked for, and a notice that answers a call you just made (`solicited`
True), such as the model saved for the next start. `shown` is whether it is for
display now. An outcome muted when it happened -- during an unattended run (a
scan or a protocol, or a run under a `claim=`), at
shutdown, or the same title shown less than 10 s before -- arrives with `shown`
False. It arrives again, with the same `outcome_id` and `shown` True, if it is
later shown. A program that displays opens only the shown ones; one that records keeps
them all. Each carries the outcome's `reason` and `cause`, so a listener
branches on them as a caller does on a raised refusal. A report made with no
outcome behind it has kind `unclassified` and no `cause`. A quiet outcome is
never delivered. `fatal` marks one that reaches a person even while an
unattended run mutes the rest. A notice also carries its `notice_level`
(`warning`, `caution` or `none`; None for any other kind), and a display heads
it with `heading`: `Warning: <title>` or `Caution: <title>` at those levels,
else the title. `interrupts` says whether a display holds the window until
the person has read it: True for a fault, a refusal, a `warning` notice, one
that offers a `remedy`, and an `unclassified` report; False for a `caution` or
`none` notice, whether or not someone asked. Over REST the `outcome` event
carries both, `heading` and `interrupts`, as fields.

```python
heard = []

def on_outcome(note):
    heard.append(note)
    if note.shown:
        print(note.kind, note.heading, '--', note.detail)

session.add_outcome_listener(on_outcome)
```

Over REST every notice, and every outcome nobody asked for, is an `outcome`
event on the event stream, sent once, at its first delivery: a muted one shown
later is not sent again. A refusal or fault that answered a call is not sent,
its asker having had it as the call's answer ([REST](rest.md)).

## Live frames

`scope.imaging.add_frame_listener(listener)` hands each frame
the camera delivers to `listener(frame)`, a read-only
[`Frame`](../api-reference.md#Frame) (`image`, `seq`, `stored`, `arrived_ns`,
`wall_ns`, `significant_bits`, `chunks`), on the camera's own
thread. A listener has 24 ms per frame: one that overruns its budget or raises
30 frames in a row is removed, and an outcome says so. Keeping a frame is safe:
it is read-only and no later frame changes it, so draw on a copy. Return
quickly.

```python
import threading

arrived = threading.Event()
frames = []

def on_frame(frame):
    frames.append(frame.seq)
    arrived.set()

scope.imaging.add_frame_listener(on_frame, name='guide')
assert arrived.wait(timeout=10)
scope.imaging.remove_frame_listener(on_frame)
```

## Events and listeners

Each change the scope makes is delivered to the listeners registered for it,
and over REST as an event on the event stream -- but a live frame, which the
live view carries, and a run's `frame_captured`, whose images are its files. The
[events table](../api-reference.md#events) lists every event, the member that
delivers it, its record (the one argument a listener is handed; the run
state's listener is handed none and reads `status`) and how it
reaches a REST client. Each `add_*_listener` has its `remove_*_listener`.

```python
import threading

settled = threading.Event()

def on_position(changed):
    if changed.axis == 'Z' and changed.axis_position.state == 'idle':
        settled.set()

scope.motion.add_position_listener(on_position)
scope.motion.move_z(4500.0)
assert settled.wait(timeout=10)
scope.motion.remove_position_listener(on_position)
```

**Threads.** A listener is called on the thread that made the change: the
MOTION lane or the motion monitor for a move, the IO lane for an LED, the camera's
thread for a frame. So a listener
returns quickly, and does not call back into the API and wait. A waiting
member called in one is refused `BlockingCallRefusedError`, reported as the
listener's raise: `'blocking_on_worker'` on a lane's thread, and
`'wait_on_motion_monitor'` on the motion monitor's, the thread that ends every
move. A call that is no waiting form, such as `session.capture_still` or
`scope.camera.set_gain_db`, is not refused on the monitor's thread, but takes its turn on a
lane and holds every move meanwhile: if the lane's own work is waiting for a
move, the call fails when its wait runs out, and so may that work. Nor can
`concurrent.futures.wait` be refused, which is Python's own: called there on
a move still under way, it never returns. Do not close the session or disconnect the scope from a
listener. A status listener may stop the run or the recording it hears begin.
If your program holds a lock of its own while it calls the API, and takes the
same lock in its listener, make it a `threading.RLock`: the listener can be
called on the thread that already holds it. A listener that
starts more work hands it to a thread of your own (an event, a queue). To do
the next thing when a move ends, no listener is needed: chain it from the
move's done-callback, which runs on a thread that may wait.

```python
import threading

finished = threading.Event()

def then(moved):
    moved.result()                 # raises here if the move failed
    scope.motion.move_z(4000.0)    # a waiting form is allowed here
    finished.set()

scope.motion.start_move_z(4500.0).add_done_callback(then)
assert finished.wait(timeout=10)
```

A listener's
raise is reported once and the other listeners are still called, so a listener
need not guard itself. A host with a window tells the process how to reach its
UI thread, and hands each listener's work to it
([A window on the scope](window.md#what-arrives-on-which-thread)); a script
never does.

**A run's events** are the `RunEvents` handlers given to its start:
`scan_started`, `step_started`, `frame_captured`, `scan_ended`, `run_ended`
and `files_written`, in that order, and `video_progress` as a video step
records and writes. `run_ended` comes once the run has let go of the scope, and
`files_written` once its images are on disk: chain the next work from
`files_written`, not from `run_ended`. A composite's `run_ended` comes once its
merge settles, which may be after its `files_written`. A handler's raise is
reported under its event's name. Each handler is handed one argument, its
event's record: `scan_started` a `ScanStarted`, `frame_captured` a
`FrameCaptured` (`image`, `frames_summed`, `frame_significant_bits`,
`frame_white_bits` and `channel`, the channel the frame was taken for), and so on, as `RunEvents`
names each. A still (`manual_capture.start_save_still`) takes
`events` as well and sends `frame_captured` alone, once its file is written.

**Levels and edges.** `session.add_status_listener` is a level: its listener
is called with no arguments once at registration, then at every run-state
change and as each piece of work the status lists ends, and reads `session.status`, so a display that registers late is not
wrong. An event told from a worker of its own is a level too, its first call
made on that worker before any later change: `runtime_state.add_optics_listener`
is told the optics now when it is added, and
`session.add_objective_question_listener` the question now once the first
startup motion has ended. An event fired on the thread that made the change --
position, turret, LED, the shown channel -- is an edge: it hears changes from
its registration on, so read the current value after registering. The settings
event tells a write, the paths it changed, never a value to start from. A run you did not start -- the window's, another
script's -- is `session.last_run()` (`POST /api/v1/last_run`), the last run's
operation, live or ended, None before any run: its progress and its end, not
its per-step events, which stay with its starter.

## Operations

**An Operation** is what every `start_` member returns. It is a
`concurrent.futures.Future`, so `concurrent.futures.wait` and `as_completed`
take it as they take any other. It is typed by what its
`result()` answers: `Operation[RunOutcome]` for a run, `Operation[None]` for a
move or a home, `Operation[tuple[SavedStill, ...]]` for a still and
`Operation[RecordingFinished]` for a recording (its `end_reason`, how long
saving ran on, and the files it wrote). `result()` waits
for the run to let go of the scope and answers its outcome. `done()` says
whether it has, and `progress()` answers where it has got. `stop()` asks it to
stop and returns at once: the run unwinds, puts the scope back, and ends
`aborted`. A run's images keep writing after it lets go: `files` is their own
operation ([A run's files](runs.md#a-runs-files)). `result()` and `exception()` take a timeout; one that runs out raises
`OperationWaitExpiredError` (a `TimeoutError`), and the operation goes on.
`add_done_callback(fn)` runs `fn(operation)` on the callback thread once it is
done, for a program that would rather be told than wait. On the UI thread of
a host with a window, they are refused (`'wait_on_ui_thread'`) until the
operation is done, as every waiting form is; so are they in a position or
turret listener on the motion monitor's thread (`'wait_on_motion_monitor'`). A still's `stop()` does nothing, and a move's or a
home's stop can be refused or fail as `stop_motion()` can.

A member's name says how it returns: `start_x` starts the work and returns its
operation, a bare `x` is the same work waited for (`move_z`, `home`,
`save_still`, `startup_motion`), and `run_x` is a protocol runner's run waited
for (`run_single_scan`, `run_protocol`, ...). Not every `start_` form has a
waiting form; where one has none (`start_hold_axis`), its operation's
`result()` waits. The waiting forms are in-process only. Over REST a run
is a job ([Jobs](rest.md#jobs)). An `asyncio` program waits for one off its
event loop: `outcome = await asyncio.to_thread(running.result)`. A setter
returns its setting as its read answers it after the write, as its `PUT`
answers over REST ([Routes](rest.md#routes)):
`session.set_setting('video.max_fps', 30)` returns `30`, and
`scope.camera.set_binning(2)` the binning the camera holds.

```python
import threading
from lumascope import RunEvents, RunStatus

session.set_channel_settings('BF', acquire='image')
protocol = session.create_empty_protocol()
scope.motion.move_to_well('B2')
session.add_step(protocol, channels=('BF',))         # one step, at B2
session.set_protocol_schedule(protocol, period_s=600.0, duration_s=3600.0)
runner = session.protocol_runner

ended = threading.Event()
events = RunEvents(run_ended=lambda run_ended: ended.set())
running = runner.start_protocol(protocol, events=events)
running.stop()
assert ended.wait(timeout=60)
assert running.result().status is RunStatus.ABORTED
```
