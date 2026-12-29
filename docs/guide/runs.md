# Protocols and runs

Protocols, runs, and post-processing.

### Protocols

A protocol is a list of steps -- each a place on the protocol's plate, a
channel, and how to capture it -- with a schedule. Three members give you one.
`session.new_protocol(...)` builds one over every well of the selected plate,
and `session.create_empty_protocol()` starts one with no steps.
`session.load_protocol(path)` reads a file and puts the scope on its plate. It
is a write, refused under another's control session and when the scope cannot
be on that plate. `new_protocol` and `add_step` capture each channel whose
acquire setting is on (`set_channel_settings`' `acquire`). `add_step(channels=...)`
names the channels instead, one acquiring nothing added as an image step, and
`add_step(protocol, at=PlateLocation(...))` adds the step at a place you name
without moving the stage: give `z_um` a number on a scope that moves Z. A step captures
an image or a video, as its channel's acquire mode says
([`AcquireMode`](../api-reference.md#AcquireMode)). A protocol carries no
stimulation: a file saved by an earlier release that asks for it is refused at
load ([`ProtocolAsksForStimulationError`](../api-reference.md#ProtocolAsksForStimulationError)).

An `add_step` step is a custom step, named `custom<n>_<channel>`, even at a
well's center, and its `well_label` is None. Each file it saves still records
the well it was taken over (`labware.well_label`,
[Saved files](captures-and-files.md#saved-files)). A `new_protocol` step is
named for its well (`A1_BF`).

A scope with no XY stage is on the plate `Center Plate` and runs its steps at
one place: leave out `move_to_well`. A scope with no Z motor runs no
autofocus and no z-stack: a protocol asking for either is refused
`'positions_unreachable'`.

```python
session.set_channel_settings('BF', acquire='image', illumination_ma=5)   # BF is captured by every step

protocol = session.create_empty_protocol()
scope.motion.move_to_well('B2')
print(session.add_step(protocol, channels=('BF',)))     # [0]: the new step's index, here on the protocol's plate
print(protocol.step_records[0])

path = session.save_protocol(protocol, session.live_folder_path('Protocols/guide.tsv'))
assert not protocol.has_unsaved_changes
assert session.load_protocol(path).num_steps == 1
```

```python
session.set_setting('zstack.range_um', 20.0)    # a stack's extent and step are settings
session.set_setting('zstack.step_size_um', 5.0)
plate = session.new_protocol(tiling='2x2', use_zstacking=True)
print(plate.num_steps, plate.tiling)
```

### Z-stacks

Every z-stack is the stored one. `new_protocol` and `add_step` with
`use_zstacking=True`, `apply_zstacking(protocol)` on steps already made, and
the runner's `start_zstack` all read the same settings: `zstack.range_um` and
`zstack.step_size_um`, both in micrometers and shipped 0, so a stack is refused
`'zstack_not_configured'` until both are written, and `zstack.position` (top, center or
bottom: where each step's Z sits in its stack). So a different stack is those
settings written first. A stack is `floor(range / step_size) + 1` slices
(`session.zstack_slice_count` answers it for the settings stored),
`step_size` apart; a range that is not a whole number of steps covers the steps
that fit (9 um at 2 um: 5 slices over 8 um).

A z-stack whose channel autofocuses is focused once: a sweep fired at its
first slice and centered on its reference slice, and the found focus lands on
that reference slice. The reference slice is the slice built at the channel's
focus: the middle slice of a center stack (the lower middle of an even count),
the top of a top stack, the bottom of a bottom stack. Every slice keeps its
distance from that slice (its record's `zstack_offset_um`), whichever of its
slices a caller turned autofocus on or moved.

`update_step` on a slice of a z-stack writes the channel's light and camera
to every slice of that channel in the stack. It writes the live X, Y and
objective to every slice of the stack, every channel. The slice alone takes
the live Z, and its label changes only when `label` is given. Naming another
channel is refused (`'step_value_refused'`). So a caller that updates a slice without
first going to it (`go_to_step`) moves the whole stack to where the stage is.

A file in which one z-stack spans several tiles is read as one stack per tile,
with a warning in the log.

### Editing a protocol

A protocol is edited only through the session (`add_step`, `update_step`,
`rename_step`, `delete_step`, `apply_tiling`, `apply_zstacking`,
`set_protocol_schedule`, `set_protocol_labware`, `set_protocol_file_name_prefix`,
`set_step_autofocus`, `apply_focus_to_channel_steps`,
`point_steps_at_turret_slot`, ...), and each edit is a write, refused under
another's control session. Its records (`step_records`) are read-only, and a
run works on its own copy, taken as its start is asked: an edit made after
that, from another thread, reaches neither the run nor its start's checks.
`protocol_size_advisory(protocol)` answers, before a
run, a `ProtocolSizeAdvisory` for a protocol of more than 10,000 steps, with one
scan's size and a full run's, and None for any other. A run is refused at
its start, `disk_space_insufficient`, unless its save folder has its whole
size free plus the 500 MB every write keeps, and never below 2 GB; a run
with a video step keeps 2 GB more, the room a recording's frames keep free
while they write. A manual recording is refused so below 2.5 GB free, and a
build below 2 GB. A start whose drive's free space cannot be read is
refused `capture_location_unusable`.
`start_go_to_step(protocol, step_index, step_list_revision=...)` moves the
scope to a step: its objective, its X, Y and Z. The index is the one the
caller chose from the list at `Protocol.step_list_revision`, read with it;
a list changed since is refused `step_list_changed`, and nothing moves. A
click on a plate map picks its step the same way: read
`step_list_revision`, then `protocol.nearest_step_index(x_mm, y_mm)` at the
click's plate position (`scope.runtime_state.stage_to_plate`, [Two
frames](concepts.md#two-frames)), None when no step has a place, then go to that index
with the revision read.
`session.start_go_to_channel_focus(channel)` moves
Z to a channel's saved focus: the one an autofocus saves,
`session.save_channel_focus(channel)` saves from the live Z, or
`set_channel_settings(channel, focus_z_um=...)` writes.

A protocol says whether it has changed since it was built, loaded or saved
(`has_unsaved_changes`), and which file it was loaded from or last saved to
(`file_path`, None for one built). Any edit counts, whichever member made it.
The channel settings a save writes into its Layer Settings block do not. Each
read writes the protocol out in memory, so ask it before discarding a
protocol, not in a loop.

### The schedule

The schedule is in seconds in the API: `period_s` between scans and
`duration_s` in all. The protocol file keeps them in minutes and hours. A
period is 0 (one scan) or at least 1 second, and any other is refused
`ProtocolScheduleRefusedError` (`'schedule_not_runnable'`). A duration shorter
than two periods is one scan.

```python
session.set_protocol_schedule(protocol, period_s=600.0, duration_s=3600.0)
assert protocol.num_scans == 6
```

### The protocol file

The protocol file is tab-separated. Its first row is
`LumaViewPro Protocol`, then the version, the period (minutes), the duration
(hours), the plate and the capture root. Then comes a Layer Settings block, a
row of each channel's settings, and then a table of steps under a row naming
its columns. `save_protocol` writes the block from each channel acquiring in
the settings, and that block is then the protocol's (`channel_settings`). The
protocol file a run copies into its folder carries the block the protocol was
last read or saved with. A protocol built in memory and never saved carries no
block of its own, so its run's copy has none.

`X` and `Y` are plate millimeters from the plate's top-left, `Z` stage
micrometers, `Illumination` milliamps, `Gain` dB, `Exposure` milliseconds, and
`Sum` the frames summed. A file of version 2 or later is converted when it is
read. Version 1, and a version newer than this release's, are refused
(`ProtocolFormatError`). A load refuses a plate the installation does not know
(`ProtocolFormatError`). It refuses glass this scope cannot put in the light
path, or a step on a channel it does not have, with the reason a run would give
(`ProtocolRunRefusedError`; `'channel_unknown'` for a channel no release has).
It also refuses a Layer Settings value no channel setting takes
(`'values_out_of_range'`), and a schedule no run could keep
(`ProtocolScheduleRefusedError`). A step's value is the one thing
loading is lenient about: one no run could use is reported when the file is
read, and refused when a run starts. A step's gain, exposure or current past
this scope's camera or LED board, or a `Sum` above 100, is not such a value: it
runs at the limit
([Intent and what was delivered](concepts.md#intent-and-what-was-delivered)).
A step or Layer Settings row that turns on a control its channel does not offer
(a `Sum` above 1 or `False_Color` on transmitted light, `Auto_Gain` on
luminescence) loads with it off, told once (`'protocol_controls_not_offered'`),
and the protocol reads as changed. A protocol that did not come through the
session's `load_protocol` (one built in memory) keeps it, and its run is
refused `'controls_not_offered'`.

`load_protocol` changes no channel's settings. A run does not need them, since
each step carries its own values, but a still, the live view and the next
`new_protocol` or `add_step` take what the channels hold.
`session.apply_channel_settings(protocol)` puts the file's Layer Settings into
them, all or none: each channel the file names takes its row, and every other
channel stops acquiring. A save writes a row only for a channel that is
acquiring, and a row holds no saved focus, display color or video length, so
those stay as they are.

```python
session.set_channel_settings('BF', acquire='image', illumination_ma=5)
path = session.live_folder_path('kept.tsv')
session.save_protocol(session.new_protocol(), path)

session.set_channel_settings('BF', illumination_ma=9)
protocol = session.load_protocol(path)
assert session.channel_settings('BF').illumination_ma == 9    # the load alone
session.apply_channel_settings(protocol)
assert session.channel_settings('BF').illumination_ma == 5    # the file's
```

Over REST it is `POST /api/v1/apply_channel_settings`, its body the handle
`load_protocol` answered: `{"protocol": "<handle>"}`.

### Runs

A run is started by the session's protocol runner and returns an
`Operation` at once:

| Member | Runs |
|---|---|
| `start_single_scan(protocol)` | every step once |
| `start_protocol(protocol)` | every scan of the schedule |
| `start_autofocus(channel)` | an autofocus where the stage is, leaving the stage at the Z it chose (`RunOutcome.autofocus_z_um`) and saving it as the channel's focus (`RunOutcome.focus_written`); under a diagnostic's claim, saved nowhere |
| `start_autofocus(channel, from_the_floor=True)` | Find focus: a sweep from the floor focus (`MotionAPI.floor_focus_z_um`) up to the objective's safe maximum Z (`MotionAPI.max_safe_z_um`), whatever Z the stage stands at, then the autofocus at its best, its first window twice the objective's autofocus half-range either side so a second surface the sweep merged with the first is searched too, ending and saving as above; no move it chooses goes above the safe maximum; a final pass scoring highest there fails the run (`'autofocus_failed'`, its `AutofocusFailedError` carrying `'best_at_safe_max'`), and an objective whose safe maximum is not above the floor is refused (`'no_room_above_the_floor'`) |
| `start_autofocus_all_steps(protocol)` | an autofocus at each step (once per z-stack), each focus found written into the protocol, however the scan ended, when its steps did not change (`RunOutcome.focus_written`); a scan stopped or failed partway reports how many steps it focused (`'focus_kept'`) |
| `start_zstack(channel)` | a stack of the stored range where the stage is |
| `start_composite(...)` | one capture per acquiring channel (two or more, at most one of BF, PC and DF), merged |

```python
from lumascope import RunStatus

runner = session.protocol_runner
started = runner.start_single_scan(protocol)
outcome = started.result(timeout=120)
assert outcome.status is RunStatus.COMPLETED, outcome.message
print(outcome.captures)                     # asked, captured, failed, saturated, dark
print(started.files.result(timeout=60))     # the run's images: written, or how many were not
```

Over REST: `POST /api/v1/create_empty_protocol` answers the protocol's
`handle`; `POST /api/v1/add_step` and `POST
/api/v1/protocol_runner/start_single_scan` take it as `{"protocol": "<id>"}`,
and the start answers its job ([`scan.sh`](../api_examples/scan.sh)).

A run that cannot start is refused before it takes the scope, mostly
`ProtocolRunRefusedError`, its `reason` naming why (`'position_unknown'`,
`'zstack_not_configured'`, `'scope_held'`, ...), or, on a new install,
`ObjectiveUnknownError` (`'objective_not_confirmed'`) until the objective
question is answered ([The plate, the objective and the
model](concepts.md#the-plate-the-objective-and-the-model)). Each start's
`Raises:` lists the rest. Once started, a run
always ends with a `RunOutcome` -- it does not raise -- whose `status` is one of
`completed`, `incomplete`, `aborted`, `failed` or `failed_at_start`, with a
`reason` and the words a person reads. Every `reason` is a
[`RunEndReason`](../api-reference.md#RunEndReason); a `failed_at_start` run's is
one of eight: [`start_failed`](../api-reference.md#reason-start_failed), [`dispatch_refused`](../api-reference.md#reason-dispatch_refused), [`capture_location_failed`](../api-reference.md#reason-capture_location_failed), [`run_dir_init_failed`](../api-reference.md#reason-run_dir_init_failed), [`camera_lane_stalled`](../api-reference.md#reason-camera_lane_stalled), [`save_stalled`](../api-reference.md#reason-save_stalled), [`camera_read_failed`](../api-reference.md#reason-camera_read_failed), [`camera_disconnected`](../api-reference.md#reason-camera_disconnected). The run's own `stop()` ends
it `aborted`, `'stopped'`. A STOP ends it as [Stopping](motion.md#stopping) says.

### A run's files

A run lets go of the scope before its images are on disk:
its operation ends with the run, and `files`, its own operation, once they are
written ([Operations](python.md#operations); over REST, the run's job and its
`files` job, [Jobs](rest.md#jobs)). Read the run's folder, or start the next
run, after `files`. Its result, a
[`RunFiles`](../api-reference.md#RunFiles), names the run's folder (`run_dir`,
None for a run that saved nothing) and counts the run's images:
`status` is `written` when every image captured is on disk, else
`incomplete`, with `not_written` and `not_written_reason`. `written` is the
images on disk, so a folder of two images and its protocol and record says
`written` 2. In a time-lapse each autofocus step starts its next
interval's sweep from the focus it last found, kept in the run's copy; the
protocol you passed keeps its Z.

### Where a run writes

Under the live folder, unless its `parent_dir` names
another:

| Run | Folder |
|---|---|
| a scan or a protocol | `ProtocolData/<date>_<time>`: an image per step and channel, the protocol it ran, a record of each capture |
| a z-stack | `Manual/Z-Stacks/<date>_<time>` |
| a composite | `Manual/Composites/<date>_<time>`; the merged image is `RunOutcome.artifact_path`, None when the merge made none, `merge_reason` saying why; a run that reached its end with every capture and made none ends `failed`, `composite_failed` |
| an autofocus | nothing, unless `save_characterization_data` asks or, left unsaid, the session is in engineering mode: `Autofocus Characterization/<date>_<time>`, the file `RunOutcome.autofocus_data_path` |

A run's video steps record as a manual recording does
([Saved files](captures-and-files.md#saved-files)), and its hyperstacks are built once the run ends.

### A scan's folder

A scan's folder holds, for each step and channel, its image
`<step name>_<scan>.<ext>` on a scope without a turret
(`custom0000_BF_0000.tiff`: step `custom0000_BF`, scan 0; the whole pattern
is below; a step's name is as [Protocols](#protocols) says). It holds the protocol it ran, named for the protocol's file
(`plate1.tsv` for a protocol loaded from or saved to `plate1.tsv`), or
`unsaved_protocol.tsv` for one never saved; a z-stack's is the file zstack.tsv. And it holds `protocol_record.tsv`, one row per
capture after a short header naming that protocol file. A build from the
folder adds `protocol_post_record.tsv`, its record of each output it made and
how, which the next build reads; a client reads what was built from the
build's answer or the listing of the folder each build writes into under
the run's (`ZProject/`, `Stitched/`, ...).

The record's columns are `Filename`, `Step Name`, `Step Index`, `Scan Count`,
`Timestamp`, `Frame Count` and `Duration (s)`. `Step Name` is the step's own
name, the protocol file's `Name` column, never its file's: its label or
well and channel, with its tile and slice. `Step Index` is the
step's row and `Scan Count` the scan, each from 0. `Timestamp` carries its UTC
offset. `Frame Count` is 1 for a still, the frames written for a video step,
and 0 for a capture that left no file. `Duration (s)` is a video step's. A
capture taken with saving off is named `unsaved`.

An image's name is built from its step, in this order:
`[<file name prefix>_]<label or well>_<channel>[_T<tile>][_<objective>][_Slot<slot>][_Z<slice>]_<scan>[_video]`.
The step's `Name` is this without the prefix, the objective, the slot and the
scan.
A tiled step's image carries its tile, `T<row><column>`: rows lettered from A,
columns numbered from 1 (`custom0000_BF_TA1_0000.tiff`); the tile is a place
in the step's grid, not a well. On a scope with a turret it carries the
short name of the objective in the light path when it was taken
(`custom0000_BF_20xCollar_0000.tiff`); without a turret, none. In engineering
mode on a scope with a turret it also carries the slot, `Slot<slot>`
(`custom0000_BF_20xCollar_Slot2_0000.tiff`;
[Saved files](captures-and-files.md#saved-files)). A z-stack's
slice carries `Z<slice>`. A build from the folder appends what it made, as
`_zproj_max` for a maximum projection or `_stitched` for a stitch
([Post-processing](#post-processing)). So a client never builds a name: it
takes them from the folder's listing (`live_folder_listing`) or from the
record's `Filename` column, as [`scan.sh`](../api_examples/scan.sh) does.

### Where a run stands

Where a run stands is its operation's `progress()`, a
[`RunProgress`](../api-reference.md#RunProgress) -- `is_live`, `step_index`,
`scans_remaining`, `run_dir` and the rest. Over REST it is the run's job's
`progress`, as a poll of the job reads it. Its `period_s` is how often the run
scans, in seconds, and None for a run of one scan: a single scan, or a protocol
whose duration is shorter than two periods, whatever the protocol's schedule
says. The scan events' `period_s` is the same answer.
`is_scanning` is whether a scan is running. `next_scan_at` is when the run's
schedule starts its next scan: local time with its offset, to the whole second
(ISO 8601 over REST). It is None while the last scan runs, or once the run has
ended or is ending. Once the run has ended, `step_index`, `num_steps`,
`scans_remaining` and `period_s` are None. Scans are a period apart start to start, the first anchored
at its first capture. A `next_scan_at` in the past means at once, after a scan
that ran past its period.
`behind_schedule_s` is how far the run has fallen behind its schedule, in
seconds. Each scan that takes longer than the period starts the next one late,
and the time lost adds up. It is None while that is under a minute, and once the
run has ended. A run that was behind says so once at its end, whether it
finished or was stopped: a notice, reason `run_behind_schedule`.
`files_left` is how many of the run's writes -- its images and the rows of its
record -- are not yet on disk, from the run's start; it stays the run's own after
the run ends, while its files are still being written, and is None once the last
has landed. `files_stuck_write` names the write the run's files wait on once it
is stuck rather than slow, the moment a new run would be refused
`files_writing_stalled`; None until then.

### Post-processing

Post-processing builds derived files from a run's folder:
[`session.post_processing.build(folder, zproject=..., stitch=..., composite=...,
video=...)`](../api-reference.md#PostProcessingAPI.build) builds the projections first, then the stitches, the composites
and the videos, each group of a run from every frame it recorded or not at all.
Each step of the answer's `built` names the files it made, in its result's
`artifact_paths`. Each build takes only what the one before it in the call carried forward, so
`zproject` and `stitch` together stitch the projections. The
[`z_stack_saved.py`](../api_examples/z_stack_saved.py) example ends with a build: its
stack's maximum projection. Each argument is a record, `ZProject`, `Stitch`
or `Video`, or `composite=True`. Over REST it is `POST
/api/v1/post_processing/start_build` with `{"folder": "<run's folder>",
"zproject": {"method": "max"}}`, answered its job. The same call made
again rebuilds nothing already made, and resumes where it stopped. Its
`artifact_paths` name only what that call made, so a call that made nothing
answers none: what an earlier call built is in the listing of its own
folder under the run's (`ZProject/`, `Stitched/`, ...). A build does
not start while a run, a recording, a home or a diagnostic holds the scope
(`'scope_held'`, naming the holder), or while a run's files are being
written (`'files_writing'`; `'files_writing_stalled'` with the writer's recovery, as a run's
start is told).
Nor does it start on a folder whose drive has less than 2 GB free, the floor a
run starts above (`'disk_space_insufficient'`). A capture and a build never
share the computer: while a build runs or waits on its lane, a run's start is
refused (`'post_processing_running'`), and so is a recording's.

`session.post_processing` also enhances an image (`enhance`), counts cells
(`count_cells`, with saved methods: `save_cell_count_method`,
`load_cell_count_method`; and the ranges a method takes: `cell_count_limits`) and draws graphs of what was counted (`graph`; in-process,
`draw_graph(...)` answers the same figure unsaved, for a window to show).
`build`, `enhance` and `count_cells` each wait for their work. `start_build`,
`start_enhance` and `start_count_cells` start the same work and return its
`Operation` at once, the form a REST client calls and reads as a job. The
operation's `stop()` ends the work: the build finishes the image, group or
frame it is on and begins no other, and the operation raises
`PostProcessingStoppedError` (reason `'stopped'`) naming the files it made,
which stay in the folder and its record; stopped while it waits behind
another build, it never starts. A stitch, z-projection, composite or video
run again makes only what is missing; an enhance runs again under fresh
names, and a stopped count writes no results. A build that had already
failed in part when it was stopped raises that failure,
`PostProcessingFaultError`, saying it was then stopped. Both are a
`PostProcessingFailedError`, so `except PostProcessingFailedError` catches
every way a build ends short. The waiting forms have no stop.

A form that tunes a cell-count method before it counts a folder previews it
on one image, in process: `read_cell_count_image(file_path)` reads the image
once, with its depth, channel and scale, and
`preview_cell_count(image, method)` counts it as `count_cells` would count
that file, answering the outlines and the counts. The default method is
`default_cell_count_method`; `cell_count_size_scale(method, ...)` answers
the scale a method counts at and what its size sliders stand for; and
`graph_options(results, x=..., y=...)` the columns of a results file a graph
can take, and the trendlines the axes chosen so far take. Each runs on the
caller's thread, not behind a build.
