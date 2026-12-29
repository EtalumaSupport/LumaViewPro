# Captures and files

A still, frame validity, which channel a still is, saved stills, and what a saved file holds.

## A still

`session.capture_still(channel)` takes one frame and returns a
`CapturedStill`: the read-only NumPy `image` and its `record`, a `FrameRecord` of
what the instrument was when the frame was taken. `channel` is the shown
channel (another is refused `'channel_not_shown'`), and another LED lit is
refused `'other_led_lit'`. `capture_still()` with no channel takes the frame
with the camera and the LEDs as they are; its record's `held_channel` is still
the shown channel, whose settings the camera holds. A still is taken on the
camera's lane, so it is refused while other work holds the scope
(`'scope_held'`), and while another client holds [the control
session](concepts.md#the-control-session) (`'control_session_held'`). The image keeps the depth the image
mode captures; `force_to_8bit=True` converts it to 8 bits. `frames_summed`
sums 1 to 100 frames (one above 100 sums 100 and reports `'value_clamped'`),
above 1 only under a channel that sums: fluorescence and luminescence do,
transmitted light does not, and a sum under it is refused `'not_offered'`. The
channel judged is the one named, or with none named the one the camera holds;
after a raw camera write the camera holds none, and the still sums as asked.
Whether a save would cut range back to 8 bits -- a sum or a binning in an
8-bit mode, or a JPG of a deeper mode -- is `session.depth_advisories(channel)`,
three hints read from what is stored and held, for a window to show before
anything is captured.
`still.significant_bits` is the image's depth. The record's
`illumination_by_address_ma` is keyed by LED board address; `scope.channel_identity` maps
a channel to its addresses.

Three of the record's words have a near twin, each its own fact. Its
`frame_significant_bits` is the depth each summed frame was delivered at;
`still.significant_bits` is the image's, which a sum raises. Its
`frame_white_bits` is the depth whose full scale the image is shown white at,
a sum's included. Its `frame_id`
is the camera's own frame counter; a judgment's `frame_seq` is the frame's
place in the order LumaViewPro was handed frames, so the two need not
agree. Its `binning` is the factor the frame was delivered at, as
`scope.camera.binning` and `set_binning` name it; the stored setting
`binning.size` holds the selector's label, `'2x2'`, and a label that is not
`NxN` is refused `'binning_size_invalid'`.

The examples on this page run after `startup_motion()`, on a scope with an
XY stage (`scope.capabilities.has_xy_stage`); on one without, leave out the
move.

```python
scope.motion.move_to_well('B2')
session.show_channel('BF')
session.light_shown_channel(True)           # at BF's stored current, 5 mA
still = session.capture_still('BF', measure_saturation=True)
record = still.record
print(still.image.shape, still.image.dtype)
print(record.held_channel, record.exposure_ms, record.gain_db, record.illumination_by_address_ma)
assert record.dark is False                 # lit, and light was seen
assert record.saturated_fraction < 0.98     # measured, because measure_saturation asked
```

Over REST: `POST /api/v1/still`, its body the member's arguments but
`force_to_8bit` (the route answers the camera's own depth), answers the
still's record and then its pixels when the still is taken, never as a job
([The live view and files](rest.md#the-live-view-and-files)).

## Frames and captures

**Frame validity.** After a change -- an LED lit, an exposure set, the stage
moved -- the camera keeps delivering frames that were exposed before the change
took effect. A capture waits by counting frames. Each source of a change has a
count, and a frame counts for a change once that many frames have arrived
since the change (for a move, since its stop):
`scope.capabilities.frame_rules` answers each source's `skip`. A capture waits
until a frame counts for every recorded change, so a capture needs no sleep
before it. A frame is counted as the camera hands it over, the same with a
window or without one, and `scope.imaging.changes_in_force()` answers whether a
frame arriving now would count. A change made outside LumaViewPro (your own
light or shutter) is not recorded: `capture_still(..., exposed_after_call=True)`
keeps only a frame exposed after the call. A
capture never infers validity from pixel content, though a gain or exposure
frame whose own chunk data disagrees with the change is not counted. When the
scope keeps changing past the capture's deadline it raises
`CaptureFailedError` (`'deadline_expired'`). Its other reasons -- no frame, no
fresh frame, a rejected chunk, a record it could not read -- are
[its reference's](../api-reference.md#CaptureFailedError). A recording, manual
or a run's video step, waits the same before its first frame, so it keeps no
frame made before a change was in force. A manual start whose change does not come into force within a capture's
limit is refused, `RecordingRefusedError` (`'changes_not_in_force'`).

**Which channel a still is.** A still is named for the shown channel, and the
camera holds that channel's stored gain, exposure and auto-gain for the frame
and after it, whatever came before: a run, a go-to. It is lit by the shown
channel's LED alone. With another LED lit through `scope.illumination`, a saved
still and `capture_still(channel)` are refused before anything changes,
`HardwareCommandRefusedError` `'other_led_lit'`. A recording's start is
refused too, `RecordingRefusedError` `'other_led_lit'`. `capture_still()` with
no channel takes the LEDs as they are ([A still](#a-still)). To take a still of another
channel, show it. While the camera is taking a saved still,
`show_channel` and a go-to to another channel, and a light of the shown channel's dark LED, are refused,
`HardwareCommandRefusedError` `'capture_in_flight'`, before anything changes;
turning the light off is not. The channel may change once only the still's
files are left to write. While `capture_still(channel)` runs, another channel is
refused the same way, and the shown channel's LED may still be turned on or off;
`capture_still()` with no channel refuses neither. Between two stills of a loop
the channel is free, so a script that must not be interrupted takes [the control
session](concepts.md#the-control-session), which refuses every other client's
write until it ends. After a raw camera write (`scope.camera.set_gain_db` and the
other setters) the written values stand, and the frame's record says so: its
`held_channel` is None.

**Dark and saturated frames are returned, not refused or taken again.** The
frame a capture keeps is chosen by the changes it waited for, never by its
pixels. With an LED lit, an image with essentially no lit pixel is returned at
once, its `record.dark` True; a sum is judged as summed, so a dim sample summed
for its signal is not dark once its total clears the floor. With nothing lit, a
dark frame is expected and is not judged (`dark` None). With
`measure_saturation=True` the frame's `saturated_fraction` is measured, and a
frame 98% saturated or more is returned like any other; a sum's is its most
saturated frame's, or its own total's against the most the sum can hold
(at most 16 bits), whichever is more. Read the record to
tell; never re-measure the pixels.

**A saved still.** On a new install answer the objective question first
([Before the first saved still](#saved-files)).
`session.manual_capture.start_save_still(...)` takes the still
LumaViewPro's Capture button takes, and saves it: the summing and the format
come from the settings. It returns an `Operation` of a `SavedStill` per file
written, each its `file` and the record of it, `record` (a `FrameRecord`, as
`capture_still` answers it); `save_still(...)` (in-process) is the same still waited for, and
returns the files. Both take `bullseye` and `crosshairs`, required: with
either `True`, one marked copy is written beside the plain file, from the same
frame, carrying the bullseye color map, the center crosshairs or both, and
named with `_overlay`. Its record is a derived file's
([Derived files](#saved-files)), and its `algorithm` names what was drawn:
`bullseye`, `crosshairs` or `bullseye+crosshairs`; the capture's time and the
frame's own facts are in the plain file. A call that leaves either out raises
`TypeError` (over REST, a 422 naming the field) before anything is taken. The
file is
`<live folder>/Manual/live_<well>_<channel>_<number>.<ext>`, the well left out
where the position has none and the number counting up from `000001`. In
engineering mode (`session.engineering_mode`) on a scope with a turret,
`_Slot<slot>` comes before the number (`_Turret<slot>` in a file an earlier
build saved). The mode is off unless
`session.set_engineering_mode(True)` or a plugin, as the host loads plugins,
turns it on; read it before you rely on a name. With
`separate_folder_per_channel` set, it is in a folder per channel under
`Manual/`. The live folder is `live_folder` in the settings, set by
`session.set_live_folder(folder)`, which creates it (in-process; a REST
server's live folder is its host's). A fluorescence or
luminescence channel's stored `false_color` setting (`<channel>.false_color`,
the false-color toggle of LumaViewPro's channel controls) decides how the file
is rendered: on, it carries the channel's color for display
([Saved files](#saved-files)); off, it is gray. A manual recording follows
the same setting. It changes how the file is shown, never what it records. A
transmitted channel (BF, PC, DF) has no `false_color`, and its file is gray.

```python
scope.motion.move_to_well('B2')
session.show_channel('BF')
session.light_shown_channel(True)
saving = session.manual_capture.start_save_still(bullseye=False, crosshairs=False)
saved = saving.result(timeout=30)
print(saved[0].file, saved[0].channel, saved[0].statistics.maximum)
assert saved[0].well_label == 'B2' and saved[0].statistics.maximum > 0   # at B2, and lit
session.light_shown_channel(False)
```

Over REST: `POST /api/v1/manual_capture/start_save_still` with the body
`{"bullseye": false, "crosshairs": false}`, answered its job,
whose `result` is the files written ([Jobs](rest.md#jobs)). The answer says
only that the still started: a still refused once started, such as
`other_led_lit` with another LED lit, ends the job `failed`, the refusal its
`error`. Read the job to its end. A file
downloads by its name in the live folder, the job's `result[0].file.name`,
`GET /api/v1/files/<name>`
([The live view and files](rest.md#the-live-view-and-files)).

**A recording.** `session.manual_recording.start()` starts the recording
LumaViewPro's Record button starts and returns its `Operation`: `stop()` ends
it, and `result()` answers a `RecordingFinished`: its `end_reason`, its
`save_wait_s`, and its `files`, each file it wrote. It keeps at most
`video.max_fps` frames a second (0, shipped, is every frame) for at most
`video.max_duration_s`. Its format is the one
`video_recording_format` names: mp4 (shipped), one MP4; frames, numbered
TIFFs; hyperstack, the TIFFs and then one OME-TIFF hyperstack of them beside
them. A protocol's video steps follow the same setting ([Saved files](#saved-files)).
`is_recording` and `elapsed_s` answer where it stands. A start that cannot
record is refused `RecordingRefusedError`. A recording stopped before its first
frame writes nothing, and its `files` is empty.

```python
import time

recording = session.manual_recording.start()
time.sleep(2)           # record for about two seconds
recording.stop()
finished = recording.result(timeout=60)
print(finished.end_reason, finished.save_wait_s)   # why it ended, and how long saving ran on
print(finished.files)   # the frames or the MP4, then the manifest, then any hyperstack
```

Over REST: `POST /api/v1/manual_recording/start`, answered `202` with its job.
`POST /api/v1/jobs/<id>/stop` stops it, as `stop()` does, and the job ends
`stopped`, its `result` the `RecordingFinished` ([Jobs](rest.md#jobs)).

A bare image carries no record. A file with the instrument's record in it is
saved by the API that took the frame -- a still, a run, a recording -- and
never by your program from the array ([Saved files](#saved-files)).

## Saved files

**Before the first saved still.** A saved still, a recording and a run are refused until
the session knows which objective is in the light path, since the file states
its scale from it: `ObjectiveUnknownError`, `'objective_not_confirmed'` on a
scope without a turret and `'slot_unassigned'` on one with a turret, as a new
install is. Answer `session.objective_question` first, with
`confirm_objective` ([The plate, the objective and the
model](concepts.md#the-plate-the-objective-and-the-model)); over REST a saved
still answers its job, which fails with that problem. `capture_still`,
which saves nothing, is not refused.

**What a still holds.** A still is saved under the live folder in the format
`image_output_format.live` names (TIFF, shipped; OME-TIFF; JPG); a run's is
`image_output_format.run`, which may also be OME-TIFF Hyperstack, an
OME-TIFF hyperstack per well. A TIFF or OME-TIFF keeps mono pixels.
With false color off they are gray. With it on, the
channel's color (gray for BF, PC and DF, so they stay gray) is carried beside
them for display: an 8-bit file as a palette, a full-depth TIFF as an ImageJ
lookup table. An OME-TIFF of mono pixels states its color in OME
`Channel.Color` at every depth, gray stated as gray; to see a full-depth one in
its color in Fiji, open it with `Plugins > Bio-Formats > Importer`, color mode
Composite. The exception is `FALSE_COLOR_RGB`, which
bakes it into three-channel pixels. A JPG is the image as it is shown: 8-bit,
gray or its channel's color baked into its pixels, and no record in the file.
A manual still's record is the `SavedStill` its capture answered.

**The image mode decides the depth and the encoding.** `ImageMode.EIGHT_BIT`
captures and saves 8-bit mono, and saves a sum of frames as it is shown,
saturating at one frame's white. The full-depth modes capture what the camera
has, 12 bits where it delivers 12. `SCIENTIFIC` saves it right-aligned: a
12-bit frame is 0 to 4095 in a 16-bit container. `SCALED` shifts it to fill the
container. `FALSE_COLOR_RGB`, with false color on, saves it as three-channel
RGB in the channel's color; with false color off, or for BF, PC and DF, it
saves as `SCALED` does. The file states the depth its values
reach in private tag 65123, and an OME-TIFF also in its schema's
`SignificantBits`; the record `read_file_record` returns does not carry it.
It is 12 for a 12-bit `SCIENTIFIC` frame and 16 for a `SCALED` one, so divide
by `(1 << depth) - 1` to scale it. A `SavedStill` states the frame's depth, not the
file's: its `significant_bits` is 12 for a 12-bit frame in every mode, and its
`statistics` are in those counts, so a `SCALED` file's values are them
shifted left by `16 - significant_bits` bits (16 times them, for 12); an
8-bit frame, a Classic's in any mode, is saved as it is. A still, a run's image, a recorded frame and a hyperstack also carry private tag
65124: the depth one frame's white is at. For a single frame it is the same as
65123 (8 and 8 for an 8-bit still). For a full-depth sum it is lower: the sum
states the bits it can reach, 14 for four 12-bit frames, and 65124 is 12. Every sum states
`frames_summed` (`FramesSummed`), how many it holds.

**The record in the file.** Each TIFF and OME-TIFF carries what the instrument
was when the frame was taken. It records the instrument (model, serial,
camera), the objective and the pixel size (`pixel_size_um`, micrometers per
pixel with the binning folded in), the plate and well, and the position (a
recorded frame also whether the stage was moving). It records each lit
channel's current and when it was read, the excitation, the exposure, gain,
black level and binning, whether high conversion gain was on, and whether the frame was dark or saturated. It also
records the timestamps and where they came from, whether the camera held the
channel's settings, and the frame-validity judgments. An OME-TIFF keeps the
exposure and position in its OME `Plane` and the rest in a `MapAnnotation`
(namespace `etaluma.com/lvp`). A TIFF that is not OME keeps the same facts
under their `Plane` names (`ExposureTime`, `PositionZ`): an 8-bit or color
TIFF as JSON in its second `ImageDescription`, a full-depth mono TIFF (an
ImageJ TIFF) in its `ImageJ=` description, where the blocks' own names are
lowercased (`plane`). Every file also
carries the record as a person reads it, its view: plain `key = value` pairs (a plain
TIFF's first `ImageDescription`, an ImageJ TIFF's `Info`), which an image
viewer lists with the file's metadata (in Fiji, the Bio-Formats importer's
*Display metadata*).

**The record a program reads.** `lumascope.read_file_record(file_path)` reads a
saved file's record into one dict, whatever container holds it and whichever
build wrote it: its keys are the API's words, the same in every container,
and each value is typed (`pixel_size_um` a number, `dark` a bool, `datetime` a
time, a structured fact such as `objective` a dict of its fields). It answers
None for a file that carries no record (a PNG, another program's TIFF),
refuses a path that names nothing (`PathRefusedError`, `'path_not_found'`),
and refuses a file it cannot open or whose record does not parse
(`InputFramesUnusableError`, `'image_unreadable'`). The reference's saved-file facts table gives each
key's unit. The Plane block is LumaViewPro's own, its names OME's and
LumaViewPro's, kept for the readers that parse it, so a key and its Plane name
can differ in one file (`camera_timestamp_tick_hz` and
`TimestampCameraTickHz`). The keys are the API's words where the API has one fact
for them (`exposure_ms`, `z_um`, `held_channel`), and differ where the file
states a fact its own way: `plate_pos_mm`, its `x` and `y`, the pair a
`SavedStill` states as `x_mm` and `y_mm`, and `illumination_ma` the one
current, with `illumination_by_channel_ma` each lit channel's, where the
frame's `FrameRecord` keys its currents by LED address
(`illumination_by_address_ma`). The channel and its light are `channel`,
`held_channel`, `illumination_ma` and `dark`. `filterset` is the scope's
filter set, whatever channel was imaged. Every key, its unit, what a sum
does to it, its name in the Plane block and every key an older file states
it under is the reference's [saved-file
facts](../api-reference.md#saved-file-facts). A fact the frame did not know is
absent, never a stand-in.

**What a key means.** Three keys need their meaning. `channel_display` is
the unit's name (`Green`) in a capture by a build through 4.0.0-beta38 and the channel's label
(`488 nm`) in one since; a derived
file states its inputs' value, so a file's value is its capture's meaning,
not its own build's. `datetime` is the capture's instant on a still, as
`timestamp_iso` is, and when a derived file was built. `instrument.serial_number`
is the motor board's, as the board reports it. A few values name a type of the reference.
`illumination_timing` is a [`LightTiming`](../api-reference.md#LightTiming),
when the currents were read. Each `judgments.<n>` (the Plane's `FrameValidity`) is a
[`Judgment`](../api-reference.md#Judgment) of the frame against one change:
`counts`, `frames_after`, `after_write_ms`, `after_in_force_ms`. It comes with
its [`Change`](../api-reference.md#Change)'s `source`, its rule's `skip`, the
frames it needed, and `counted_by`, each counted frame's number and the
[`Counter`](../api-reference.md#Counter) that counted it (`287:drain`). A
change met by its end rather than its frames states `ended_after`, the
frames handed over after the change when it ended: turning auto-gain off
ends the settle its arm recorded, so a frame after the off counts for the
arm's change without its `skip` frames. An auto-gain arm's change met
because its frames held still states `steady_after`, the frames handed
over after the change when they did: the arm waits until the brightness
the frames' own reported gain and exposure give holds within its rule's
[`SteadyRule`](../api-reference.md#SteadyRule) tolerance over its window,
and its `skip` is only the ceiling, for a loop that never holds still. While
auto-gain runs, every other change starts that settle afresh, so a still
straight after a light change or a move waits for auto-gain to follow it. A
still whose time ran out first is kept, and its `auto_gain_convergence` says
`not_settled`: it may be too dark or too bright. Stills taken one after another
with nothing changed between them share one settle, for up to 50 frames, and
come at the camera's rate.

Read a saved file's record with `read_file_record`, or keep the `SavedStill`
or the run's record the capture answered. A `SavedStill` carries no scale:
the file's `pixel_size_um` does, as `scope.runtime_state.pixel_size_um` did at
the capture. Over REST there is no read of a file's record: keep the job's
`result[0].record`, or read the downloaded TIFF's own description (above).
In Python:

```python
import lumascope

session.show_channel('BF')
session.light_shown_channel(True)
path = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(timeout=30)[0].file
session.light_shown_channel(False)

record = lumascope.read_file_record(path)
print(record['channel'], record['illumination_ma'], record['pixel_size_um'])
assert record['channel'] == 'BF' and record['dark'] is False
print(record['objective']['id'], record['labware'].get('well_label'))   # a structured fact is a dict
```

The view a person reads carries the same keys as text: `dark` the word false,
and a structured fact's field dotted, `objective.id` or `plate_pos_mm.x`.

**Derived files.** A z-projection, a stitch, a composite, a video or a still's
`_overlay` copy states none of one capture's own facts (its time, frame id,
how it was judged), and any other fact only when every input states the same:
a composite of several channels states no current, and a sum of slices no
`FramesSummed`. A run's hyperstack is
one OME-TIFF per well, its scans the T axis (a video step's frames are a stack
of their own per well and scan), its channels colored by OME `Channel.Color`. In
Fiji, open it with `Plugins > Bio-Formats > Importer`, color mode Composite.

**Recordings.** A recording is saved as numbered TIFFs, each frame with its
own record (position, whether the stage was moving, the channel and its
current), or as an MP4 played at the frames' own times. The numbered TIFFs
share their folder with a `recording_manifest.json`: a manual recording's
are `Manual/Video_<date>_<time>/ManualVideo_Frame_<n>_<stamp>.tiff`. An MP4's manifest is named
for the video: a manual recording writes `Manual/Video_<date>_<time>.mp4` and
`Manual/Video_<date>_<time>_manifest.json` in the live folder. Either manifest
holds what was measured: the frames delivered, their
timestamps and the rate. A rate is a limit: with one set, the manifest's
`frame_budget` is the frames the limit and the duration allow, and a camera
slower than the limit ends at the duration with fewer (`frames_selected`).
A slow disk does not drop frames while the computer has memory to hold them,
so saving can run on after the recording ends; when memory runs short (under
1 GB free) with frames still waiting, new frames are skipped and counted
(`frames_skipped`). A frame lost to a write error, skipped for memory, lost at
the camera (`frames_lost_at_camera`), or that arrived without the camera's
timestamp is counted and reported. How long saving ran on is the manifest's
`save_wait_s`, a manual recording's answer (`RecordingFinished.save_wait_s`)
and a run's (`RunOutcome.video_save_wait_s`). A wait over 10 s is reported once
saving finishes. A recording's frames are built into a hyperstack of their
channel when `video_recording_format` is hyperstack, whatever the run format.
The run format stacks only stills.

**A manifest's former words.** A manifest an older build wrote may carry a
word today's does not. Its `manifest_version` has been 1 through every change
below and has never marked one, so a manifest is told by its keys: a reader of
older manifests reads each word below as the one beside it, and `timestamp_source`
is the source a saved file names the same way. Each
row is the word, the key it was a value of (or *key* for a key), the builds
that wrote it, and the word that replaced it.

| Word | Of | Written | Now |
|---|---|---|---|
| `camera` | `timestamp_grade` | through 4.0.0-beta38 | `camera_frame_start` |
| `host` | `timestamp_grade` | through 4.0.0-beta38 | `host_arrival` |
| `user_stop` | `end_reason` | 4.0.0-beta29 through beta47 | `stopped` |
| `disk_floor` | `end_reason` | 4.0.0-beta29 through beta47 | `disk_space_critical` |
| `short_delivery` | *key* | 4.0.0-beta29 and beta30 | removed |
| `timestamp_grade` | *key* | 4.0.0-beta24 through beta48 | `timestamp_source` |
