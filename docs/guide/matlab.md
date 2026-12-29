# MATLAB

The API from MATLAB, by calling LumaViewPro's Python in MATLAB or over REST: examples of what people do with a microscope, the two ways and which to choose, Python in MATLAB, the request helper, JSON both ways, jobs, the control session, problems, a run's events and files, the live view, and why Octave does not run it.

Start with an example. Each does one thing people do with a microscope, runs
on the simulated scope as it comes, and leaves its images and numbers in
MATLAB as ordinary variables:

| What you want to do | File |
|---|---|
| Connect, home, see what the scope has, close it | [`connect_to_scope.m`](../api_examples/matlab/python/connect_to_scope.m) |
| Take a picture, show it, save it as a TIFF and a `.mat` | [`take_a_picture.m`](../api_examples/matlab/python/take_a_picture.m) |
| Watch the live picture, with a Start/Stop button | [`live_view.m`](../api_examples/matlab/python/live_view.m) |
| Move the stage, the focus and the turret | [`move_the_scope.m`](../api_examples/matlab/python/move_the_scope.m) |
| Work the microscope from one window | [`control_panel.m`](../api_examples/matlab/python/control_panel.m) |

They call LumaViewPro's Python in MATLAB ([Python in
MATLAB](#python-in-matlab)), and how to run them is [their
README](../api_examples/README.md#in-matlab-with-python).

MATLAB reaches LumaViewPro one of two ways
([Two ways, and which to choose](#two-ways-and-which-to-choose)). Over REST,
it calls a LumaViewPro that is running: its REST server, or its window once
its settings turn REST on
([Getting started](getting-started.md#4-your-client)); with
MATLAB's own HTTP classes, `matlab.net.http` (R2016b and later); every
route, header and answer is [rest.md](rest.md)'s, and most of this page is
what a MATLAB program does with them. Or it calls the API's Python itself,
in MATLAB ([Python in MATLAB](#python-in-matlab)), and the program is the
scope's one host.
Over REST, five more examples do a task each, as their Python and `curl` forms do:
[`first_still.m`](../api_examples/first_still.m),
[`still_as_array.m`](../api_examples/still_as_array.m),
[`scan.m`](../api_examples/scan.m),
[`stop_a_run.m`](../api_examples/stop_a_run.m) and
[`refusals_and_faults.m`](../api_examples/refusals_and_faults.m); a sixth,
[`live_view.m`](../api_examples/live_view.m), shows the live view in a
figure ([The live view](#the-live-view)). Each sends
its requests through [`lvp.m`](../api_examples/lvp.m) beside it. How to run
them on a simulated server is [their README](../api_examples/README.md).
An installed LumaViewPro carries them in its install folder's
`docs\api_examples` (under Program Files): copy that folder to one of your
own, such as Documents, and run them there, since they save files into the
folder they run in. Over REST, MATLAB needs no Python of its own.

The channels are named by LumaViewPro 4's names: LumaViewPro 3's `Blue`,
`Green` and `Red` are refused (`'channel_unknown'`), and on a stock unit are
`Ex405`, `Ex488` and `Ex589`; `BF`, `PC` and `DF` are unchanged
([Light and camera](light-and-camera.md#illumination); `scope.channel_identity`,
`GET /api/v1/scope/channel_identity`, lists the unit's own).

### Two ways, and which to choose

- **Python in MATLAB** ([Python in MATLAB](#python-in-matlab)), the one to
  choose when you can: fewer lines,
  and frames without the HTTP between, for a program on the computer the
  scope is plugged into, with LumaViewPro's window closed and its source installed (an installed
  LumaViewPro gives MATLAB no Python to use). It needs MATLAB R2024b or later for
  LumaViewPro's Python 3.12, R2026a or later for 3.13
  ([MathWorks' table](https://www.mathworks.com/support/requirements/python-compatibility.html)). The program holds the scope while it runs, as LumaViewPro's
  window does. A real scope is opened by one program at a time: while
  LumaViewPro's window or a REST server has it, `create` is refused
  `ScopeInUseError`, and while the program has it, they cannot open it
  ([One session per scope](concepts.md#one-session-per-scope)).
- **REST**: for a program beside LumaViewPro's open window, where the person
  at the window and the program share the scope, or on another computer;
  and for a program in any language, since the routes are the same for all.

### Python in MATLAB

MATLAB calls Python with `py.`
([MATLAB's Python interface](https://www.mathworks.com/help/matlab/call-python-libraries.html)),
and LumaViewPro's API is the Python package `lumascope`
([python.md](python.md)), in the Python the install script set up (`venv`
in the LumaViewPro folder). [`lvpy.m`](../api_examples/matlab/python/lvpy.m)
sets that up and connects; everything after it is the API itself:

```matlab
addpath('/path/to/LumaViewPro/docs/api_examples/matlab/python');  % where lvpy.m is
session = lvpy.connect();              % homes, as LumaViewPro does at its start
scope = session.scope;

scope.illumination.led_on('BF', 5);    % a channel, at 5 mA
scope.camera.set_exposure_ms(2);       % an all-white picture is too bright: lower either
still = session.capture_still();       % the camera and the LEDs as they are
pixels = lvpy.picture(still);          % uint8, or uint16 where the camera's pixels are deeper
imagesc(pixels); axis image; colormap gray;
scope.motion.move_z_by(10);            % focus up 10 um, back once it is there
scope.illumination.led_off('BF');

lvpy.disconnect();                     % before LumaViewPro's window is opened
```

- `lvpy.connect('simulate')` opens the simulated scope. The session stays
  open between scripts, and `connect` answers the same one at once, after
  `clear all` too; `lvpy.disconnect()` turns the LEDs off and lets go of the
  scope.
- **A light left on.** A script that stops on an error leaves its light on.
  Light the sample inside a function that starts with
  `dark = onCleanup(@() lvpy.lights_off());`, and the light goes off however
  the function ends, as in `take_a_picture.m`. From R2026b, Ctrl-C during a
  Python call ends Python itself; `lvpy.lights_off()` then connects again to
  turn the light off, and closes the scope.
- **Whole numbers.** A MATLAB number is a `double`, which Python receives as
  a `float`: a member that takes an `int` (a turret slot, a binning, a count)
  refuses it `'wrong_argument_type'` unless it is given an integer, as in
  `scope.motion.move_turret(int32(2))`.
- **Changing channel.** `led_on` leaves a light that is on as it is: turn the
  other off first, `scope.illumination.leds_off()`.
- **Stills in a loop.** `session.capture_still()` in a loop kept 42 to 43
  stills a second, 1900 x 1900 pixels at a 20 ms exposure, in MATLAB R2026a
  on a Mac with Python 3.13, on a real scope, and 20 to 30 a second shown in
  a figure. It waits for a move to end, so a live picture reads the camera's
  frames instead, as `live_view.m` does.
- **The record.** `lvpy.record(still)` is what the scope was when the still
  was taken, as a MATLAB struct, which a `.mat` file can hold.

LumaViewPro 3's `py.lumascope_api.Lumascope()` is gone; its calls are the
scope's members here, and its channel names are 4's ([above](#matlab)).
The other members are
[python.md](python.md)'s and [outside-engines.md](outside-engines.md)'s:
`led_on`, `set_exposure_ms` and `capture_still` write and read the scope as
the program sets it, never a channel's stored settings. A call that is refused raises a
Python error, which MATLAB raises as its own, its words the refusal's.

### The request helper

`webread` and `webwrite` raise on a `4xx` or `5xx` with its status alone,
so a refusal's `reason` and `detail` never reach the program. A request sent
with `matlab.net.http.RequestMessage` comes back whatever its status, with
its body. [`lvp.m`](../api_examples/lvp.m) is a class of such helpers,
and a program of your own uses it by keeping a copy in its folder. It has no
method per scope function: `lvp.call` reaches every route in
[rest.md](rest.md), so moving, lighting and setting the camera are each an
`lvp.call` with that route's path. Its methods:
`lvp.request` sends one request and answers its status and its body decoded
from JSON; `lvp.call` answers the body, waiting for a call that runs long
([Jobs](#jobs)), and ends the script, printing the
problem, on any status from `300` up; `lvp.download` saves a file the server
answers; `lvp.still` takes a still saved nowhere, as an array with its record
([The live view](#the-live-view)); `lvp.live_frame` reads the live view's newest frame
([The live view](#the-live-view)); `lvp.wait` waits for a job to end, however
long it runs ([Jobs](#jobs)); `lvp.ended_as` checks how it ended. A
POST or PUT with nothing to send sends `{}`, since MATLAB warns at one with
no body. A refusal met on purpose goes
through `lvp.request`, which never ends the script:

```matlab
job = lvp.call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
[status, problem] = lvp.request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
```

The helpers send with `HTTPOptions('ConvertResponse', false, 'SavePayload', true)`
and decode `Body.Payload`, the answer's bytes, with `jsondecode`. MATLAB
decodes only `application/json` on its own, and a problem is
`application/problem+json`; decoding every answer the one way reads both.
`SavePayload` is what keeps the bytes: without it MATLAB empties `Payload`,
and every answer reads as empty. A body is encoded with `jsonencode` and set
as the message's `Payload` with a `ContentTypeField` of `application/json`,
so it is sent as encoded. The server is this computer's on port 8000; a
server on another port is named with `LVP_PORT`, and one on another computer
with `LVP_HOST`, its address (a name such as `scope-pc` is refused, `421`),
each set before the first request: `setenv('LVP_PORT', '8001')`,
`setenv('LVP_HOST', '192.168.1.20')`. As shipped a server serves this
computer alone: for another computer, the scope's computer sets
`rest_api.address` to its own network address, and `LVP_HOST` names that
address ([Serving another computer](rest.md#serving-another-computer)).

### JSON both ways

What `jsonencode` sends and `jsondecode` answers:

- A JSON list is a cell array: `struct('channels', {{'BF'}})` sends
  `{"channels": ["BF"]}`. `struct()` takes a cell array as one struct per
  element, so a list goes inside another cell. A list of strings answered is
  a cell array of character vectors, and a list of objects with the same
  keys a struct array: `job.result(1).file.name`.
- `null` answered is `[]`: test it with `isempty`. To send `null`, send
  `NaN`, which `jsonencode` writes as `null`; `[]` it writes as `[]`. A
  field that is not required can instead be left out. On a scope with no
  turret, the objective question's `turret_slot` is null, and the examples
  send `confirm_objective` its `objective_id` alone.
- A number answered is a `double`. An id or handle is a string, put into a
  path as it is: `['/jobs/' job.id]`. The event cursor `next` is a number:
  `sprintf('/events/held?after=%d', after)`.
- A key that is not a MATLAB name is renamed by `jsondecode`: a key that is
  a number gains an `x`, so a turret's slots `"1"` to `"4"` are `x1` to `x4`,
  and a still record's `illumination_by_address_ma` `{"3": 5.0}` is `x3`.
  Read such a field by its new name, or with `fieldnames`.
- An empty list answered is `[]`, not an empty cell: test it with `isempty`.
- A list of numbers answered is a column vector. A list of one number is
  sent as a cell, `{5}`, since `jsonencode` writes `5` alone as a number.

### Jobs

A route that starts an operation -- a move, a still, a run -- answers its
job, `202` while it runs. So does any other call still running after 2 s, or
after the wait its `Prefer` header asks for; `lvp.call` waits such a call out
and hands back its own answer, never its job, unless you send it a `Prefer`
of your own. `GET
/api/v1/jobs/<id>` with `Prefer: wait=60` waits up to 60 s for it to end, the
most the server waits, and answers the job as it is then: `running` if it has
not ended ([Jobs](rest.md#jobs)). `lvp.wait(job)` repeats that read until the
job is no longer `running`, so a run of any length is waited for. The read
answers `200` however the job ended, so a program checks its `status`
(`lvp.ended_as`): `completed`, its `result` the operation's record; `failed`,
its `error` the problem; or `stopped`, a stop ended it, what it ended with
kept. A run's job carries a second, `files`, which ends once the run's images
are on disk:

```matlab
job = lvp.ended_as(lvp.wait(job), 'completed');
files = lvp.ended_as(lvp.wait(job.files), 'completed');
```

`POST /api/v1/jobs/<id>/stop` stops a running job: it only asks, and the
job ends on its own (`stop_a_run.m`). A wait sets how long the server holds
the request; `HTTPOptions`' `ResponseTimeout`, unset, lets MATLAB wait as long
as it does.

### The control session

While your program holds [the control session](rest.md#the-control-session),
every write it sends carries its id in the `Control-Session` header, a header
name and value after the body:

```matlab
taken = lvp.call('POST', '/take_control', struct('name', 'my experiment'));
control = taken.control_session_id;   % the id, a string
lvp.call('POST', '/show_channel', struct('channel', 'BF'), 'Control-Session', control);
lvp.call('POST', '/end_control', struct('control_session_id', control));   % the scope open to all again
```

A program that errors before its `end_control` leaves the scope refused to
everyone else until the session times out. In a function, `ending =
onCleanup(@() lvp.call('POST', '/end_control', struct('control_session_id',
control)))` ends it however the function ends; a script's variables outlive
its error, so a script ends it in a `try`/`catch`.

### Problems

A problem's `reason` is what a program branches on, `cause` whether the same
request could succeed later (`state`, `request` or `restart`), and `detail`
the words a person is shown ([Problems](rest.md#problems)):

```matlab
if status == 422 && strcmp(problem.reason, 'position_out_of_range')
    fprintf('%s\n', problem.detail);
end
```

A failed job's `error` is the same problem, its `status` the one a route
would have answered (`refusals_and_faults.m`).

### A run's events

MATLAB has no reader for the event stream, `GET /api/v1/events`. A program
polls `GET /api/v1/events/held?after=<id>` instead: each answer is
`{"events": [...], "next": <id>}`, and `next` is the next poll's `after`.
Read the first cursor before starting the run, so none of its events is
missed. A run's events carry the job that started it, `data.run.job`; a run
started over REST ends its scans with `scan_ended` ([The event
stream](rest.md#the-event-stream)). The server holds the last 1024 events: a
poll that fell further behind is answered `reset`, then a `status` of its
own, the scope as it is now, and polling on from that answer's `next` starts
again from there.

### Files

A saved still or a run's image is downloaded from
`GET /api/v1/files/<name>`, its name the one its record gives, which carries
its folder under the live folder (`Manual/live_B2_BF_000001.tiff`).
A name goes into the path, or a query, through `lvp.escaped`, which
percent-encodes it, so a protocol named with a space, `#` or `%` is read:
`lvp.download(['/files/' lvp.escaped(still.file.name)], 'still.tiff')`. The
TIFF's bytes are written to a file and read with `imread`
(`first_still.m`). `POST /api/v1/still`, a still saved nowhere, answers its
record and pixels in one body ([The live view and files](rest.md#the-live-view-and-files)),
not an image, which `lvp.still` reads (`still_as_array.m`).

### The live view

A saved still is three requests and a file: `first_still.m` starts it,
waits for its job, which writes a TIFF, and downloads the file. A still
saved nowhere is one request: `lvp.still` answers its pixels at the
camera's own depth, rows by columns, with its record and the depth they
reach, and in a loop each call keeps the next frame the camera delivers,
which may have been exposed before the call (a light or shutter switched
outside LumaViewPro is waited for with `exposed_after_call`).
`still_as_array.m` takes one, then 30, and prints how fast:

```matlab
still = lvp.still(struct('channel', 'BF'));
imagesc(still.image); axis image; colormap gray;
```

The loop keeps the camera's rate while each request and what the program
does with its frame fit in one frame period, and about half of it past
that. A 4K frame at 16 bits is about 16 MB a still: from another computer
over gigabit Ethernet that is about 7 stills a second at most, where a saved
still's TIFF is compressed, often to far less. With the channel's auto-gain on,
the loop pauses for auto-gain to settle at its first still, after each change
and every 50 frames, so set exposure and gain for a loop with no pauses.

Framing and focusing by eye read the live view instead: `GET /api/v1/live.jpg` answers the camera's
newest frame as a JPEG, saved nowhere and changing nothing, and
`lvp.live_frame` reads it as an image array. `live_view.m` shows it in a
figure until the figure is closed, which is how it is stopped:

```matlab
fig = figure('Name', 'Live view');
shown = [];
while true
    drawnow limitrate;
    if ~isvalid(fig)
        break
    end
    pixels = lvp.live_frame();
    if isempty(pixels)
        fig.Name = 'Live view: waiting for the camera';
        continue
    end
    if isempty(shown)
        set(groot, 'CurrentFigure', fig);
        shown = imagesc(pixels);
        colormap gray;
        axis image off;
    else
        shown.CData = pixels;
    end
    fig.Name = 'Live view';
end
```

`lvp.live_frame` answers `[]` when the camera sent no frame in the 2 s the
server waits for one (`503`, `'no_frame_yet'`): while the camera restarts
after a change of frame size, say, or between the frames of an exposure
longer than that. The loop keeps the last picture and asks again at once,
since a pause can miss a slow camera's frames. Any other refusal, such as a
camera that is not connected, ends the script with its problem printed.

A JPEG is for the eye. A frame to measure, saved nowhere, is `lvp.still`.

### Octave

GNU Octave does not run the examples. It has no `matlab.net.http`, its
`webwrite` sends a form or a query string and never a JSON body, and its
`webread` raises on a `4xx` or `5xx` with no body.
