# MATLAB

The API from MATLAB, over REST or by calling LumaViewPro's Python in MATLAB: the two ways and which to choose, the request helper, JSON both ways, jobs, the control session, problems, a run's events and files, the live view, and why Octave does not run it.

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
Four examples do a task each, as their Python and `curl` forms do:
[`first_still.m`](../api_examples/first_still.m),
[`scan.m`](../api_examples/scan.m),
[`stop_a_run.m`](../api_examples/stop_a_run.m) and
[`refusals_and_faults.m`](../api_examples/refusals_and_faults.m); a fifth,
[`live_view.m`](../api_examples/live_view.m), shows the live view in a
figure ([The live view](#the-live-view)). Each sends
its requests through [`lvp.m`](../api_examples/lvp.m) beside it. How to run
them on a simulated server is [their README](../api_examples/README.md).

### Two ways, and which to choose

- **Python in MATLAB**: the fewest lines and the fastest frames, for a
  program on the computer the scope is plugged into, with LumaViewPro's
  window closed. The program holds the scope while it runs, as LumaViewPro's
  window does. A real scope is opened by one program at a time: while
  LumaViewPro's window or a REST server has it, `create` is refused
  `ScopeInUseError`, and while the program has it, they cannot open it
  ([One session per scope](concepts.md#one-session-per-scope)).
- **REST**: for a program beside LumaViewPro's open window, where the person
  at the window and the program share the scope, or on another computer;
  and for a program in any language, since the routes are the same for all.

### The request helper

`webread` and `webwrite` raise on a `4xx` or `5xx` with its status alone,
so a refusal's `reason` and `detail` never reach the program. A request sent
with `matlab.net.http.RequestMessage` comes back whatever its status, with
its body. [`lvp.m`](../api_examples/lvp.m) is a class of such helpers,
and a program of your own uses it by keeping a copy in its folder:
`lvp.request` sends one request and answers its status and its body decoded
from JSON; `lvp.call` answers the body, and ends the script, printing the
problem, on any status from `300` up; `lvp.download` saves a file the server
answers; `lvp.live_frame` reads the live view's newest frame
([The live view](#the-live-view)); `lvp.ended_as` checks how a job ended. A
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
server on another port is named with `LVP_PORT`, set before the first
request: `setenv('LVP_PORT', '8001')`.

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
- A key that is not a MATLAB name is renamed by `jsondecode`; no key of the
  API's records is.

### Jobs

A route that starts an operation -- a move, a still, a run -- answers its
job, `202` while it runs, and `GET /api/v1/jobs/<id>` with `Prefer: wait=60`
waits up to 60 s for it to end ([Jobs](rest.md#jobs)). The read answers `200`
however the job ended, so a program checks its `status`: `completed`, its
`result` the operation's record; `failed`, its `error` the problem; or
`stopped`, a stop ended it, what it ended with kept. A run's job carries
a second, `files`, which ends once the run's images are on disk:

```matlab
job = lvp.ended_as(lvp.call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'), 'completed');
files = lvp.ended_as(lvp.call('GET', ['/jobs/' job.files.id], [], 'Prefer', 'wait=60'), 'completed');
```

`POST /api/v1/jobs/<id>/stop` stops a running job: it only asks, and the
job ends on its own (`stop_a_run.m`). A wait sets how long the server holds
the request; `HTTPOptions`' `ResponseTimeout`, unset, lets MATLAB wait as long
as it does.

### The control session

While a session holds [the control session](rest.md#the-control-session),
every write it sends carries its id in the `Control-Session` header, a header
name and value after the body:

```matlab
taken = lvp.call('POST', '/take_control', struct('name', 'my experiment'));
control = taken.control_session_id;   % the id, a string
lvp.call('POST', '/show_channel', struct('channel', 'BF'), 'Control-Session', control);
```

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
its folder under the live folder (`Manual/live_B2_BF_000001.tiff`). The
TIFF's bytes are written to a file and read with `imread`
(`first_still.m`). `POST /api/v1/still`, a still saved nowhere, answers its
record and pixels in one body ([The live view and files](rest.md#the-live-view-and-files)),
not an image; the examples read saved files.

### The live view

A still is a saved acquisition: `first_still.m` confirms the objective,
shows and lights its channel, waits for the camera's frames to follow the
change, writes a TIFF, and downloads it. Repeated in a loop, that is a few
frames a second at best, whatever the client. Framing and focusing by eye
read the live view instead: `GET /api/v1/live.jpg` answers the camera's
newest frame as a JPEG, saved nowhere and changing nothing, and
`lvp.live_frame` reads it as an image array. `live_view.m` shows it in a
figure until the figure is closed:

```matlab
shown = imagesc(lvp.live_frame());
colormap gray;
axis image off;
while true
    drawnow limitrate;
    if ~isvalid(shown)
        break
    end
    shown.CData = lvp.live_frame();
end
```

A JPEG is for the eye. A frame to measure, saved nowhere, is
`POST /api/v1/still`, its record and pixels in one body
([The live view and files](rest.md#the-live-view-and-files)).

### Python in MATLAB

Not yet tried in MATLAB: the Python below runs on the simulator; how MATLAB
carries it is MATLAB's own. MATLAB calls Python with `py.`
([MATLAB's Python interface](https://www.mathworks.com/help/matlab/call-python-libraries.html)),
and LumaViewPro's API is the Python package `lumascope`
([python.md](python.md)), in the Python the install script set up (`venv`
in the LumaViewPro folder). LumaViewPro 3's `py.lumascope_api.Lumascope()`
is gone; its calls are the scope's members below. Its channel names for
the fluorescence LEDs are refused (`'channel_unknown'`): a stock unit's
`Blue`, `Green` and `Red` are `Ex405`, `Ex488` and `Ex589`
([Light and camera](light-and-camera.md#illumination); `scope.channel_identity`
lists the unit's own).

```matlab
% Once a MATLAB session, before any py. call: LumaViewPro's Python, run in a
% process of its own (venv\Scripts\python.exe on Windows).
folder = '/path/to/LumaViewPro';  % the folder holding lumaviewpro.py
pyenv(Version=fullfile(folder, 'venv', 'bin', 'python'), ExecutionMode='OutOfProcess');

lumascope = py.importlib.import_module('lumascope');
session = lumascope.ScopeSession.create( ...
    lumascope.ScopeSession.load_user_settings(folder), installation_path=folder);
session.startup_motion();          % homes, as LumaViewPro does at its start
scope = session.scope;

scope.illumination.led_on('BF', 50);   % a channel, at 50 mA
scope.camera.set_exposure_ms(100);
still = session.capture_still();       % the camera and the LEDs as they are
imagesc(double(still.image)); axis image; colormap gray;
scope.motion.move_z_by(10);            % focus up 10 um, back once it is there
scope.illumination.led_off('BF');

session.shutdown();                    % before MATLAB lets go of the scope
```

`session.capture_still()`, called again and again, is the live view here: a
frame a call, saved nowhere, at the camera's own depth
(`still.significant_bits`), with its record (`still.record`). What the scope
was when it was taken, and the other members, are
[python.md](python.md)'s and [outside-engines.md](outside-engines.md)'s:
`led_on`, `set_exposure_ms` and `capture_still` write and read the scope as
the program sets it, never a channel's stored settings. A record becomes a
MATLAB struct through its `to_dict()`. A call that is refused raises a
Python error, which MATLAB raises as its own, its words the refusal's.
`session.shutdown()` turns the LEDs off and lets go of the scope; a program
that ends without it holds the scope until MATLAB's Python ends
(`terminate(pyenv)`).

### Octave

GNU Octave does not run the examples. It has no `matlab.net.http`, its
`webwrite` sends a form or a query string and never a JSON body, and its
`webread` raises on a `4xx` or `5xx` with no body.
