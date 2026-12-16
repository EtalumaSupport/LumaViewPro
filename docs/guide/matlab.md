# MATLAB

The API from MATLAB, over REST: the request helper, JSON both ways, jobs, the control session, problems, a run's events and files, and why Octave does not run it.

MATLAB calls LumaViewPro over REST, with MATLAB's own HTTP classes,
`matlab.net.http` (R2016b and later). Every route, header and answer is
[rest.md](rest.md)'s: this page is what a MATLAB program does with them.
Four examples do a task each, as their Python and `curl` forms do:
[`first_still.m`](../api_examples/first_still.m),
[`scan.m`](../api_examples/scan.m),
[`stop_a_run.m`](../api_examples/stop_a_run.m) and
[`refusals_and_faults.m`](../api_examples/refusals_and_faults.m). How to run
them on a simulated server is [their README](../api_examples/README.md).

### The request helper

`webread` and `webwrite` raise on a `4xx` or `5xx` with its status alone,
so a refusal's `reason` and `detail` never reach the program. A request sent
with `matlab.net.http.RequestMessage` comes back whatever its status, with
its body. Each example ends with the same helpers: `request` sends one
request and answers its status and its body decoded from JSON; `call` answers
the body, and ends the script, printing the problem, on any status from `300`
up. A refusal met on purpose goes through `request`, which never ends the
script:

```matlab
job = call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
[status, problem] = request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
```

The helpers send with `HTTPOptions('ConvertResponse', false, 'SavePayload', true)`
and decode `Body.Payload`, the answer's bytes, with `jsondecode`. MATLAB
decodes only `application/json` on its own, and a problem is
`application/problem+json`; decoding every answer the one way reads both.
`SavePayload` is what keeps the bytes: without it MATLAB empties `Payload`,
and every answer reads as empty. A body is encoded with
`jsonencode` and set as the message's `Payload` with a `ContentTypeField` of
`application/json`, so it is sent as encoded.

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
job = completed(call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60'));
files = completed(call('GET', ['/jobs/' job.files.id], [], 'Prefer', 'wait=60'));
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
taken = call('POST', '/take_control', struct('name', 'my experiment'));
control = taken.control_session_id;   % the id, a string
call('POST', '/show_channel', struct('channel', 'BF'), 'Control-Session', control);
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

### Octave

GNU Octave does not run the examples. It has no `matlab.net.http`, its
`webwrite` sends a form or a query string and never a JSON body, and its
`webread` raises on a `4xx` or `5xx` with no body.
