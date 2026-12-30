# REST

The API over HTTP: serving it, routes, handles, jobs, limits, the control session, problems, events, the live view and files, a walkthrough with `curl`, and serving a client on another computer.

A server is LumaViewPro's, beside its window, or one with no window
([Serving it](#serving-it)). `GET /api` answers
the versions served, and `GET /api/v1/app_version` the LumaViewPro version
behind them. The OpenAPI 3.1 description of every route is at
`/api/v1/openapi.json`, with an interactive reference at `/docs`, served
whole by the server, so it works with no internet; the bare address, `/`,
and the API's, `/api/v1`, redirect to it. Each route's
description lists the refusals and faults its member declares, under the
status each answers, and it declares `Prefer` and `Idempotency-Key` where the
route honors them, so a client generated from it can send them.

## Serving it

Two hosts serve the API, the same API from either:

- **LumaViewPro**, beside its window, when `rest_api.enabled` is `true` in its
  settings (shipped `false`).
- **The server with no window**, a program run in a terminal. Installed on
  Windows it is `rest_server\lumaviewpro_server.exe` in the install folder,
  which needs no Python and has no shortcut. From source it is
  `python -m lumascope.rest`, run by the Python the install script installed
  into ([Where it runs](python.md#where-it-runs)). Both take the same flags
  and do the same. It serves even when `enabled` is `false`, but `enabled`
  must still be `true` or `false`.

```bash
venv/bin/python -m lumascope.rest --simulate      # a simulated scope; leave out --simulate for the hardware
```

(`venv\Scripts\python` on Windows; another Python cannot import `lumascope`.)
Installed, in Command Prompt:

```text
"C:\Program Files\LumaViewPro\rest_server\lumaviewpro_server.exe"
```

The server with no window brings the scope up as LumaViewPro does -- the user's settings, the startup
motion, the plugins -- and serves where `rest_api` says (shipped
`127.0.0.1:8000`, this computer only). It takes the single-instance lock, so
it will not start while LumaViewPro or another server runs on this computer,
simulated or not ([One session per scope](concepts.md#one-session-per-scope)). A failed home in the startup
motion is reported and the server still serves, so a client can home again. What
bring-up found -- each part, why one is not up, and the remedy it offers -- is
`GET /api/v1/bring_up_record`, for a client that connects after it was told. Ctrl-C or
SIGTERM closes it: new calls are refused (`'session_closing'`), the session
shuts down with the event stream open, and the stream's last event is
`closing`. Stop it with Ctrl-C, never by closing its terminal's window: on
Windows that may end it before it has turned the LEDs off. It exits `0`, or `1` when it could not take the lock or serve
(printing why), stopped before it served, or the session did not close cleanly
(the log says why). The log is `logs/LVP_Log/`, `lumaviewpro.log` and
`lumaviewpro_errors.log`, and captures go to the live folder, `capture/` as
shipped (`live_folder` `./capture`): both under the source folder or, installed,
under `Documents\LumaViewPro <version>\`, where the window's are too.

`--installation FOLDER` runs it on another folder's `data/` instead: its
settings, its catalogs, and the live folder they name. A simulated server
on a copy of `data/` leaves your own settings and captures untouched. The
copy carries the same single-instance lock, so one server still runs at a
time. A folder with no `data/settings.json` in it is refused, and the
server exits `1`. The log stays where it was, not in the copy. Installed,
copy the install folder's `data`, which is whole; the one in Documents holds
no `settings.json`.
A simulated server runs as the model its settings' `microscope` names
(`LS850` shipped); a copy whose `data/settings.json` names another, with no
`current.json` beside it, comes up as that model (`"LS850T"` for a turret).

The commands that make the copy and serve it, on each platform, are
[Getting started, A simulated scope](getting-started.md#3-a-simulated-scope).

To serve a session your own program has brought up, its startup motion
included (`build_server` and `build_app` run none), build its server, the one
every host serves through:

```python norun
from lumascope import build_server

server = build_server(session, shut_down=session.shutdown)
server.run()    # until Ctrl-C, whose close shuts the session down
if not server.close_begun:    # it stopped before it served
    session.shutdown()
elif server.close_error is not None:    # what the session's shutdown raised
    print(server.close_error)
```

To mount the API in an ASGI application of your own, take it from
`build_app(session)`. Its `allowed_clients` and its body deadline apply
whoever serves it. The header deadline is `build_server`'s, so your program
sets its own server's. The address check below is on with
`build_app(session, bound=True)`, for a server on `rest_api`'s address and
port. Mounted, its
startup is not run for you: run it inside your own application's lifespan,
`async with api.router.lifespan_context(api):` where `api` is what
`build_app` returned, or it has no event stream.

**Addressed to it.** The server answers only a request addressed to its own
address and port. The `Host` a client sends names them, in any spelling of the
address, or `localhost` at that port when it serves on `127.0.0.1` or `::1`.
Any other is refused `421` (`'wrong_host'`), so address the scope by its IP
address, never by a name, which any site can point at it. A request sent by a
page from another site, its `Origin` not the server's own, is refused `403`
(`'foreign_origin'`): no web page you open can drive the scope. A program sends
no `Origin`, and `/docs` sends the server's own.

**The settings.** The server reads `rest_api` from the session's settings. It
is installation-only: no call changes it, from any caller
(`'installation_only'`). So it is edited in the
[installation](concepts.md#the-installation)'s `data/current.json`
([Settings](python.md#settings)),
with LumaViewPro and the server closed. Each of them on a scope writes the whole
settings file back as it runs and when it closes, over an edit made meanwhile;
run with `--simulate`, neither saves. A source
folder neither has run in has no `current.json`, and serves from the template's
`rest_api`; to make one, start LumaViewPro there once on the scope and close it
([Getting started, A real scope](getting-started.md#5-a-real-scope)). A
simulated server on a copy of `data/` saves nothing and has no
`current.json`: its `rest_api` is edited in the copy's `data/settings.json`
([Getting started, A simulated scope](getting-started.md#3-a-simulated-scope)). The port is
`rest_api.port`, 1024 to 65535, and the command takes no port of its own: to
serve on another, change the setting. The lock that lets one of LumaViewPro and the
server run at a time on a computer is a port too, `lvp_lock_port` (shipped
`43101`), installation-only: two installations on one computer share it unless
one's port is changed in its `current.json`.

A `rest_api` the server cannot use, or
an address and port it cannot take, is refused `RestServerNotStartedError`
before anything is served, from every host: LumaViewPro shows it and runs on
without a server, and the server with no window prints it and exits `1`. A
`current.json` the server cannot use -- an edit that left it short of a key or
holding a block of the wrong kind -- is `SettingsFileError`, printed the same
way, naming the file and what is wrong. The file is not changed. So is a
`microscope` setting naming a model this version does not know, on a scope
whose motor board reports no model: `CatalogNameRefusedError` (reason
`model_unknown`), naming the setting and the models it does know. (A board that
reports a model, an OEM name included, says what the scope is.) While it
serves, `server.reach` says where and to whom (the server with no window
prints it, and LumaViewPro shows it in Advanced Settings).

### Testing a client without a server

To test a client with no server, no port and no instance lock, send its
requests through FastAPI's `TestClient`:
`with fastapi.testclient.TestClient(build_app(session)) as client:`, the
session a simulated one on a copy of `data/`, so the test writes nothing into
your own. The `with` runs the application's startup, which the event stream
needs. A job is read ended once its work ends, by any client of the
application, inside a `with` or not. Make every client, a second one
included, with its own `with`, each after the one before it has ended.
`TestClient` returns a response only when its body ends, so it never returns
from `GET /api/v1/events` or `/live`: read the events from `/events/held` and
a frame from `/live.jpg`. `TestClient` needs `httpx2`, which the install
script does not put in place: `venv/bin/python -m pip install -r
requirements-dev.txt` in the LumaViewPro folder installs it at the version
that file pins, with `pytest` (`venv\Scripts\python` on Windows).

## Routes

The session is the root: its member `<member>` is `/api/v1/<member>`, and each sub-object is
a path segment, so `session.scope.motion.start_move_xy` is
`POST /api/v1/scope/motion/start_move_xy`. As in Python, what is the session's
is a session route (`POST /api/v1/show_channel`) and the hardware is under
`/api/v1/scope/`. Each capability has one route. A camera setting's held read
and its fresh read (`gain_db`, `read_gain_db`) are two capabilities, each its
own member and route, refused and answered its own way
([Camera](light-and-camera.md#camera)).

- **A read is `GET`**: a property, a published field, or a method that changes
  nothing. A read method's arguments are its query string
  (`GET /api/v1/scope/motion/axis_limits?axis=Z`); a list is its key
  repeated, and a record one key per field, `<parameter>.<field>`.
- **A setting is `PUT` on its read's URL**, with the setter's arguments as a
  JSON object; the answer is the read after the write, the value the scope took
  (`PUT /api/v1/scope/camera/binning` with `{"binning": 2}` answers `2`). A
  setting with no member of its own is written by its path
  (`PUT /api/v1/setting` with `{"path": "video.max_fps", "value": 30}` answers
  `30`, as `GET /api/v1/setting?path=video.max_fps` then does). A
  setting kept per channel takes the channel in the body and the query
  (`PUT /api/v1/channel_settings` with `{"channel": "BF", "acquire": "image"}`,
  then `GET /api/v1/channel_settings?channel=BF`). There a key left out is a
  setting not written, and `null` is the value. Such a setter has no route
  of its own. Not every setter is one: `set_auto_gain` keeps its own `POST`
  beside its read. Nor is every one named `set_`: `select_labware` is
  `PUT /api/v1/labware_id`, and `select_model` and `assign_turret_objective`
  likewise. Each member's [reference](../api-reference.md) entry names
  its route.
- **Every other call is `POST`**, its arguments a JSON object by parameter
  name; `null` is None, and a parameter left out takes its default. A member
  that returns an operation is a `POST` even when it changes nothing on the
  scope: `last_run` hands out the last run's job, and holds again a job a
  client forgot, so it changes what the server holds, which a `GET` never
  does. Before any run it answers `200` with `null`. So is a setter that
  takes a protocol's handle, which has no read to share a URL with
  (`set_protocol_labware`,
  `set_protocol_schedule`, `set_protocol_file_name_prefix`,
  `set_step_autofocus`), and `scope.motion.set_precision_mode`, which has no
  read. The parameter names are the member's, in its
  [reference](../api-reference.md) entry and its route's body in `/docs`:
  `move_to_well(well)` is `{"well": "B2"}`.
- **A closed set crosses as its value**, the member's name in lower snake
  case: `CameraAutoMode.CONTINUOUS` is `"continuous"`, `ZProjectMethod.MAX`
  is `"max"`. The values a parameter takes are in its route's body in
  `/docs`, and a refusal's `offered` lists them. Axis letters (`"Z"`,
  `"ALL"`) and the output formats (`"OME-TIFF"`) keep their own spelling.
- **A body carries only the keys its record names.** A key it does not name,
  in a nested record too, is refused `422` `invalid_request`. A key the
  record defaults may be left out and takes that default, as its field's
  `= value` in the [reference](../api-reference.md) shows; leaving out any
  other is refused the same way. A record is one
  schema in the OpenAPI description, whether it is sent or answered, and an
  answer is open: a record may gain a key in a later release. So send a
  record back built from its schema, not as the answer it came in.
- **The answer** to a finished call is `200` with its value as the body, `null`
  for None.
- **Arguments are checked before the member runs**: a key it does not take, a
  value of the wrong type, a missing one, or a number that is not finite is
  refused `422` (`'invalid_request'`), its `errors` naming each argument. A
  number where a channel is named is refused here too, as `'invalid_request'`.
- **Paths are names in the live folder**, `/`-separated
  (`"ProtocolData/run1"`). A name that leaves it is refused
  (`'outside_live_folder'`); `"."` is the live folder itself. An answered path is
  `{"name": ..., "host_path": ...}`, `name` null for a path outside it;
  `host_path` is the path on the scope PC in its own form, for a program
  running there to open. One folder can answer in two forms (a link and
  its target: `/tmp` and `/private/tmp` on macOS), so a program compares or
  matches answered paths by their `name`, never by `host_path`.
- **Units are the API's**: an axis position crosses as
  `{"position_um": ..., "state": ...}`, a duration as a number of seconds, and
  a time as ISO 8601 with its offset.

In-process members -- those taking a callback, returning a live object, or
waiting on the caller's thread -- have no route. Each has a wire form beside
it. A listener is an event, and `acting_in_control` is the `Control-Session`
header. A call that waits for a long action -- a move, a home, a go-to, a
build, a cell count, a report -- is its `start_` form, read as a job.

## Handles

A live object -- a protocol -- crosses as a handle,
`{"handle": "1", "type": "Protocol"}`. Its members are at
`/api/v1/handles/<type>/<id>/<member>` (`GET /api/v1/handles/Protocol/1/period_s`),
and a parameter that takes it is sent its id (`{"protocol": "1"}`).
`GET /api/v1/handles` lists every handle held, oldest first.
`DELETE /api/v1/handles/<type>/<id>` forgets the id, never the object (`204`).
The session's protocol runner is no handle: it is a field, as
`manual_capture` is, its members at fixed routes
(`POST /api/v1/protocol_runner/start_single_scan`). A forget is a write: under another's control session it is
refused. The handles held are bounded ([Limits](#limits)), so forget the
handles a client is done with.

## Jobs

Every call runs on its own thread, and its route waits for it as long as the
client says: `Prefer: wait=<seconds>`, 2 s when it says nothing, a longer wait
cut to 60 s. `Prefer: respond-async` asks for no wait at all. A preference
taken is echoed in `Preference-Applied`. A call still running then answers
`202 Accepted` with `Location: /api/v1/jobs/<id>`, `Retry-After: 1` and the
job:

```json
{"id": "3", "member": "protocol_runner/start_single_scan", "status": "running",
 "requested": "2026-10-29T11:47:56.043127-07:00", "ended": null,
 "progress": {"files_left": 0, "files_stuck_write": null,
              "is_last_run": true, "is_live": true, "is_scanning": true,
              "is_stopping": false, "next_scan_at": null,
              "num_steps": 1, "period_s": null,
              "run_dir": {"name": "ProtocolData/20261029_114756", "host_path": ...},
              "scans_remaining": 1, "step_index": 0},
 "files": {"id": "4", "member": "protocol_runner/start_single_scan/files",
           "status": "running", "requested": "2026-10-29T11:47:56.047311-07:00",
           "ended": null, "progress": null}}
```

A member that returns an operation -- a run's start, `start_move_to_well`,
`start_home`, a saved still's `start_save_still` -- is answered the operation's
job as soon as it has started, whatever the wait, so its answer carries no
`Preference-Applied`: with a `Prefer` sent, that header on a `202` is how a
program tells a call that ran past its wait, whose `result` is the call's own
answer, from an operation's job. A job in an answer's body is
`202`, with `Location` and `Retry-After`, while it runs, and `200` once it has
ended: a move to where the axis already is has ended when it is answered. The route's description
names the job's model, and its `result` the record the operation ends with
(`start_build`'s `BuildsResultJob`, a run's `RunOutcomeJob`). Its twin that
waits for the operation, `move_to_well` or `home`, is in-process and has no
route. Any other call is answered `200` with its result within the wait, a
`202` job past it. `GET /api/v1/jobs/<id>` reads a job and answers `200`
whatever its status. It waits as `Prefer: wait` says. With
`Prefer: respond-async` it answers at once, which is how you poll the job's
`progress`. Once it has ended it carries `result` or `error` (the problem).

So a status in a member's "Outcomes by REST status" is the route's own answer
only when the call raises it before answering. What the operation meets
after that is the job's `error`, the same problem with the same `status`:
`start_save_still` with another LED lit answers its job, and the job ends
`failed`, its `error` a `409` `other_led_lit`. A call answered `202` because
it ran past its wait is read the same way. The member's **Raises** says which
outcomes the call raises and which the operation does. Read the job to its
end before taking an operation as done. A job ends `completed` with its
`result`, `failed` with its `error`, or `stopped` when a stop ended it, with
what it ended with kept:

| A stopped | Kept |
|---|---|
| move, home | `error`: kind `notice`, reason `stopped` |
| move another command superseded | `error`: kind `quiet`, reason `superseded`, title "Move Superseded" |
| recording | `result`, its `end_reason` `stopped` |
| run | `result`, its `status` `aborted`, its `reason` `stopped` or `stage_stopped` |
| post-processing build, enhance, cell count, plugin's post-processor | `error`: kind `notice`, reason `stopped`, its words the count of files made, which stay in the folder |

A move the lid stopped did not end by a command: its job is `failed`. A run
that ended any other way is `completed`, its `result` saying how it ended. A
composite's job is `completed` when its merge made no file too: read its
`result.artifact_path`, None when no composite was made, and then
`merge_reason` says why, and the run's `status` is `failed`, its `reason`
`composite_failed`, when the run captured everything it was asked for.

A run's job also carries `files`, the job of
the run's images, its `result` the run's `RunFiles`
([A run's files](runs.md#a-runs-files)). The next run is refused
`'files_writing'` until it ends. `GET /api/v1/jobs` lists every job held,
newest first.

`POST /api/v1/jobs/<id>/stop` stops a job's operation and answers the job,
`202` while it runs and `200` once it has ended: a stop that lands just after
the run ended answers the ended job, its result kept. A stop passes any control
session. A post-processing build's stop lets it finish the image, group or
frame it is on; a build waiting behind another never starts. A build that had
already failed in part is `failed`, its words saying it was then stopped. A
still has no stop, and its job ends as it would have. A call that
became a job only because it ran past its wait has no operation to stop: its
stop is refused `409` (`'not_stoppable'`). `DELETE /api/v1/jobs/<id>` forgets
an ended job (`204`) and refuses a running one, `409` (`'job_running'`). A
forget is a write: under another's control session it is refused, and the job
is kept. A job forgotten is held again when a call names its operation again,
`POST /api/v1/last_run` among them. How many jobs are kept, how many calls run at once, and
how large and how slow a body may be are [Limits](#limits). Take a job's id from the answer that made it, never count it: every call held
as a job takes the next id.

A `POST` or `PUT` that may be sent twice, an upload among them, carries
`Idempotency-Key`. Sent again with the same key, it runs nothing and is
answered what the first was, with `Idempotent-Replayed: true`. A key sent with
another request is refused `422` (`'idempotency_key_reused'`). A refusal is
replayed too: retry a `409` with a new key. How long a key is held is
[Limits](#limits).

## A plugin's post-processor

`GET /api/v1/post_processing/processors` lists the post-processors a client can
run on a folder, one per plugin that described one: its `plugin_name`, its
`title`, and its `controls`, each with its `key`, `label`, `kind` (`choice`,
`number`, `text` or `checkbox`) and, a text box aside, its default. `POST
/api/v1/post_processing/start_processor` starts one and answers its job:

```json
{"plugin_name": "image_table", "folder": "ProtocolData/20261029_114756",
 "values": {"min_exposure_ms": 10, "subfolders": true}}
```

`folder` is a name in the live folder, as every path is, and a key left out of
`values` is its control's default. A value its control cannot take is refused
`422` before anything starts (`'not_a_number'`, `'not_offered'`). The plugin
writes into a new folder of its own inside `folder`. Its job's `result` is the
plugin's `ProcessorResult`, and a plugin that failed ends it `failed`, reason
`plugin_failed`. How to write one is the plugin tutorial's
[A post-processor a person runs](../plugin-tutorial.md#a-post-processor-a-person-runs).

## Limits

- **Calls.** At most 256 run at once, an upload counted among them while its
  body arrives; past that a call is refused `503` (`'overloaded'`).
- **Jobs.** Finished jobs are kept up to 1000 and 24 hours.
- **Handles.** At most 1000 are held, each until a client forgets it; past
  that, a call whose answer could carry a new one is refused `409`
  (`'too_many_handles'`) before it runs. Waiting does not lift it: forget the
  handles no longer needed, then ask again.
- **Bodies.** A call's JSON body is at most 64 KiB, an upload's 64 MiB, refused
  `413` (`'body_too_large'`) past it: on its `Content-Length` before a byte is
  read, a chunked one at the first byte past it. The server still reads a
  refused body to its end.
- **Uploads.** Four are read at once, each counted among the calls while its
  body arrives: a fifth, or one past the 256 calls, is refused `503`
  (`'overloaded'`, `Retry-After`) before its body is read, whichever clients
  hold the four.
- **Time.** A body arrives within 20 s plus its length at 64 KiB a second,
  else it is refused `408` (`'body_too_slow'`), its connection closed and its
  place given back: an upload whose client's link dropped is refused so. A
  connection has 20 s for each request's headers, from its opening and from
  each answer, or is closed. A request that has arrived is never ended by it,
  however long its answer takes.
- **Idempotency keys.** A key is held for 24 hours, and at most 10,000.
  Past that count the address holding the most keys lets go its oldest
  first, so a client that keys every call lets go its own keys, never
  another client's answer. A key sent again from any address is answered
  the first answer.

## The control session

The wire form of [the control session](concepts.md#the-control-session).
`POST /api/v1/take_control` with `{"name": ...}` answers, to this client
alone, the id as `control_session_id`, beside the session taken as
`control_session`. `GET /api/v1/control` reads who holds it, and since when. While
it is held, every write carries its id in the `Control-Session` header. Any
other write is refused `409` (`'control_session_held'`), and a write naming
an ended session `422` (`'control_session_ended'`). Reads, stops and the
display preferences (the settings the reference's
[Settings](../api-reference.md#settings) marks a preference) pass without it,
and a read or a stop naming an ended session is answered as one with no header: a client stops what it started
whatever became of its session. `POST /api/v1/end_control` with
`{"control_session_id": ...}` ends it, stopping a run or recording taken in it.
Every request carrying the header renews the session, a read or a job poll
included. A client that waits longer between requests renews it with
`POST /api/v1/renew_control` and `{"control_session_id": ...}`, refused
`control_session_ended` once the session has ended. When a silent one ends is
[The control session](concepts.md#the-control-session).
Taking back control without the id is the window's alone: it has no route.

## Problems

Every answer that is not a result is an RFC 9457 problem,
`application/problem+json`:

```json
{"type": "urn:lumascope:problem:not_offered", "title": "Not One of the Values Offered",
 "detail": "axis must be one of X, Y, Z, T; 'W' is not one.", "status": 422,
 "instance": "urn:uuid:3faa1296-...", "kind": "refusal", "reason": "not_offered",
 "cause": "request", "notice_level": null, "remedy": null, "argument": "axis",
 "offered": ["X", "Y", "Z", "T"], "board": null, "labware_id": null, "limits": null,
 "member": null, "takes": null}
```

`title` and `detail` are the words a person is shown. `reason` is the code to
branch on, and `kind` is the outcome's. A problem names no class: a reason
means one thing whichever class carries it, and the Outcomes by REST status
in its member's reference entry name the class. `cause` is whether the same request
could succeed later, the [cause](concepts.md#reasons-and-causes) a Python
caller reads (`state`, `request` or `restart`; null for a fault). `remedy` is
taken by sending its `name` back as `POST /api/v1/apply_remedy` with
`{"remedy": "recover_file_writer"}`. A refusal carries every
field its class publishes -- `argument`, `offered`, `limits`, `holder` --
null where unused, so a client corrects its request without reading the
words. An outcome that declares no reason is `type` `about:blank`.

The status is the outcome's [cause](concepts.md#outcomes), or the server's own
refusal's. Every reason and its status, and what each one that is only
reported means, is in the reference's
[Every reason](../api-reference.md#every-reason).

| Status | Means |
|---|---|
| `409` | A refusal the scope's state gave: the same request may succeed later. Also a move or home a stop ended (`kind` `notice`), `'not_stoppable'`, `'job_running'` and `'too_many_handles'`. |
| `422` | A refusal of the request as sent: change it. Also `'invalid_request'` (among them a handle or a job named in a body or a query that is not held, its `errors` naming the argument) and `'idempotency_key_reused'`. |
| `403` | `'client_not_allowed'`: a client [`allowed_clients`](#serving-another-computer) does not list; its connection is closed. `'foreign_origin'`: a page from another site sent it ([Serving it](#serving-it)). |
| `421` | `'wrong_host'`: a request addressed to another server than this one's address and port ([Serving it](#serving-it)). |
| `500` | A fault: the call failed. |
| `404` | No such route or file, or no handle or job its URL names. |
| `405` / `408` / `413` / `415` | The wrong method; a body that did not arrive in time (`'body_too_slow'`; the connection is closed); a body larger than its route takes (`'body_too_large'`), both in [Limits](#limits); a body that is not JSON. |
| `503` | With `Retry-After`, try again later (`'overloaded'`, `'no_frame_yet'`). Without it, nothing succeeds until the application restarts (`'not_connected'`, `'session_closing'`, and every other restart cause). |

## The event stream

`GET /api/v1/events` is a server-sent event stream. Its first event is
`status`, the scope as `GET /api/v1/status` reads it. After that every change
is an event, named as in the [events table](../api-reference.md#events), its data
the event's record -- but `frame`, the camera's frames, which are the live
view's, and `frame_captured`, which is not sent. Each event is an `id:` line
(a whole number), an `event:` line (its name) and one `data:` line of JSON,
ended by a blank line. The stream opens with `retry: 1000` (reconnect after
1 s) and sends a `: keepalive` comment every 15 s while quiet. The opening
`status`, and a `reset` with its `status`, carry the newest id, which an event
already sent can have: resume from an id, never key events by it.

A run's events carry `run`, `{"job": "<id>"}`, the job of the run that sent
them. Only a run started over REST sends them: a run started in the window or
by Python in the same process shows on the stream as the scope's own events
alone (`status`, `position`, `led` and the like). They come as
`scan_started`, a `step_started` per step (and `video_progress` while a video
step records), `scan_ended`, scan after scan, one for every `scan_started` however
the scan ended (finished, stopped or cut by a fault); then `run_ended`,
`files_written` and the two jobs' `job_ended`, in no fixed order. No event
marks a step's end: it has ended at the next `step_started` or `scan_ended`.
Every job's end is a
`job_ended` event, its data the job as it stood when the job ended: a run's
`files` in a run's `job_ended` can still read `running`, its own `job_ended`
following. A run's `files` job ends with its own, so
match a `job_ended` by its `id`. Every notice, and every outcome nobody asked
for, is an `outcome` event (a model set for the next start among them), its
words a `title` and a `detail` as a problem's are, headed by its `heading`
(`Warning: <title>`, `Caution: <title>` or the title). A window holds until
the person has read an outcome whose `interrupts` is true (a fault or a
refusal, a notice whose `notice_level` is `warning`, one that carries a
`remedy`, and an unclassified report); the rest it may show and let pass
([python.md](python.md)). A
refusal or fault that answered a call is not, its asker having had it, and
neither is a notice that ended a REST client's job (a move stopped by its
`POST /api/v1/jobs/<id>/stop`, `'stopped'`): it reaches the stream as that job's
`job_ended`, its error.

A client that reconnects with `Last-Event-ID` is sent what it missed. When the
server no longer holds it (more than 1024 events ago, or a restarted server),
it is sent `reset` and then `status`, where it starts again. So is a
connected reader that falls 1024 events behind. A client that
cannot hold a stream open polls `GET /api/v1/events/held?after=<id>`. It gets
the events a stream resumed from `after` is sent, as
`{"events": [{"id", "event", "data"}, ...], "next": <id>}`. Send `next` as the
next `after`. With no `after`, it gets `status` and its id. The last event is
`closing`.

## The live view and files

Every frame below -- `/live`, `/live.jpg`, `/still`'s pixels -- has row 0 at
the top of the picture, as LumaViewPro's window and its saved files have it.

- `GET /api/v1/live` -- the camera's frames as MJPEG, for a browser's `<img>`;
  `max_width` bounds a frame's width in pixels, half the camera's frame when not given.
  Each part carries `X-Frame-Ordinal`, a count of the camera's frames received
  while anyone watched (a gap is frames this client skipped; it is not
  `Frame.seq`), and `X-Frame-Timestamp`, the host's clock when the frame
  arrived, ISO 8601. The camera's delivered frame rate is
  `GET /api/v1/scope/imaging/delivered_rate`.
- `GET /api/v1/live.jpg` -- the newest frame, with the same two headers, `max_width`
  as for `/live`; `503` (`'no_frame_yet'`, with `Retry-After`) when the camera
  sends none in time. With nobody else watching, it is the first frame to
  arrive after the request: when the last watcher leaves, the view lets go of
  its frame. While a `/live` stream or another `/live.jpg` watches, it can
  answer a frame already answered, with the same `X-Frame-Ordinal`, so a
  client counting frames compares ordinals. The ordinal counts only the
  frames received while someone watches.
- `GET /api/v1/live_folder_listing?name=<folder>` -- what a folder in the live
  folder holds, one level, each entry by its full name. A download sends that
  name percent-encoded, its `/` kept as `/`: a protocol's file name can put a
  space, `#` or `%` in it (`curl` needs `%20` for a space). A run's folder is its `files` job's
  `result.run_dir` ([`RunFiles`](../api-reference.md#RunFiles)), so list it once
  that job has ended; its job's `progress.run_dir` names it from the run's start.
- `GET /api/v1/files/<name>` -- a file in the live folder, as an attachment; a
  `Range` request resumes a large download.
- `PUT /api/v1/files/<name>` -- a new file in the live folder, answered `201`
  with its path; a file already at the name is refused (`'file_exists'`), so
  an upload never replaces a capture, and so is one its drive has too little
  room for, as a run's write is (`'no_room_to_write'`, `409`). It is a write, carrying
  `Control-Session` under a held session. Its size, how many are read at once
  and its deadline are [Limits](#limits).
- `GET /api/v1/previews/<name>` -- a saved image downscaled to a JPEG for
  display (`max_width` as for `/live`), `ScopeSession.live_folder_preview`
  on the wire: a stack of several planes is shown as its first, and a name
  that names nothing is refused as the member refuses it
  (`'path_not_found'`, `422`).
- `POST /api/v1/still` -- a still at the camera's own depth, saved nowhere
  (`ScopeSession.capture_still`): the body is the still's record as JSON,
  `X-Record-Length` bytes, then its pixels, row by row, little-endian, shaped
  by `X-Image-Shape` (`rows,columns`), `X-Image-Dtype` (a NumPy dtype name,
  such as `uint16`) and `X-Significant-Bits`. Its JSON body
  takes the member's arguments, each its own default when left out. With
  `{"channel": "BF"}` the camera holds the shown channel's stored settings for
  the frame, unless a raw camera write came after the channel was shown: the
  written values stand, and the record's `held_channel` is null. With no body
  it takes the camera as set.
  `{"frames_summed": 4, "sum_delay_s": 0.1}` sums four frames, under a channel
  that sums (422 `not_offered` under transmitted light). `accept_dark`,
  `measure_saturation` and `timeout_s` are the member's.
  `{"exposed_after_call": true}` keeps only a frame exposed after the call, for
  a light or shutter LumaViewPro did not switch. It answers when the still is
  taken, never as a job. In Python, with NumPy:

  ```python
  import json
  import urllib.request

  import numpy as np

  request = urllib.request.Request(
      'http://127.0.0.1:8000/api/v1/still', data=b'{"channel": "BF"}',
      headers={'Content-Type': 'application/json'})
  with urllib.request.urlopen(request) as answer:
      body, headers = answer.read(), answer.headers
  size = int(headers['X-Record-Length'])
  record = json.loads(body[:size])
  rows, columns = (int(n) for n in headers['X-Image-Shape'].split(','))
  dtype = np.dtype(headers['X-Image-Dtype']).newbyteorder('<')
  pixels = np.frombuffer(body[size:], dtype=dtype).reshape(rows, columns)
  ```

The live view and previews are display: 8-bit gray, lossy, with no metadata.
The data is the file. Every answer carries `X-Request-ID`, which a problem
names as its `instance`, and each request is one line of
`lumaviewpro_rest_api.log`.

## A walkthrough

A session over REST with `curl`: the status, a move and a light, a one-step run and its files, and the control session.

**Before the first capture.** A new server refuses every saved still and
every run until it knows which objective is mounted: a run is refused `409`,
and a saved still answers its job, which fails, its problem
`'objective_not_confirmed'`, or `'slot_unassigned'` on a scope with a turret.
The walkthrough confirms the objective before its run, and so must any
client's first capture ([Before the first saved
still](captures-and-files.md#saved-files)).

Against a simulated server on a copy of `data/`, the `--installation` form in
[Serving it](#serving-it): the walkthrough confirms an objective and writes a
channel's settings, which a server on your own `data/` would keep. It runs in
`bash`: on macOS, type `bash` in Terminal first, since Terminal's own shell,
zsh, does not take the lines' `#` comments and stops at `quote>` (on Windows,
Git Bash or WSL:
[the examples' README](../api_examples/README.md#running-a-rest-example)),
with `curl` 7.82 or newer, and reads the answers with `jq`, as the sections
above describe them. Each line calls the server through `call`, the first
lines' helper: it prints the answer, and an answer that is a problem it prints
to stderr and fails, so a refusal is never read as an id. Each line's
comment is the status it answers; a handle's or a job's id is read from the
answer that made it.

```bash
API=http://127.0.0.1:8000/api/v1
call() {
    local answer
    answer=$(curl --fail-with-body -sS "$@") || { printf '%s\n' "$answer" >&2; return 1; }
    printf '%s\n' "$answer"
}
# A native jq.exe under Git Bash ends its lines CRLF, and bash keeps the CR
# in a variable read from it; -b keeps the line ends as jq made them.
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) jq() { command jq -b "$@"; } ;; esac

call $API/status                                         # 200: the scope's work, axes and camera
call "$API/scope/motion/axis_limits?axis=W"          # 422 not_offered: offered X, Y, Z, T
MOVE=$(call --json '{"z_um": 4000.0}' $API/scope/motion/start_move_z | jq -r .id)   # its job: 202 while it runs, 200 once it has ended
call -H 'Prefer: wait=60' $API/jobs/$MOVE               # 200: "status": "completed"
call --json '{"channel": "BF", "illumination_ma": 5.0}' $API/scope/illumination/led_on   # 200: 5.0
call --json '{}' $API/scope/illumination/leds_off        # 200
```

Build a one-step protocol and run it. A run is answered `202` at once with its
job. Poll the job at once with `Prefer: respond-async`, or read it with
`Prefer: wait` until it has ended, then its `files` job until the run's images
are on disk. A run is refused until the session knows which objective is
mounted ([The plate, the objective and the
model](concepts.md#the-plate-the-objective-and-the-model)), so the first lines
say which it is. `GET $API/current_slot_objective_question` always answers,
proposing the objective a scope already knows, so the lines change nothing
there. Its `turret_slot` is `null` without a turret.

```bash
OBJECTIVE=$(call $API/current_slot_objective_question | jq -r .proposed)   # 200
SLOT=$(call $API/current_slot_objective_question | jq -r .turret_slot)    # 200: null without a turret
call --json "{\"objective_id\": \"$OBJECTIVE\", \"slot\": $SLOT}" $API/confirm_objective   # 200
call -X PUT --json '{"channel": "BF", "acquire": "image"}' $API/channel_settings   # 200: BF's settings
PROTOCOL=$(call --json '{}' $API/create_empty_protocol | jq -r .handle)        # 200
MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # its job: 202 while it runs, 200 once it has ended
call -H 'Prefer: wait=60' $API/jobs/$MOVE               # 200: "status": "completed"
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200: [0], the new step's index
JOB=$(call --json "{\"protocol\": \"$PROTOCOL\"}" $API/protocol_runner/start_single_scan | jq -r .id)   # its job: 202 while it runs, 200 once it has ended
call -H 'Prefer: respond-async' $API/jobs/$JOB           # 200: the job as it stands, its "progress" where the run has got
FILES=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -r .files.id)   # 200: "status": "completed", "result" the RunOutcome
call -H 'Prefer: wait=60' $API/jobs/$FILES               # 200: "result" the RunFiles, once the images are on disk
call "$API/live_folder_listing?name=ProtocolData"        # 200: the run's folder
```

Take the control session, and see another write refused while it is held.

```bash
CONTROL=$(call --json '{"name": "walkthrough"}' $API/take_control | jq -r .control_session_id)   # 200: the id, for this client alone
call --json '{"z_um": 3000.0}' $API/scope/motion/start_move_z                    # 409 control_session_held
MOVE=$(call -H "Control-Session: $CONTROL" --json '{"z_um": 3000.0}' $API/scope/motion/start_move_z | jq -r .id)   # its job: 202 while it runs, 200 once it has ended
call -H 'Prefer: wait=60' $API/jobs/$MOVE               # 200: "status": "completed"
call --json "{\"control_session_id\": \"$CONTROL\"}" $API/end_control                    # 200
call $API/events/held                                    # 200: where a poll of the events begins
```

A client that holds a connection open reads the events as they happen with
`curl -N $API/events`.

## Serving another computer

Shipped, the server answers this computer only (`127.0.0.1`). To drive the
scope from another computer over a dedicated cable, or a private network the
lab trusts, name the scope PC's address on that link:

```json
"rest_api": {
    "enabled": true,
    "port": 8000,
    "address": "192.168.10.2",
    "allowed_clients": ["192.168.10.3"]
}
```

- `address` is one address of the scope PC, IPv4 or IPv6, never `0.0.0.0` or
  `::` (every network the PC is on), never a name such as `localhost` (write
  `127.0.0.1`), and not a link-local IPv6 address with a zone (`fe80::1%eth0`).
- `allowed_clients`, optional, lists the client addresses or networks served
  (`"192.168.10.3"`, `"192.168.10.0/24"`); a request from any other address is
  refused `403` (`client_not_allowed`, [Problems](#problems)). Empty, every client that can reach the
  address is served. A network is written as its network address: `192.168.10.0/24`,
  not `192.168.10.5/24`. Each entry is the address's family, and a list beside
  `127.0.0.1` is refused, since no other computer reaches it.

This is plain HTTP with no credential: anyone who can reach the address drives
the scope, and the control session's id travels unencrypted. The allowlist
guards against a client on the wrong network, not an attacker on the same one.
Use it on a cable or a network you trust. Nor does it bound connections: a
machine that can reach the address can open them faster than their header
deadline closes them, until the server, and LumaViewPro with it, has no more
files it can open.

On the scope PC:

- **Connect the network before LumaViewPro starts.** An unplugged cable takes
  its address with it, so a server started before the cable is in cannot take
  the address. LumaViewPro says so and runs with REST off until it restarts,
  and the server with no window prints it and exits `1`.
- **The firewall.** The installer adds no firewall rule: only REST on a
  network address needs one. Windows asks, the first time LumaViewPro serves
  on a network, whether to allow it, and answering needs an administrator.
  Press **Show more** and tick both **Public networks** and **Private
  networks** before **Allow**: Windows ticks only the type of the network the
  PC is on at that moment, and a client may come in on the other, since a
  direct cable with fixed addresses is an unidentified network, which Windows
  counts as Public. Canceling the prompt
  makes Windows block LumaViewPro, and a block outranks any allow. Where no
  one can answer the prompt, or after a cancel, an administrator opens it in
  a Command Prompt run as administrator, the first line removing any block:

  ```
  netsh advfirewall firewall delete rule name=all dir=in program="C:\Program Files\LumaViewPro\lumaviewpro.exe"
  netsh advfirewall firewall add rule name="LumaViewPro REST" dir=in action=allow program="C:\Program Files\LumaViewPro\lumaviewpro.exe" enable=yes
  ```

  `netsh advfirewall firewall delete rule name="LumaViewPro REST"` removes
  it. A site whose policy ignores local rules needs its IT to add the rule.
  A rule is for one program: for the installed server with no window, name
  `C:\Program Files\LumaViewPro\rest_server\lumaviewpro_server.exe`
  in both lines.
  A server run from source serves through its `python.exe`, and Windows asks
  for that program instead. On Linux, a firewall that is on (firewalld on Fedora and RHEL, ufw when enabled
  on Ubuntu) drops the connection with no prompt and no message: open the port,
  for example `sudo firewall-cmd --permanent --add-port=8000/tcp && sudo
  firewall-cmd --reload`, or `sudo ufw allow from 192.168.10.3 to any port 8000
  proto tcp`.
