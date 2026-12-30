# The Lumascope API guide

This guide shows how to drive an Etaluma Lumascope from your own program, in
Python or over REST: how the API fits together, and how to do each task with
it. Every member, field, closed set and outcome class is in the
[API reference](api-reference.md), generated from the code; this guide links to
it rather than repeating it. The guide is this page and the files under
[`guide/`](guide): load the ones [the map](#the-map) names for your task.

**What freezes.** The API is frozen: a release changes it only as the
[changelog](api-changelog.md)'s rules allow, an addition or a behavior change
at a minor version, never a rename or removal without a deprecation cycle.
Each change is a row there. Every 4.x release serves the REST API at the same
`/api/v1/<member>` routes, and your program reads the version it runs against as
`session.app_version` (`GET /api/v1/app_version`). What freezes is what the
[API reference](api-reference.md) lists, the
[setting paths](api-reference.md#settings) among them, and the plugin contract
([Plugins](#plugins)), with one exception: the simulator's surface --
[`SimulationAPI`](api-reference.md#SimulationAPI),
[`SimulatedScope`](api-reference.md#SimulatedScope) (the `simulated_scope=` of
`create`) and every type only those two take, hold or return -- may change in
any 4.x release ([The simulator](guide/simulator.md#the-simulator)). Etaluma's
bench and support members are not in the reference and are outside the freeze.

**Contents.** [What LumaViewPro is](#what-lumaviewpro-is) ·
[Supported Lumascopes](#supported-lumascopes) ·
[The architecture at a glance](#the-architecture-at-a-glance) ·
[The map](#the-map) · [Plugins](#plugins) · [The changelog](api-changelog.md)

## What LumaViewPro is

LumaViewPro controls Etaluma's Lumascope microscopes: the LEDs that light the
sample, the stage, focus and objective turret that move it, and the camera that
images it. It runs as a desktop application, and the API it is built on is open
to your own programs:

- **Python**, in the same process: a script, a notebook, or a
  plugin loaded into LumaViewPro.
- **REST**, over HTTP from any language: a server LumaViewPro starts beside its
  window, or one you start without a window at all.

This guide is for researchers who script an experiment and for developers who
integrate a Lumascope into a larger system. LumaViewPro runs on Python 3.12 and
3.13, on Windows, macOS and Linux.

Choose your way in by what it needs:

| Way in | Needs | Beside LumaViewPro's open window? |
|---|---|---|
| A Python program | LumaViewPro's source and the Python its install script set up ([Where it runs](guide/python.md#where-it-runs)) | No, on a real scope: one program opens a scope at a time; a second is refused `ScopeInUseError` ([One session per scope](guide/concepts.md#one-session-per-scope)). A simulated one runs beside it. |
| A REST client of LumaViewPro's own server | An installed or source LumaViewPro with `rest_api.enabled` on ([Serving it](guide/rest.md#serving-it)) | Yes: the server runs beside the window |
| A REST client of a server with no window | An installed LumaViewPro, `rest_server\lumaviewpro_server.exe`, or its source, `python -m lumascope.rest` ([Serving it](guide/rest.md#serving-it)) | No: it is the one program on the scope |
| A plugin | LumaViewPro run from source: an installed LumaViewPro loads its built-in plugins alone ([plugin-tutorial.md](plugin-tutorial.md)) | It runs inside the window |

A REST client itself needs only HTTP, from any language. To start, bring a session up on the simulator, which needs no microscope
([Bringing a session up in Python](guide/python.md#bringing-a-session-up-in-python),
`simulate=True`), or start a simulated server
([Serving it](guide/rest.md#serving-it), `--simulate`); each also says where
your settings, captures and logs live.

## Supported Lumascopes

Every shipped Lumascope is supported. The models differ in what they have, and
the API tells your program what the attached scope has, so it never needs to
know models by name. Here, as in every example, `session` is the
`ScopeSession` your program brought up and `scope` is `session.scope`:

```python
caps = scope.capabilities                   # read once, when the scope came up
print(caps.axes, caps.has_xy_stage, caps.has_turret)
print(caps.camera_model, caps.sensor_pitch_um, caps.max_led_ma)
```

`caps.image_center` is how far the unit's optical axis lands from the middle
of the sensor, as measured at the factory, or None for a unit nobody measured.
It is stated only: a frame is centered on the middle of the sensor.

Over REST it is `GET /api/v1/scope/capabilities`. `camera_model` names the
sensor, not the scope: every FX2 model answers `MT9P031-LS620`.

| Model | Focus (Z) | XY stage | Turret | Channels | Controller |
|---|---|---|---|---|---|
| LS820 | yes | -- | -- | BF, PC, DF, Ex405, Ex488, Ex589 | EL-0940 |
| LS850 | yes | yes | -- | BF, PC, DF, Ex405, Ex488, Ex589 | EL-0940 |
| LS850-0 | yes | yes | -- | BF, PC, DF | EL-0940 |
| LS850T | yes | yes | yes | BF, PC, DF, Ex405, Ex488, Ex589 | EL-0940 |
| LS850T-0 | yes | yes | yes | BF, PC, DF | EL-0940 |
| Lumi | yes | -- | -- | BF, PC, DF, Lumi | EL-0940 |
| LS560 | -- | -- | -- | BF, Ex488 | FX2 |
| LS460 | -- | -- | -- | BF | FX2 |
| LS620 | -- | -- | -- | BF, Ex405, Ex488, Ex589 | FX2 |
| LS720 | yes | yes | -- | BF, Ex405, Ex488, Ex589 | FX2, with a TMCM-6110 motor board |

- **Channels.** `BF` brightfield, `PC` phase contrast, `DF` darkfield, `Ex405`,
  `Ex488` and `Ex589` fluorescence named for its excitation wavelength in nm, and
  `Lumi` luminescence, which lights no LED. The FX2 models label brightfield
  "BF-Phase". Which channels the
  attached scope has, and which LEDs each drives, is `scope.channel_identity`
  ([Illumination](guide/light-and-camera.md#illumination)).
- **EL-0940 models** have one mainboard carrying the LED controller and the
  motor controller, and a Basler or IDS camera, either on any model
  (`scope.capabilities.camera_model` says which).
- **FX2 models** have one USB device that serves both the camera and the LEDs.
  The LS720 adds a TMCM-6110 motor board for X, Y and focus; the LS460, LS560
  and LS620 have no motion, and present identically, so the user selects which.

## The architecture at a glance

| Layer | What it is | How a caller reaches it |
|---|---|---|
| The session, `ScopeSession` | One per microscope, brought up by `ScopeSession.create` the same way in every host. It owns the settings, protocols, runs, captures, the control session and outcomes. | In Python, the session your program brought up, or the one a plugin is handed; over REST, `/api/v1/<member>`. |
| The scope, `session.scope` | The instrument, one area per part: `motion`, `illumination`, `camera`, `imaging` and the rest. | In Python, `session.scope.<area>`; over REST, `/api/v1/scope/<area>/<member>`. |
| The drivers and the hardware | The motor board, the LED board and the camera, or the simulator, which stands in for every board. | Only through the scope. |

LumaViewPro's window is one client of the same API, and its REST server, beside
the window or run without one, has one route per member that crosses the wire.
Each route is described at `/api/v1/openapi.json` (OpenAPI 3.1), with an
interactive reference at `/docs`, both served by the server itself.

- **Python and REST are one API**: `scope.motion.start_move_z` is
  `POST /api/v1/scope/motion/start_move_z`, with the same refusals, faults and
  events; the waiting form, `move_z`, is in-process, and a REST client reads
  the `start_` form's job instead. Each part's commands, from every caller, run one at a time, in order.
- **A call that works returns its value; every other outcome is a typed
  exception** with a `reason`. A run is the one exception: how it ended is
  the `RunOutcome` its operation's `result()` returns, and only a run
  refused before it starts raises. It is raised to the caller or reported to
  listeners. It is a refusal (nothing was done), a fault (something broke), a
  notice (something the caller should know, a stopped move among them) or
  quiet (an expected answer, such as a wait that ran out).
- **One client at a time may take the control session**, so that no other
  client writes ([Who may act](guide/concepts.md#who-may-act)).
- **Work holds the scope for its length** -- a run, a home, a recording, a
  diagnostic -- and a command that would change what it uses is refused
  ([The holders](guide/concepts.md#the-holders)).

The detail is [concepts.md](guide/concepts.md).

## The map

New to LumaViewPro's API: [getting-started.md](guide/getting-started.md)
installs it from source, checks the install, and runs your client (Python,
`curl` or MATLAB) on a simulated scope, then on a real one. A first program:
run [`first_still.py`](api_examples/first_still.py) on the simulator, as
[its README](api_examples/README.md) says, and change it from there. For every task, read four sections of [concepts.md](guide/concepts.md)
first: [Words this guide uses](guide/concepts.md#words-this-guide-uses),
[Outcomes](guide/concepts.md#outcomes),
[Bringing a session up](guide/concepts.md#bringing-a-session-up) and
[Who may act](guide/concepts.md#who-may-act). Then read
[python.md](guide/python.md) if your program calls the API from Python, in its
own process or as a plugin, or [rest.md](guide/rest.md) if it calls over HTTP;
over HTTP, [A walkthrough](guide/rest.md#a-walkthrough) is the fast path, a
worked session with `curl`. Then read the files the task's row names; each
links to the others, and to the rest of concepts.md, where it needs them. Every member, field and outcome is in the
[API reference](api-reference.md), which the files link into by anchor.
[`api_examples/`](api_examples) holds a Python script per task, each with a
`.sh` twin that does the same over REST with `curl`, and four with a `.m` form
for MATLAB; its [README](api_examples/README.md) says how to run them.

| Task | Start from | Example | Read |
|---|---|---|---|
| Install from source and check it; serve a simulated scope or a real one, and run a client against it | the install script; `python -m lumascope.rest`, or installed `rest_server\lumaviewpro_server.exe` | `first_still` | [getting-started.md](guide/getting-started.md) |
| Bring a session up; read and write its settings | `ScopeSession.create` (`simulate=True` for the simulator), `session.startup_motion()`, `session.set_setting` | `first_still` | [concepts.md](guide/concepts.md), [python.md](guide/python.md), [rest.md](guide/rest.md) |
| Move the stage, the focus or the turret, by stage position or on the plate | `scope.motion`'s `home`, `move_z`, `move_xy`, `move_to_well`, `move_turret`, which wait, in-process; over REST their `start_` forms (`start_home`, `start_move_z`, `start_move_xy`, `start_move_to_well`, `start_move_turret`), read as jobs; `scope.motion.axis_limits` bounds every move | `motion` | [motion.md](guide/motion.md) |
| Light a channel; set the camera | `session.show_channel`, the channel a capture is named for; `scope.illumination.led_on`, `leds_off`; `session.set_channel_settings`; `scope.camera.set_exposure_ms`, `set_gain_db` | `channel_settings` | [light-and-camera.md](guide/light-and-camera.md) |
| Take a still or a recording; download a file | `session.capture_still`, `session.manual_capture.start_save_still`, `session.manual_recording.start`; the record a saved file carries | `first_still`, `still_as_array` | [light-and-camera.md](guide/light-and-camera.md), [captures-and-files.md](guide/captures-and-files.md) |
| Run a scan, a protocol, an autofocus or a z-stack; follow it; build a stack, stitch, composite or video from its folder | `session.create_empty_protocol`, `session.add_step`, `session.protocol_runner` (`start_single_scan`, `start_protocol`, `start_autofocus`, `start_zstack`), the run's `Operation.progress()`, `session.post_processing.build` | `scan`, `z_stack_saved`, `stop_a_run` | [runs.md](guide/runs.md) |
| Take the control session, so no other client writes ([Who may act](guide/concepts.md#who-may-act)) | `session.take_control`, `session.acting_in_control`, `session.end_control`; over REST, the `Control-Session` header ([The control session](guide/rest.md#the-control-session)) | `control_session` | [concepts.md](guide/concepts.md), [python.md](guide/python.md), [rest.md](guide/rest.md) |
| Hear outcomes, events and live frames ([Hearing outcomes](guide/python.md#hearing-outcomes), [The event stream](guide/rest.md#the-event-stream)) | `session.add_outcome_listener`, `scope.imaging.add_frame_listener`; `GET /api/v1/events`, `GET /api/v1/live` | `listen` | [python.md](guide/python.md), [rest.md](guide/rest.md) |
| Test against the simulator, or inject a fault; test a REST client without a server | `simulate=True`, `scope.simulation`; `TestClient(build_app(session))` ([Testing a client without a server](guide/rest.md#testing-a-client-without-a-server)) | `refusals_and_faults` | [simulator.md](guide/simulator.md), [rest.md](guide/rest.md) |
| Drive the scope from another acquisition engine (Micro-Manager, pymmcore-plus, a lab's own sequencer) | `session.capture_still(exposed_after_call=True)`, `scope.camera.set_exposure_ms`, `scope.illumination.led_on` | | [outside-engines.md](guide/outside-engines.md), [light-and-camera.md](guide/light-and-camera.md) |
| Call the API from MATLAB, by calling its Python in MATLAB or over REST | the examples' `lvpy.connect`; `matlab.net.http.RequestMessage`, the examples' `call` and `request` helpers | `take_a_picture`, `live_view`, `control_panel`; over REST `first_still`, `scan`, `stop_a_run`, `refusals_and_faults`, `live_view` | [matlab.md](guide/matlab.md), [rest.md](guide/rest.md) |
| Serve REST, on this computer or for a client on another; learn it from a worked session with `curl` ([Serving it](guide/rest.md#serving-it), [A walkthrough](guide/rest.md#a-walkthrough), [Serving another computer](guide/rest.md#serving-another-computer)) | `python -m lumascope.rest`, `build_server` | the walkthrough | [rest.md](guide/rest.md) |
| Write a plugin | `PluginSpec`, `ctx.plugins.<namespace>.register` | | [plugin-tutorial.md](plugin-tutorial.md), [python.md](guide/python.md) |
| Write a program with a window (Tk, Qt, wx), or have an assistant write one ([The prompt](guide/window.md#the-prompt)) | `ScopeSession.set_ui_dispatcher`, `ScopeSession.start_window_bring_up`, `session.start_request`, `ScopeSession.report_uncaught`, `scope.imaging.display_pixels` | `window` | [window.md](guide/window.md), [python.md](guide/python.md) |

## Plugins

A plugin extends LumaViewPro: a post-processor or a live frame processor.
It is a Python package loaded at startup, handed the
session, and it uses the API this guide describes. How to write one, its
lifecycle, and which plugin API level a host offers are in
[`plugin-tutorial.md`](plugin-tutorial.md); what each level holds is
[`plugin-api-levels.md`](plugin-api-levels.md). A plugin needs LumaViewPro
run from source: an installed LumaViewPro loads its built-in plugins alone. The plugin contract -- the session's
`plugins` and the namespaces' members the tutorial teaches -- is frozen with the
API. A plugin cannot add REST routes in this release, and that
namespace is outside the freeze
([The reserved namespace](plugin-tutorial.md#the-reserved-namespace)).
