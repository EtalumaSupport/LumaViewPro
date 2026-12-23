# LumaViewPro -- Plugin Tutorial

## What a plugin is

A LumaViewPro plugin is a Python package that the host discovers at
startup via the `lvp.plugins` entry-points group. Each plugin exposes
a module-level `PluginSpec`, a `register(ctx)` function, and an
optional `unregister(ctx)`. `register(ctx)` calls one or more
`ctx.plugins.<namespace>.register(...)` methods to attach the
plugin's handlers; the host wraps the call in try/except so a bad
plugin cannot crash the app. `ctx` is the `ScopeSession` hosting the
plugin: the same session LumaViewPro's window, REST and scripts drive. A
plugin starts from it as every caller does: the session's members for what is the
session's (its settings, the shown channel, runs, captures), `ctx.scope.<api>`
for the hardware ([the API guide](api-guide.md)).

A plugin of yours loads only in LumaViewPro run from source: an installed
LumaViewPro loads its built-in plugins alone
([Project layout and registration](#project-layout-and-registration)).

Five namespaces are defined for 4.x:

| Namespace | Purpose | State in this release |
|---|---|---|
| `panels` | A panel in the window, described as data, and its runs | live; see [A panel](#a-panel) below |
| `ui` | Adds widgets at the window's mount points | not published: its one mount is the Kivy window's, which the Qt window replaces |
| `post_processing` | Operates on saved capture folders | live; this tutorial's subject |
| `live_processing` | Per-frame listeners on the live camera stream | live; see **Live frame listeners** below |
| `rest` | HTTP sub-routers mounted under `/plugins/<name>/` | reserved: a plugin cannot add REST routes in this release |

This tutorial covers `post_processing` end-to-end, then `panels`
([A panel](#a-panel)). The other three are under **Lifecycle and namespaces**: **Live frame listeners**, **The
reserved namespace**, and **UI mounts**, which says why `ui` is not yours
to register in this release.

---

## Hello-world post-processor

The smallest possible plugin: a processor that walks an input
directory, tags every TIFF it finds, and writes a one-line summary
into the output directory. No image edits; the goal is to see the
contract end-to-end. Its spec sets `auto_run_on_protocol_complete`, so it
runs after every full protocol run (`start_protocol`, the window's *Run Full
Protocol*; [Running it](#running-it)). Its two files
are in [`api_examples/hello_postproc/`](api_examples/hello_postproc), as
this page shows them.

### Directory layout

```text
hello_postproc/
    pyproject.toml
    hello_postproc/
        __init__.py
    tests/
        test_hello_postproc.py
```

`tests/` is yours to add ([Testing your plugin](#testing-your-plugin)); it goes
inside the project folder, beside `pyproject.toml`.

### `hello_postproc/__init__.py`

```python
"""Hello-world post-processor for LumaViewPro.

Registers a processor that lists the TIFFs in input_dir and writes a
summary.txt into output_dir. Demonstrates the plugin contract; not a
useful processor on its own.
"""

from __future__ import annotations

import os
from typing import Any

from lumascope import PluginSpec, ProcessorResult


__version__ = '0.1.0'


spec = PluginSpec(
    name='hello_postproc',
    version=__version__,
    requires_lvp_version='>=4.0.0',
    description='Lists TIFFs in a capture folder and writes a summary.',
    capabilities=('scope.imaging',),
    auto_run_on_protocol_complete=True,
    author='Your Name',
    url='https://example.com/hello_postproc',
)


def _process(input_dir: str, manifest: dict, output_dir: str) -> ProcessorResult:
    """Processor callable. Signature is fixed by the post_processing namespace.

    Args:
        input_dir: Absolute path to the capture folder being processed.
        manifest: Capture manifest dict. After a run it is
            {'protocol_name', 'run_dir', 'trigger_source'}; treat other
            keys as opaque.
        output_dir: Absolute path the plugin writes outputs into: after a
            run, <run folder>/<plugin name>. The host creates this
            directory before invoking the processor.

    Returns:
        ProcessorResult naming the produced files plus a one-line
        user-facing message.
    """
    tiffs = []
    for entry in sorted(os.listdir(input_dir)):
        if entry.lower().endswith(('.tif', '.tiff')):
            tiffs.append(entry)

    summary_path = os.path.join(output_dir, 'summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as fh:
        fh.write(f'hello_postproc v{__version__}\n')
        fh.write(f'input_dir: {input_dir}\n')
        fh.write(f'tiff_count: {len(tiffs)}\n')
        for name in tiffs:
            fh.write(f'  - {name}\n')

    return ProcessorResult(
        success=True,
        outputs=(summary_path,),
        message=f'Tagged {len(tiffs)} TIFF(s).',
    )


#: The lowest plugin API level carrying everything this plugin calls.
PLUGIN_API_LEVEL_NEEDED = 330


def register(ctx: Any) -> None:
    """Called once at app startup. Attach the processor to the registry."""
    # A LumaViewPro older than plugin levels has no plugin_api_level: 0.
    level = getattr(ctx, 'plugin_api_level', 0)
    if level < PLUGIN_API_LEVEL_NEEDED:
        raise RuntimeError(
            f'hello_postproc needs plugin API level {PLUGIN_API_LEVEL_NEEDED}; '
            f'this LumaViewPro has {level}'
        )
    ctx.plugins.post_processing.register(spec, _process)


def unregister(ctx: Any) -> None:
    """Optional. Called at app shutdown in reverse load order.

    Nothing to tear down for this plugin. Implementations that opened
    files, started threads, or added listeners of their own (a run-state
    listener, a frame listener added through scope.imaging) must release
    them here so a clean re-load works; a frame listener registered
    through ctx.plugins.live_processing the host removes first.
    """
    return None
```

### What each `PluginSpec` field means

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Unique within a namespace. Duplicate -> `PluginRegistrationError`. |
| `version` | yes | Your plugin's version. Free-form; not parsed by the host. |
| `requires_lvp_version` | yes | A PEP 440 version specifier: `>=4.0.0`, `~=4.0.0` (4.0.x), `>=4.0,<5`. The host is compared by its leading release, `X.Y.Z` (`4.0.0-beta8` is 4.0.0). A value that is not a specifier, or is empty, is not met: the plugin is not loaded. |
| `description` | yes | One sentence saying what the plugin does. |
| `capabilities` | no | Tuple of dotted paths the plugin uses (`scope.imaging`, `scope.camera`). A declaration only: not read, and not sandbox-enforced, in 4.x. |
| `author` | no | Free-form. |
| `url` | no | Free-form. |
| `auto_run_on_protocol_complete` | no | `post_processing` only. `True` hands your processor the folder of every run `start_protocol` starts, whoever started it; no other run is handed on. See **After a protocol**. Defaults to `False`. |

`PluginSpec` is a frozen dataclass; attempting to mutate a field
after construction raises.

The support report records each loaded plugin's `name`, `version`
and namespace, each plugin that did not load with its reason, and the
errors a loaded plugin raised while the host called it.

### What `ProcessorResult` means

| Field | Meaning |
|---|---|
| `success` | True if the processor completed. When the host ran it (**After a protocol**), False is reported to the person as your plugin's failure, with your `message`. |
| `outputs` | Tuple of absolute paths of the files the processor wrote, a tuple and not a list (a list is not refused, but leaves the frozen record unhashable). When the host ran it, its log says how many and the folder they share, without normalizing them. |
| `message` | One-line summary for the person using the microscope; no internal IDs or exception class names. Logged when the host's run succeeds, shown when it fails. |

`ProcessorResult` is also a frozen dataclass.

---

## Project layout and registration

The host discovers plugins via the `lvp.plugins` entry-points group.
A minimum `pyproject.toml` for the `hello_postproc` package above:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "hello-postproc"
version = "0.1.0"
description = "Hello-world post-processor for LumaViewPro."
requires-python = ">=3.12"
authors = [{name = "Your Name", email = "you@example.com"}]

[project.entry-points."lvp.plugins"]
hello_postproc = "hello_postproc"

[tool.setuptools.packages.find]
where = ["."]
```

The single line under `[project.entry-points."lvp.plugins"]` is what
makes the plugin discoverable. The left side (`hello_postproc`) is
the entry-point name shown in error messages; the right side is the
importable module that exposes `spec`, `register`, and optionally
`unregister`.

Install into the same Python environment LumaViewPro runs in:

```text
pip install -e /path/to/hello_postproc
```

A plugin you install needs LumaViewPro run from source: the installed
app loads its built-in plugins alone.
A plugin runs on the package versions LumaViewPro's `requirements.txt`
pins: a dependency of yours that moves one makes every start refuse
(`'packages_not_as_pinned'`, naming the package).

Restart LumaViewPro. At startup its session iterates entry points,
imports each one, reads its `spec`, checks `requires_lvp_version`
against the running LumaViewPro version, then calls `register(ctx)`. If any
step fails the plugin is skipped and the rest of the app keeps loading;
when discovery ends, every plugin that did not load is reported
together, once, each with its reason.

### Running it

Set the protocol to one scan first: Period and Duration 0 in the window, or
`session.set_protocol_schedule(protocol, period_s=0, duration_s=0)` in a
script. A new protocol runs the stored schedule, a scan every 20 minutes for
48 hours, and the folder is handed over only when the whole run ends. Then
run a Full Protocol (`session.protocol_runner.start_protocol`; in the window,
Run Full Protocol). Once the run's images are written, LumaViewPro hands
its folder to `hello_postproc`, which writes
`<run folder>/hello_postproc/summary.txt`, listing every TIFF the run saved.
A single scan, an autofocus or a z-stack is handed to no processor
([After a protocol](#after-a-protocol-optional)).

---

## Testing your plugin

A test loads your plugin as LumaViewPro does: a session on the simulated
scope's `fast` tier, then `session.load_plugins()`, which finds your plugin by
its entry point, reads its `spec`, checks `requires_lvp_version` and calls
your `register` with the session. So install the plugin first
(`pip install -e`, [Project layout and registration](#project-layout-and-registration)).
`load_plugins` loads every other plugin installed in that Python too, and the
built-ins. A plugin that does not load is not raised: the test reads why in
`session.plugin_health.not_loaded`. The session's settings are the shipped
ones, and nothing it writes is saved ([the simulator's
Tiers](guide/simulator.md#tiers)).

Place this in `tests/test_hello_postproc.py`, and run pytest from the folder
holding `pyproject.toml`:

```python
"""Tests for hello_postproc. Run with: pytest tests/test_hello_postproc.py"""
from __future__ import annotations

import pytest

import lumascope
from lumascope import ScopeSession

import hello_postproc


@pytest.fixture
def session(tmp_path):
    """A simulated session per test, its plugins loaded as LumaViewPro loads them."""
    lumascope.configure_logging(log_files=False)
    session = ScopeSession.create(
        {"simulator_tier": "fast", "live_folder": str(tmp_path / "capture")},
        simulate=True,
    )
    try:
        session.load_plugins()
        yield session
    finally:
        session.shutdown()


def test_loads_in_post_processing_namespace(session):
    assert "hello_postproc" in session.plugins.post_processing.names(), (
        session.plugin_health.not_loaded
    )


def test_processor_writes_summary(session, tmp_path):
    processor = session.plugins.post_processing.get("hello_postproc")

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    (input_dir / "frame_001.tiff").write_bytes(b"")
    (input_dir / "frame_002.tif").write_bytes(b"")
    (input_dir / "notes.txt").write_bytes(b"")

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    result = processor(str(input_dir), {}, str(output_dir))

    assert result.success is True
    assert result.outputs == (str(output_dir / "summary.txt"),)
    summary = (output_dir / "summary.txt").read_text(encoding="utf-8")
    assert "tiff_count: 2" in summary


def test_register_refuses_a_level_below_the_one_it_needs(session, monkeypatch):
    monkeypatch.setattr(
        hello_postproc, "PLUGIN_API_LEVEL_NEEDED", session.plugin_api_level + 1
    )
    with pytest.raises(RuntimeError, match="needs plugin API level"):
        hello_postproc.register(session)


def test_unregister_does_not_raise(session):
    hello_postproc.unregister(session)
```

Run them with the Python LumaViewPro's install script set up
([Where it runs](guide/python.md#where-it-runs)), which imports `lumascope`
from any folder.

## A panel

A plugin gives the person controls in LumaViewPro's window by describing a
panel as data: tabs of controls, from the kinds `lumascope` publishes
(`Choice`, `NumberField`, `TextField`, `Check`, `Facts`, `RunButton` and
`Folded`). The window draws it as a section of its left panel, after its
own sections, with the run strip in view under it, so the plugin
writes no window code and its panel survives a change of window. The
description is checked whole when it is registered: a key that is empty or used
twice, an empty tab or `Folded`, a `Folded` inside a `Folded`, or a choice that
lists an option twice or does not offer its default is refused then
(`PluginRegistrationError`), never when it is drawn.

A `RunButton` names a run: a plain blocking function, `run(inputs)`, that
LumaViewPro runs on a worker of its own, so the plugin builds no thread. It
is handed a `PanelRunInputs`:

- `values`: its own tab's values, already checked. A number box's text is
  read as a number (None for an empty box), and one holding no number is
  refused `not_a_number`, naming the box, before the run is called;
- `progress(progress_pct, status)`: how far it has got, 0 to 100, for the
  panel's status line; a figure that is not a number from 0 to 100 is dropped
  and reported once, and the run goes on;
- `ask(message)`: a yes or no question to the person, which waits, without
  a time limit, until it is answered or the run is stopped;
- `is_stopping`, and `on_stop(callback)` for a run that has a stop of its own:
  `callback(closing)` is called at Stop, the panel's or the red STOP's from
  any client, and again with `closing` true if LumaViewPro's close comes
  after. A run that stops its own moves, under the claim it holds, calls
  `session.scope.motion.halt()`: `stop_motion()` is a person's STOP, and
  stops the run.

It answers a `PanelRunResult`: a `message` for the person and its `outputs`, the
absolute paths of the files it wrote. A run closes over the session its plugin's `register` was handed, as
every plugin callable does; `PanelRunInputs` carries no session. One plugin run is
live at a time, and LumaViewPro's close stops it and waits for it. A `Facts`
read runs on the window's thread: it reads held state and never waits.

Any client in LumaViewPro's process drives a panel's runs as the window
does, through `ctx.plugins.panels`: `start_run(plugin_name, run_name, values)`
returns the run's `Operation`, `stop_run(plugin_name)` stops it, `answer` answers
its question by id, and `panel_state(plugin_name)`, with its listener, reads it.
REST does not carry them.

### `hello_panel/__init__.py`

```python
"""Hello-world panel for LumaViewPro: a number box and a run that counts down from it."""

from __future__ import annotations

import time
from typing import Any

from lumascope import (
    NumberField,
    Panel,
    PanelRunInputs,
    PanelRunResult,
    PluginSpec,
    RunButton,
    Tab,
)

__version__ = '0.1.0'


spec = PluginSpec(
    name='hello_panel',
    version=__version__,
    requires_lvp_version='>=4.1.0',
    description='Counts down from a number, asking first.',
)


def _count_down(inputs: PanelRunInputs) -> PanelRunResult:
    """The run: asks, then counts down, saying how far it has got."""
    start = inputs.values['start'] or 3
    if not inputs.ask(f'Count down from {start}?'):
        return PanelRunResult('Not counted.')
    for left in range(start, 0, -1):
        if inputs.is_stopping:
            # The run ends stopped, whatever it answers.
            break
        inputs.progress(100 * (start - left) / start, f'{left} left')
        time.sleep(0.1)
    return PanelRunResult(f'Counted down from {start}.')


PANEL = Panel(
    'Hello',
    (
        Tab(
            'Count',
            (
                NumberField('start', 'Start from', integer=True, hint='3'),
                RunButton('count', 'Count down', _count_down),
            ),
        ),
    ),
)

#: The plugin API level that brought the panel names this plugin uses.
PLUGIN_API_LEVEL_NEEDED = 377


def register(ctx: Any) -> None:
    """Called once at app startup. Registers the panel."""
    level = getattr(ctx, 'plugin_api_level', 0)
    if level < PLUGIN_API_LEVEL_NEEDED:
        raise RuntimeError(
            f'hello_panel needs plugin API level {PLUGIN_API_LEVEL_NEEDED}; '
            f'this LumaViewPro has {level}'
        )
    ctx.plugins.panels.register(spec, PANEL)
```

Its `pyproject.toml` is the post-processor's with its own names:

```toml
[project]
name = "hello-panel"
version = "0.1.0"
requires-python = ">=3.10"

[project.entry-points."lvp.plugins"]
hello_panel = "hello_panel"
```

Its tests, in `tests/test_hello_panel.py`, drive the run as a script
would, through `session.plugins.panels`, with the session fixture of
[Testing your plugin](#testing-your-plugin):

```python
"""Tests for hello_panel. Run with: pytest tests/test_hello_panel.py"""
from __future__ import annotations

import threading

import pytest

import lumascope
from lumascope import ArgumentRefusedError, PanelRunEnd, PanelRunStoppedError, ScopeSession


@pytest.fixture
def session(tmp_path):
    """A simulated session per test, its plugins loaded as LumaViewPro loads them."""
    lumascope.configure_logging(log_files=False)
    session = ScopeSession.create(
        {"simulator_tier": "fast", "live_folder": str(tmp_path / "capture")},
        simulate=True,
    )
    try:
        session.load_plugins()
        yield session
    finally:
        session.shutdown()


@pytest.fixture
def asked(session):
    """The id of each question the panel's run asks, as a window hears them."""
    questions = []
    heard = threading.Event()

    def listener(state):
        if state.plugin_name == "hello_panel" and state.question is not None:
            questions.append(state.question.question_id)
            heard.set()

    session.plugins.panels.add_panel_state_listener(listener)
    yield questions, heard
    session.plugins.panels.remove_panel_state_listener(listener)


def test_the_count_runs_once_the_question_is_answered_yes(session, asked):
    questions, heard = asked
    panels = session.plugins.panels
    run = panels.start_run("hello_panel", "count", {"start": "2"})
    assert heard.wait(30)
    panels.answer("hello_panel", questions[0], True)
    assert run.result(30).message == "Counted down from 2."
    assert panels.panel_state("hello_panel").last_end is PanelRunEnd.DONE


def test_a_stop_ends_the_run_stopped(session, asked):
    _questions, heard = asked
    panels = session.plugins.panels
    run = panels.start_run("hello_panel", "count", {})
    assert heard.wait(30)
    panels.stop_run("hello_panel")
    with pytest.raises(PanelRunStoppedError):
        run.result(30)


def test_a_box_holding_no_number_is_refused_before_the_run(session):
    with pytest.raises(ArgumentRefusedError) as refused:
        session.plugins.panels.start_run("hello_panel", "count", {"start": "three"})
    assert refused.value.reason == "not_a_number"
```

---

## Lifecycle and namespaces

### Load

A host asks its session for plugins with `session.load_plugins()`;
LumaViewPro does at startup. A script's or a test's session that never
asks has none: `session.plugins` is None until `load_plugins()`. For each entry point in `lvp.plugins`, and then for each
built-in:

1. Import the module. Import failure -> not loaded.
2. Read module-level `spec`. Missing or not a `PluginSpec` -> not loaded.
3. Check the spec: a `requires_lvp_version` the running LumaViewPro version
   does not meet -> not loaded.
4. Call `register(ctx)` with the session. Exception -> remove whatever
   it registered before the exception (a widget, a processor, a frame
   listener), then call `unregister(ctx)`, if the plugin has one, for
   its own cleanup -> not loaded.
5. Track the module so `session.unload_plugins()` can call its
   `unregister` at shutdown.

A plugin that did not load is recorded with its reason, for
`session.plugin_health` and the support report.

An installed plugin claiming a built-in's name (the one built-in,
`stitcher`) keeps it; the built-in is the one reported as not loaded.

Each step's failure leaves the rest of the app intact. The one report
when discovery ends says, for each plugin, `The "<name>" plugin did not
load: <reason>.`, then `The rest of LumaViewPro is unaffected.` -- if
you see that on startup, that's why.

### Unload

At app shutdown `session.unload_plugins()` walks the loaded list in
reverse, removes each plugin's frame listener from the camera, and
calls its `unregister(ctx)`, a panel run of the plugin's stopped for the
close first; a session's `shutdown()` does it first for a host that did not. Exceptions are
caught and logged at WARNING; shutdown is not blocked by a plugin's
teardown failure. It runs before the hardware is disconnected: a plugin
driving the scope stops that work here and waits, bounded, for it to
put the scope back. Make a run of your own a panel's run ([A panel](#a-panel)):
`live_work` names it by the panel's title and the run's label, and the close stops it and waits for it, with nothing
more from you. `ctx.plugin_run_in_flight()`, which counted a run on a worker
you started, is deprecated: it works through 4.x with a `FutureWarning` and is
removed in 5.0.0.

Reverse order matters when plugin B was registered after plugin A
and depends on resources A exposes -- B comes down first.

### After a protocol (optional)

If your post-processing spec sets `auto_run_on_protocol_complete=True`,
your processor is handed the folder of every run `start_protocol` starts,
whoever started it, once its images are written and its hyperstack build has
ended; no other run is handed on. A run whose images are not all written is
handed to no processor. It runs on the post-processing lane, apart from the
run: the scope takes the next run while it works. From there a session
post-processing build runs inline, on the lane it is already on. A member
that waits for the scope -- a camera, motion or file call -- is refused
(`BlockingCallRefusedError`, `'blocking_on_worker'`); read the held state
instead, such as `ctx.scope.camera.exposure_ms`.

### UI mounts

The `ui` namespace is not published in this release: its one mount, an
item of the left sidebar's accordion, is the Kivy window's, which the Qt
window replaces, so a widget built for it would not survive the change.
Etaluma's own plugin mounts there; a plugin of yours does not. A mount a
plugin may rely on comes with members of its own, as a level in
[Plugin API levels](plugin-api-levels.md).

### Live frame listeners

`ctx.plugins.live_processing.register(spec, handler)` adds `handler`
as a listener on every frame the camera delivers, live view and runs
alike. The registry forwards to `scope.imaging.add_frame_listener`
under your plugin's name, so the log names your plugin when the
handler runs over its budget or raises. The host removes it when it
unloads your plugin, before it calls your `unregister(ctx)`, so your
`unregister` does not remove it. This is the way to add a listener that
lives as long as your plugin; a listener for a single action, one
characterization or one measurement, is added with
`scope.imaging.add_frame_listener(handler, name=...)` and removed by
whoever added it, with `remove_frame_listener` in a `finally`.

```python
def register(ctx):
    def on_frame(frame):
        # Runs on the camera's thread: return quickly, and never write
        # to frame.image (draw on frame.image.copy()).
        ...

    ctx.plugins.live_processing.register(spec, on_frame)
```

The handler is called `handler(frame)` with the camera's `Frame`
record. The record's fields, the read-only frame, the per-frame time
budget and the auto-removal of a handler that overruns it or keeps
raising are in the guide's [Live frames](guide/python.md#live-frames). With no
camera connected, registration raises and nothing is registered.

### The reserved namespace

The REST namespace is reserved, and a plugin cannot add REST routes in
this release, so a shipped plugin registers none. Registering a route
raises `PluginRegistrationError` (`rest_namespace_reserved`). The
namespace is outside the freeze. Don't catch and ignore the raise; let
your plugin fail to load, and serve what it needs through `post_processing`
or `live_processing`.

---

## What a plugin calls

What a plugin calls today. Every name here is published
([the reference](api-reference.md)); anything else is not API and may change in any release. A plugin
starts from the session, `ctx`, as every caller does.

- **The session's own**: a setting (`ctx.setting(path)`,
  `ctx.set_setting(path, value)`), the shown channel
  (`ctx.show_channel`, `ctx.light_shown_channel`), a still
  (`ctx.capture_still`), a saved still and a recording
  (`ctx.manual_capture`, `ctx.manual_recording`), protocols and their runs
  (`ctx.create_empty_protocol`, `ctx.load_protocol`, `ctx.protocol_runner`),
  the scope's clock (`ctx.host_steady_ns()`) and the level
  (`ctx.plugin_api_level`).
- **The hardware**, `ctx.scope.<api>`: `motion` (a position to keep,
  `positions_to_keep`; the axes, `axis_positions`), `illumination`, `camera`,
  `imaging` (whether a frame would count, `changes_in_force`,
  `judge_frame`), and the catalogs (`ctx.scope.labware`, `objective`,
  `all_labware`, `all_objectives`).
- **Registering**: `ctx.plugins.post_processing.register`,
  `ctx.plugins.live_processing.register` and a panel,
  `ctx.plugins.panels.register` ([A panel](#a-panel)); a plugin adds no REST
  routes and mounts no widget of its own.
- **Listening**: a frame listener for the plugin's life through
  `ctx.plugins.live_processing.register`, and one for a single action
  through `scope.imaging.add_frame_listener`; a position, turret or LED
  listener through `scope.motion.add_position_listener`,
  `add_turret_listener` and `scope.illumination.add_led_listener`; a
  settings change through `ctx.add_settings_listener`, called with the
  `SettingsChanged` a write stored, whoever wrote it. Each is handed its
  event's record, on the thread
  that caused the change, so UI work goes to the UI thread
  ([Threads](guide/python.md#events-and-listeners)).
- **Logging**: the `LVP` logger, or a name under it (`LVP.<plugin>`).

---

## The plugin API level

`session.plugin_api_level` says what
this LumaViewPro does that a plugin may rely on, within its major version.
A version cannot say it: many builds share one beta number. A change to
behavior a plugin relies on raises the level by one. A plugin checks it at
its own entry, as `hello_postproc`'s `register` does, against the lowest level
carrying everything it calls, and refuses below it, naming both levels; a host
older than plugin levels has no `plugin_api_level`, which reads as 0
(`getattr(ctx, 'plugin_api_level', 0)`). The person sees the refusal at
startup, as a plugin whose `register()` raised ([Common errors](#common-errors)),
and the rest of LumaViewPro loads. `PluginSpec.requires_lvp_version` still
states the versions the plugin runs on.

What each level holds is in
[`plugin-api-levels.md`](plugin-api-levels.md).

---

## Common errors

### Startup notification: `The "foo" plugin did not load: it has no module-level PluginSpec` for a plugin that has one

Python was started in the folder above the project, where the project
folder (the one holding `pyproject.toml`) is imported in place of the
installed package, as an empty namespace package. Start it in the project
folder, or in any folder but the one above it.

### `PluginRegistrationError: Plugin 'foo' already registered in 'post_processing'`

Two plugins (or one plugin's `register` called twice) tried to claim
the same name in the same namespace. Pick a different `spec.name`,
or ensure your `register(ctx)` runs exactly once. Names are unique
**within a namespace**; the same name across `post_processing` and
`live_processing` is allowed but not recommended for clarity.

### Startup notification: `The "foo" plugin did not load: version 0.1.0 needs LumaViewPro >=4.1.0, and this is 4.0.0`

Your `spec.requires_lvp_version` excludes the running LumaViewPro. Either
loosen the requirement (`>=4.0.0`), update LumaViewPro, or accept
that your plugin is gated to a future LumaViewPro.

### Startup notification: `The "foo" plugin did not load: its register() raised <ExceptionType>: <message>`

Your `register(ctx)` raised. The host removed whatever it had
registered before the exception -- nothing of the plugin is mounted,
run or called -- and then called your `unregister(ctx)` for any other
cleanup. The notification names the exception and its message; read the
log for the full traceback. Common causes are typos in the
spec (e.g. `capabilities=("scope.imaging",)` vs `capabilities="scope.imaging"`), or
your processor closing over a missing module-level binding.

### `TypeError` when host invokes your processor

`ctx.plugins.post_processing` calls processors with three positional
arguments: `(input_dir: str, manifest: dict, output_dir: str)`. A
method registered from its class (`MyProcessor._process`, where an
instance's `processor._process` was meant), or a callable of a different
positional shape, raises when the host calls it, not at registration.
Match the signature in the hello-world example above.

---

## Next steps

If something this tutorial promised doesn't work, or if you hit a
case the API can't express, file an issue against
`EtalumaSupport/LumaViewPro` with the smallest reproducing plugin
package attached.
