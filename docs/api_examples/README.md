# API examples

Each example does one task on a simulated microscope, so it needs no hardware
and moves nothing real. Each task comes in two forms that do the same thing,
and four of them in a third:

- `<task>.py` -- Python, calling the API in its own process.
- `<task>.sh` -- the same task over REST, with `curl`, against a simulated
  server running on a copy of LumaViewPro's `data/`.
- `<task>.m` -- the same task over REST from MATLAB, against the same
  server, each request sent through [`lvp.m`](lvp.m), the helper class
  beside it ([matlab.md](../guide/matlab.md)).

MATLAB has examples of its own too, chosen from what people do with a
microscope and calling LumaViewPro's Python in MATLAB, which is faster and
simpler than REST: [In MATLAB, with Python](#in-matlab-with-python).

| Task | Python | REST | MATLAB |
|---|---|---|---|
| A first saved still | [`first_still.py`](first_still.py) | [`first_still.sh`](first_still.sh) | [`first_still.m`](first_still.m) |
| Moving the focus, the stage and the turret; stopping a move | [`motion.py`](motion.py) | [`motion.sh`](motion.sh) | |
| A still as an array, saved nowhere: its pixels, depth and record | [`still_as_array.py`](still_as_array.py) | [`still_as_array.sh`](still_as_array.sh) | [`still_as_array.m`](still_as_array.m) |
| Channels with their own current, exposure and gain | [`channel_settings.py`](channel_settings.py) | [`channel_settings.sh`](channel_settings.sh) | |
| A scan of two wells, its images kept | [`scan.py`](scan.py) | [`scan.sh`](scan.sh) | [`scan.m`](scan.m) |
| Hearing outcomes, the stage's positions and a run's events; polling a run's progress | [`listen.py`](listen.py) | [`listen.sh`](listen.sh) | |
| Stopping a run | [`stop_a_run.py`](stop_a_run.py) | [`stop_a_run.sh`](stop_a_run.sh) | [`stop_a_run.m`](stop_a_run.m) |
| A saved z-stack and its maximum projection | [`z_stack_saved.py`](z_stack_saved.py) | [`z_stack_saved.sh`](z_stack_saved.sh) | |
| Refusals, one of each cause | [`refusals_and_faults.py`](refusals_and_faults.py) | [`refusals_and_faults.sh`](refusals_and_faults.sh) | [`refusals_and_faults.m`](refusals_and_faults.m) |
| Taking the control session | [`control_session.py`](control_session.py) | [`control_session.sh`](control_session.sh) | |
| The live view in a figure, for framing and focusing by eye | | | [`live_view.m`](live_view.m) |
| A program with a window: live view, the stage and focus moved, a still, a scan and its Stop, every notice, a clean close | [`window/window.py`](window/window.py) | | |

The window is Python alone: a REST client draws its own window from the
same routes the other twins call. The live view in a figure is MATLAB's
alone, since a Python program shows frames as the window does and `curl`
has no figure to show them in. It changes nothing on the scope. How any window drives LumaViewPro, in any
toolkit, is [window.md](../guide/window.md).

The examples are written for the shipped model, the LS850, and run as the
model your settings name. `first_still`, `still_as_array` and `live_view` run on every
model. `channel_settings`, `scan`, `listen`, `stop_a_run`, `z_stack_saved`,
`control_session` and the window's scan move to well B2, so they need an XY stage and a well
plate; a scope without them refuses the move. `channel_settings` also needs an
`Ex488` channel, which an LS850-0 has not. `motion` needs focus, which an
LS460, LS560 and LS620 have not. `refusals_and_faults` runs on every model but
a Classic (an LS460, LS560, LS620 or LS720), where pulling the camera's cable
takes the LEDs with it, so lighting the channel after it is refused.
What each one does is at the top of its file; `first_still.py` and the `.m`
files show what they print, and a `.sh` file's line comments the status each
answers. How the API fits
together is the guide, [`api-guide.md`](../api-guide.md); every
member is in [`api-reference.md`](../api-reference.md).

## In MATLAB, with Python

| What you want to do | File |
|---|---|
| Connect, home, see what the scope has, close it | [`connect_to_scope.m`](matlab/python/connect_to_scope.m) |
| Take a picture, show it, save it as a TIFF and a `.mat` | [`take_a_picture.m`](matlab/python/take_a_picture.m) |
| Watch the live picture, with a Start/Stop button | [`live_view.m`](matlab/python/live_view.m) |
| Move the stage, the focus and the turret | [`move_the_scope.m`](matlab/python/move_the_scope.m) |
| Work the microscope from one window | [`control_panel.m`](matlab/python/control_panel.m) |

They need LumaViewPro's source, installed with its install script
([Getting started](../guide/getting-started.md)), on the computer the scope
is plugged into, with LumaViewPro's window closed; and MATLAB R2024b or
later for LumaViewPro's Python 3.12, R2026a or later for 3.13. No toolbox.

1. In MATLAB, go to the examples' folder:
   `cd('/path/to/LumaViewPro/docs/api_examples/matlab/python')`.
2. Run one by its name: `take_a_picture`. The first one starts Python and
   homes the scope, some 20 s; the next ones find it open.
3. Each opens the simulated scope as it comes. For the microscope, close the
   simulated one with `lvpy.disconnect()` and set the example's first line to
   `which_scope = 'scope';`.
4. `lvpy.disconnect()` closes the scope when you are done.

[`lvpy.m`](matlab/python/lvpy.m), beside them, connects. Your own script,
kept anywhere, reaches it with `addpath` and that folder: leave `lvpy.m`
where it is, since it finds LumaViewPro from there. These examples have been
run call by call on the simulated scope, and not yet in MATLAB itself.

## Running a Python example

A Python example needs LumaViewPro's source: it imports the API from
`lumascope`.

1. Get the source and run its install script, as
   [Getting started](../guide/getting-started.md) says; the Python it
   installed into runs the examples.
2. Open a terminal in the source folder, the one holding
   `lumaviewpro_qt.py`
   ([The LumaViewPro folder and its Python](../guide/getting-started.md#the-lumaviewpro-folder-and-its-python)).
3. Run the example by its path, with the Python the script installed into,
   `venv/` in the source folder:

   ```
   venv/bin/python docs/api_examples/first_still.py
   ```

   (`venv\Scripts\python` on Windows.) Another Python, `python3` among them,
   fails at the import, `ModuleNotFoundError: No module named 'lumascope'`.

It prints what it did. Its images are saved in the live folder your
LumaViewPro settings name: `capture/` under the source folder, as shipped.

The window example runs the same way, and opens a window until you close it:

```text
venv/bin/python docs/api_examples/window/window.py
```

(`venv\Scripts\python docs\api_examples\window\window.py` on Windows.)

It needs Tk, which a python.org Python has (on Windows unless its installer's
"tcl/tk and IDLE" was unticked); the top of its file says how to add it to
Homebrew's Python and Linux's. Like every Python example it saves
no settings: the objective you confirm in it and the light it sets last
until it closes.

## Running a REST example

A REST example runs against a simulated server started from the source
on a copy of its `data/` folder, never against LumaViewPro's own settings.
Each example confirms the objective the simulator proposes and writes the
settings it uses; a simulated server saves none of them, and a copy keeps
the images it captures out of your own folders.
On a real scope, run `first_still` alone, once the objective LumaViewPro
shows is the one mounted
([A real scope](../guide/getting-started.md#5-a-real-scope)).

You need LumaViewPro's source, installed as in [Running a Python
example](#running-a-python-example), and `bash`, `curl` 7.82 or newer and
[`jq`](https://jqlang.github.io/jq/) (macOS has `jq` from macOS 15; on
macOS 14, `brew install jq`). On Windows, run them in Git Bash (from
[Git for Windows](https://gitforwindows.org)), which has `bash` and `curl`
(install `jq` with `winget install jqlang.jq`, then open a new Git Bash so it
finds it), or in WSL with the source
installed there; in WSL, start the server in WSL too.

1. Start the simulated server on a copy of `data/`, as
   [Getting started](../guide/getting-started.md#3-a-simulated-scope) says
   for your platform. It serves until you press Ctrl-C.
2. In another terminal, in a folder you can write to (`first_still.sh`,
   `scan.sh`, `still_as_array.sh` and `listen.sh` write files into it), run
   the example by its path, the LumaViewPro folder's full path before
   `docs/`:

   ```
   bash /Users/you/Downloads/LumaViewPro-main/docs/api_examples/first_still.sh
   ```

Each line prints its answer, and its comment says the status it answers.
An example stops at the first answer it does not expect, with the problem
it was answered printed, and exits non-zero. A job that ended other than
`completed` prints through `jq` as `jq: error (at <stdin>:1): the job ended
<status>: <problem>`. An example stopped part way can leave its channel lit:
darken it with `{"lit": false}` to `/api/v1/light_shown_channel`, as the
examples do. One that shows a refusal on
purpose checks that it is that refusal and goes on, and `curl` prints the
refusal's status as it does. The server is `http://127.0.0.1:8000`, this
computer only. A copy of `data/` with another `rest_api.port` serves on
that port: name it to the example with `LVP_PORT`, as in
`LVP_PORT=8001 bash .../first_still.sh`. The interactive reference of
every route is at `http://127.0.0.1:8000/docs` while the server runs.

`refusals_and_faults` pulls the simulated camera's cable, as its Python form
does: restart the server after it to have a camera again.

## Running a MATLAB example

A MATLAB example runs against the same simulated server as a REST example, in
MATLAB R2016b or later; it uses MATLAB's own `matlab.net.http`, and
[matlab.md](../guide/matlab.md) says why. GNU Octave does not run it.

1. Have a server running. From source, start the simulated server on a copy
   of `data/`, as step 1 of [Running a REST example](#running-a-rest-example)
   says. An installed LumaViewPro has a simulated server too ([Getting
   started](../guide/getting-started.md#3-a-simulated-scope)). On a real
   scope ([Getting started](../guide/getting-started.md#5-a-real-scope)) run
   `first_still.m` alone (the others write the settings they use into
   yours).
2. Make the examples' folder MATLAB's current folder: choose it in the
   Current Folder bar, or `cd` to its full path. From source it is the
   LumaViewPro folder's `docs/api_examples`. Installed, copy the install
   folder's `docs\api_examples` to a folder of your own first, since an
   example saves files beside itself, and use that copy. Run the example
   there:

   ```
   run('first_still.m')
   ```

   It finds `lvp.m` beside it; `first_still.m` and `scan.m` save the image
   they download there.
3. Compare what it prints with the printout at the top of its file. A file's
   number, a run's folder and a pixel value vary; the lines do not.

An example stops at the first answer it does not expect, with the problem it
was answered printed. A server on another port is named with `LVP_PORT`, set
before running it: `setenv('LVP_PORT', '8001')`. Run `refusals_and_faults.m`
last: it pulls the simulated camera's cable, and the others need the server
restarted after it. A program of your own sends its requests the same way,
with a copy of `lvp.m` in its folder.
