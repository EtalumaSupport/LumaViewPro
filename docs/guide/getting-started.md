# Getting started

From a computer with nothing installed to your own program driving a scope:
LumaViewPro installed from source, checked, a simulated scope served, your
client (Python, `curl` or MATLAB) run against it, then the same client on a
real scope.

## The LumaViewPro folder and its Python

Every command on this page is typed in a terminal whose current folder is
**the LumaViewPro folder**: the folder holding `lumaviewpro_qt.py` and `data/`.
A downloaded ZIP unpacks to one named for what you downloaded, as
`LumaViewPro-main`; a clone is `LumaViewPro`. On Windows, Extract All puts it
inside a folder of the same name: the LumaViewPro folder is the inner one.
Open a terminal there:

| Platform | A terminal in the LumaViewPro folder |
|---|---|
| macOS | Open Terminal (Applications, Utilities), type `cd ` with a space, drag the folder from Finder onto the window, and press Return |
| Linux | Right-click the folder in the file manager and choose Open in Terminal, or `cd` to it |
| Windows | Open the folder in File Explorer, type `cmd` in its address bar, and press Enter |

The install script makes a Python of LumaViewPro's own, a virtual
environment named `venv` inside the LumaViewPro folder. It holds the packages
LumaViewPro needs and makes the API (`lumascope`) importable. Every command
that runs LumaViewPro's code names that Python by its path; you never
activate it:

| Platform | LumaViewPro's Python |
|---|---|
| macOS, Linux | `venv/bin/python` |
| Windows | `venv\Scripts\python` |

Any other Python -- `python`, `python3`, `py`, MATLAB's own -- does not have
LumaViewPro's packages, and fails at the import:
`ModuleNotFoundError: No module named 'lumascope'`. From another folder,
name LumaViewPro's Python by its full path, as
`/Users/you/Downloads/LumaViewPro-main/venv/bin/python` (macOS, Linux) or
`C:\Users\you\Downloads\LumaViewPro-main\LumaViewPro-main\venv\Scripts\python`
(Windows).
`pwd` in the LumaViewPro folder prints its full path on macOS and Linux,
`cd` on Windows.

## 1. Install, once

You need Python 3.12 or 3.13 (the README's
[Requirements](../../README.md#requirements-running-from-source)), and on a
Mac, macOS 14 (Sonoma) or later. With no Python yet, take a 3.13 installer
from python.org's list of releases
([macOS](https://www.python.org/downloads/macos/),
[Windows](https://www.python.org/downloads/windows/)), not the newest one its
download button offers, which the install script refuses; then open a new
terminal. Get the
source, as a ZIP or with Git ([Get the Source](../../README.md#get-the-source)),
then run the install script for your platform in the LumaViewPro folder
([Quick Install](../../README.md#quick-install)): `bash scripts/install_mac.sh`,
`bash scripts/install_linux.sh`, or `scripts\install_windows.bat`.

The script finds a Python 3.12 or 3.13 (on macOS, it asks which when you
have both; Enter takes the newest), makes `venv`, and installs the packages.
On Linux it installs system packages with `sudo`, so it asks your password,
and it uses `python3`, which must itself be 3.12 or 3.13 (Ubuntu 24.04 to
25.10, Fedora 40 to 42; later releases ship Python 3.14, which the script
refuses). Lines beginning `Ignoring` (`ids-peak...`, `pywin32`) are
expected: those packages are for another platform. It ends with
`LumaViewPro installation complete!`. After an update, a new ZIP or a
`git pull`, run the script again: a LumaViewPro whose packages are not the
ones `requirements.txt` pins refuses to start and says so. Run again where
`venv` already is, the macOS script asks whether to recreate it (Enter keeps
it) and ends `Update complete!`.

On a real scope, the camera's SDK is also needed: Basler pylon for a Basler
camera, IDS peak for an IDS one. The simulator needs neither. Where to get
them: the README's [Requirements](../../README.md#requirements-running-from-source).

## 2. Check the install

In the LumaViewPro folder:

```text
venv/bin/python -c "import lumascope; print(lumascope.__file__)"
```

(`venv\Scripts\python -c "import lumascope; print(lumascope.__file__)"` on
Windows.) It prints the path of `src/lumascope/__init__.py` in your
LumaViewPro folder. `no such file or directory: venv/bin/python` (macOS, Linux)
or `is not recognized as an internal or external command` (Windows) means the
command was not typed in the LumaViewPro folder, or the install script has
not run there.

On macOS, this and every later command, starting LumaViewPro's window
included, may first print two lines beginning
`objc[...]: Class AVFFrameReceiver` and `objc[...]: Class AVFAudioReceiver`,
`is implemented in both`, ending `This may cause spurious casting failures and
mysterious crashes`. They are noise: no failure has been seen from them. macOS
warns when two loaded libraries define the same class, and OpenCV (image
processing) carries its own copy of FFmpeg beside PyAV's (writing recordings
as MP4). The two classes are FFmpeg's capture of a camera or microphone on the
Mac, which LumaViewPro never uses: its cameras are read through their own SDKs.
Neither package can be dropped (OpenCV's FFmpeg cannot write the H.264
recordings PyAV does), and only rebuilding OpenCV would remove its copy, so the
lines stay.

## 3. A simulated scope

The simulator stands in for a scope: no hardware, nothing real moves, and
every example runs on it.

**From Python**, an example brings up its own simulated scope. In the
LumaViewPro folder:

```text
venv/bin/python docs/api_examples/first_still.py
```

(`venv\Scripts\python docs\api_examples\first_still.py` on Windows.) It
prints what it took, something like this (the file's
number and path, and the brightness, vary):

```text
Saved .../capture/Manual/live_B2_BF_000001.tiff
  channel BF, well B2
  exposure 2.0 ms, gain 1.0 dB
  lit: True
  brightest pixel 52 of 255
```

It saves into your LumaViewPro folder's own `capture/`.

**Over REST**, for `curl`, MATLAB or any HTTP client, start a simulated
server. Close any LumaViewPro window first: one LumaViewPro, or one REST
server, runs on a computer at a time. The server runs on a copy of `data/`,
so the images the examples save stay out of your own; a simulated server
saves no settings. In the LumaViewPro folder:

macOS and Linux:

```text
rm -rf /tmp/lvp-sim && mkdir -p /tmp/lvp-sim && cp -R data /tmp/lvp-sim/ && rm -f /tmp/lvp-sim/data/current.json
venv/bin/python -m lumascope.rest --simulate --installation /tmp/lvp-sim
```

Windows, in Command Prompt (in PowerShell, type `cmd` first):

```text
rmdir /S /Q "%TEMP%\lvp-sim" 2>nul
xcopy data "%TEMP%\lvp-sim\data\" /E /I /Q
del "%TEMP%\lvp-sim\data\current.json" 2>nul
venv\Scripts\python -m lumascope.rest --simulate --installation "%TEMP%\lvp-sim"
```

An installed LumaViewPro on Windows serves one too, with no Python, on a copy
of the install folder's `data` (the `data` in Documents is not a whole one). In
Command Prompt:

```text
rmdir /S /Q "%TEMP%\lvp-sim" 2>nul
xcopy "C:\Program Files\LumaViewPro\data" "%TEMP%\lvp-sim\data\" /E /I /Q
"C:\Program Files\LumaViewPro\rest_server\lumaviewpro_server.exe" --simulate --installation "%TEMP%\lvp-sim"
```

The copy has no `current.json`, so the simulated scope comes up as a new
install. It homes as it starts, printing nothing for about 15 seconds, and
once it has, the server prints:

```text
LumaViewPro REST server: http://127.0.0.1:8000/api/v1 (127.0.0.1:8000, HTTP, this computer only; reference: /docs)
```

It serves until you press Ctrl-C in its terminal (it prints nothing as it
stops), so leave that terminal open and run your client in another; the two macOS `objc[...]` lines of
step 2 may come first. `Another copy of LumaViewPro is already running` means a LumaViewPro
window or another server is still open (the log names its process id and
command line when it finds it): close it and start again. `The REST server was not started on 127.0.0.1:8000 (Address already in
use ...)` means another program has port 8000: open the copy's
`data/settings.json` (`/tmp/lvp-sim/data/settings.json`, or
`%TEMP%\lvp-sim\data\settings.json` on Windows), change `"port": 8000` in its
`"rest_api"` block to a free port, such as 8001, and run the server's line
alone, since the lines before it remake the copy. Name that port to your
client: `LVP_PORT=8001` for an example. While the server runs,
`http://127.0.0.1:8000`, or the address it printed, in a browser opens the
reference of every route (`/docs`), and its Try it out sends a request.

## 4. Your client

A REST client first checks the server answers: in another terminal,
`curl http://127.0.0.1:8000/api/v1/app_version` prints LumaViewPro's version
as JSON, a quoted string such as `"4.1.0"` (in MATLAB,
`webread('http://127.0.0.1:8000/api/v1/app_version')`). A
connection refused (`curl`'s `Failed to connect`, MATLAB's error that it could
not connect) means no server serves that address and port.

| Client | How to run it |
|---|---|
| Python | [Running a Python example](../api_examples/README.md#running-a-python-example) |
| `curl` (a shell) | [Running a REST example](../api_examples/README.md#running-a-rest-example) |
| MATLAB | [Running a MATLAB example](../api_examples/README.md#running-a-matlab-example) |

In MATLAB, make the examples' folder the current folder (its Current Folder
bar, or `cd` to its full path) and run an example there: from source, the
LumaViewPro folder's `docs/api_examples`; installed, the folder of your own
you copied the install folder's `docs\api_examples` into ([Running a MATLAB
example](../api_examples/README.md#running-a-matlab-example)):

```text
run('first_still.m')
```

A new server refuses a saved still or a run until it is told which
objective is mounted (`objective_not_confirmed`, or `slot_unassigned` on a
scope with a turret): every example confirms it in its first lines, with
`GET /api/v1/current_slot_objective_question` and `POST
/api/v1/confirm_objective`, and a program of your own does the same before its
first capture ([Before the first capture](rest.md#a-walkthrough)). How a
program of your own goes on from an example is the guide's
[map](../api-guide.md#the-map).

## 5. A real scope

A REST or MATLAB client runs on a scope through a server on the scope's
computer; a Python program is its own host (below). The scope's camera SDK is
installed (step 1), the scope is connected and on, and no simulated server is
running. Two hosts serve REST:

**LumaViewPro's window.** LumaViewPro serves REST beside its window when
`rest_api.enabled` is `true` in its settings; it ships `false`. No control in
the window changes it: it is edited in the settings file, with LumaViewPro
closed, since LumaViewPro writes the whole file back as it runs and when it
closes.

1. Close LumaViewPro.
2. Open `data/current.json` in a text editor: in the LumaViewPro folder from
   source, or, for an installed LumaViewPro on Windows, in the `data` folder
   of `Documents\LumaViewPro <version>\` ([The
   installation](concepts.md#the-installation)); where Documents is kept in
   OneDrive, it is OneDrive's Documents. With no `current.json`,
   LumaViewPro has not yet run on a scope from that folder: start it once,
   let it come up, and close it.
3. In its `"rest_api"` block, change `"enabled": false` to `"enabled": true`,
   and save it.
4. Start LumaViewPro (`./run.sh` on macOS and Linux, `run.bat` on Windows,
   from source; the desktop shortcut, installed) and let it home. Advanced
   Settings shows `REST server: Serving 127.0.0.1:8000, HTTP, this computer
   only`. `REST server: Off` means the file saved was not the one
   LumaViewPro read, or `enabled` is still `false`; `REST server: Not
   started (...)` names why it could not serve, a port in use among them
   ([Serving it](rest.md#serving-it)).
5. Check that the objective LumaViewPro shows is the one mounted: an example
   confirms the objective the scope proposes, and a still's scale is that
   objective's.
6. Run your client as in step 4, against `http://127.0.0.1:8000`.

**No window.** The server with no window, with no `--simulate`, serves the
scope on LumaViewPro's own settings, whatever `rest_api.enabled` says. From
source, in the LumaViewPro folder:

```text
venv/bin/python -m lumascope.rest
```

(`venv\Scripts\python -m lumascope.rest` on Windows.) Installed, in Command
Prompt:

```text
"C:\Program Files\LumaViewPro\rest_server\lumaviewpro_server.exe"
```

Stop it with Ctrl-C, never by closing its terminal's window. Set the mounted
objective in LumaViewPro's window first, and close it; the server then
proposes that one. How the server runs and stops, its port, and serving a
client on another computer: [Serving it](rest.md#serving-it) and
[Serving another computer](rest.md#serving-another-computer).

**From Python**, your program is the host, with no server: close LumaViewPro
(a session on the scope is refused while the window holds it,
`ScopeInUseError`), and create the session with `simulate=False`, the
default. Its writes are kept only with
`settings_file=ScopeSession.user_settings_file(root)` ([Saving](python.md#saving)).
`first_still.py` runs on the scope with its `simulate=True` changed to
`simulate=False`; like the REST examples it confirms the objective the scope
proposes, so check first that LumaViewPro's window shows the one mounted
(step 5 of the window's list above).

Of the examples, run `first_still` alone on a real scope (`.sh` or `.m` over
REST, `.py` as above): the others' `.sh` and `.m` forms write the settings
they use, and on a scope they would write them into your own. On a scope with an XY stage it
moves to well B2 first; on one with focus alone (an LS820) it takes its still
where the sample is. On a real scope the startup motion leaves Z where the
board's home ends it (on the LS850, 4000 µm), not at the sample's focus, so
the first still is out of focus
until Z is moved to the sample (a stored focus, or an autofocus:
[Motion](motion.md), [Runs](runs.md)).
