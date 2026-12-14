# Getting started

From a computer with nothing installed to your own program driving a scope:
LumaViewPro installed from source, checked, a simulated scope served, your
client (Python, `curl` or MATLAB) run against it, then the same client on a
real scope.

## The LumaViewPro folder and its Python

Every command on this page is typed in a terminal whose current folder is
**the LumaViewPro folder**: the folder holding `lumaviewpro.py` and `data/`.
A downloaded ZIP unpacks to one named for what you downloaded, as
`LumaViewPro-main`; a clone is `LumaViewPro`. Open a terminal there:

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
`C:\Users\you\Downloads\LumaViewPro-main\venv\Scripts\python` (Windows).
`pwd` in the LumaViewPro folder prints its full path on macOS and Linux,
`cd` on Windows.

## 1. Install, once

You need Python 3.12 or 3.13 (the README's
[Requirements](../../README.md#requirements-running-from-source)). Get the
source, as a ZIP or with Git ([Get the Source](../../README.md#get-the-source)),
then run the install script for your platform in the LumaViewPro folder
([Quick Install](../../README.md#quick-install)): `bash scripts/install_mac.sh`,
`bash scripts/install_linux.sh`, or `scripts\install_windows.bat`.

The script finds a Python 3.12 or 3.13 (on macOS, it asks which when you
have both; Enter takes the newest), makes `venv`, and installs the packages.
It ends with `LumaViewPro installation complete!`. After an update, a new ZIP
or a `git pull`, run the script again: a LumaViewPro whose packages are not
the ones `requirements.txt` pins refuses to start and says so.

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
LumaViewPro folder. `No such file or directory` (macOS, Linux) or
`is not recognized as an internal or external command` (Windows) means the
command was not typed in the LumaViewPro folder, or the install script has
not run there.

## 3. A simulated scope

The simulator stands in for a scope: no hardware, nothing real moves, and
every example runs on it. Close any LumaViewPro window first: one
LumaViewPro, or one REST server, runs on a computer at a time.

**From Python**, an example brings up its own simulated scope. In the
LumaViewPro folder:

```text
venv/bin/python docs/api_examples/first_still.py
```

(`venv\Scripts\python docs\api_examples\first_still.py` on Windows.)

**Over REST**, for `curl`, MATLAB or any HTTP client, start a simulated
server. It runs on a copy of `data/`, so the settings the examples write and
the images they save stay out of your own. In the LumaViewPro folder:

macOS and Linux:

```text
mkdir -p /tmp/lvp-sim && cp -R data /tmp/lvp-sim/ && rm -f /tmp/lvp-sim/data/current.json
venv/bin/python -m lumascope.rest --simulate --installation /tmp/lvp-sim
```

Windows, in Command Prompt:

```text
rmdir /S /Q "%TEMP%\lvp-sim" 2>nul
xcopy data "%TEMP%\lvp-sim\data\" /E /I /Q
del "%TEMP%\lvp-sim\data\current.json" 2>nul
venv\Scripts\python -m lumascope.rest --simulate --installation "%TEMP%\lvp-sim"
```

The copy has no `current.json`, so the simulated scope comes up as a new
install. It homes as it starts, and once it has, the server prints:

```text
LumaViewPro REST server: http://127.0.0.1:8000/api/v1 (127.0.0.1:8000, HTTP, this computer only; reference: /docs)
```

It serves until you press Ctrl-C in its terminal, so leave that terminal
open and run your client in another. On macOS, two lines beginning
`objc[...]: Class AVFFrameReceiver is implemented in both` may come first:
they come from two of the installed packages, and the server runs past
them. `Another LumaViewPro or REST server is already running on this
computer.` means a LumaViewPro window or another server is still open:
close it and start again. While the server runs,
`http://127.0.0.1:8000/docs` in a browser is the reference of every route,
and its Try it out sends a request.

## 4. Your client

| Client | How to run it |
|---|---|
| Python | [Running a Python example](../api_examples/README.md#running-a-python-example) |
| `curl` (a shell) | [Running a REST example](../api_examples/README.md#running-a-rest-example) |
| MATLAB | [Running a MATLAB example](../api_examples/README.md#running-a-matlab-example) |

A MATLAB example is run by its full path, in a folder you can write to:

```text
run('/Users/you/Downloads/LumaViewPro-main/docs/api_examples/first_still.m')
run('C:\Users\you\Downloads\LumaViewPro-main\docs\api_examples\first_still.m')
```

How a program of your own goes on from an example is the guide's
[map](../api-guide.md#the-map).

## 5. A real scope

The same client runs on a scope through a server on the scope's computer.
The scope's camera SDK is installed (step 1), the scope is connected and on,
and no simulated server is running. Two hosts serve it:

**LumaViewPro's window.** LumaViewPro serves REST beside its window when
`rest_api.enabled` is `true` in its settings; it ships `false`. No control in
the window changes it: it is edited in the settings file, with LumaViewPro
closed, since LumaViewPro writes the whole file back as it runs and when it
closes.

1. Close LumaViewPro.
2. Open `data/current.json` in a text editor: in the LumaViewPro folder from
   source, or, for an installed LumaViewPro on Windows, in
   `Documents\LumaViewPro <version>\` ([The
   installation](concepts.md#the-installation)). With no `current.json`,
   LumaViewPro has not yet run on a scope from that folder: start it once,
   let it come up, and close it.
3. In its `"rest_api"` block, change `"enabled": false` to `"enabled": true`,
   and save it.
4. Start LumaViewPro (`./run.sh` on macOS and Linux, `run.bat` on Windows,
   from source) and let it home. Advanced Settings shows
   `REST server: Serving 127.0.0.1:8000, HTTP, this computer only`.
5. Check that the objective LumaViewPro shows is the one mounted: an example
   confirms the objective the scope proposes, and a still's scale is that
   objective's.
6. Run your client as in step 4, against `http://127.0.0.1:8000`.

**No window.** From source, `python -m lumascope.rest` with no `--simulate`
serves the scope on the LumaViewPro folder's own settings, with no window
and whatever `rest_api.enabled` says. In the LumaViewPro folder:

```text
venv/bin/python -m lumascope.rest
```

(`venv\Scripts\python -m lumascope.rest` on Windows.) Set the mounted
objective in LumaViewPro's window first, and close it; the server then
proposes that one. How the server runs and stops, its port, and serving a
client on another computer: [Serving it](rest.md#serving-it) and
[Serving another computer](rest.md#serving-another-computer).

Of the examples, run `first_still` alone on a real scope: the others write
the settings they use, and on a scope they would write them into your own.
On a scope with an XY stage it moves to well B2 first; on one with focus
alone (an LS820) it takes its still where the sample is.
