# The GUI benchmark: Kivy against Qt

`RESULTS.md` holds what it measured on the Mac simulator and how. This file
holds the commands, chiefly the ones for the Windows field box with the
LS850T, which give the numbers that decide (the Mac's are a first look).

## What it runs

| File | What it is |
|---|---|
| `probe.py` | Inside the measured process: the GIL wake-up probe, the frame listener, the swap counter per GUI, the UI-thread post probe, CPU / RSS / load, the startup marks |
| `run_target.py` | Starts the probe, then the host it measures in the same process (`lumaviewpro.py`, `lumaviewpro_qt.py`, a headless session, or nothing) |
| `bench.py` | Builds each run's installation, alternates the conditions, waits out machine load, keeps each run's figures, logs and a picture of its window |
| `aggregate.py` | A results folder to one table (median over runs, `[low-high]` range), and the py-spy summary |
| `upload_gil.py` | How long one frame's way to the screen keeps other Python threads waiting, by path: the GL uploads (8- and 12-bit) and the QImage draws |
| `still_then_record.py` | The whole window: a still, then a 3 s recording, several times; writes the outcomes (the dropped-frame fault's check) |

Conditions: `qt` (the Qt window maximized, about the Kivy window's area),
`qtsmall` (the Qt window at its opening size), `kivy30` (Kivy at the shipped
`live_view_fps` 30), `kivymax` (Kivy at `live_view_fps` 0, Max), `headless`
(the same session, no window), `bare` (the probe alone, `--bare`), and the
diagnosis `qtnoframes` (the Qt window up, its live view frozen: no frame uploaded
or painted).

Each run: the host brings the scope up and runs the startup motion; the
shown channel (BF) is lit (Kivy: the walk presses `enable_led_btn`; Qt:
`--light`, the request the LED button makes; headless:
`light_shown_channel`); measuring
starts 5 s after the start finished and lasts `--seconds`; the host closes
itself 3 s after.

## On this Mac (the simulator)

From the worktree root, with the Qt venv:

```
.venv-qt/bin/python -m qt.bench.bench --rounds=3 --seconds=60 --bare --out=qt/bench/results/mac_sim_run1
.venv-qt/bin/python -m qt.bench.aggregate qt/bench/results/mac_sim_run1
```

About 25 minutes. Each run is an installation of its own in the system's
temporary folder, so it can run beside other simulator work, but the
machine's load moves the numbers: a run waits for the whole machine's CPU
busy to fall under `--cpu-limit` (percent, default 50) and is re-run once
when its window's median was over it.

## The upload paths, on a slow Windows laptop

`upload_gil.py` needs only NumPy and PySide6, so no LVP checkout: copy the
one file to the laptop and, in a folder of its own:

```
python -m venv venv
venv\Scripts\python -m pip install numpy PySide6==6.12.1
venv\Scripts\python upload_gil.py --frames=300 --view=1600x1000
```

Set `--view` to the live view's size on that screen, about the window's
area less the tool dock (for a 1920 x 1080 screen, about `1300x950`).
A minute or two. The table's `lock held` column against `call ms` is the
answer: a QImage path that holds the lock for most of its call gives back
what the ctypes upload removed. Keep the printed first line too; it names
the GPU and its driver.

## On the Windows field box with the LS850T

Prerequisites, once, in the LVP checkout the box runs from:

```
git fetch origin
git switch dev/4.1
python -m pip install -r requirements.txt -r requirements-dev.txt
```

`requirements-dev.txt` brings `pytest` (the Kivy walk needs it) and
`py-spy`. Launch LumaViewPro once on the scope and close it, so
`data/current.json` is the LS850T's, with its objective confirmed. No other
LumaViewPro, REST server or script may hold the scope.

1. The latency runs, the scope's own camera, no sampler (about 25 minutes):

```
python -m qt.bench.bench --real --rounds=3 --seconds=60 --conditions=qt,kivy30,kivymax,headless --bare --out=qt\bench\results\win_ls850t
python -m qt.bench.aggregate qt\bench\results\win_ls850t
```

2. The GIL samples, W3c's measurement for both GUIs: py-spy
   `record --gil --native --rate 100 --format raw` over each run's 60 s
   window, started by the bench when the window opens (about 8 minutes):

```
python -m qt.bench.bench --real --rounds=1 --seconds=60 --conditions=qt,kivymax,kivy30 --py-spy --out=qt\bench\results\win_ls850t_pyspy
python -m qt.bench.aggregate qt\bench\results\win_ls850t_pyspy
```

   Each run leaves `<run>.pyspy.txt` (the raw stacks); the aggregate's last
   lines give the share of wall time the lock was held and the functions
   holding it, the figures W3c gave for Kivy (95 % of wall, `Window.on_draw`
   81 %). py-spy pauses the process for each sample, so the latency rows of
   these runs are not the latency figures; step 1's are. The
   py-spy used is the one installed for the Python that runs the bench; for
   another, give its path: `--py-spy=C:\path\to\py-spy.exe`.

3. If the Qt GIL share is high, the diagnosis that splits the live view's
   paint from the rest of the window:

```
python -m qt.bench.bench --real --rounds=3 --seconds=60 --conditions=qtnoframes,qt --out=qt\bench\results\win_ls850t_noframes
```

What `--real` does: no `--simulate`; the installation is this checkout, so
the logs land in its `logs\LVP_Log` (copied per run only on the simulator);
each condition's settings (`live_view_fps`) are written into
`data\current.json` for its run and the file is put back as it was when the
bench ends. The window pictures are written to `qt\_shots\bench_<run>.png`.

The simulator also runs on Windows (drop `--real`), but its installations
are folders of symbolic links (`qt/testing.py`), which Windows makes only
with Developer Mode on or from an elevated prompt.

### By hand, if the bench cannot start a sampler

Start a run with a long window and attach from a second prompt once the
window is lit (the probe's figures still come out at the end):

```
python -m qt.bench.run_target --target=qt --seconds=120 --out=qt\bench\results\hand_qt.json -- --light --quit-after=128
py-spy record --gil --native --rate 100 --duration 60 --format raw --pid <pid> --output hand_qt.pyspy.txt
```

The Kivy window by hand: `lumaviewpro.py` with `--no-engineering`, Live view
FPS set to Max in Advanced Settings, BF lit, then the same `py-spy` line
against its PID (W3c's own procedure).
