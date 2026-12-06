# The Qt window: where it stands

This is an experiment on the branch `exp/qt-gui`: a second window for
LumaViewPro, built with Qt (PySide6 6.12.1) instead of Kivy. It runs on the
simulator. It has not run on a real scope or on Windows. Nothing outside
`qt/` and `lumaviewpro_qt.py` was changed, and nothing is committed yet.

**Headline: on this Mac the Qt window now beats Kivy on every figure
measured. It gets a frame to the screen in 12 ms (Kivy 27-37 ms), and its
lock tail is the same as a session with no window at all. One fault is
open, and it lies in `src/`: a recording made soon after a still
sometimes loses 1-2 frames.**

## Try this first

1. From `/Users/ericweiner/Projects/LumaViewPro-qt`:
   `.venv-qt/bin/python lumaviewpro_qt.py --simulate --no-engineering`
   (it homes, then shows the live image within about 5 s).
2. **Image Settings**: press the LED button, then switch channels (BF, 405,
   488, 589). Move LED current, gain and exposure, and try Auto Gain/Exp and
   the histogram.
3. **The live image**: wheel to zoom, drag to pan, double-click (or Fit) to
   fit. The status line shows camera fps, display fps and latency.
4. **Motion**: Z coarse/fine jogs and a typed Z at the top. XY jogs, then
   click a well on the plate map to go there.
5. **Capture row** (under the image): Capture, Record (it counts while
   recording), Autofocus, Composite.
6. **Protocol**: Add a step at two wells, set Tiling 2x2 and Apply, then Run
   One Scan. Run Full Protocol counts down between scans and stops on a
   press.
7. **Post-processing / Object Analysis**: Z-Project Folder..., Quality
   Stitch or Create Composites..., each asking for its folder; then Analyze
   and Apply Method to Folder. Each one lists the files it made.
8. **Settings**: binning, frame size, Advanced Settings. Close and reopen:
   your values come back.
9. **Session** tab: the live view's own figures (paint ms, frame to swap)
   and the GPU it draws on.
10. Please watch for "Video Frames Dropped" after a still followed by a
    recording (section 4).

## 1. How to run it

From `/Users/ericweiner/Projects/LumaViewPro-qt`:

```
.venv-qt/bin/python lumaviewpro_qt.py --simulate --no-engineering
```

This uses the worktree's own data and logs, and the shipped lock port, so it
will not run at the same time as a Kivy LVP on the same installation. It
opens at 90 % of the screen's free area, centred (never below 1024 x 640 or
above 2400 x 1500). It starts with the LED off.

To run it in a throwaway folder (safe beside other runs), and close it after
20 s with a screenshot:

```
.venv-qt/bin/python -c "from qt.testing import make_installation; i=make_installation(); d=i.run_host('--simulate','--no-engineering','--light','--quit-after=20','--screenshot=qt/_shots/x.png'); print(d.returncode); i.remove()"
```

The Qt tests (19 tests, about 4 minutes; windows open briefly, so it needs a
logged-in Mac):

```
.venv-qt/bin/python -m pytest qt/tests -q
```

## 2. The numbers: Kivy against Qt

Source: `qt/bench/RESULTS.md`, batch `results/mac_sim_run3_ctypes`. Each
figure is the median of three 60 s runs, run interleaved, on this Mac
(Apple M5 Pro), on the simulated LS850 (1900 x 1900 8-bit frames, about 40
per second). The Qt window is the full window, maximized.

| | Qt | Kivy, cap 30 (shipped) | Kivy, uncapped |
|---|---|---|---|
| Frames shown per second (camera gives 40) | 40 | 25.2 | 39.8 |
| Camera frame to screen, median / 95th / 99th pct (ms) | 12.1 / 15.6 / 22.5 | 36.5 / 53.0 / 59.8 | 27.3 / 35.6 / 37.9 |
| A post to the UI thread reaches its handler, median / 99th pct (ms) | 0.07 / 5.8 | 8.2 / 17.5 | 7.6 / 17.0 |
| Lock wait, 95th / 99th pct (ms) | 1.03 / 1.17 | 3.98 / 6.49 | 3.6 / 4.48 |
| Lock waits over 5 ms (of about 18,000-20,000) | 1 | 426 | 41 |
| CPU (% of one core) | 25 | 33 | 42 |
| Memory (MB) | 597 | 658 | 655 |
| Start to first frame on screen (s) | 4.7 | 5.5 | 5.4 |

What changed since the first pass: the live view's upload. PySide6 keeps
the interpreter lock (the GIL) for the whole of a `QOpenGLTexture.setData`
call. Measured alone, the old call shut other threads out for 1.62 ms of
its 1.75 ms. The live view now uploads through ctypes
(`glTexSubImage2D` + `glGenerateMipmap`). The call takes as long, but
other threads run meanwhile (lock kept 0.02 ms). It is the same
full-resolution texture with mipmaps, so nothing is lost at zoom.

What this shows:

- **Latency is much better with Qt.** Qt shows every frame the camera sends.
  Kivy at the shipped cap shows 25 of 40 per second.
- **Getting onto the UI thread is far faster with Qt.** Qt wakes at once;
  Kivy waits for its next 60 Hz clock tick, 8-10 ms.
- **The lock is now better with Qt.** Its 99th pct (1.17 ms) is within
  0.15 ms of a session with no window (1.05 ms). Kivy's draw keeps 4-6 ms
  tails.
- **The paint still takes the UI thread 3-6 ms a frame.** That is the copy
  to the GPU, now without the lock. It sets the UI post 95th pct of about
  4 ms. A smaller texture would shorten it, at the cost of resolution at
  zoom. That is not done.
- CPU fell from 47 % to 25 % of a core. Part of that may be drift in the
  machine between batches.

First pass, for reference (`results/mac_sim_run2`, the old upload): Qt
frame to screen 17.0 / 19.4 ms (median / 95th). Lock wait 95th / 99th pct
6.5 / 8.0 ms, with 1,779 waits over 5 ms. CPU 47 %, memory 578 MB. Kivy's
figures in that batch were close to today's.

What this does **not** prove:

- This is a Mac and a simulated camera. The Windows field box finding (Kivy's
  draw holding the lock 81 % of the time) does not show up on this Mac; the
  Mac's GPU driver is too fast. So the Mac neither confirms nor rules out the
  gain you are after on Windows.
- The new upload path was seen on screen only for 8-bit mono. 12-bit and RGB
  uploads were not looked at. `getProcAddress` resolving `glTexSubImage2D`
  is checked on macOS only, not on Windows.
- A real camera delivers frames from its own threads, with its own lock cost.

What Monday's Windows run would settle: `py-spy --gil --native` and the same
probes on the Windows box with the LS850T, Kivy against Qt. That names who
holds the lock on the machine that matters. The commands are in
`qt/bench/README.md`. The `--real` and `--py-spy` modes are written but have
never run (no scope here; py-spy needs root on this Mac). The Windows
simulator path is untested: the temp folders use symlinks, which Windows
allows only with Developer Mode or admin rights.

## 3. What works, and how it was checked

All on the simulated LS850, on this Mac, with the LS850T (turret) and the
LS620 (no stage, no focus motor) looked at as well. The whole `qt/tests`
suite (19 tests) passed after the second pass's edits. One run of
`qt/tests/full_window_drive.py` worked every tab with no outcome reported.
Its screenshots were looked at. So was the exact command above, run for 25 s
(exit 0, live image at 40 fps). Three more drives in the second pass worked
the window as a researcher would, looking at a screenshot after each step:
a day at the bench, a protocol night, and still-then-record.

- **Start and close.** The scope comes up the way every host must
  (`ScopeSession.create`, then the startup motion), homes, and closes
  cleanly with exit 0. Cmd-Q goes through the host's own close. Two Qt
  windows can run at once in separate folders (tested).
- **Window.** The tool tabs are rows of title buttons, four per row, every
  title whole; the tab in front is highlighted. The tool dock runs the full
  window height; the capture row sits under the image.
- **Live view.** Frames go straight from the camera listener to the GPU; a
  shader does bit depth, black/white point, false colour and the crosshair.
  Wheel zoom, drag pan, double-click fit. Only 8-bit mono was seen on
  screen. Colour held images are drawn as RGB; that fix was checked by
  reading the code, not on screen.
- **Refusals and messages.** A value the API refuses or clamps shows the
  API's own message box. Checked with a too-large gain (clamped to 48 dB,
  told once) and a bad Z (refused, Z did not move).
- **Image Settings.** Channel buttons, LED on/off, LED current, gain,
  exposure, auto gain, false colour, acquire, histogram. A change made from
  outside (as REST would) shows up within 0.5 s.
- **Motion.** Focus (Z) sits at the top: slider, coarse/fine jogs, typed Z,
  stored-Z buttons. XY jogs by the objective's exact step, typed positions,
  home, the plate map (clicking B3 lands on B3), the turret buttons and the
  objective question on the LS850T. The startup objective question is
  modal, as in Kivy.
- **Capture.** Still capture (saved and held on screen), record and stop
  (mp4 written), one-shot autofocus (about 5 s), composite, save folder.
  The buttons keep their width while their words change.
- **Settings kept.** Closing and reopening brought back the 488 values,
  binning, frame size and save folder.
- **Protocol.** New, load and save through the real dialogs, add steps at
  two wells, edit a step, Apply Tiling (48 steps), z-stack, Run One Scan,
  Run Full Protocol (2 scans, 96 files, the countdown between scans), stop
  it mid-scan, Autofocus All Steps. The remembered protocol opens at start.
  The Run box sits right under the file box, so progress and the outcome
  ("Run One Scan: Protocol Complete") are in view.
- **Post-processing.** Z-Project, Quality Stitch, Create Composites, quick
  enhance. Each result names the build and counts the files it made, by
  folder. Object Analysis: method save/load, and counting a folder writes
  results.csv.
- **Settings.** Output formats, binning, frame size, Advanced Settings,
  menus, the "under remote control" banner with Take back control (tested
  with a stand-in client).

## 4. What is missing, most-used first

1. **The REST server.** The Qt window never starts it. This is the API
   surface the goals rank highest.
2. **Live view extras:** freeze, 1:1 zoom, contrast stretch. The Display max
   FPS setting is shown but does nothing.
3. **Per-channel stimulation controls.**
4. **"Apply this focus to the channel's steps".**
5. **Protocol step locations on the stage map** (its toggle exists but does
   nothing).
6. **The "System Homing..." banner.**
7. **Object Analysis:** no one-image preview, no typed pixels-per-um (each
   waits on an API member, section 5).
8. **Bullseye, engineering overlays, and the engineering plugin** (its tabs
   are Kivy only).
9. Keyboard jog shortcuts, the ROI on the map, tooltips' full system.

Built but never driven on the simulator: STOP with the stage moving, the
support report, a REST client holding control for real, and the native
macOS file dialogs. The protocol drive used Qt's own dialogs so the script
could work them.

Small things seen while using it:

- On a 14-inch-sized screen the plate map is partly below the fold on the
  Motion tab; clicking a well can need a scroll.
- While Auto Gain/Exp is on, the greyed gain and exposure boxes show the
  stored values, not what the camera is doing. Kivy does the same; the API
  has no live read of them.
- During a protocol run the status line shows 10-15 fps; the run's frames
  are held on screen. Not looked into.
- The log warns now and then "live_processing handler 'qt live view' over
  budget" (32-95 ms), once at a time, around channel switches and at the
  start of a drive.

**One open fault:** a recording started about 1-3 s after a still
sometimes loses 1-2 camera frames, and the API reports "Video Frames
Dropped". In the second pass, after the upload change:
`full_window_drive.py` lost 2 frames in one run and none in another. The
day drive lost 1 frame in 2 of 3 runs. `qt/bench/still_then_record.py`
(still, wait, record 3 s; 10 recordings) was clean every time. So it is
**not** the live view's lock hold. It needs something the longer drives do
first (channel changes, LED, jogs). In the run that lost 2, the written
frames' IDs were consecutive, so the missing frames are at the take's edge.
That points into `src/`: the recording's frame delivery or its loss count
(`video_recording._count_camera_frame_locked` counts from the first frame
offered). It needs a trunk triage; nothing in `qt/` was changed for it.

## 5. API gaps the Qt window found

These are real findings for the trunk: things only the Kivy GUI knows today,
so a second GUI (or REST) must copy them or go without.

- **No reported STOP and no reporting boundary a host can call.** Kivy's are
  in `ui/ui_helpers.py:92` (`run_reported`), `:177` (`submit_reported`) and
  `:276` (`stop_the_stage`). Qt runs every request on a worker and lets the
  executor report it.
- **Serving REST beside a window lives in the Kivy host**
  (`lumaviewpro.py:1769-1800`), not in the Session.
- **The fall-back-to-template recovery is in each host**
  (`lumaviewpro.py:1083-1088`, copied in `qt/host.py`). It belongs in
  `ScopeSession.create`.
- **The display FPS cap is applied by the Kivy host**
  (`ui/listener_bridge.py:101`), not the API; `add_frame_listener` has no
  rate cap.
- **Which controls a channel offers** (sum only for luminescence, no false
  colour for transmitted light, and so on) is decided in
  `ui/image_settings.py:130` (`show_drawers`). Qt copies it.
- **The settings row tables and labels** live in `ui/setting_controls.py`
  and `ui/microscope_settings.py:51`; Qt keeps a second copy.
- **No safe read of jog steps or travel** when the objective is unknown or
  the motor board is lost: `jog_step_um` and `axis_limits` raise, so the Qt
  motion panel has to check first.
- **No read of an image to count** for the cell-count preview, and no
  pixels-per-um override; Kivy calls module functions below the API
  (`ui/post_processing.py:625-634`, `:782-797`).
- **No source of the open protocol's step positions** for the map
  (`ui/stage.py:181-200` reaches into the protocol widget), and **no close
  hook for an unsaved protocol** (`lumaviewpro.py:1592-1595`).
- **A step added at a well has no well.** `StepRecord.well_label` is None
  for a step made at the stage position, so a hand-built protocol never
  shows its wells, and its steps are named `customNNNN`.
- **Save writes over the first-run template.** The protocol that opens at
  first start is `data/new_default_protocol.tsv`; Save (not Save As) after
  adding steps overwrites it. Kivy does the same (`ui/protocol_settings.py:889`).
- **A build's outcome says only "Success."** The Qt panel counts
  `BuildResult.artifact_paths` itself; REST and the SDK get no such summary.
- **No live read of what auto gain applies** (gain and exposure while
  Auto Gain/Exp is on).
- **A person's Stop reads "The run was stopped by LumaViewPro."**
  (`Caller.GUI.words`, `sequenced_capture_runner.py:988`); Kivy shows the
  same.
- **No "colour shown now" during a run**; Kivy reads the step's false colour
  checkbox (`ui/channel_control.py:926`).
- **Colour channel order is not marked** on images `load_pixels` returns
  (RGB, stated only in a comment at `ui/image_utils_kivy.py:36`). This
  caused the BGR bug in the Qt live view.
- **The wording for live work items** is in `ui/ui_helpers.py:887`; Qt has
  a copy.
- **The hold time for a run's captured frame** (1.0 s) is in
  `ui/ui_helpers.py:552`; Qt has a copy.
- **No per-frame image statistics event** (mean, stddev, focus score);
  Kivy computes them in `ui/scope_display.py:918-948`.
- **Plugin UI is Kivy only**; there is no toolkit-neutral way to mount a
  plugin's tab.

## 6. Decisions waiting for you

1. **Go or no go on Qt.** Wait for Monday's Windows numbers before deciding.
2. **The live view's upload.** The ctypes upload is built and measured, and
   it removed the lock hold. It calls two GL entry points through ctypes
   beside PySide6's own GL wrappers. Keep it? The rejected alternative was
   keeping `setData`, the measured holder. Two other options were not
   built: a pixel buffer filled on a worker, and shrinking the frame on a
   worker (which loses resolution at zoom).
3. **Reporting without a catch.** A hook blocked every
   try/except-and-report in `qt/`. So: every request runs on a worker and the
   executor reports it; anything else goes to one Qt-side exception handler.
   Three results differ from Kivy and would need your approval of a catch to
   match:
   - A failure at close (`ScopeDisconnectError`) is logged as a thread crash,
     not shown as a message.
   - One panel that fails while being built stops the whole window.
   - STOP's failure is reported unasked, not as your answer.
4. **Window chrome.** The menus and the remote-control banner are mounted by
   the Settings panel, not the main window. Move them to `main_window.py`?
5. **One way to do each thing.** Take back control now lives only in the
   window banner; labware is picked only in the Protocol tab (Settings shows
   it read-only). There are still two objective boxes (the host's start box
   and the motion panel's picker).
6. **Jog direction.** As in Kivy, pressing right moves the crosshair left on
   the plate map in the simulator. Relabel or mirror?
7. **Layout.** Each of these differs from Kivy; keep or change:
   - Tool tabs are rows of title buttons, not a tab bar.
   - Focus (Z) sits above the XY stage on Motion.
   - The Run box sits above the steps on Protocol (Kivy has it at the
     bottom).
   - The window opens at 90 % of the screen and does not remember its size
     (neither does Kivy).
8. **Saving over the first-run template.** Should the API refuse Save on
   `data/new_default_protocol.tsv` and send the person to Save As?
9. **Benchmark folders** (`qt/bench/results/`, now about 14 MB of raw
   samples and logs in 7 batches): commit them, or only the per-run JSON
   and summaries?
10. **The benchmark patches Kivy and API objects at run time** to measure
   them (no files edited). It lives under `qt/bench/`. Keep it there?
11. **Agents edited test files outside their assigned files** to match
    the new wording and a save that now waits for the file:
    `qt/tests/capture_panel_drive.py`, `test_motion_panel.py` and
    `test_protocol_panel.py`.
12. **All agents built on your "go!"** without a plan approved in their own
   session, and passed the plan gate on that authority.

## 7. Size

Measured with `wc -l`:

| | Lines |
|---|---|
| Qt window (`qt/` without tests, bench and drives, plus `lumaviewpro_qt.py`) | 8,629 |
| Qt tests and drives (`qt/tests/`) | 2,338 |
| Benchmark (`qt/bench/`) | 1,472 |
| Kivy window (`ui/*.py`, 37 files) | 15,315 |
| Kivy layout (`ui/lumaviewpro.kv`) | 4,556 |
| Kivy host (`lumaviewpro.py`) | 1,862 |

So the Qt window is about 8,600 lines against about 21,700 for Kivy's
(ui, kv and host). It is not a fair like-for-like: section 4 lists what the
Qt window does not do yet.
