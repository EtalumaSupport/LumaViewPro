# The Qt window: where it stands

The branch `exp/qt-gui` holds a second window for LumaViewPro, built with Qt
(PySide6 6.12.1) in place of Kivy. LumaViewPro moves to it after 4.0; 4.0
ships Kivy. The Qt window runs on the simulator on macOS and has run on the
Windows PC with the LS850T. It drives the scope through the Session and
the API, as any client does, and takes the trunk's API by merge.

**Headline: of the 398 things Kivy's window does, the Qt window does 336
the way Kivy does and 21 differently by your ruling. What it still lacks
is section 4: most of it is work inside `qt/`, a few items wait on the API,
and a few wait on a decision.**

## 1. How to run it

From `/Users/ericweiner/Projects/LumaViewPro-qt`:

```
.venv-qt/bin/python lumaviewpro_qt.py --simulate
```

It opens maximized over Kivy's start-up view, homes, then shows the live
image. It uses the worktree's own data and logs and the shipped lock port,
so it will not run beside a Kivy LVP on the same installation.

To run it in a throwaway folder (safe beside other runs) and close it after
20 s with a screenshot:

```
.venv-qt/bin/python -c "from qt.testing import make_installation; i=make_installation(); d=i.run_host('--simulate','--light','--quit-after=20','--screenshot=qt/_shots/x.png',background=False); print(d.returncode); i.remove()"
```

The Qt tests (113 test functions; they need a logged-in Mac, and on Windows
Developer Mode for the throwaway folders' symlinks):

```
.venv-qt/bin/python -m pytest qt/tests -q
```

The other flags: `--skip-startup-motion`, `--no-engineering`,
`--show-panel`, `--background` and `--stats`.

## 2. The numbers: Kivy against Qt

**On this Mac** (`qt/bench/RESULTS.md`, batch `results/mac_sim_run3_ctypes`).
Each figure is the median of three 60 s runs, interleaved, on the simulated
LS850 (1900 x 1900 8-bit frames, about 40 per second), with the window
maximized.

| | Qt | Kivy, cap 30 (shipped) | Kivy, uncapped |
|---|---|---|---|
| Frames shown per second (camera gives 40) | 40 | 25.2 | 39.8 |
| Camera frame to screen, median / 95th / 99th pct (ms) | 12.1 / 15.6 / 22.5 | 36.5 / 53.0 / 59.8 | 27.3 / 35.6 / 37.9 |
| A post to the UI thread reaches its handler, median / 99th pct (ms) | 0.07 / 5.8 | 8.2 / 17.5 | 7.6 / 17.0 |
| Lock wait, 95th / 99th pct (ms) | 1.03 / 1.17 | 3.98 / 6.49 | 3.6 / 4.48 |
| CPU (% of one core) | 25 | 33 | 42 |
| Start to first frame on screen (s) | 4.7 | 5.5 | 5.4 |

The live view uploads each frame through ctypes (`glTexSubImage2D`), which
lets other threads run during the copy. PySide6's own `setData` kept the
interpreter lock for 1.62 ms of its 1.75 ms.

**On the Windows PC with the LS850T** (part E of `qt/bench/README.md`): Qt
showed 49.9 frames per second of the camera's 68.9, frame to screen 24.9 ms
at the median. No Kivy figure exists yet: every Kivy run stopped at its
first step behind the start-up notices ("This PC May Slow LumaViewPro",
"Windows Can Stop a Run"), which the bench does not answer.

What is still unmeasured: Kivy on that PC, the slow Windows laptop, and
`py-spy --gil --native` on Windows. Those numbers decide how the live view
uploads its frames. They do not decide whether LumaViewPro moves to Qt.

## 3. What it does

Measured on 2026-12-13 against the 398 behaviours of Kivy's window, in five
areas, at `c5ea11d71`:

| Area | Behaviours | Same as Kivy | Differs by decision | Open |
|---|---|---|---|---|
| Window frame, Microscope Settings, Advanced Settings, start and close | 104 | 74 | 10 | 20 |
| Image Settings and channels | 68 | 59 | 4 | 4 |
| Motion, objective, turret, plate map | 80 | 72 | 1 | 2 |
| Protocol and Z-stack | 77 | 70 | 6 | 1 |
| Post Processing and Object Analysis | 69 | 61 | 0 | 7 |

Seven behaviours are not carried over: four state readouts were removed
to match Kivy and kept as design ideas, two are dead or switched off in
Kivy, and one was ruled not a defect. "Differs by
decision" covers each departure you ruled on: the step table, Save / Don't
Save / Cancel for unsaved changes, zoom by the wheel about the cursor,
double-click to fit, the grouped Microscope Settings, the run footer's
single button height, and the Session panel and automation flags kept until
the Windows comparison.

Built since that count:

- Show Tooltips turns off every hint in the window, not only the settings
  panel's.
- A message box is 60 % of the window wide and the progress popup is as
  tall as its words, as Kivy's popups are.
- The image modes name the bit depth a full-depth mode keeps.
- The live view draws the scale bar, from the API's frame with its bar.
- The histogram draws the API's counts.
- The camera row hides while the mouse rests. STOP is Kivy's stop sign.
- Every left section is padded 5 dp in one place.
- Home and End move no slider; PgUp and PgDn move it the larger step.
- Ten reads moved onto published members: the turret's slots, Save
  Focus, whether the camera is connected, MB/s, the live view's swap time,
  the depth hints, the plate conversion, the nearest step to a click, the
  protocol's steps (the table and the plate map's markers), and the go-to
  step's revision.

## 4. What is missing

### Work in `qt/` alone

Most used first:

1. **Sum is offered only on luminescence.** The API now offers Sum on
   fluorescence as well, and Auto Gain wherever the channel offers it.
   Kivy reads the API's offer; Qt still judges both by the channel's
   modality (`qt/panels/illumination.py:237`, `:602`). A person on a
   fluorescence channel in the Qt window cannot sum.
2. **Cell Count preview:** Load Image and Apply Method to Preview. The API
   members they need are published (`read_cell_count_image`,
   `preview_cell_count`). The preview area shows nothing today.
3. **Live image extras:** contrast stretching (the row is shown greyed),
   and Display max FPS, which is stored but changes nothing.
4. **The common convention's last three:** a macOS menu with Settings...
   (Cmd+,) and About; Save As opening on the protocol's own folder and name;
   the plate map in its true proportions, not stretched.
5. **Microscope and Advanced Settings:** the Labware row comes out (Kivy
   has none); the binning hint takes Kivy's words; the crosshairs hint says
   a capture also saves a marked copy; Advanced Settings takes Kivy's
   Protocol row order and two hint facts, and Show step locations stays
   live during a run.
6. **Close:** the image keeps drawing while the close drains; a close
   during bring-up says which step it waits on; "Quit and repair" quits
   without the exit question; the close's progress is recorded as Kivy
   records it.
7. **Post Processing:** Analyze, Plot and the tool headers stay live during
   a run or recording (Kivy greys them); the Z-Projection record logs the
   method's value, not its label.
8. **Image Settings:** the histogram box's outline and Kivy's colour; one
   Log box per channel (Qt has one for all); the "step" record when a
   person goes to a step.
9. **Records:** every box logged once where it opens, in the main log as
   well as the GUI log; window events, keys and the settled geometry
   recorded as Kivy's are.
10. **Engineering mode:** Bullseye Mode, the frame-validity dot, the
    reduced preview for slow GPUs.
11. **A walk driver** for the Qt window, as `ui/walk.py` is for Kivy's. No
    person sees it.

### Waits on the API

- **A slider's per-press step.** An arrow key or wheel click moves
  Exposure 0.01 ms on a transmitted channel. The API's `SliderSpan.nudge`
  has landed on `dev/4.0.0` (`7a65564ff`); the Qt and Kivy sliders move by
  it once it is merged.
- **A typed Pixel Ratio** in Cell Count: the typed-text rule
  (`with_pixels_per_um`) is a module function, not a published member.
- **Engineering statistics** under the histogram (mean, std dev, focus
  score): `image_statistics` and `focus_function` are not published.
- **The plate map's TARGET_WELL record:** no published well-label read.
- **A plugin's tab.** Plugins load and turn engineering mode on, but no
  toolkit-neutral mount exists, and the Qt window drops the engineering
  plugin's tab without saying so. Until a mount exists, the Qt window
  should at least report each mount it cannot attach. Plugin crash
  attribution is likewise Kivy's host's alone.
- **A post-processing build's real Stop:** Close takes the popup down and
  the build runs on, as in Kivy, until the builds have a cancel point.
- **Where Load opens:** both windows open the live folder; the Session has
  no read of the last folder a protocol came from.

### Waits on a decision

- **What Post Processing becomes in the Qt window.** The rows match Kivy;
  the layout is undecided.
- **The second-copy refusal:** whether the Qt launcher shows Kivy's
  start-up window or its own box with Kivy's words. The Windows console
  close goes with it.
- **"No camera" and Latency on the status line**, and the Session panel:
  kept until the Windows comparison, then removed or kept.
- **The stimulation controls:** they return as a step kind of the protocol
  designer, which is built in the Qt window after 4.0.

### Not yet tried

- A REST client holding control for real, the native macOS file dialogs,
  and 12-bit and colour frames on screen. Each is built; none has been
  driven.
- **A recording made 1-3 s after a still lost 1-2 frames** ("Video Frames
  Dropped") in two of the prototype's longer drives, and never in ten
  still-then-record runs alone. It has not been run again since, and no
  one has traced it.

## 5. What both windows compute

The count found 29 places where Kivy and the Qt window each compute the
same thing from the API's answers. A customer's window would have to
compute each one a third time. Among them: the status line's work text and
frame rate, the cursor readout, the XY and Z readouts, the target well, the
schedule's minutes and hours, the Full Protocol countdown, Add's target
step, the Confirm Exit and closing words, the objective question's words,
the size-filter sliders' bounds, and the frame-size coalescing. Moving them
into the API is a 4.0 row after the freeze; it adds members and changes
none. The reads named in section 3 were the first of this kind.

## 6. Decided

- **Qt after 4.0.** "We are definitely going to go to QT but after 4.0."
- **The Qt window behaves as Kivy's does.** A change of behaviour is a
  question for both windows, not for Qt alone.
- **How the live view uploads** waits for the Windows laptop's numbers.
- **Saving over the first-run template stays allowed.**
- **The benchmark** (`qt/bench/`, which patches Kivy and API objects at run
  time to measure them) stays until the Windows comparison.
- **The trunk's freeze** reaches `exp/qt-gui` by merge once it lands on
  `dev/4.0.0`.

## 7. Size

Measured with `wc -l` at `89486db44`:

| | Lines |
|---|---|
| Qt window (`qt/` without tests and bench, plus `lumaviewpro_qt.py`) | 12,998 |
| Qt tests and drives (`qt/tests/`) | 11,722 |
| Benchmark (`qt/bench/`) | 1,602 |
| Kivy window (`ui/*.py`, 37 files) | 15,117 |
| Kivy layout (`ui/lumaviewpro.kv`) | 4,553 |
| Kivy host (`lumaviewpro.py`) | 1,556 |

So the Qt window is about 13,000 lines against about 21,200 for Kivy's
(ui, kv and host).
