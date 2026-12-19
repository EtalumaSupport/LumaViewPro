# Kivy against Qt on the Mac simulator: a first number

This is a first number and does not decide anything. The simulated camera is
not a real camera, and this Mac (Apple M5 Pro, 18 cores, Apple GPU, macOS)
is not the Windows field box (Intel UHD, where W3c found Kivy's draw holding
the interpreter lock 81 % of wall). The numbers that decide are `py-spy
--gil --native` and these same probes on the Windows box with the LS850T;
`README.md` has the commands.

## Headline (batch `results/mac_sim_run2`)

All conditions were interleaved over three rounds on one Qt window build
(digest `89fec0c81cad`). Each figure is the median of three 60 s runs, with
the range in brackets.

| | Qt (maximized) | Kivy, cap 30 (shipped) | Kivy, uncapped |
|---|---|---|---|
| Frames shown / camera frames per s | **40 / 40** | 25.2 / 40 | 39.6 / 40 |
| Frame-to-screen p50 / p95 (ms) | **17.0 / 19.4** | 40.3 / 57.1 | 28.7 / 37.2 |
| UI-thread post to handler, p50 / p99 (ms) | **0.13 / 9.0** | 9.5 / 19.6 | 8.3 / 18.1 |
| GIL wake-up lateness, p95 / p99 (ms) | 6.5 / 8.0 | 4.8 / 6.6 | **4.0 / 4.9** |
| Wake-ups more than 5 ms late (of about 17,000) | 1,779 | 809 | **114** |
| CPU (% of one core) | 47 | 43 | 47 |
| RSS (MB) | **578** | 655 | 657 |
| Process start to first frame drawn (s) | **4.7** | 5.3 | 5.3 |

What this says, on this Mac:

1. **Latency: Qt is much better.**
   - A camera frame reaches the screen in 17 ms with Qt. Kivy takes 29 ms
     uncapped and 40 ms at the shipped cap.
   - Qt shows every frame the camera delivers. At the shipped 30 fps cap,
     Kivy shows 25 of the camera's 40 per second, because the cap and the
     camera's rate beat against each other.
   - Kivy's figures here are its own architecture: the display thread's
     paced pull, a post to the UI thread that waits for the next Clock
     tick, then the next frame's full redraw.
2. **Getting onto the UI thread: Qt is far faster at the median.**
   - Anything posted to the UI thread starts in 0.13 ms with Qt (a queued
     signal wakes the loop). With Kivy it waits for the next Clock tick,
     8-10 ms at a 60 Hz clock.
   - The tails are closer: 9 ms with Qt and 18-20 ms with Kivy at p99. Qt's
     tail is the live view's paint occupying the UI thread.
3. **GIL contention: Qt as written is not better. Its tail is worse.**
   - The cause is identified. With the Qt live view told no frames
     (`qtnoframes`), the window stays up and the camera keeps running, but
     the GIL tail disappears:
     - p95 1.03 and p99 1.13 ms, the same as the headless session (1.02 /
       1.05) and the bare process (1.03 / 1.04);
     - 1 wake-up more than 5 ms late, against 1,779.
   - So the GIL holder is the live view's paint. It runs 7.2 ms per frame
     (the live view's own `paint_ms` p50), and the late wake-ups top out at
     8-9 ms, matching it.
   - Most of that paint is the upload of the full 1900 x 1900 frame
     (`QOpenGLTexture.setData`) plus mipmap generation, called from Python
     through PySide6, which does not release the lock around those calls.
     Kivy downscales on its display thread first (cv2 releases the lock)
     and uploads only a widget-sized texture.
   - The lever is in `qt/live_view.py`, not in the toolkit: upload a
     smaller texture, or upload from a thread or a PBO that holds no lock.
     This is a hypothesis until it is measured (see "For the Qt live view"
     below).
4. **Machine cost is about even.** CPU is about the same (43-47 % of a
   core). Qt uses 80 MB less RSS and shows its first frame 0.6 s sooner.

The W3c question (Kivy's draw holding the lock most of wall on the Intel
box) cannot be reproduced here. On this Mac, Kivy's draw adds only 3-4 ms
tails over headless. The Apple GPU driver does in microseconds what W3c
measured the Intel driver doing under the lock. So the Mac neither confirms
nor rules out the Windows gain. It does show that the Qt live view, as
built, would put a new per-frame lock hold of its own on the Windows box.

## Method

The code is `qt/bench/`; `README.md` has the commands.

- **One process, two GUIs, nothing edited.** `run_target.py` starts the
  probe, then runs the host in the same process: `lumaviewpro.py` or
  `lumaviewpro_qt.py` as `__main__`, or a headless session. Both are run
  with the same interpreter (the Qt venv, Python 3.13.16, Kivy 2.3.1,
  PySide6 6.12.1).
  - The probe finds the session and the display by wrapping
    `ScopeSession.create`, `ScopeSession.attach_metrics_display` (a
    window's, before its startup motion) and
    `ScopeSession.start_startup_motion` as the module is imported. The
    measured window starts `SETTLE_S` after the startup motion's operation
    settles.
  - Nothing in `src/`, `ui/` or `lumaviewpro.py` is edited.
- **Each run is a fresh installation** (`qt.testing.make_installation`,
  plus the Kivy window's files), on the template's simulated LS850:
  1900 x 1900 8-bit frames, BF 5 mA, 2 ms exposure, 1 dB gain, the drifting
  cells slide, about 40 frames per second.
  - The shown channel is lit as each window's LED button lights it (Kivy: a
    walk presses `ChannelDrawer[channel=BF]/control/enable_led_btn`; Qt:
    `--light`, the request the LED button makes). The logs show
    `TOGGLE LED_BF ON` and `BUTTON LIGHT_SHOWN_CHANNEL` before the window
    opened.
  - The measured window starts 5 s after the start finished (startup motion
    over) and lasts 60 s. The host closes itself 3 s after it ends.
  - The window pictures are taken after the window, so they are outside the
    measurement: `qt/_shots/bench_<run>.png`.
- **The GIL probe.**
  - A thread does `time.sleep(0.002)` in a loop and records how far past
    2 ms it runs again. A woken thread needs the lock before its next
    bytecode, so the lateness is the OS timer slack plus the time another
    thread held the lock (a C call that does not release it, or up to the
    5 ms switch interval of pure Python).
  - `bare` (the probe alone) gives the slack: p50 about 1.0 ms and p99
    1.04 ms on this Mac in both batches. It was 0.5 ms in short runs earlier
    the same night, so read the tails against `bare` and `headless`, not
    the p50.
- **Displayed frames and frame-to-screen latency.** The probe's own frame
  listener keeps each frame's `arrived_ns` by `seq`. A displayed frame is a
  buffer swap that puts a live frame on screen that was not there at the
  previous swap. Its latency is the session's steady clock when the swap
  returns, minus that frame's `arrived_ns`.
  - Qt: the swap is `frameSwapped`. The frame is the one the live view's
    paint last uploaded (`_uploaded_key`).
  - Kivy: the swap is the return of `Window.flip` (SDL's swap). The frame
    is the display thread's last pickup when the UI thread set the live
    texture.
  - Checks:
    - Qt's own `arrival_to_swap_ms` agrees with the probe: p50 16.7-17.3
      against 15.1-17.3 ms.
    - Kivy's own displayed rate agrees with the probe's count: 25 against
      25.2, and 40 against 39.6.
- **UI-thread post latency.** Every 50 ms, a thread posts a callback through
  `ui_queue.schedule_ui`, the path every API event takes to the UI thread,
  and records the time from the post to the callback's start. This is the
  "posted UI event to its handler" figure. A synthetic button press was not
  measured.
- **Process figures.**
  - psutil, every second: CPU as % of one core, RSS, threads, and the 1 min
    load average.
  - Startup marks are seconds from the process's creation.
- **Load.**
  - A run starts only when the 1 min load average is under 9 (half the
    cores). A run whose window's median load was 9 or more is discarded and
    run again once.
  - No run was redone. Load during the windows was 0.6-3.6 on 18 cores.
    Other simulator runs and test suites were running on the machine at
    the same time.

## Other batches

- **`results/mac_sim_run1`**: the same conditions plus `qtsmall` (the Qt
  window at its opening size, 2048 x 1200 device px), with no
  `qtnoframes`.
  - Its ordering is the same: Qt frame-to-screen 13.6 ms p50, against Kivy
    27.3 uncapped and 37.0 capped. Input p50 0.08 against 7.8-8.3 ms. GIL
    p99 5.3 (Qt) against 4.2-4.6 (Kivy).
  - Its numbers are lower across the board, Kivy's included. The Qt
    window's code changed during that batch: `qt_r1` ran with three tabs,
    later runs with all eight panels.
  - Run-to-run drift of this machine's state between batches is about as
    large as some of the differences between conditions. That is why run2
    interleaves everything on one code digest and is the headline.
  - `qtsmall` against `qt`: the window's size barely moves Qt's figures
    (frame-to-screen 13.8 against 13.6 ms), which fits a cost that is the
    frame's upload, not the screen area.
- **`results/mac_sim_diag_noframes`**: `qt` against `qtnoframes`, three
  rounds. It gives the same finding as run2: GIL p99 7.6 against 1.12 ms,
  and 1,420 against 1 wake-ups more than 5 ms late.

## Caveats

- The simulated camera makes its frames in-process. A real camera's SDK
  delivers from its own threads, with its own lock behavior (W3: the Pylon
  buffer copy was 10 % of wall).
- The Mac's GPU, driver and timer are not the Windows box's. This Mac does
  not reproduce W3c's Kivy draw cost.
- The two windows differ in what they hold:
  - The Kivy live image is 3456 x 2060 device px; the maximized Qt live
    image is 2164 x 1702.
  - Both windows carry a live histogram.
  - The Qt window is a moving target tonight (its digest is recorded per
    run).
- Kivy's frame-to-screen may name a frame one camera interval too new. This
  happens when the display thread picks up the next frame between posting a
  frame and the UI thread drawing it, which can only understate Kivy's
  latency.
- Kivy at the 30 cap shows more GIL tail than uncapped (809 against 114
  wake-ups over 5 ms). This was not investigated.
- Unmeasured:
  - **py-spy on this Mac.** It needs root to attach to the python.org
    interpreter. `bench.py --py-spy` and the aggregator's py-spy summary
    are written for the Windows box; only the summary's parser was
    exercised, on a hand-made file.
  - **`--real`** was not run (there is no scope here).
  - **The Windows simulator path**, whose temp installations need symlinks.

## For the Qt live view

From the measurement, not yet built: the Qt live view's per-frame paint is
the process's largest GIL holder on this Mac. Two measurements would settle
it:

- the same probe with the upload made smaller (downscale on a worker thread
  as Kivy does, or no mipmaps);
- `py-spy --gil --native` of `qt` on the Windows box, which names the
  holding frames directly.

This is a design choice for the live view's owner. It is not changed here.

## Full window (batch `results/mac_sim_full_window`)

One `qt` run, 60 s, after the integration pass: every registered panel
docked in the integrated layout (the tool tabs down the right at their own
width, the Capture row under the image with no tab bar or title), the Image
Settings tab in front with its live histogram, the window maximized. Code
digest `99c87bb62714`; window 3456 x 2104 device px, live image 2494 x 1804
(run2's Qt image was 2164 x 1702). Median 1-minute load 2.5.

| Figure | Full window (n=1) | run2 Qt (n=3, for reference) |
|---|---|---|
| Frames shown / camera frames per s | 40 / 40 | 40 / 40 |
| Frames heard / shown | 2401 / 2400 | |
| Frame-to-screen p50 / p95 / p99 (ms) | 17.1 / 26.6 / 33.1 | 17.0 / 19.4 / - |
| UI-thread post to handler p50 / p95 / p99 (ms) | 0.14 / 5.0 / 16.2 | 0.13 / - / 9.0 |
| GIL wake-up lateness p95 / p99 (ms) | 6.5 / 8.0 | 6.5 / 8.0 |
| Wake-ups more than 5 ms late (of 16,345) | 1,846 | 1,779 |
| CPU (% of one core) | 48 | 47 |
| RSS (MB) | 593 | 578 |
| Process start to first frame drawn (s) | 4.7 | 4.7 |

What it says, with one run behind it:

- The median latency and the GIL tail are run2's: the integrated window
  adds no lock holder of note beside the live view's paint.
- The frame-to-screen p95 (26.6 against 19.4 ms) and the post-to-handler
  p99 (16.2 against 9.0 ms) are worse. This run's live image is about 22 %
  more device pixels than run2's, and the machine's state drifts between
  batches by about as much (see run1); one run cannot tell those apart from
  the panels' own UI-thread work (the histogram's 0.5 s read, the status
  ticks). An interleaved batch would.

## 2026-12-03: the live view's upload taken off the lock (batch `results/mac_sim_run3_ctypes`)

The live view's paint was the GIL holder (above). It now uploads each frame
through ctypes, so the frame is copied with the lock released, and the
window's lock tail falls to the floor of a session with no window.

### Finding the holder

- **Frames on against frames off, today** (`results/mac_sim_gil_baseline`,
  one run each, the old upload): GIL p95 / p99 4.41 / 6.28 ms with frames,
  1.03 / 1.18 ms without; wake-ups more than 5 ms late 610 against 2. The
  paint's own time was 4.1 ms median (p95 4.7).
- **The upload call alone** (`upload_gil.py`, an offscreen GL 3.3 context
  on the M5 Pro, a 1900 x 1900 8-bit frame into a kept texture, 300 calls
  per path, a second thread reading the clock as fast as the lock allows,
  switch interval 0.1 ms so plain Python hands the lock over at once):

  | Path | Call ms p50 / p95 / max | Lock kept from the other thread, ms p50 / p95 / max |
  |---|---|---|
  | `QOpenGLTexture.setData`, mipmaps (the old live view) | 1.75 / 1.94 / 4.87 | 1.62 / 1.81 / 4.72 |
  | `QOpenGLTexture.setData`, one level | 1.66 / 1.84 / 2.24 | 1.53 / 1.72 / 2.21 |
  | ctypes `glTexSubImage2D` + `glGenerateMipmap` (now) | 1.85 / 2.06 / 3.58 | 0.02 / 0.05 / 0.17 |
  | ctypes `glTexSubImage2D` alone | 1.64 / 1.78 / 1.94 | 0.02 / 0.04 / 0.08 |

  PySide6 keeps the lock for the whole of `setData`: the other thread is
  shut out for the full length of the call. A ctypes foreign call releases
  the lock for its length. The call takes as long by both paths. Only who
  can run meanwhile changes. In the window the copy is longer (the old
  paint was 4-7 ms), because the texture is still in use by the frame being
  shown.

### What was tried

Only candidate (a), the ctypes upload into the kept texture, was built. On
its own it brought the lock tail to the no-window floor (below). The PBO
filled from a worker (b) and the worker-thread downscale (c) were not
built. Each is more machinery, and (c) loses resolution at zoom, to remove
a hold that (a) already removes. Full resolution is kept: the
texture is the frame, with its mipmaps, as before.

Its first three runs (`results/mac_sim_gil_ctypes`, Qt alone) gave GIL p99
1.25 ms [1.19-5.2]. Two runs were at the floor. The third had all of its
197 late wake-ups in its last 15 s, while the machine's load rose from 3.0
to 4.7 and the window's own display rate fell to 35-39 fps. Its paint's
p95 was 13.9 ms and its maximum 41 ms. That is a stall from outside the
process (other windows and test suites shared the GPU), not a per-frame
hold. It did not happen again in the three interleaved runs below.

### Kivy against Qt again (interleaved, three rounds, 60 s each)

Same method as run2. The Qt window is the full integrated window, maximized
(live image 2494 x 1804 device px). Median of three runs with the range in
brackets. Load during the windows was 1.5-4.2. `qt/` was being edited
during the batch, so the digests vary; `live_view.py` did not change
between runs except for one comment.

| | Qt (ctypes upload) | Kivy, cap 30 (shipped) | Kivy, uncapped |
|---|---|---|---|
| Frames shown / camera frames per s | **40 / 40** | 25.2 / 40 | 39.8 / 40 |
| Frame-to-screen p50 / p95 / p99 (ms) | **12.1 / 15.6 / 22.5** | 36.5 / 53.0 / 59.8 | 27.3 / 35.6 / 37.9 |
| UI-thread post to handler, p50 / p95 / p99 (ms) | **0.069 / 3.95 / 5.79** | 8.22 / 14.2 / 17.5 | 7.6 / 14.1 / 17.0 |
| GIL wake-up lateness, p95 / p99 (ms) | **1.03 [1.03-1.03] / 1.17 [1.13-1.19]** | 3.98 [3.58-4.69] / 6.49 [5.3-6.63] | 3.6 [3.35-3.77] / 4.48 [4.39-4.61] |
| GIL wake-up lateness, max (ms) | **5.18 [2.59-5.47]** | 8.23 [7.56-24.5] | 7.41 [5.62-12] |
| Wake-ups more than 2 ms late (of about 18,000-20,000) | **12 [3-31]** | 1,757 [1,527-1,938] | 2,064 [1,913-2,292] |
| Wake-ups more than 5 ms late | **1 [0-1]** | 426 [271-755] | 41 [27-51] |
| CPU (% of one core) | **24.8** | 32.6 | 41.6 |
| RSS (MB) | **597** | 658 | 655 |
| Process start to first frame drawn (s) | **4.68** | 5.53 | 5.41 |
| The live view's paint, ms p50 (per run) | 2.9, 3.6, 6.0 | | |

For comparison, run2's Qt (the old upload) had GIL p95 / p99 6.5 / 8.0 ms
and 1,779 wake-ups more than 5 ms late. With the window drawing every frame,
the GIL tail is now near that of the headless session and the bare process in
run2 (p99 1.05 and 1.04 ms) and of `qtnoframes` (1.13 ms); run3 ran neither,
so this compares across batches, whose drift is about as large as the
differences between conditions.

What it says, on this Mac:

1. **With Qt, the live view no longer holds the lock.** Every Qt run's GIL
   p99 is within 0.15 ms of the no-window floor. Kivy's draw path keeps
   3-6 ms tails.
2. **Latency is better than before as well.** Frame-to-screen p50 is 12.1
   ms (run2: 17.0). The UI thread's p99 for a post is 5.8 ms (run2: 9.0).
   The upload no longer waits for the camera's thread to let go of the lock,
   nor the other way round.
3. **The paint still occupies the UI thread for 3-6 ms a frame.** The copy
   takes as long as before, with the lock free. This is UI-thread time, not
   lock time. It sets the UI post p95 of about 4 ms. A smaller
   texture would shorten it, at the cost of resolution at zoom. That is not
   done.
4. CPU fell from 47 % (run2) to 25 % of a core, likely because threads now
   wait less on the lock. Part of the gap may be machine drift between
   batches.

Not proven here: the Windows box. ctypes releases the lock there too (a
property of ctypes, not of the driver). The upload's length and the Intel
driver's own cost are unmeasured. `getProcAddress` resolving
`glTexSubImage2D` (a GL 1.1 entry point) is checked only on macOS.

### The open fault: a recording about 1 s after a still loses frames

Re-run after the upload change:

- `still_then_record.py` (this folder): the whole window, the shown channel
  lit, then five times Capture, wait for the still, Record 3 s, stop. Two
  runs, 10 of 10 recordings clean: no outcome reported, `frames_lost_at_camera`
  0, FrameIDs consecutive in every manifest.
- `qt/tests/full_window_drive.py` (one run, idle 20 s): **still reported.**
  "Video Frames Dropped: 2 frame(s) the camera sent never reached the
  recording". 124 frames written, 0 skipped, 2 lost at the camera. The
  written frames' FrameIDs are consecutive (593-716). So the two missing
  numbers lie before the first written frame or after the last, not inside
  the video.

So the live view's lock hold was not the cause. The fault needs what the
full drive does before its still: channel changes, LED and jogs. A still
and a recording with nothing before them do not show it. It lies in the
recording's frame delivery or its loss count (`src/`). It was not changed
here.
