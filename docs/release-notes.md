# LumaViewPro 4.0.0

LumaViewPro 4.0 is a complete rewrite, built for performance, stability
and connectivity: protocols run faster on less CPU, the camera delivers
more than 60 frames per second at 1400 x 1400, and other programs can
drive the microscope through a documented API.

Windows: download the setup program below. macOS and Linux: run from
source with Python 3.12 or 3.13, as the README describes.

## Upgrading from 2.3

- **Settings start fresh.** Each version keeps its settings in its own
  `Documents\LumaViewPro <version>` folder, so 4.0 starts from its own
  defaults. Fluorescence and Luminescence now start at 10 dB gain. Don't
  copy 2.3's `data\current.json` into 4.0's folder: 4.0 reads it only in
  part, and each channel's LED, gain and exposure come up at the defaults.
- **Fluorescence channels are named by excitation wavelength.** Blue, Green
  and Red are now 405, 488 and 589 nm (`Ex405`, `Ex488`, `Ex589`), and file
  names change with them. 2.3 protocols still load.
- **Full-bit-depth images:** 2.3's Full Pixel Depth is replaced by Image
  Mode. **Scaled** saves 12-bit images the way 2.3 did; **Scientific** saves
  the camera's values unscaled.
- **Freeze no longer turns the LED off.** Only the display stops.
- **LumaViewPro asks which objective is installed**, instead of assuming a
  20x and putting the wrong scale on images.
- **Some 2.3 protocols are refused, with the reason**: positions beyond the
  stage's travel (2.3 silently clamped them), two steps saving to the same
  file name (2.3 overwrote one), or an objective not on the turret.
- **Installing:** Windows has a setup program that installs the camera
  drivers and adds shortcuts. Java and ImageJ are no longer needed.
- **Python scripts** written for 2.3's `lumascope_api` must move to the new
  `lumascope` package.

## Upgrading from a 3.0 or 4.0 beta

- **The setup program replaces the installed beta.** You do not need to
  uninstall it first.
- **Settings start fresh here too.** 4.0.0 keeps its settings, protocols and
  logs in `Documents\LumaViewPro 4.0.0`. The beta's own folder, for example
  `Documents\LumaViewPro 4.0.0-beta50`, is left as it was.
- **To keep a 4.0 beta's settings**, copy its `data\current.json` into the
  new folder, as "Downloading and installing" in the manual's
  [installing page](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/manual/installing.qmd) describes. Settings 4.0.0 added
  are filled in the next time it starts.

## Known issues

- **Windows 11's Smart App Control**, when it is on, can refuse to load the
  Basler camera module and the Lumascope Classic's USB library, so
  LumaViewPro does not open. "LumaViewPro doesn't open on Windows 11" in the
  manual's [installing page](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/manual/installing.qmd) tells how to turn it
  off.
- **The IDS camera driver is not included in the setup program.** With an
  IDS camera, install IDS peak from IDS yourself
  (https://en.ids-imaging.com/ids-peak.html); see also "Downloading and
  installing" in the manual's [installing page](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/manual/installing.qmd).
- **The Python API and your own plugins need LumaViewPro run from source**,
  not the installed program ([Getting started](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/guide/getting-started.md),
  [the plugin tutorial](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/plugin-tutorial.md)). The REST API works with
  either.
- **A post-processing build cannot be stopped once it has started.** Close
  on its progress window hides the progress; the build runs to its end.
- **A REST client making many separate calls slowly grows LumaViewPro's
  memory**: each finished call keeps about 22 KB. A client taking stills one
  call at a time for days should restart LumaViewPro between experiments; a
  protocol run started as one call is not affected. To be fixed in a 4.0.x
  release.

## Microscopes

- **Lumascope Classic support (beta):** the LS460, LS560, LS620 and LS720
  (with its motorized stage). The Windows setup program installs the
  Classic's USB driver.
- The LS850 and LS850T with transmitted light only are supported.
- The window shows only what your microscope has: XY controls only with a
  motorized stage, and only the channels the unit has.

## Imaging

- **Auto Gain/Exp** meters the center of the image, aims fluorescence at a
  lower brightness so sparse samples do not saturate, and on fluorescence
  raises gain before exposure. In protocols it finishes as soon as the image settles, so
  auto-gain steps are much shorter.
- **Sum** (adding frames into one capture) works on the fluorescence
  channels as well as Luminescence, without clipping.
- Gain and exposure ranges follow the attached camera. A value past what the
  hardware allows is set at the limit, and you are told.
- **Faster frame rates:** the camera delivers more than 60 frames per
  second at 1400 x 1400 in 8-bit (measured on an LS850T). The live view
  draws up to 30 frames per second by default (2.3: 10), with less CPU;
  Display max FPS in Advanced Settings raises it to 60, or every frame.

## Focus

- **Find Focus** finds a sample that is millimeters out of focus: it sweeps
  the focus range, then autofocuses at the best point.
- **Autofocus** is faster and more repeatable, and says "no focus" on a dark
  or empty field instead of moving to a meaningless height.
- **Z-stacks with autofocus** focus once and take the stack around that
  focus. In 2.3 every slice autofocused, so the stack collapsed onto one
  plane.
- In a time-lapse, each autofocus starts from the focus it last found, so a
  drifting sample is followed.

## Stage

- A red **STOP** button halts every motor and ends the protocol or recording
  driving them.
- Jogging, right-click to center, or clicking the plate map past the end of
  travel goes to the end and stops, with no re-home needed.
- Objectives are chosen by turret position.

## Protocols

- A run is checked before it starts (stage travel, plate, objective, step
  values, free disk space) and refused with the reason, instead of failing
  partway.
- On a turret scope, each step turns to its own objective, and two
  identical objectives no longer get mixed up.
- Opening a saved protocol restores which channels were enabled. 2.3 left
  only one.
- **Time-lapse timing is exact:** scans start one period apart from the
  first image (2.3 drifted up to a second per scan), and the Run button
  counts down to the next scan.
- Controls are locked while a protocol runs or a video records.
- A run that stops on an error says why, and a run that missed captures ends
  marked incomplete with a count.
- **Root** puts your text at the front of every file a protocol saves.
- **Tiling Overlap** sets how much tiles overlap.

## Recording

- Recordings are standard H.264 `.mp4` files (2.3's `.mp4v` came out empty
  on some Windows PCs), or individual frames, or an OME-TIFF hyperstack for
  Fiji.
- The frame rate goes up to 200 fps (2.3: 40), and the time limit is a
  setting up to an hour (2.3: 30 s).
- Each frame keeps its real capture time, and videos play back at it.

## Post-processing

- **Stitching** places tiles by their recorded stage position, with Quality
  and Fast Preview modes.
- **Quick Enhance** (new) saves an easier-to-see copy of an image or folder.
- **Object Analysis** measures at the scale saved in each image (2.3 assumed
  1 pixel per micron, so areas were wrong), and each results row names its
  well, channel and tile.
- Composites add channels that share a color instead of dropping one.
- **Z-Projection** no longer needs ImageJ.

## Saved files

- Every TIFF and OME-TIFF records how it was taken: the microscope, camera,
  objective, well, channel, gain, exposure, LED and position of that frame.
  Fiji shows it. 2.3 recorded "BF" as the channel of every manual capture.
- **JPG** can be chosen for captures and protocol images.

## Reliability

- Unplugging the microscope or a USB cable no longer closes LumaViewPro: one
  message names the lost part, and a run stops at once.
- LumaViewPro keeps the computer awake while it is open, so the computer's
  idle sleep no longer ends a run. Closing a laptop's lid, choosing Sleep, or
  a Windows Update restart still does; the manual's time-lapse chapter tells
  how to prevent them.
- Error messages say what happened and what to do, once.
- A user manual is installed with a desktop shortcut.

## Automation

- The **API is fully documented, with examples**: [the API guide](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/api-guide.md),
  [the reference](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/api-reference.md) and [runnable examples](https://github.com/EtalumaSupport/LumaViewPro/tree/v4.0.0/docs/api_examples)
  in Python, the shell and MATLAB.
- A **REST API** lets other programs run the microscope: live view,
  stills, recordings, protocols and post-processing. It is off by default
  and serves only the local computer.
- **MATLAB support (beta)** drives the microscope over REST or through
  LumaViewPro's Python in MATLAB ([the MATLAB guide](https://github.com/EtalumaSupport/LumaViewPro/blob/v4.0.0/docs/guide/matlab.md)).
- The **Python API** (`from lumascope import ScopeSession`) does everything
  the window does, with or without the window.

**Full changelog**: https://github.com/EtalumaSupport/LumaViewPro/compare/v2.3.0...v4.0.0
