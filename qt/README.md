# The Qt window

LumaViewPro's window from 4.1, in PySide6, over the same Session REST and
scripts use. It displays; the API decides. Where a comment says a control is
"as Kivy's", it names the behaviour the control was built to match: the Kivy
window, deleted after the tag `last-kivy-window`.

```
python lumaviewpro_qt.py --simulate
```

Flags: `--simulate`, `--skip-startup-motion`,
`--sim-scene=still|drift`, `--sim-camera=absent|hcg`,
`--sim-slide=cells|ronchi[:N]|images:<folder>`; for unattended checks
`--light` (light the shown channel once started), `--quit-after=S`,
`--screenshot=PATH` (also writes `<PATH stem>_live.png`, the GL view alone),
`--show-panel=TITLE`, `--stats=PATH` (the live view's figures as JSON).

## Files

| File | What it is |
|---|---|
| `lumaviewpro_qt.py` (repo root) | The launch: path, logging, settings, instance lock, then `QtHost` |
| `host.py` | Bring-up on its own thread, the startup motion, the startup questions, the close |
| `dispatch.py` | The process's UI dispatcher (`install_ui_dispatcher`), `QtScheduler`, the loop's one exception handler, the UI-thread hold reporter |
| `notifications.py` | The outcome listener: shown notifications as message boxes, remedies as offers |
| `live_view.py` | The live image (QOpenGLWidget), its figures (`stats()`) |
| `main_window.py` | The window: bring-up view, live view, docks, status line |
| `file_dialogs.py` | The one file picker: every folder, file and save question, and a script's answers to them |
| `panels/__init__.py` | The panel contract (`Panel`, `PanelContext`, `Place`, `Section`) |
| `panels/registry.py` | The one list of panels |
| `testing.py` | Isolated installations, a window or a session in one, safe in parallel |

## The panel contract

1. Your panel is a subclass of `qt.panels.Panel` in its own module,
   `qt/panels/<name>.py`. Set `title` (the section's words), `log_item`
   (what a person's open of the section is recorded as, under
   `SETTINGS_SECTION`) and optionally `order` (lower first; default 100).
   It is a section of the left panel's accordion, as Kivy's; `place`
   (`Place.RIGHT`, `Place.CAMERA_ROW`) is for the window's own two, and a
   panel that is two Kivy sections overrides `sections()`.
2. Register it with ONE line in `qt/panels/registry.py`, directly above the
   marker comment, in the form `'qt.panels.<module>:<Class>',`, inserted
   before `    # -- add one line per panel above this marker --`.
3. The constructor takes `context: PanelContext` and calls
   `super().__init__(context)` first. `self.session` is the `ScopeSession`
   (its members; hardware is `self.session.scope.<api>`);
   `context.live_view` is the live image (`show_held`, `set_crosshairs`,
   `stats()`); `context.scheduler` is a `QtScheduler`
   (`schedule_interval(callback, seconds)` returns a handle for
   `unschedule`; the callback takes no arguments and runs on the UI thread).
4. The panel is built on the UI thread after bring-up and before the startup
   motion. `started()` is called once the startup motion has ended (the
   scope is homed and free). `close_panel()` is called at the window's
   close, before the session shuts down: remove every listener and schedule
   you added there.
5. Reading: on the UI thread, straight from the API, at each redraw. Keep no
   copy of any state the API holds.
6. Requests: `gui_request.run_reported(call, self.redraw, 'UPPER_CASE')`, or `gui_request.submit_reported(call, self.redraw, 'UPPER_CASE', lane=...)` for a call that waits on a lane: Kivy's routine, each call in the form its Kivy counterpart takes.
   `run_reported` runs the call here, on the UI thread, before anything
   else the thread does; a member that waits on a lane raises there, by
   name. `submit_reported` runs it on the executor its `lane=` names, which
   is required: the one lane every member in the call dispatches to
   (`session.scope.camera_lane()` for camera members), or an executor that
   is not a lane, such as `session.executor_bundle.worker_pool`, for a call
   that waits on several. Either reports a raise (refusal, fault) as a
   message box by itself; `redraw` then runs on the UI thread whatever
   happened. Never catch an API exception, never check a range or
   pre-check a refusal in the panel.
7. Events from the API (`session.add_status_listener`,
   `add_settings_listener`, `add_shown_channel_listener`,
   `scope.<api>.add_*_listener`) arrive on whatever thread changed the
   state. Post the redraw to the UI thread:
   `ScopeSession.post_state_to_ui((self, 'what'), lambda: self.redraw())`
   for a state, `ScopeSession.post_to_ui(lambda: ...)` for an event, the
   published posts onto LVP's one queue (a guard refuses `ui_queue`'s own). A
   status listener is also called once, at once, when added.
8. Log every widget action once, in its handler, through
   `_lumascope.modules.gui_logger` (`button`, `toggle`, `slider`, `select`,
   `text_input`) before calling `submit`. Name each control as you build it
   (`qt.control_names.name_control`): a script finds it by that name, and
   `qt/tests/control_names_in_process.py` fails for a control with no name
   or with one already taken.
9. Gray controls from `session.controls_lock` on each status edge
   (`run_lockout` for the run surface, `controls_locked` for everything).
10. A raise inside your panel's construction ends the app at startup (the
    crash hook logs it); after the start, a raise in a slot or tick is
    reported as a message box and the window stays up.

If the API lacks something your panel needs, do not add it and do not
decide it in the panel: leave a labeled stub and report the gap.

### Example

```python
# qt/panels/led.py
from PySide6.QtWidgets import QPushButton, QVBoxLayout

from _lumascope.modules import gui_logger, gui_request
from _lumascope.modules.scope_session import ScopeSession
from lumascope import ShownChannel
from qt.control_names import name_control
from qt.panels import Panel, PanelContext


class LedPanel(Panel):
    title = 'Light'
    log_item = 'LIGHT'
    order = 20

    def __init__(self, context: PanelContext) -> None:
        super().__init__(context)
        self._button = name_control(QPushButton(checkable=True), 'SHOWN_CHANNEL_LIGHT')
        self._button.clicked.connect(self._pressed)
        QVBoxLayout(self).addWidget(self._button)
        self.session.add_shown_channel_listener(self._moved)
        self.session.add_status_listener(self._edge)
        self.redraw()

    def _moved(self, shown: ShownChannel) -> None:
        ScopeSession.post_state_to_ui((self, 'shown'), lambda: self.redraw())

    def _edge(self) -> None:
        ScopeSession.post_state_to_ui((self, 'shown'), lambda: self.redraw())

    def _pressed(self, checked: bool) -> None:
        gui_logger.toggle('SHOWN_CHANNEL_LIGHT', checked)
        session = self.session
        gui_request.submit_reported(
            lambda: session.light_shown_channel(checked), self.redraw, 'SHOWN_CHANNEL_LIGHT',
            lane=session.executor_bundle.worker_pool,
        )

    def redraw(self) -> None:
        shown = self.session.shown_channel
        self._button.setChecked(shown.lit)
        self._button.setText(f'{shown.channel}: {"on" if shown.lit else "off"}')
        self._button.setEnabled(not self.session.controls_lock.controls_locked)

    def close_panel(self) -> None:
        self.session.remove_shown_channel_listener(self._moved)
        self.session.remove_status_listener(self._edge)
```

Registry line: `'qt.panels.led:LedPanel',`

## Checking your panel on the simulator

```python
from qt.testing import make_installation
i = make_installation(prefix='lvp_qt_mypanel_')
done = i.run_host('--simulate', '--light', '--quit-after=6',
                  '--show-panel=Light', '--screenshot=qt/_shots/mypanel.png',
                  background=True)   # behind your windows; False to watch it
print(done.returncode, i.errors_log())   # then Read the PNG; i.remove() when done
```

Each installation is a temp folder with its own settings, live folder, logs
(`i.log_dir`) and instance-lock port, so several run at once. For a check of
API calls with no window, `qt.testing.isolated_session(i)` brings a simulated
session up in-process; import `qt.testing` before anything imports
`_lumascope`. The offscreen Qt platform has no OpenGL: the window itself
needs the native platform (a logged-in Mac session).

Tests: `python -m pytest qt/tests` draws offscreen and skips the tests that open a window on the screen; `--native-windows` runs them too (the window on the native platform, and the input checks macOS alone shows). GitHub runs them on Linux at every push, one at a time. Their windows run as macOS's background app (`qt/background.py`), behind yours, taking no focus, except the input checks', which are the active window's focus and come to the front briefly.

## The whole window, worked as a person would

`qt/tests/full_window_drive.py` starts the real host on a simulated LS850
and works every panel through its widgets (LED, channels, jogs, a still, a
recording, an autofocus, a z-stack, a z-projection and a count of it, two
protocol steps and one scan, Advanced Settings, the crosshair), saves
`qt/_shots/full_<tab>.png` for each tab, keeps the live image up for
`idle_s` more seconds, and writes a JSON report (steps, outcomes reported,
live figures). From an installation's root, with no PYTHONPATH:

```
R=$(python -c "from qt.testing import make_installation; print(make_installation().root)")
cd $R && env -u PYTHONPATH python -m qt.tests.full_window_drive <worktree>/qt/_shots report.json 150
```
