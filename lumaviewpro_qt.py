#!/usr/bin/python3
# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""LumaViewPro's experimental Qt window (PySide6).

    python lumaviewpro_qt.py --simulate

The host's launch duties, as ``lumaviewpro.py`` does them for the Kivy
window: the checkout's own API first on the path, the camera SDKs preloaded
while the process is nearly empty, the program's logging started before
anything can log, the installation's settings prepared, the single-instance
lock taken before a window opens. The window itself is ``qt.host.QtHost``.

Automation flags, for a check or a benchmark with no person at the screen:
``--quit-after=S`` closes the window S seconds after the start has finished,
``--screenshot=PATH`` saves the window just before, ``--stats=PATH`` writes
the live view's figures there as JSON.
"""

import os
import sys

# This checkout's own API, whatever lumascope.pth the interpreter holds; the
# link is not followed, so a scratch folder of links stays its own launch
# folder, with its own data, logs and lock port.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The IDS camera stack must initialize while the process is still nearly
# empty, before Qt's and numpy's libraries are loaded.
from _lumascope.modules.app_environment import preload_camera_sdks

preload_camera_sdks()

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='lumaviewpro_qt.py', description=__doc__.splitlines()[0])
    parser.add_argument('--simulate', action='store_true', help='drive the simulated scope')
    parser.add_argument(
        '--no-engineering', action='store_true', help='leave the engineering plugin out'
    )
    parser.add_argument(
        '--skip-startup-motion', action='store_true', help='run no startup motion (home, turret)'
    )
    parser.add_argument(
        '--sim-scene',
        choices=('still', 'drift'),
        help='hold the simulated slide still, or let it drift',
    )
    parser.add_argument(
        '--sim-camera',
        choices=('absent', 'hcg'),
        help='the simulated camera unplugged, or with a switchable conversion gain',
    )
    parser.add_argument('--sim-slide', help='cells | ronchi[:LINES_PER_MM] | images:<folder>')
    parser.add_argument(
        '--quit-after',
        type=float,
        help='close the window this many seconds after the start finished',
    )
    parser.add_argument(
        '--screenshot', help='save the window here just before --quit-after closes it'
    )
    parser.add_argument(
        '--light',
        action='store_true',
        help='light the shown channel once the start has finished, as its LED button would',
    )
    parser.add_argument(
        '--show-panel', help='bring the panel with this title to the front before --screenshot'
    )
    parser.add_argument(
        '--stats',
        help='write the live view figures here as JSON just before --quit-after closes it',
    )
    arguments = parser.parse_args(argv)
    sim_only = ('sim_scene', 'sim_camera', 'sim_slide')
    if not arguments.simulate and any(getattr(arguments, name) is not None for name in sim_only):
        parser.error('the --sim-* flags need --simulate')
    return arguments


def _simulated_scope(arguments: argparse.Namespace):
    """The simulated scope the flags name; None for a real scope."""
    if not arguments.simulate:
        return None
    from _lumascope.modules.lumascope_api.simulation import SimulatedScope

    fields = {}
    if arguments.sim_slide is not None:
        from _lumascope.drivers.simulated_specimen import Slide

        name, _, given = arguments.sim_slide.partition(':')
        fields['slide'] = Slide(name)
        if given and fields['slide'] == Slide.IMAGES:
            fields['slide_images'] = given
        elif given:
            fields['ronchi_lines_per_mm'] = float(given)
    return SimulatedScope(
        camera_present=arguments.sim_camera != 'absent',
        camera_supports_high_conversion_gain=arguments.sim_camera == 'hcg',
        drift=arguments.sim_scene != 'still',
        **fields,
    )


def _finish_automatically(host, arguments: argparse.Namespace) -> None:
    """Save the screenshot and figures the flags ask for, then close as a person would."""
    from PySide6.QtCore import QTimer

    def finish() -> None:
        live_view = host.window.live_view
        if arguments.show_panel and not host.window.select_panel(arguments.show_panel):
            print(f'--show-panel: no panel titled {arguments.show_panel!r}', file=sys.stderr)
        if arguments.screenshot:
            path = pathlib.Path(arguments.screenshot)
            path.parent.mkdir(parents=True, exist_ok=True)
            host.window.grab().save(str(path))
            live_view.grabFramebuffer().save(str(path.with_name(path.stem + '_live' + path.suffix)))
        if arguments.stats:
            stats = live_view.stats()
            session = host.session
            figures = {
                'camera_fps': session.scope.imaging.delivered_rate.frame_rate_fps,
                'display_fps': stats.display_fps,
                'frames_drawn': stats.frames_drawn,
                'frames_heard': stats.frames_heard,
                'heard_to_paint_ms': stats.heard_to_paint_ms,
                'arrival_to_swap_ms': stats.arrival_to_swap_ms,
                'paint_ms': stats.paint_ms,
                'frame_intervals_ms': live_view.frame_interval_percentiles_ms(),
                'image_size': live_view.image_size,
                'last_frame': live_view.last_frame_description(),
                'gl': live_view.gl_description,
            }
            pathlib.Path(arguments.stats).write_text(
                json.dumps(figures, indent=2), encoding='utf-8'
            )
        host.request_close()

    def when_started(session) -> None:
        if arguments.light:
            from _lumascope.modules import gui_logger, gui_request

            gui_logger.button('LIGHT_SHOWN_CHANNEL', 'automation')
            gui_request.submit_reported(
                lambda: session.light_shown_channel(True),
                None,
                'LIGHT_SHOWN_CHANNEL',
                lane=session.executor_bundle.worker_pool,
            )
        QTimer.singleShot(int(arguments.quit_after * 1000), finish)

    host.run_when_started(when_started)


def main(argv: list[str]) -> int:
    arguments = _arguments(argv)

    # LumaViewPro owns this process: the logging, its crash hooks with it,
    # start before anything below can write a record or raise.
    from _lumascope.lvp_logger import start_program_logging

    start_program_logging()

    from _lumascope.lvp_logger import logger
    from _lumascope.modules.app_environment import init_environment

    environment = init_environment()
    source_path = environment.source_path
    title_version = environment.version
    if environment.build_timestamp:
        title_version = f'{environment.version} ({environment.build_timestamp})'
    logger.info(f'[LVP Qt    ] LumaViewPro {title_version}, Qt window')

    import matplotlib

    matplotlib.use('Agg')

    from _lumascope.modules.settings_init import load_lvp_settings

    settings = load_lvp_settings(logger, source_path)
    simulated = _simulated_scope(arguments)

    from PySide6.QtWidgets import QApplication, QMessageBox

    from qt.live_view import request_gl_format

    # The GL format is the process's default before the application exists.
    request_gl_format()
    app = QApplication(sys.argv[:1])
    app.setApplicationName('LumaViewPro')

    # One LumaViewPro per installation: taken before the window opens, so a
    # second launch exits before it touches the scope.
    import _lumascope.modules.lvp_lock as lvp_lock

    instance_lock = lvp_lock.take_instance_lock(source_path)
    if instance_lock is None:
        logger.error('[LVP Lock ] Another instance of LVP may already be running. Exiting.')
        QMessageBox.critical(
            None,
            'LumaViewPro: already running',
            'Another copy of LumaViewPro is already running.\n\n'
            'This copy will now close. Switch to the existing window, '
            'or close the other instance first before launching again.',
        )
        return 1

    from _lumascope.modules.caller import Caller, calling
    from qt.host import HostOptions, QtHost

    host = QtHost(
        HostOptions(
            source_path=source_path,
            settings=settings,
            title=f'LumaViewPro {title_version} (Qt)',
            simulate=arguments.simulate,
            simulated=simulated,
            no_engineering=arguments.no_engineering,
            skip_motion=arguments.skip_startup_motion,
        )
    )
    if arguments.quit_after is not None:
        _finish_automatically(host, arguments)
    host.start()
    # Every call the Qt main thread makes is the GUI's; the threads the GUI
    # hands work to are stamped where it hands it (gui_request).
    with calling(Caller.GUI):
        code = app.exec()
    host.dispose()
    instance_lock.close()
    logger.info('[LVP Qt    ] LumaViewPro exiting.', extra={'force_error': True})
    return code


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
