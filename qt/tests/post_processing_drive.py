# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Drive the Post-processing panel over a simulated z-stack, in an installation of its own; print what it showed.

Run as ``python qt/tests/post_processing_drive.py <installation root> <screenshot.png>``
from the installation's folder (``test_post_processing_panel.py`` does). It
brings a simulated session up in this process, saves a five-slice z-stack on
brightfield, builds the panel on the offscreen platform, and presses its
buttons as a person would, answering each folder question: a cancelled
Create Video, Z-Project on the stack's folder, then Quick
Enhance of one slice through ``enhance``; then the Object Analysis panel's
threshold, a method saved and loaded back, and a count of the folder. Each build runs through the panel's
own path (the post-processing lane, the executor's reporting, the redraw).
It prints one JSON line of what the panel showed and what landed on disk.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(sys.argv[1])
SHOT = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(ROOT))

from qt.testing import Installation, isolated_session  # noqa: E402

from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QPushButton  # noqa: E402


class _HeldImages:
    """Stands in for the live view, which needs OpenGL: records each image the panel holds."""

    def __init__(self) -> None:
        self.held: list[tuple[tuple[int, ...], int, float]] = []

    def show_held(self, image, significant_bits, *, seconds, channel) -> None:
        self.held.append((tuple(image.shape), significant_bits, seconds))


def _wait_for(app: QApplication, done, timeout_s: float) -> bool:
    from PySide6.QtCore import QEvent

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        # The deletes Qt defers to the event loop, which processEvents alone
        # never runs: a widget deleted while its work goes on is deleted here
        # as it is in the window.
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        if done():
            return True
        time.sleep(0.02)
    return False


def _controls(widget) -> list[list[str]]:
    """``widget``'s labels, boxes and buttons in layout order: [kind, words, tooltip]."""
    from PySide6.QtWidgets import QComboBox, QLabel, QLineEdit

    found: list[list[str]] = []

    def walk(layout) -> None:
        for index in range(layout.count()):
            item = layout.itemAt(index)
            if item.layout() is not None:
                walk(item.layout())
            child = item.widget()
            if child is None:
                continue
            if isinstance(child, (QLabel, QPushButton, QCheckBox, QLineEdit, QComboBox)):
                words = '' if isinstance(child, QComboBox) else child.text()
                found.append([type(child).__name__, words, child.toolTip()])
            elif child.layout() is not None:
                walk(child.layout())

    walk(widget.layout())
    return found


def _press(panel, text: str) -> None:
    button = next(b for b in panel.findChildren(QPushButton) if b.text() == text)
    button.click()


class _FolderAnswers:
    """Stands in for the native folder dialog, which no drive can press: records each question, answers the next."""

    def __init__(self) -> None:
        self.asked: list[list[str]] = []
        self.next: list[str] = []

    def __call__(self, parent, title: str, start: str) -> str:
        self.asked.append([title, start])
        return self.next.pop(0)


class _FileAnswers:
    """Stands in for the native open and save dialogs, which no drive can press: records each question, answers the next."""

    def __init__(self) -> None:
        self.asked: list[list[str]] = []
        self.next: list[str] = []

    def __call__(self, parent, title: str, start: str, kinds: str) -> tuple[str, str]:
        self.asked.append([title, start, kinds])
        return self.next.pop(0), kinds


def main() -> None:
    app = QApplication(['post_processing_drive', '-platform', 'offscreen'])
    from PySide6.QtWidgets import QFileDialog

    folders = _FolderAnswers()
    # a stand-in by design: the native folder dialog, which no drive can press.
    QFileDialog.getExistingDirectory = folders
    files = _FileAnswers()
    # a stand-in by design: the native open and save dialogs, which no drive can press.
    QFileDialog.getOpenFileName = files
    QFileDialog.getSaveFileName = files
    installation = Installation(ROOT)
    with isolated_session(installation) as session:
        from qt.dispatch import QtScheduler, install_ui_dispatcher
        from qt.panels import PanelContext
        from qt.objective_question import ObjectiveAsker
        from qt.panels.motion_stage_map import StageMap
        from qt.panels.post_processing import PostProcessingPanel

        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        session.update_settings('zstack.range', 20.0)
        session.update_settings('zstack.step_size', 5.0)
        session.update_settings('zstack.position', 'center')
        session.set_channel_settings('BF', illumination_ma=5)
        stacking = session.protocol_runner().start_zstack('BF', sequence_name='qt_pp_stack')
        stacking.result(timeout=120)
        stacking.files.result(timeout=60)
        run_dir = stacking.progress().run_dir
        slices = sorted(run_dir.glob('*.tiff'))
        # Installed once the stack is saved: the waits above are a script's, not the window's.
        install_ui_dispatcher()

        live_view = _HeldImages()
        scheduler = QtScheduler()
        context = PanelContext(
            session=session,
            live_view=live_view,
            scheduler=scheduler,
            objective=ObjectiveAsker(session, None),
            stage_map=StageMap(session, protocol=lambda: None),
            open_channel_panel=lambda: None,
            protocol_editor=lambda: None,
        )
        # The panel in its sidebar, in a window at the main window's least size:
        # Object Analysis opens at 85% of the window, as Kivy's popup.
        from PySide6.QtWidgets import QWidget

        window = QWidget()
        window.resize(1024, 600)
        panel = PostProcessingPanel(context)
        panel.setParent(window)
        panel.setGeometry(0, 0, 460, 600)
        window.show()
        tools = panel.tools
        sections = [(section.title, section.log_item) for section in tools.sections]
        open_at_start = tools.itemText(tools.currentIndex())

        pages = {
            section.title: _controls(tools.widget(index))
            for index, section in enumerate(tools.sections)
        }

        # A cancelled question starts nothing.
        folders.next.append('')
        _press(panel, 'Create Video...')
        from qt.tests.progress_popup_watch import PopupWatch, open_popup

        cancelled_idle = open_popup() is None and not session.post_processing.work()
        # Each build as a person reaches it: its section opened, then its button.
        tools.setCurrentIndex(3)
        folders.next.append(str(run_dir))
        projection_popup = PopupWatch()
        _press(panel, 'Z-Project Folder...')
        projected = _wait_for(app, projection_popup.sample, 120)
        projections = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob('*zproj*'))

        enhance_popup = PopupWatch()
        panel.enhance(slices[0])
        # Kivy greys Quick Enhance while its build runs, and gives it back at the answer.
        enhance_page = tools.widget(4)
        enhance_greyed = not enhance_page.isEnabled()
        enhanced = _wait_for(app, enhance_popup.sample, 120)
        enhance_back = enhance_page.isEnabled()
        _wait_for(app, lambda: False, 0.3)
        panel.grab().save(str(SHOT))
        enhanced_files = sorted(p.name for p in run_dir.rglob('*_enhanced*'))

        # A Quick Enhance switch is a setting: the click writes it, the redraw shows the store.
        denoise = panel._switches['denoise_enabled']
        denoise_before = session.setting('quick_enhance.denoise_enabled')
        denoise.click()
        _wait_for(
            app, lambda: session.setting('quick_enhance.denoise_enabled') != denoise_before, 30
        )
        _wait_for(app, lambda: False, 0.3)
        denoise_after = session.setting('quick_enhance.denoise_enabled')
        denoise_shown = denoise.isChecked()

        # A folder that is not there: the API refuses, the boundary reports it,
        # and the popup goes with no outcome shown.
        refused_popup = PopupWatch()
        folders.next.append(str(ROOT / 'no_such_folder'))
        _press(panel, 'Z-Project Folder...')
        refused_cleared = _wait_for(app, refused_popup.sample, 30)

        # Cancel takes the popup off the screen at once; the build runs on to
        # its end, and the panel still has its end (Quick Enhance comes back).
        panel.enhance(slices[1])
        cancelled_title = open_popup().windowTitle()
        open_popup().findChild(QPushButton).click()
        cancel_left = open_popup() is None
        cancelled_built = _wait_for(
            app,
            lambda: enhance_page.isEnabled() and any(run_dir.rglob(f'{slices[1].stem}_enhanced*')),
            120,
        )

        # Object Analysis, Post Processing's sixth section: a threshold set on
        # the slider, the method saved and loaded back, then the stack's
        # folder counted by it.
        tools.setCurrentIndex(5)
        _press(panel, 'Analyze')
        dialog = panel._analysis_dialog
        analysis_dialog = {
            'title': dialog.windowTitle(),
            'modal': dialog.windowModality().name,
            'shown': dialog.isVisible(),
            'share': [
                round(dialog.width() / panel.window().width(), 2),
                round(dialog.height() / panel.window().height(), 2),
            ],
        }
        counting = panel.object_analysis
        analysis_rows = [row[:2] for row in _controls(counting._controls)]
        counting._threshold.setValue(35)
        counting._threshold.set_by_hand.emit()  # as a person lets go of it
        method_file = ROOT / 'method_35.json'
        files.next.append(str(method_file))
        _press(counting, 'Save Method As...')
        _wait_for(app, method_file.exists, 30)
        counting._threshold.setValue(10)
        counting._threshold.set_by_hand.emit()  # as a person lets go of it
        files.next.append(str(method_file))
        _press(counting, 'Load Method')
        loaded = _wait_for(app, lambda: counting.method.threshold_pct == 35, 30)

        # A filter set by hand on its range slider, as Kivy's: sphericity's low
        # handle dragged to 0.3; the area's high handle dragged to its stop is no bound.
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        def drag(slider, start: int, end: int) -> None:
            middle = slider.height() // 2
            QTest.mousePress(
                slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider._x_of(start)), middle)
            )
            QTest.mouseMove(slider, QPoint(round(slider._x_of(end)), middle))
            QTest.mouseRelease(
                slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider._x_of(end)), middle)
            )

        sphericity = counting._sliders['sphericity']
        drag(sphericity, 0, 30)
        sphericity_set = counting.method.filters.sphericity
        sphericity_words = counting._slider_words['sphericity'].text()
        area = counting._sliders['area_um2']
        drag(area, area.maximum(), area.maximum() // 2)
        area_halved = counting.method.filters.area_um2
        drag(area, area.maximum() // 2, area.maximum())
        area_open = counting.method.filters.area_um2
        area_words = counting._slider_words['area_um2'].text()
        filter_rows = [
            [label.text(), label.toolTip()]
            for label in counting.findChildren(QLabel)
            if label.text()
            in (
                'Area',
                'Perimeter',
                'Sphericity',
                'Min Intensity',
                'Mean Intensity',
                'Max Intensity',
            )
        ]
        folders.next.append(str(run_dir))
        count_popup = PopupWatch()
        _press(counting, 'Apply Method to Folder')
        counted = _wait_for(app, count_popup.sample, 120)
        _wait_for(app, lambda: False, 0.3)
        counting.grab().save(str(SHOT.with_name(SHOT.stem + '_cell_count.png')))
        results = run_dir / 'results.csv'
        panel.close_panel()
        scheduler.shutdown()
        print(
            json.dumps(
                {
                    'run_dir': str(run_dir),
                    'sections': sections,
                    'pages': pages,
                    'analysis_dialog': analysis_dialog,
                    'analysis_rows': analysis_rows,
                    'enhance_greyed': enhance_greyed,
                    'enhance_back': enhance_back,
                    'open_at_start': open_at_start,
                    'slices': [p.name for p in slices],
                    'projected': projected,
                    'projection_popup': projection_popup.seen(),
                    'projections': projections,
                    'enhanced': enhanced,
                    'enhance_popup': enhance_popup.seen(),
                    'enhanced_files': enhanced_files,
                    'held': live_view.held,
                    'denoise': [denoise_before, denoise_after, denoise_shown],
                    'refused_cleared': refused_cleared,
                    'refused_popup': refused_popup.seen(),
                    'cancel': [cancelled_title, cancel_left, cancelled_built],
                    'method_loaded_threshold': loaded,
                    'sphericity_set': [sphericity_set.min, sphericity_set.max],
                    'sphericity_words': sphericity_words,
                    'area_halved': [area_halved.min, area_halved.max],
                    'area_open': [area_open.min, area_open.max],
                    'area_words': area_words,
                    'filter_rows': filter_rows,
                    'counted': counted,
                    'count_popup': count_popup.seen(),
                    'results_rows': len(results.read_text().splitlines()) - 1
                    if results.exists()
                    else None,
                    'last_save_folder': str(session.last_save_folder),
                    'live_folder': session.setting('live_folder'),
                    'cancelled_idle': cancelled_idle,
                    'folders_asked': folders.asked,
                    'files_asked': files.asked,
                }
            )
        )
    from _lumascope.modules.scope_session import ScopeSession

    ScopeSession.set_ui_dispatcher(None)


if __name__ == '__main__':
    main()
