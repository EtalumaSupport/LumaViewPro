# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Drive the Post-processing panel over a simulated z-stack, in an installation of its own; print what it showed.

Run as ``python -m qt.tests.post_processing_drive <installation root> <screenshot.png>``
from the installation's folder (``test_post_processing_panel.py`` does). It
brings a simulated session up in this process, saves a five-slice z-stack on
brightfield, builds the panel on the offscreen platform, and presses its
buttons as a person would, answering each folder question: a cancelled
Create Video, Z-Project on the stack's folder, then Quick
Enhance of one slice through ``enhance``, and of another closed by Escape; then the Object Analysis panel's
threshold, a method saved and loaded back, and a count of the folder. Each build runs through the panel's
own path (its ``start_`` member, the request's reporting, the redraw).
It prints one JSON line of what the panel showed and what landed on disk.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(sys.argv[1])
SHOT = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(ROOT))

from qt.testing import Installation, isolated_session  # noqa: E402

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QFileDialog,
    QLabel,
    QPushButton,
    QToolBox,
)


class _HeldImages:
    """Stands in for the live view, which needs OpenGL: records each image the panel holds."""

    def __init__(self) -> None:
        self.held: list[tuple[tuple[int, ...], int, float]] = []

    def show_held(self, image, significant_bits, *, seconds, channel, label) -> None:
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


def _popup_shown(window, title: str) -> dict:
    """The open popup titled ``title``: its modality and its share of ``window``."""
    from PySide6.QtWidgets import QDialog

    # Not at the top: the window's modules import the API, read from the
    # installation only once its session has entered it.
    from qt import modality

    dialog = next(
        widget
        for widget in QApplication.allWidgets()
        if isinstance(widget, QDialog) and widget.windowTitle() == title and widget.isVisible()
    )
    return {
        'title': dialog.windowTitle(),
        'holds': modality.holds(dialog),
        'shown': dialog.isVisible(),
        'share': [
            round(dialog.width() / window.width(), 2),
            round(dialog.height() / window.height(), 2),
        ],
    }


def _dialog(title: str):
    """The popup titled ``title``, shown or not."""
    from PySide6.QtWidgets import QDialog

    return next(
        widget
        for widget in QApplication.allWidgets()
        if isinstance(widget, QDialog) and widget.windowTitle() == title
    )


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
    """Answers the open and save dialogs and records each question, in the order asked.

    Called in place of the native open dialog, which no drive can press; a
    save is typed into the window's own dialog, so what that dialog does to
    the name is seen.
    """

    def __init__(self) -> None:
        self.asked: list[list[str]] = []
        self.next: list[str] = []

    def type_into_save(self, page, typed: str) -> None:
        """Have the save dialog the next press on ``page`` opens be answered with ``typed``."""

        def answer() -> None:
            (dialog,) = [d for d in page.findChildren(QFileDialog) if d.isVisible()]
            self.asked.append(
                [dialog.windowTitle(), dialog.directory().path(), ';;'.join(dialog.nameFilters())]
            )
            dialog.selectFile(typed)
            dialog.accept()

        QTimer.singleShot(0, answer)

    def __call__(self, parent, title: str, start: str, kinds: str) -> tuple[str, str]:
        self.asked.append([title, start, kinds])
        return self.next.pop(0), kinds


def main() -> None:
    app = QApplication(['post_processing_drive', '-platform', 'offscreen'])

    folders = _FolderAnswers()
    # a stand-in by design: the native folder dialog, which no drive can press.
    QFileDialog.getExistingDirectory = folders
    files = _FileAnswers()
    # a stand-in by design: the native open dialog, which no drive can press.
    QFileDialog.getOpenFileName = files
    installation = Installation(ROOT)
    with isolated_session(installation) as session:
        from qt.dispatch import QtScheduler, install_ui_dispatcher
        from _lumascope.rest.served import ServedBeside
        from qt.panels import PanelContext
        from qt.objective_question import ObjectiveAsker
        from qt.tests.in_process import box_window
        from qt.panels.motion_stage_map import StageMap
        from qt.panels.post_processing import PostProcessingPanel

        question = session.objective_question
        if question is not None:
            session.confirm_objective(question.proposed, slot=question.turret_slot)
        session.set_setting('zstack.range_um', 20.0)
        session.set_setting('zstack.step_size_um', 5.0)
        session.set_setting('zstack.position', 'center')
        session.set_channel_settings('BF', illumination_ma=5)
        stacking = session.protocol_runner.start_zstack('BF')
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
            objective=ObjectiveAsker(session, box_window()),
            calibration_steps=None,
            stage_map=StageMap(session),
            open_channel_panel=lambda: None,
            protocol_editor=lambda: None,
            rest=ServedBeside(lambda session: session.shutdown()),
        )
        # The panel in its sidebar, in a window at the main window's least size:
        # Object Analysis opens at 85% of the window, as Kivy's popup.
        from PySide6.QtWidgets import QWidget

        window = QWidget()
        window.resize(1024, 600)
        panel = PostProcessingPanel(context)
        panel.setParent(window)
        panel.setGeometry(0, 0, 460, 600)
        # Its popups are held inside it, as the main window holds them.
        box_window(window)
        # As tall as its boxes, as the window's scrolled section holds it.
        panel.resize(460, max(600, panel.sizeHint().height()))
        app.processEvents()
        boxes = panel.boxes
        box_titles = [box.title() for box in boxes.values()]
        # Every tool open at start, and no accordion left to open one.
        every_box_shown = all(box.isVisibleTo(panel) for box in boxes.values())
        tool_boxes = len(panel.findChildren(QToolBox))
        # Each box follows the one above it, with no empty band between them.
        tops_and_bottoms = [
            (
                box.mapTo(panel, box.rect().topLeft()).y(),
                box.mapTo(panel, box.rect().bottomLeft()).y(),
            )
            for box in boxes.values()
        ]
        widest_gap_between_boxes = max(
            below[0] - above[1] for above, below in itertools.pairwise(tops_and_bottoms)
        )

        pages = {title: _controls(box) for title, box in boxes.items()}

        # A cancelled question starts nothing.
        folders.next.append('')
        _press(panel, 'Create Video...')
        from qt.tests.progress_popup_watch import PopupWatch, open_popup

        cancelled_idle = open_popup() is None and not session.post_processing.work()
        # Each build as a person reaches it: its button, its box already open.
        folders.next.append(str(run_dir))
        projection_popup = PopupWatch(lambda: _press(panel, 'Z-Project Folder...'))
        projected = _wait_for(app, projection_popup.sample, 120)
        projections = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob('*zproj*'))

        enhance_popup = PopupWatch(lambda: panel.enhance(slices[0]))
        # Kivy grays Quick Enhance while its build runs, and gives it back at the answer.
        enhance_page = boxes['Quick Enhance']
        enhance_grayed = not enhance_page.isEnabled()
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
        folders.next.append(str(ROOT / 'no_such_folder'))
        refused_popup = PopupWatch(lambda: _press(panel, 'Z-Project Folder...'))
        refused_cleared = _wait_for(app, refused_popup.sample, 30)

        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest

        # Escape, the popup's Close, takes it off the screen at once; the
        # build runs on to its end, and the panel still has its end (Quick
        # Enhance comes back). Its button is the build's Stop.
        panel.enhance(slices[1])
        cancelled_title = open_popup().windowTitle()
        cancelled_button = open_popup().findChild(QPushButton).text()
        QTest.keyClick(open_popup(), Qt.Key.Key_Escape)
        cancel_left = open_popup() is None
        cancelled_built = _wait_for(
            app,
            lambda: enhance_page.isEnabled() and any(run_dir.rglob(f'{slices[1].stem}_enhanced*')),
            120,
        )

        # Object Analysis, Post Processing's sixth section: a threshold set on
        # the slider, the method saved and loaded back, then the stack's
        # folder counted by it.
        _press(panel, 'Analyze')
        analysis_dialog = _popup_shown(window, 'Post Processing - Object Analysis')
        counting = panel.object_analysis
        analysis_rows = [row[:2] for row in _controls(counting._controls)]
        counting._threshold.setValue(35)
        counting._threshold.set_by_hand.emit()  # as a person lets go of it
        method_file = ROOT / 'method_35.json'
        files.type_into_save(counting, str(method_file.with_suffix('')))
        _press(counting, 'Save Method As...')
        _wait_for(app, method_file.exists, 30)
        counting._threshold.setValue(10)
        counting._threshold.set_by_hand.emit()  # as a person lets go of it
        files.next.append(str(method_file))
        _press(counting, 'Load Method')
        loaded = _wait_for(app, lambda: counting.method.threshold_pct == 35, 30)

        # A filter set by hand on its range slider, as Kivy's: sphericity's low
        # handle dragged to 0.3; the area's high handle dragged to its stop is no bound.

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
        count_popup = PopupWatch(lambda: _press(counting, 'Apply Method to Folder'))
        counted = _wait_for(app, count_popup.sample, 120)
        _wait_for(app, lambda: False, 0.3)
        counting.grab().save(str(SHOT.with_name(SHOT.stem + '_cell_count.png')))
        results = run_dir / 'results.csv'
        last_save_after_count = str(session.last_save_folder)

        # The preview: a slice loaded through Load Image is shown outlined by
        # the method, its size sliders sized on the image; Apply Method to
        # Preview counts it again by the method as it stands.
        from qt.commit_box import CommitBox
        from qt.fitted_image import qimage_of

        files.next.append(str(slices[0]))
        _press(counting, 'Load Image')

        def count_ended() -> bool:
            # Its button has its own words again once no image is being read or counted.
            return any(
                b.text() == 'Apply Method to Preview' and b.isEnabled()
                for b in counting.findChildren(QPushButton)
            )

        load_counted = _wait_for(app, count_ended, 60)
        loaded_preview = counting.preview.image
        preview_size = (
            None if loaded_preview is None else [loaded_preview.width(), loaded_preview.height()]
        )
        source = session.post_processing.read_cell_count_image(slices[0])
        image_scale = session.post_processing.cell_count_size_scale(
            counting.method, shape=source.pixels.shape, pixel_size_um=source.pixel_size_um
        )
        # The area's high handle dragged halfway bounds the area at the size the
        # image's scale puts there, not the size with no image; then back to no bound.
        half = area.maximum() // 2
        drag(area, area.maximum(), half)
        area_on_image = [
            counting.method.filters.area_um2.max,
            image_scale.area.size_at((0, half))[1],
            session.post_processing.cell_count_size_scale(counting.method).area.size_at((0, half))[
                1
            ],
        ]
        drag(area, half, area.maximum())
        expected_preview = session.post_processing.preview_cell_count(
            source, dataclasses.replace(counting.method, threshold_pct=5)
        ).image
        counting._threshold.setValue(5)
        counting._threshold.set_by_hand.emit()  # as a person lets go of it
        unchanged_by_threshold = counting.preview.image == loaded_preview
        _press(counting, 'Apply Method to Preview')
        apply_counted = _wait_for(app, count_ended, 60)
        reapplied = counting.preview.image == qimage_of(expected_preview)
        counting._threshold.setValue(35)
        counting._threshold.set_by_hand.emit()

        # The Pixel Ratio box: a typed number is the method's scale; words that
        # spell none are refused and the box shows the method's again; blank is
        # each image's own scale.
        scale_box = counting.findChildren(CommitBox)[0]

        def type_scale(text: str) -> None:
            scale_box.setFocus()
            scale_box.selectAll()
            QTest.keyClicks(scale_box, text)
            QTest.keyClick(scale_box, Qt.Key.Key_Return)

        type_scale('4')
        typed_scale = counting.method.pixels_per_um
        type_scale('four')
        refused_scale = [counting.method.pixels_per_um, scale_box.text()]
        scale_box.setFocus()
        scale_box.selectAll()
        QTest.keyClick(scale_box, Qt.Key.Key_Delete)
        QTest.keyClick(scale_box, Qt.Key.Key_Return)
        blank_scale = counting.method.pixels_per_um

        # Object Plotting, opened by Plot: the count's results loaded through
        # its button, an axis picked on each picker, a trendline, a title
        # typed and committed, then the graph saved as a PNG.
        _press(panel, 'Plot')
        plotting_dialog = _popup_shown(window, 'Post Processing - Object Plotting')
        plotting = panel.object_plotting
        plotting_rows = [row[:2] for row in _controls(plotting._controls)]
        empty_frame = plotting.view.image is not None
        files.next.append(str(results))
        _press(plotting, 'Load Object-Analysis Data')
        offered = session.post_processing.graph_options(results)
        offered_on_time = [
            kind.label
            for kind in session.post_processing.graph_options(results, x='time').trendlines
        ]

        def items(picker) -> list[str]:
            return [picker.itemText(index) for index in range(picker.count())]

        loaded_axes = [items(plotting._x_picker), items(plotting._y_picker)]
        # Power picked before any axis, then a time X, which takes no Power:
        # the pick is still shown, and the draw a Y asks for is refused.
        plotting._trendline_picker.activated.emit(items(plotting._trendline_picker).index('Power'))
        plotting._x_picker.activated.emit(offered.x_axes.index('time'))
        kept_on_time = [items(plotting._trendline_picker), plotting._trendline_picker.currentText()]
        plotting._y_picker.activated.emit(offered.y_axes.index('total_object_intensity'))
        refused_on_time = plotting._trendline_picker.currentText()
        # A z-stack's slices share one scan and differ in z: no curve fits
        # against scan, and a line fits against z.
        x_axis, y_axis = 'scan', 'total_object_intensity'
        plotting._x_picker.activated.emit(offered.x_axes.index(x_axis))
        plotting._y_picker.activated.emit(offered.y_axes.index(y_axis))
        picked = [
            plotting._x_picker.currentText(),
            plotting._x_label_box.text(),
            plotting._y_picker.currentText(),
            plotting._y_label_box.text(),
        ]
        trendlines = items(plotting._trendline_picker)
        offered_trendlines = [
            kind.label
            for kind in session.post_processing.graph_options(
                results, x=x_axis, y=y_axis
            ).trendlines
        ]
        plotting._trendline_picker.activated.emit(trendlines.index('Linear'))
        refused_trendline = plotting._trendline_picker.currentText()
        plotting._x_picker.activated.emit(offered.x_axes.index('z'))
        after_axis_change = plotting._trendline_picker.currentText()
        image_before = plotting.view.image
        trendlines_on_z = items(plotting._trendline_picker)
        plotting._trendline_picker.activated.emit(trendlines_on_z.index('Linear'))
        trendline_shown = plotting._trendline_picker.currentText()
        redrawn = plotting.view.image is not image_before
        plotting._title_box.setFocus()
        QTest.keyClicks(plotting._title_box, 'Counts')
        QTest.keyClick(plotting._title_box, Qt.Key.Key_Return)
        # Grayed while another client holds the scope, as Kivy's run lockout.
        client = session.take_control('a test client')
        locked = _wait_for(app, lambda: not plotting._controls.isEnabled(), 10)
        session.end_control(client.control_session_id)
        unlocked = _wait_for(app, plotting._controls.isEnabled, 10)
        graph_file = ROOT / 'graph.png'
        files.type_into_save(plotting, str(graph_file.with_suffix('')))
        _press(plotting, 'Save Graph as PNG')
        graph_saved = _wait_for(app, graph_file.exists, 30)
        _wait_for(app, lambda: False, 0.3)
        plotting.grab().save(str(SHOT.with_name(SHOT.stem + '_plotting.png')))

        # Each popup closes from its Close and from Escape, as a person
        # closes it, each press going through the hold; once both are gone
        # nothing holds the window.
        from qt import modality

        def close_by(title: str, way: str) -> list:
            dialog = _dialog(title)
            on_top = modality.held_by() is dialog
            if way == 'Close':
                close = next(b for b in dialog.findChildren(QPushButton) if b.text() == 'Close')
                QTest.mouseClick(close, Qt.MouseButton.LeftButton)
            else:
                QTest.keyClick(QApplication.focusWidget() or dialog, Qt.Key.Key_Escape)
            app.processEvents()
            return [title, way, on_top, dialog.isVisible()]

        closed = [
            close_by('Post Processing - Object Plotting', 'Close'),
            close_by('Post Processing - Object Analysis', 'Escape'),
        ]
        held_after_first = modality.held_by()
        _press(panel, 'Analyze')
        _press(panel, 'Plot')
        app.processEvents()
        closed += [
            close_by('Post Processing - Object Plotting', 'Escape'),
            close_by('Post Processing - Object Analysis', 'Close'),
        ]
        held_after_all = [held_after_first, modality.held_by()]
        panel.close_panel()
        scheduler.shutdown()
        print(
            json.dumps(
                {
                    'run_dir': str(run_dir),
                    'box_titles': box_titles,
                    'every_box_shown': every_box_shown,
                    'tool_boxes': tool_boxes,
                    'pages': pages,
                    'analysis_dialog': analysis_dialog,
                    'analysis_rows': analysis_rows,
                    'plotting_dialog': plotting_dialog,
                    'plotting_rows': plotting_rows,
                    'closed': closed,
                    'held_after_closes': [held is None for held in held_after_all],
                    'empty_frame': empty_frame,
                    'loaded_axes': loaded_axes,
                    'offered_axes': [list(offered.x_axes), list(offered.y_axes)],
                    'picked': picked,
                    'axes_chosen': [x_axis, y_axis],
                    'trendlines': trendlines,
                    'offered_trendlines': offered_trendlines,
                    'kept_on_time': kept_on_time,
                    'offered_trendlines_on_time': offered_on_time,
                    'refused_on_time': refused_on_time,
                    'plot_lock': [locked, unlocked],
                    'refused_trendline': refused_trendline,
                    'after_axis_change': after_axis_change,
                    'trendline_shown': trendline_shown,
                    'redrawn': redrawn,
                    'graph_saved': graph_saved,
                    'enhance_grayed': enhance_grayed,
                    'enhance_back': enhance_back,
                    'widest_gap_between_boxes': widest_gap_between_boxes,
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
                    'cancel': [cancelled_title, cancelled_button, cancel_left, cancelled_built],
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
                    'last_save_folder': last_save_after_count,
                    'preview_size': preview_size,
                    'area_on_image': area_on_image,
                    'unchanged_by_threshold': unchanged_by_threshold,
                    'preview_counts_ended': [load_counted, apply_counted],
                    'reapplied': reapplied,
                    'typed_scale': typed_scale,
                    'refused_scale': refused_scale,
                    'blank_scale': blank_scale,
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
