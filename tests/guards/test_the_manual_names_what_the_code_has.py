"""Structural guard: the user manual names only what the code has.

The manual (``docs/manual/``) marks every name a reader types or clicks:
a control ``[Image Mode]{.guilabel}``, a channel drawer
``[488 nm Excitation]{.channel}``, a setting
``[auto_gain.max_gain_db]{.setting}``. Each mark is checked
against the code that owns the name, so a control renamed or removed in the
code fails here instead of outliving it in the manual, as "Enable Full Pixel
Depth", "Apply to Steps" and ``max_duration_seconds`` did in the three
manuals this one replaced. When this goes red the MANUAL is what gets
corrected: it follows the code, never the reverse.

Also held: the model table in chapter 1 states what ``data/scopes.json``
says each model has; the link to the integration guide names a file in the
tree; every image is used and none is a full-resolution original; no
cross-reference starts a line the way Pandoc starts an example list; and the
manual is left out of the source archive (``export-ignore``), so its images
do not weigh down GitHub's "Download ZIP".

A default or a range the prose quotes is marked too, naming its setting:
``[90]{.default setting="jpg_quality"}``,
``[1 to 100]{.range setting="jpg_quality"}``. A default is checked against
the shipped template, a range against the setting's rule in ``_RANGES``.
A line the startup resources notice is told past is marked with what it
measures: ``[4 GB]{.limit of="memory"}``; it is checked by asking the
notice's judge at the line and just past it.

A control is looked for in both windows, the Qt one and the Kivy one. A
control only the Kivy window shows is a page to correct before that window
goes; ``_KIVY_ALONE`` lists them, and a Qt label that stops matching the
manual fails there now.

Not checked: a label the UI builds by f-string (other than the drawers', and
a Qt label built from a literal the loop around it names),
a control whose behaviour changes under the same name, a slider's span (a
widget's range is display), a limit the hardware declares, and a quoted
value that is no number or switch ("Max", a percentage of a fraction).
Those belong to the manual's claims audit and to the read of the trunk's
behaviour changes at each manual session's start.
"""

import ast
import dataclasses
import fnmatch
import itertools
import json
import pathlib
import re
import urllib.parse

from PIL import Image

from _lumascope.modules import host_resources
from _lumascope.modules.channel_record import channel_title, load_scope_models
from _lumascope.modules.exceptions import SettingRefusedError
from _lumascope.modules.settings_paths import _RANGES
from tests.ast_seams import REPO_ROOT, Words, gui_modules, tracked_files

MANUAL = 'docs/manual'

# The longest edge a manual image may have: a whole-window shot at 2x on a
# Mac is 2992 px wide, and a camera original (about 4032 px) must not land.
MAX_IMAGE_EDGE_PX = 3000

_MARK = re.compile(r'\[([^\[\]]+)\]\{\.(guilabel|channel|setting)\}')


def _files(folder, pattern):
    """The tracked files in ``folder`` matching ``pattern``, as paths."""
    return [REPO_ROOT / rel for rel in tracked_files([folder], pattern)]


def _pages():
    return _files(MANUAL, '*.qmd')


def _marks(kind):
    """Every (page, text) the manual marks with ``kind``, whitespace folded."""
    return [
        (page.name, ' '.join(text.split()))
        for page in _pages()
        for text, mark in _MARK.findall(page.read_text(encoding='utf-8'))
        if mark == kind
    ]


def _literal_texts(node):
    """The whole labels an expression can set: a string literal, or each
    literal branch of a conditional (``'Frames' if ... else 'mp4'``,
    ``objective_id or 'Assign Objective'``)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _literal_texts(node.body) + _literal_texts(node.orelse)
    if isinstance(node, ast.BoolOp):
        return [text for value in node.values for text in _literal_texts(value)]
    return []


# What the Qt window's own functions, classes and variables call the words a control shows.
_WORDS_NAMES = Words({'text', 'words', 'title', 'label', 'idle_text', 'running_text'})
# Qt's own calls that take a control's words, always as their first argument.
_QT_TAKES_WORDS = Words(
    {
        'QLabel',
        'QPushButton',
        'QCheckBox',
        'QRadioButton',
        'QGroupBox',
        'QAction',
        'setText',
        'setWindowTitle',
        'addAction',
        'addButton',
        'addItem',
        'addMenu',
        'addRow',
    }
)


def _words_positions(tree):
    """{function or class: the positions of its arguments that are a control's words}.

    A class's are its ``__init__``'s, or a dataclass's fields in their order.
    """
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            init = next(
                (d for d in node.body if isinstance(d, ast.FunctionDef) and d.name == '__init__'),
                None,
            )
            names = (
                [arg.arg for arg in init.args.args[1:]]
                if init is not None
                else [
                    field.target.id
                    for field in node.body
                    if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                ]
            )
        elif isinstance(node, ast.FunctionDef):
            names = [arg.arg for arg in node.args.args if arg.arg != 'self']
        else:
            continue
        positions = {place for place, name in enumerate(names) if name in _WORDS_NAMES}
        if positions:
            found.setdefault(node.name, set()).update(positions)
    return found


def _rows(node, named):
    """The elements a loop over ``node`` goes through, where they are written out."""
    if isinstance(node, ast.Name):
        return [row for table in named.get(node.id, []) for row in _rows(table, named)]
    if isinstance(node, (ast.Tuple, ast.List)):
        return node.elts
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == 'enumerate':
            return [
                ast.Tuple([ast.Constant(place), row])
                for place, row in enumerate(_rows(node.args[0], named))
            ]
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'items':
            return [
                ast.Tuple([key, value])
                for table in _tables(node.func.value, named)
                for key, value in zip(table.keys, table.values, strict=True)
            ]
    return []


def _tables(node, named):
    """The dict displays ``node`` names."""
    if not isinstance(node, ast.Name):
        return []
    return [table for table in named.get(node.id, []) if isinstance(table, ast.Dict)]


def _bound(target, row):
    """(name, what it is) for each name a loop's ``target`` takes from ``row``."""
    if isinstance(target, ast.Name):
        yield target.id, row
    elif isinstance(target, ast.Tuple) and isinstance(row, ast.Tuple):
        for part, value in zip(target.elts, row.elts, strict=False):
            yield from _bound(part, value)


def _words_of(node, named):
    """The words an expression of the Qt window can show: a literal, each branch
    of a conditional, a name's literal, an f-string over names' literals, and
    every entry of a table a call reads (``_STITCH_WORDS.get(mode)``)."""
    if isinstance(node, ast.IfExp):
        return _words_of(node.body, named) + _words_of(node.orelse, named)
    if isinstance(node, ast.BoolOp):
        return [text for value in node.values for text in _words_of(value, named)]
    if isinstance(node, ast.Name):
        return [text for value in named.get(node.id, []) for text in _words_of(value, {})]
    if isinstance(node, ast.JoinedStr):
        parts = [
            _words_of(part.value if isinstance(part, ast.FormattedValue) else part, named)
            for part in node.values
        ]
        return [''.join(built) for built in itertools.product(*parts)]
    if isinstance(node, ast.Call):
        read = [*node.args, getattr(node.func, 'value', None)]
        return [
            text
            for name in read
            for table in _tables(name, named)
            for value in table.values
            for text in _words_of(value, {})
        ]
    return _literal_texts(node)


def _qt_module_labels(tree, positions):
    """Every word a module of the Qt window hands a control.

    Handed as a call's argument (Qt's own calls, ``_QT_TAKES_WORDS``; the
    window's own functions and classes, ``positions``), or put in a variable
    or an attribute of one of ``_WORDS_NAMES``. A tooltip is not one, nor a
    record's name, but where the code calls it a ``label``, as a run's.
    """
    labels = set()
    local = _words_positions(tree)

    def read_call(node, named, bases):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
        called = [name]
        if (
            name == '__init__'
            and isinstance(func.value, ast.Call)
            and getattr(func.value.func, 'id', None) == 'super'
        ):
            called = bases
        for name in called:
            places = {0} if name in _QT_TAKES_WORDS else local.get(name) or positions.get(name, ())
            for place in places:
                if place < len(node.args):
                    labels.update(_words_of(node.args[place], named))
        for keyword in node.keywords:
            if keyword.arg in _WORDS_NAMES:
                labels.update(_words_of(keyword.value, named))

    def walk(node, named, bases):
        if isinstance(node, ast.ClassDef):
            bases = [base.id for base in node.bases if isinstance(base, ast.Name)]
        elif isinstance(node, ast.Call):
            read_call(node, named, bases)
        elif isinstance(node, ast.Assign):
            names = {
                getattr(target, 'attr', getattr(target, 'id', None)) for target in node.targets
            }
            if names & _WORDS_NAMES:
                labels.update(_words_of(node.value, named))
        elif isinstance(node, ast.For):
            taken = {}
            for row in _rows(node.iter, named):
                for name, value in _bound(node.target, row):
                    taken.setdefault(name, []).append(value)
            named = {**named, **taken}
        for child in ast.iter_child_nodes(node):
            walk(child, named, bases)

    constants = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            constants.update({t.id: [node.value] for t in targets if isinstance(t, ast.Name)})
    walk(tree, constants, [])
    return labels


def _qt_labels():
    """Every label the Qt window's code gives a control, whitespace folded.

    The image modes' labels name the camera's depth; the ones read are those
    of a camera that states none, as the manual writes them.
    """
    from qt.panels.settings_controls import image_mode_labels

    trees = [
        tree
        for path, tree in gui_modules()
        if path.startswith('qt/') or path == 'lumaviewpro_qt.py'
    ]
    positions = {}
    for tree in trees:
        for name, places in _words_positions(tree).items():
            positions.setdefault(name, set()).update(places)
    labels = set(image_mode_labels(None).values())
    for tree in trees:
        labels |= _qt_module_labels(tree, positions)
    return {' '.join(label.split()) for label in labels}


def _kivy_labels():
    """Every literal ``text`` or ``title`` the Kivy window sets, ``\\n`` read as a
    space, the image modes' labels and every setting picker's choices. Kv rules are read from the ``.kv``
    files and from the kv strings a module hands ``Builder.load_string``
    (Advanced Settings is one)."""
    from ui.microscope_settings import IMAGE_MODE_LABELS
    from ui.setting_controls import ALL as SETTING_CONTROLS
    from ui.setting_controls import Picker

    labels = set()
    kv_line = re.compile(r'^\s*(?:text|title)\s*:\s*(\'[^\']*\'|"[^"]*")\s*$')

    def read_kv(source):
        for line in source.splitlines():
            m = kv_line.match(line)
            if m:
                labels.add(ast.literal_eval(m.group(1)))

    for kv in _files('ui', '**/*.kv'):
        read_kv(kv.read_text(encoding='utf-8'))
    for py in _files('ui', '**/*.py'):
        for node in ast.walk(ast.parse(py.read_text(encoding='utf-8'))):
            loads_kv = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'load_string'
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            )
            if loads_kv:
                read_kv(node.args[0].value)
            sets_a_label = (isinstance(node, ast.keyword) and node.arg in ('text', 'title')) or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(t, ast.Attribute) and t.attr in ('text', 'title')
                    for t in node.targets
                )
            )
            if sets_a_label:
                labels.update(_literal_texts(node.value))
    labels.update(IMAGE_MODE_LABELS.values())
    for row in SETTING_CONTROLS:
        if isinstance(row, Picker):
            labels.update(row.label(choice) for choice in row.choices)
    return {' '.join(label.split()) for label in labels}


def _resolves_in(tree, dotted):
    node = tree
    for part in dotted.split('.'):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def test_every_marked_setting_is_one_lvp_stores():
    """A ``{.setting}`` is a full dotted path the shipped settings hold, or
    one the settings' range table names (its ``*`` standing for any layer)."""
    shipped = json.loads((REPO_ROOT / 'data' / 'settings.json').read_text(encoding='utf-8'))
    unknown = [
        (page, path)
        for page, path in _marks('setting')
        if not _resolves_in(shipped, path)
        and not any(fnmatch.fnmatchcase(path, key) for key in _RANGES)
    ]
    assert not unknown, f'settings the manual names that LVP does not have: {unknown}'


_NUMBER_MARK = re.compile(r'\[([^\[\]]+)\]\{\.(default|range) setting="([^"]+)"\}')
_NUMBER = re.compile(r'-?\d+(?:\.\d+)?')


def _number_marks(kind):
    """Every (page, text, settings) the manual marks ``{.<kind> setting="..."}``.

    A ``{.default}`` or ``{.range}`` written any other way (no ``setting``, a
    second attribute) is not a mark this guard can read, so it fails here
    rather than going unchecked.
    """
    marks, unread = [], []
    for page in _pages():
        source = page.read_text(encoding='utf-8')
        found = _NUMBER_MARK.findall(source)
        marks += [(page.name, text, paths.split()) for text, mark, paths in found if mark == kind]
        if len(re.findall(r'\{\.(?:default|range)\b', source)) != len(found):
            unread.append(page.name)
    assert not unread, (
        f'pages with a {{.default}} or {{.range}} mark this guard cannot read: {unread}'
    )
    assert marks, f'the manual marks no {kind}: the check below would pass on nothing'
    return marks


def _shipped(path):
    node = json.loads((REPO_ROOT / 'data' / 'settings.json').read_text(encoding='utf-8'))
    for part in path.split('.'):
        node = node[part]
    return node


def test_every_marked_default_is_the_shipped_one():
    """A ``{.default setting="a b"}`` states what the shipped template holds
    for each setting named: "on" or "off" for a switch, else its numbers,
    one for every setting or one each, in order (``1900 x 1900`` for the
    frame's width and height)."""
    wrong = []
    for page, text, paths in _number_marks('default'):
        shipped = [_shipped(path) for path in paths]
        if text in ('on', 'off'):
            stated = [text == 'on'] * len(paths)
            agrees = all(
                isinstance(s, bool) and s == t for s, t in zip(shipped, stated, strict=True)
            )
        else:
            numbers = [float(n) for n in _NUMBER.findall(text)]
            stated = numbers * len(paths) if len(numbers) == 1 else numbers
            agrees = len(stated) == len(paths) and all(
                not isinstance(s, bool) and isinstance(s, (int, float)) and float(s) == t
                for s, t in zip(shipped, stated, strict=True)
            )
        if not agrees:
            wrong.append((page, text, dict(zip(paths, shipped, strict=True))))
    assert not wrong, f'defaults the manual states that the shipped settings do not hold: {wrong}'


def _refusal(rule, path, value):
    """The reason ``rule`` refuses ``value`` for, or None when it takes it."""
    try:
        rule(path, value)
    except SettingRefusedError as refused:
        return refused.reason
    return None


def test_every_marked_range_is_the_one_lvp_refuses_outside():
    """A ``{.range setting="..."}`` reading "<low> to <high>" is the range
    the setting's rule in ``_RANGES`` holds: both ends are taken, and one
    whole unit beyond either end is refused as ``out_of_range``."""
    wrong = []
    for page, text, paths in _number_marks('range'):
        low, high = (int(n) if float(n).is_integer() else float(n) for n in _NUMBER.findall(text))
        for path in paths:
            rule = next(rule for key, rule in _RANGES.items() if fnmatch.fnmatchcase(path, key))
            answers = {
                value: _refusal(rule, path, value) for value in (low, high, low - 1, high + 1)
            }
            expected = {low: None, high: None, low - 1: 'out_of_range', high + 1: 'out_of_range'}
            if answers != expected:
                wrong.append((page, text, path, answers))
    assert not wrong, f'ranges the manual states that the settings rules do not hold: {wrong}'


_LIMIT_MARK = re.compile(r'\[([^\[\]]+)\]\{\.limit of="([^"]+)"\}')
_GB = 2**30

# A PC with room to spare: the notice's judge finds nothing past a line.
_ROOMY = host_resources.HostReading(
    ram_available_bytes=16 * _GB,
    live_folder=pathlib.Path('/data'),
    disk_free_bytes=500 * _GB,
    cpu_pct=20.0,
    programs=(),
    unread_processes=0,
    window_s=10.0,
    drawing_gpu=None,
    gpus=None,
)


def _busy(pct):
    return (host_resources.ProgramCpu(name='other.exe', pid=1, cpu_pct=pct),)


# What each limit measures: the stated figure as a reading, a reading just
# past it, and whether the judge's notice counts that reading past its line.
_LIMITS = {
    'memory': (
        lambda gb: {'ram_available_bytes': int(gb * _GB)},
        lambda gb: {'ram_available_bytes': int(gb * _GB) - 1},
        lambda notice: notice.ram_low,
    ),
    'save_drive': (
        lambda gb: {'disk_free_bytes': int(gb * _GB)},
        lambda gb: {'disk_free_bytes': int(gb * _GB) - 1},
        lambda notice: notice.disk_low,
    ),
    'program_cpu': (
        lambda pct: {'programs': _busy(pct)},
        lambda pct: {'programs': _busy(pct + 0.1)},
        lambda notice: bool(notice.busy),
    ),
}


def _past(changed, counted):
    """Whether the judge counts ``_ROOMY`` with ``changed`` past the line ``counted`` reads."""
    notice = host_resources.judge(dataclasses.replace(_ROOMY, **changed))
    return notice is not None and counted(notice)


def test_every_marked_limit_is_the_line_the_resources_notice_is_told_past():
    """A ``{.limit of="..."}`` states the line "This PC May Slow LumaViewPro"
    is told past: memory or the save drive's free space under the stated GB,
    another program over the stated share of the CPU. At the figure the
    notice is not told for it; just past it, it is."""
    pages = {page.name: page.read_text(encoding='utf-8') for page in _pages()}
    marks = [
        (name, text, of) for name, src in pages.items() for text, of in _LIMIT_MARK.findall(src)
    ]
    unread = [
        name
        for name, src in pages.items()
        if len(re.findall(r'\{\.limit\b', src)) != len(_LIMIT_MARK.findall(src))
    ]
    assert not unread, f'pages with a {{.limit}} mark this guard cannot read: {unread}'
    assert {of for _, _, of in marks} == set(_LIMITS), (
        f'the manual marks limits {sorted({of for _, _, of in marks})}, '
        f'the guard checks {sorted(_LIMITS)}'
    )
    wrong = []
    for page, text, of in marks:
        (figure,) = (float(n) for n in _NUMBER.findall(text))
        at, past, counted = _LIMITS[of]
        if _past(at(figure), counted) or not _past(past(figure), counted):
            wrong.append((page, text, of))
    assert not wrong, f'limits the manual states that the resources notice does not use: {wrong}'


def test_every_marked_control_is_a_label_a_window_shows():
    """A ``{.guilabel}`` is a label of the Qt window or of the Kivy one: words
    its code gives a control, a conditional's literal branches included, or a
    value of a label table."""
    labels = _qt_labels() | _kivy_labels()
    unknown = [(page, text) for page, text in _marks('guilabel') if text not in labels]
    assert not unknown, f'controls the manual names that no window shows: {unknown}'


# The controls the manual names as the Kivy window words them, which the Qt
# window does not show under those words. Each is wrong in the manual once the
# Kivy window goes; an entry leaves when its pages say what the Qt window shows.
_KIVY_ALONE = Words(
    {
        'Acceleration Max (%)',
        'Enable Crosshairs',
        'Enable Scale Bar',
        'Field of View',
        'Frame Size',
        'Generate Support Report',
        'High Conversion Gain',
        'Image Mode',
        'JPG Quality',
        'Line Noise Reduction',
        'Live Image Contrast Stretching',
        'Live Image Format',
        'Lumascope Model',
        'Restore Focus and Objective After Home',
        'Sequenced Image Format',
        'Show Tooltips',
        'Tiling Overlap',
        'Video Recording Format',
        'Video Time Limit (s)',
        'Video Timestamp Overlay',
    }
)


def test_the_qt_window_shows_every_other_control_the_manual_marks():
    """A control renamed or removed in the Qt window fails here, though the
    Kivy window still shows it."""
    labels = _qt_labels()
    missing = {(page, text) for page, text in _marks('guilabel') if text not in labels}
    unlisted = sorted((page, text) for page, text in missing if text not in _KIVY_ALONE)
    assert not unlisted, f'controls the manual names that the Qt window does not show: {unlisted}'
    listed = sorted(_KIVY_ALONE - {text for _page, text in missing})
    assert not listed, f'the Qt window shows these, or no page marks them; drop them: {listed}'


def test_the_qt_label_reader_sees_each_form():
    """Guards the test above against a control it cannot read, and against a
    tooltip or a record's name read as one."""
    tree = ast.parse(
        '_IDLE = "a name"\n'
        '_WORDS = {1: "a table read", 2: "its other entry"}\n'
        'class Stop(QPushButton):\n'
        '    title = "a class attribute"\n'
        '    def __init__(self):\n'
        '        super().__init__("the base class")\n'
        '@dataclass\n'
        'class Row:\n'
        '    path: str\n'
        '    words: str\n'
        '    tip: str\n'
        'def _button(text, tip, name): ...\n'
        'QCheckBox("a check box")\n'
        'form.addRow("a form row", field)\n'
        'menu.addAction("an action")\n'
        'Row("a.path", "a field", "a row tip")\n'
        '_button("a helper", "a tip", "A_RECORD")\n'
        'button.setText(_IDLE if idle else "a branch")\n'
        'QLabel(_WORDS.get(mode))\n'
        'for place, (axis, tip) in enumerate((("X", "x tip"), ("Y", "y tip"))):\n'
        '    QLabel(f"Set {axis}")\n'
        'button.setToolTip("a set tip")\n'
        'gui_logger.button("A_PRESS")\n'
    )
    assert _qt_module_labels(tree, {}) == {
        'a name',
        'a table read',
        'its other entry',
        'a class attribute',
        'the base class',
        'a check box',
        'a form row',
        'an action',
        'a field',
        'a helper',
        'a branch',
        'Set X',
        'Set Y',
    }


def test_every_marked_channel_is_a_drawer_lvp_titles():
    """A ``{.channel}`` is the drawer title of a layer some model has."""
    titles = {
        channel_title(record) for model in load_scope_models().values() for record in model.channels
    }
    unknown = [(page, text) for page, text in _marks('channel') if text not in titles]
    assert not unknown, f'channel drawers the manual names that no model has: {unknown}'


def _model_table():
    """Chapter 1's model table as {model: (focus, xy, turret, channels)}.

    A row whose every cell is empty is the gap that sets one group of
    models apart from the next, and states no model.
    """
    lines = (REPO_ROOT / MANUAL / 'index.qmd').read_text(encoding='utf-8').splitlines()
    caption = next(i for i, line in enumerate(lines) if '{#tbl-models' in line)
    end = caption
    while not lines[end - 1].startswith('|'):
        end -= 1
    start = end
    while lines[start - 1].startswith('|'):
        start -= 1
    header, _rule, *rows = (
        [cell.strip() for cell in line.strip().strip('|').split('|')] for line in lines[start:end]
    )
    assert header == ['Model', 'Focus motor', 'XY stage', 'Turret', 'Channels'], header
    return {
        model: (focus, xy, turret, channels)
        for model, focus, xy, turret, channels in rows
        if any((model, focus, xy, turret, channels))
    }


def test_the_model_table_states_what_each_model_has():
    """Every model ``data/scopes.json`` lists is a row, and each row's focus
    motor, XY stage, turret and channels are the model's."""
    yes_no = {True: 'yes', False: 'no'}
    expected = {
        name: (
            yes_no[model.has_focus],
            yes_no[model.has_xy_stage],
            yes_no[model.has_turret],
            ', '.join(record.label for record in model.channels),
        )
        for name, model in load_scope_models().items()
    }
    table = _model_table()
    wrong = {
        name: {'manual': table.get(name), 'scopes.json': expected.get(name)}
        for name in expected.keys() | table.keys()
        if table.get(name) != expected.get(name)
    }
    assert not wrong, f'model table rows that differ from data/scopes.json: {wrong}'


def test_the_integration_guide_link_names_the_guide():
    """The manual points integrators at ``docs/api-guide.md`` by its
    GitHub URL (a relative link is dead in the PDF), and that file exists."""
    urls = [
        url
        for page in _pages()
        for url in re.findall(
            r'https://github\.com/EtalumaSupport/LumaViewPro/blob/[^)\s]+',
            page.read_text(encoding='utf-8'),
        )
    ]
    paths = [urllib.parse.urlsplit(url).path.split('/', 5)[5] for url in urls]
    assert 'docs/api-guide.md' in paths, f'no link to the integration guide; links: {urls}'
    missing = [path for path in paths if not (REPO_ROOT / path).is_file()]
    assert not missing, f'linked files not in the tree: {missing}'


def test_no_cross_reference_starts_a_line_as_an_example_list_marker():
    """A line that starts with ``(@label)`` and then a space or its end is
    Pandoc's example-list marker: inside a list item it opens an example
    list, and every ``(@label)`` in the book then prints as that example's
    number, "(1)", instead of a link to the section. A cross-reference that
    starts a line is followed by its punctuation, or the line is wrapped
    before it."""
    marker = re.compile(r'^\s*\(@[\w:-]+\)(\s|$)')
    offenders = [
        f'{page.name}:{number}: {line.strip()}'
        for page in _pages()
        for number, line in enumerate(page.read_text(encoding='utf-8').splitlines(), 1)
        if marker.match(line)
    ]
    assert not offenders, 'a line starts with an example-list marker:\n' + '\n'.join(offenders)


def test_every_image_is_used_and_print_sized():
    """Every file in ``images/`` is referenced by a page or the style, and
    none has an edge longer than a 2x window shot."""
    referers = ''.join(
        path.read_text(encoding='utf-8')
        for path in [*_pages(), *_files(f'{MANUAL}/style', '*.typ')]
    )
    unused = sorted(
        image.name
        for image in _files(f'{MANUAL}/images', '*')
        if f'images/{image.name}' not in referers
    )
    assert not unused, f'images nothing in the manual uses: {unused}'
    oversize = {}
    for image in _files(f'{MANUAL}/images', '*'):
        with Image.open(image) as picture:
            if max(picture.size) > MAX_IMAGE_EDGE_PX:
                oversize[image.name] = picture.size
    assert not oversize, f'images over {MAX_IMAGE_EDGE_PX} px on an edge (an original?): {oversize}'


def test_the_manual_is_left_out_of_source_archives():
    """``.gitattributes`` marks the manual's folder ``export-ignore``."""
    lines = (REPO_ROOT / '.gitattributes').read_text(encoding='utf-8').splitlines()
    assert 'docs/manual export-ignore' in (line.strip() for line in lines)
