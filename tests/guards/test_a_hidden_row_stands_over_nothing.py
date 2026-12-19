# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A row the window hides at no height holds no child of a fixed height.

The kv hides a row by giving it no height, no opacity and ``disabled``. A
horizontal row lays its children from its bottom, so a child that keeps its
own height while the row has none stands over the rows above it, invisible.
It is disabled with its row, and a disabled Kivy widget takes a touch that
lands on it; it was added after the rows it covers, so it is offered the touch
first. The control beneath reads enabled and takes no click: the LS460, LS560
and LS620 Exposure slider under the hidden Focus buttons, and Assign Objective
under the hidden Z-stack before it.

A child sized by its row (no ``size_hint_y: None``) has no height when the
row has none. A row kept at its height while hidden, the tiling row's shape,
stands over nothing and is not walked.

pin-justified: kv is declarative source with no headless seam; the kv text is
the contract.
"""

import re
from pathlib import Path

KV = Path(__file__).resolve().parents[2] / 'ui' / 'lumaviewpro.kv'
_WIDGET = re.compile(r'^[A-Z]\w*:$')


def _indent(line: str) -> int:
    """Indentation width, as Kivy's parser reads it (a tab is 4)."""
    return len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())


def _widgets(lines: list[str]) -> list[tuple[int, str, dict[str, str], list[int]]]:
    """Every widget in the kv: its line, its class, its own properties, its children's lines."""
    found = []
    for at, line in enumerate(lines):
        text = line.strip()
        if not _WIDGET.match(text):
            continue
        base = _indent(line)
        props: dict[str, str] = {}
        children: list[int] = []
        for i in range(at + 1, len(lines)):
            inner = lines[i].strip()
            if not inner or inner.startswith('#'):
                continue
            if _indent(lines[i]) <= base:
                break
            if _indent(lines[i]) == base + 4:
                if _WIDGET.match(inner):
                    children.append(i)
                elif ':' in inner:
                    key, value = inner.split(':', 1)
                    props[key] = value.strip()
        found.append((at, text[:-1], props, children))
    return found


def _hides_at_no_height(widget: str, props: dict[str, str]) -> bool:
    """A horizontal box whose height goes to 0 and which is disabled while it is hidden."""
    horizontal = (
        widget == 'BoxLayout' and props.get('orientation', "'horizontal'") == "'horizontal'"
    )
    collapses = props.get('size_hint_y') == 'None' and re.search(
        r'\belse 0$', props.get('height', '')
    )
    disabled = props.get('disabled', '') in ('not self.visible', 'False if self.visible else True')
    return bool(horizontal and collapses and disabled)


def _keeps_its_height(props: dict[str, str]) -> bool:
    """A child that sets its own height, which does not go to 0 with the row's."""
    hint = props.get('size_hint_y') or props.get('size_hint', '').split(',')[-1].strip()
    if hint != 'None':
        return False
    height = props.get('height') or props.get('size', '')
    return not re.search(r'\belse 0$', height)


def offenders(kv_text: str) -> list[str]:
    """Each fixed-height child of a row hidden at no height, by line and class."""
    lines = kv_text.split('\n')
    widgets = {at: (widget, props) for at, widget, props, _ in _widgets(lines)}
    found = []
    for at, widget, props, children in _widgets(lines):
        if not _hides_at_no_height(widget, props):
            continue
        found += [
            f'kv:{child + 1} {widgets[child][0]} keeps its height in the row hidden at kv:{at + 1}'
            for child in children
            if _keeps_its_height(widgets[child][1])
        ]
    return found


def test_a_row_hidden_at_no_height_holds_no_child_of_a_fixed_height():
    text = KV.read_text(encoding='utf-8')
    # The walk finds the rows it judges: the Focus row and the LED row at least.
    hidden = [w for w in _widgets(text.split('\n')) if _hides_at_no_height(w[1], w[2])]
    assert len(hidden) >= 10, len(hidden)
    found = offenders(text)
    assert not found, '\n'.join(found)
