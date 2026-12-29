# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every file question of the window goes through ``qt.file_dialogs``, and a script answers it there with no picker opened.

No window and no application: a picker that opened would need both.
"""

import ast

import pytest

from _lumascope.modules import gui_logger
from qt import file_dialogs
from tests.ast_seams import iter_package_modules


@pytest.fixture
def script():
    placed = file_dialogs.ScriptedAnswers()
    file_dialogs.answer_by(placed)
    yield placed
    file_dialogs.answer_by(None)


@pytest.fixture
def recorded(monkeypatch):
    records: list[tuple[str, object]] = []
    monkeypatch.setattr(gui_logger, 'select', lambda name, value: records.append((name, value)))
    return records


def test_only_the_one_picker_names_qts_file_dialog():
    """A question asked beside it would open the system's picker in the middle of a script."""
    naming = {
        path
        for path, tree in iter_package_modules(['qt'])
        if not path.startswith('qt/tests/')
        for node in ast.walk(tree)
        if (isinstance(node, ast.alias) and node.name == 'QFileDialog')
        or (isinstance(node, ast.Attribute) and node.attr == 'QFileDialog')
    }
    assert naming == {'qt/file_dialogs.py'}


def test_a_scripts_answer_is_the_choice_and_is_recorded_as_a_persons(script, recorded):
    answers = []
    script.answer_next('/data/run')
    answers.append(file_dialogs.choose_folder(None, 'Folder', '/data', context='a_folder'))
    script.answer_next('/data/a.tsv')
    answers.append(file_dialogs.choose_file(None, 'Open', '/data', '(*.tsv)', context='a_file'))
    script.answer_next('/data/b.tsv')
    answers.append(
        file_dialogs.choose_save_file(
            None, 'Save', '/data', '(*.tsv)', context='a_save', suffix='tsv'
        )
    )

    assert answers == ['/data/run', '/data/a.tsv', '/data/b.tsv']
    assert recorded == [
        ('FOLDER_CHOOSE', 'context=a_folder path=/data/run'),
        ('FILE_CHOOSE', 'context=a_file path=/data/a.tsv'),
        ('FILE_SAVE', 'context=a_save path=/data/b.tsv'),
    ]
    assert not script.waiting
    assert script.unanswered == []


def test_a_scripts_cancel_is_a_cancel_and_not_a_missing_answer(script, recorded):
    script.answer_next(None)

    assert file_dialogs.choose_folder(None, 'Folder', '/data', context='a_folder') is None
    assert recorded == [('FOLDER_CHOOSE', 'context=a_folder canceled')]
    assert script.unanswered == []


def test_a_picker_the_script_gave_no_answer_is_canceled_and_named(script, recorded):
    assert file_dialogs.choose_file(None, 'Open', '/data', '(*.tsv)', context='a_file') is None
    assert recorded == [('FILE_CHOOSE', 'context=a_file canceled')]
    assert script.unanswered == ['a_file']


def test_an_answer_no_picker_took_still_waits_and_a_second_is_refused(script):
    script.answer_next('/data/a.tsv')

    with pytest.raises(RuntimeError, match='already waiting'):
        script.answer_next('/data/b.tsv')
    assert script.waiting
    assert file_dialogs.choose_file(None, 'Open', '/', '(*)', context='a_file') == '/data/a.tsv'
