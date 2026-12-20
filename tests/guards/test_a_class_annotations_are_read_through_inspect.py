# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A class's annotations are read through ``inspect.get_annotations``, never out of its namespace.

From Python 3.14 a class's annotations are made when first asked for
(PEP 649) and are no longer stored in its namespace, so
``vars(cls).get('__annotations__', {})`` reads nothing for a class whose
module lacks ``from __future__ import annotations``, and nothing for a
``NamedTuple`` or ``TypedDict`` with it. That read made the REST server
fail to import on 3.14: every record's fields read as undeclared. A
field's annotation is read by ``wire_encoding.field_annotation``; a
class's own, by ``inspect.get_annotations``. Both answer the same on every
supported Python. A function's ``__annotations__`` attribute, which 3.14
keeps, is not this read.
"""

import ast

import pytest

from tests.ast_seams import parse_module, tracked_files


def _is_annotations_key(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == '__annotations__'


def _is_namespace(node: ast.AST) -> bool:
    """``vars(x)`` or ``x.__dict__``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'vars':
        return True
    return isinstance(node, ast.Attribute) and node.attr == '__dict__'


def namespace_reads(tree: ast.Module) -> list[int]:
    """The lines reading ``__annotations__`` out of a namespace, by key or by ``.get``."""
    by_key = (
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and _is_namespace(node.value)
        and _is_annotations_key(node.slice)
    )
    by_get = (
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'get'
        and _is_namespace(node.func.value)
        and node.args
        and _is_annotations_key(node.args[0])
    )
    return sorted([*by_key, *by_get])


@pytest.mark.slow
def test_no_module_reads_a_class_annotations_out_of_its_namespace():
    offenders = [
        f'{path}:{line}' for path in tracked_files() for line in namespace_reads(parse_module(path))
    ]
    assert not offenders, (
        'These read __annotations__ out of a namespace, which is empty for most classes '
        'from Python 3.14; read a field through wire_encoding.field_annotation, or a '
        'class through inspect.get_annotations:\n  ' + '\n  '.join(offenders)
    )


def test_each_form_of_the_read_is_caught_and_the_function_attribute_is_not():
    planted = ast.parse(
        "vars(cls).get('__annotations__', {})\n"
        "vars(cls)['__annotations__']\n"
        "cls.__dict__.get('__annotations__')\n"
        "cls.__dict__['__annotations__']\n"
        'inspect.get_annotations(cls)\n'
        'function.__annotations__\n'
        "vars(cls).get('__doc__')\n"
    )
    assert namespace_reads(planted) == [1, 2, 3, 4]
