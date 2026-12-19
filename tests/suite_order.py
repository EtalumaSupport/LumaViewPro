"""The order the suite hands its tests out in: the long work first.

xdist hands collected tests to its workers in collection order, so long
work collected late runs alone while every other worker sits idle. The
suite already says which tests are long (the ``slow`` mark: 5 s or more),
and a file carrying an ``xdist_group`` mark runs whole on one worker, one
chain of work however short its tests; so every file holding either is
collected before every file holding neither. Each file stays whole and in
its own order, so a module fixture an ungrouped file's slow and fast tests
share is still built once per worker that draws the file.

Registered by ``tests/conftest.py``; a plugin of its own so a ``pytester``
run can load it alone.
"""

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    long_files = {
        item.path
        for item in items
        if item.get_closest_marker('slow') or item.get_closest_marker('xdist_group')
    }
    items.sort(key=lambda item: item.path not in long_files)
