"""The order the suite hands its tests out in: the long files first.

xdist hands collected tests to its workers in collection order, so a long
test collected late runs alone while every other worker sits idle. The
suite already says which tests are long (the ``slow`` mark: 5 s or more),
so every file holding one is collected before every file holding none.
Each file stays whole and in its own order, so a module fixture its slow
and fast tests share is still built once per worker that draws the file.

Registered by ``tests/conftest.py``; a plugin of its own so a ``pytester``
run can load it alone.
"""

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    slow_files = {item.path for item in items if item.get_closest_marker('slow')}
    items.sort(key=lambda item: item.path not in slow_files)
