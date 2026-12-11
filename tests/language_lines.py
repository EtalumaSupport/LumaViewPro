# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The 5.0 language's lines with their checks, as a board writes them and a
host sends them: the one place a test's literal line is given its check, so
no test spells one by hand."""

from _lumascope.drivers.board_link import check_of


def checked(text: str) -> str:
    """``text`` with its check last. A request's, one beginning with the
    start character, covers the bytes after it; a reply line's, every
    byte."""
    return f'{text}*{check_of(text.removeprefix(">").encode()).decode()}'
