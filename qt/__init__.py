# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The experimental PySide6 GUI for LumaViewPro.

A client of the Session like every other host: it brings the scope up
through ``ScopeSession.create`` and the startup motion, shows what the API
answers, and sends what a person asks for back to the API. Nothing here
imports Kivy or anything under ``ui/``; nothing here decides what the
instrument may do. ``qt/README.md`` holds the panel contract.
"""

import os

# PySide6 builds each Qt type's Python class on its first use (lazy loading),
# and in 6.12.1 that build can crash the process: Shiboken's incarnateType
# segfaults erasing from its own type table, reached through a Python event
# filter on the application while a widget is constructed, which every
# application-wide filter here makes possible on any event. Off, every class is
# built when its module is imported, and that code never runs. Read once, at
# PySide6's first import, so it is set here, which the window's launcher,
# every module below and every Qt check imports first.
os.environ['PYSIDE6_OPTION_LAZY'] = '0'
