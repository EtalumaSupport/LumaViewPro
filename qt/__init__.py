# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The experimental PySide6 GUI for LumaViewPro.

A client of the Session like every other host: it brings the scope up
through ``ScopeSession.create`` and the startup motion, shows what the API
answers, and sends what a person asks for back to the API. Nothing here
imports Kivy or anything under ``ui/``; nothing here decides what the
instrument may do. ``qt/README.md`` holds the panel contract.
"""
