# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The GUI benchmark: the Kivy window, the Qt window and a headless session, measured alike.

``probe`` is what runs inside the measured process; ``run_target`` starts the
probe and then the host it measures; ``bench`` builds the installations,
alternates the runs and keeps their figures; ``aggregate`` turns a folder of
runs into the table ``RESULTS.md`` quotes. ``README.md`` holds the commands.
"""
