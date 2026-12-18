# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Ports a test hands mpremote by name, so its own code runs in the test.

mpremote opens its port itself, through pyserial's ``serial_for_url``, and
pyserial looks a URL's scheme up in the packages named in
``serial.protocol_handler_packages``. This package is one: ``mpy://<name>``
is a real MicroPython, the simulator's own runtime, with its files in a
folder of the test's (`protocol_mpy`), and ``scripted://<name>`` is a board
whose every answer the test sets (`protocol_scripted`), for what a real
runtime cannot be made to do: a firmware's answers on either side of the
session, and a port that fails.

``boards`` maps each URL's name to what stands behind it. The
``file_ports`` fixture (``tests/test_board_files.py``) registers the
package for a test and empties the table after it.
"""

PACKAGE = __name__

boards: dict[str, object] = {}
