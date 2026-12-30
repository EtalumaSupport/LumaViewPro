# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""The installed REST server, ``rest_server\\lumaviewpro_server.exe``: the REST API with no window.

What ``python -m lumascope.rest`` runs from source, for an installation,
which has no Python; ``_lumascope.rest.headless`` states its flags, output and
exit codes. The IDS camera libraries load first, as in the window's launcher:
their DLLs fail to initialize once the rest of the app's are in the process.
"""

import sys

from _lumascope.modules.app_environment import preload_camera_sdks

preload_camera_sdks()

from _lumascope.rest.headless import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main(program='lumaviewpro_server'))
