# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""No message the camera API composes names USB.

A Basler or IDS camera may be on GigE, and every camera, whatever its cable,
reaches the camera API's refusals. Its refused geometry write, its write
nobody answered and its write whose read failed once told the person to
check "the USB connection", which a GigE scope does not have. They now name
the camera's cable. A driver's own words may name its transport (the
Classic's USB driver, a Basler's USB-only transfer size); the API's are
every transport's, so this guard reads every sentence in the camera API's
module, by file and line.
"""

from tests import ast_seams

_CAMERA_API = 'src/_lumascope/modules/lumascope_api/camera.py'


def test_no_sentence_the_camera_api_composes_names_usb():
    tree = ast_seams.parse_module(_CAMERA_API)

    naming_usb = [
        f'{_CAMERA_API}:{line} ({text!r})'
        for line, _cls, text in ast_seams.sentences_a_person_reads(tree)
        if 'usb' in text.lower()
    ]

    assert not naming_usb, (
        "these camera API messages name USB, which a GigE camera does not have: name the camera's "
        'cable:\n  ' + '\n  '.join(naming_usb)
    )
