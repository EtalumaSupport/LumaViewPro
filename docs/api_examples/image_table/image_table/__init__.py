"""A post-processor a person runs, for LumaViewPro: a table of a folder's images.

Writes a row per image LumaViewPro saved in the folder: its file, channel,
exposure, gain and time, read from the record each file carries.
"""

from __future__ import annotations

import csv
from typing import Any

from lumascope import (
    Check,
    Choice,
    NumberField,
    PluginSpec,
    PostProcessor,
    ProcessorInputs,
    ProcessorResult,
    read_file_record,
)

__version__ = '0.1.0'


spec = PluginSpec(
    name='image_table',
    version=__version__,
    requires_lvp_version='>=4.1.0',
    description="Lists a folder's images in a table.",
)

_COLUMNS = ('channel', 'exposure_ms', 'gain_db', 'timestamp_iso')


def _process(inputs: ProcessorInputs) -> ProcessorResult:
    """The run: a row per image, saying how far it has got and ending early when stopped."""
    found = inputs.input_folder.glob('**/*' if inputs.values['subfolders'] else '*')
    images = sorted(path for path in found if path.suffix.lower() in ('.tif', '.tiff'))
    tabs = inputs.values['separator'] == 'tab'
    table = inputs.output_folder / ('images.tsv' if tabs else 'images.csv')
    listed = 0
    with table.open('w', newline='', encoding='utf-8') as fh:
        rows = csv.writer(fh, delimiter='\t' if tabs else ',')
        rows.writerow(('file', *_COLUMNS))
        for done, image in enumerate(images):
            if inputs.is_stopping:
                break
            inputs.progress(100 * done / len(images), image.name)
            record = read_file_record(image)
            # An image another program saved carries no record.
            if record is None or record.get('exposure_ms', 0) < inputs.values['min_exposure_ms']:
                continue
            name = image.relative_to(inputs.input_folder).as_posix()
            rows.writerow((name, *(record.get(column, '') for column in _COLUMNS)))
            listed += 1
    return ProcessorResult(
        success=True,
        outputs=(str(table),),
        message=f'Listed {listed} of {len(images)} image(s).',
    )


PROCESSOR = PostProcessor(
    'Image Table',
    _process,
    (
        NumberField('min_exposure_ms', 'Shortest exposure (ms)', default=0.0),
        Choice('separator', 'Separator', ('comma', 'tab'), 'comma'),
        Check('subfolders', 'Include subfolders'),
    ),
)

#: The plugin API level that brought the post-processor names this plugin uses.
PLUGIN_API_LEVEL_NEEDED = 404


def register(ctx: Any) -> None:
    """Called once at app startup. Registers the post-processor."""
    ctx.plugins.post_processing.register(spec, PROCESSOR)
