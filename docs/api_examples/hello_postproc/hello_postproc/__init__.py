"""Hello-world post-processor for LumaViewPro.

Registers a processor that lists the TIFFs in input_dir and writes a
summary.txt into output_dir. Demonstrates the plugin contract; not a
useful processor on its own.
"""

from __future__ import annotations

import os
from typing import Any

from lumascope import PluginSpec, ProcessorResult


__version__ = '0.1.0'


spec = PluginSpec(
    name='hello_postproc',
    version=__version__,
    requires_lvp_version='>=4.0.0',
    description='Lists TIFFs in a capture folder and writes a summary.',
    capabilities=('scope.imaging',),
    auto_run_on_protocol_complete=True,
    author='Your Name',
    url='https://example.com/hello_postproc',
)


def _process(input_dir: str, manifest: dict, output_dir: str) -> ProcessorResult:
    """Processor callable. Signature is fixed by the post_processing namespace.

    Args:
        input_dir: Absolute path to the capture folder being processed.
        manifest: Capture manifest dict. After a run it is
            {'protocol_name', 'run_dir', 'trigger_source'}; treat other
            keys as opaque.
        output_dir: Absolute path the plugin writes outputs into: after a
            run, <run folder>/<plugin name>. The host creates this
            directory before invoking the processor.

    Returns:
        ProcessorResult naming the produced files plus a one-line
        user-facing message.
    """
    tiffs = []
    for entry in sorted(os.listdir(input_dir)):
        if entry.lower().endswith(('.tif', '.tiff')):
            tiffs.append(entry)

    summary_path = os.path.join(output_dir, 'summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as fh:
        fh.write(f'hello_postproc v{__version__}\n')
        fh.write(f'input_dir: {input_dir}\n')
        fh.write(f'tiff_count: {len(tiffs)}\n')
        for name in tiffs:
            fh.write(f'  - {name}\n')

    return ProcessorResult(
        success=True,
        outputs=(summary_path,),
        message=f'Tagged {len(tiffs)} TIFF(s).',
    )


#: The lowest plugin API level carrying everything this plugin calls.
PLUGIN_API_LEVEL_NEEDED = 207


def register(ctx: Any) -> None:
    """Called once at app startup. Attach the processor to the registry."""
    # A LumaViewPro older than plugin levels has no plugin_api_level: 0.
    level = getattr(ctx, 'plugin_api_level', 0)
    if level < PLUGIN_API_LEVEL_NEEDED:
        raise RuntimeError(
            f'hello_postproc needs plugin API level {PLUGIN_API_LEVEL_NEEDED}; '
            f'this LumaViewPro has {level}'
        )
    ctx.plugins.post_processing.register(spec, _process)


def unregister(ctx: Any) -> None:
    """Optional. Called at app shutdown in reverse load order.

    Nothing to tear down for this plugin. Implementations that opened
    files, started threads, or added listeners of their own (a run-state
    listener, a frame listener added through scope.imaging) must release
    them here so a clean re-load works; a frame listener registered
    through ctx.plugins.live_processing the host removes first.
    """
    return None
