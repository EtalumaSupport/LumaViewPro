# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Free disk space is read in one place and judged by two.

Whether a run, a manual recording or a post-processing build may start
where it saves is ``common_utils.room_to_start``'s answer; whether a write
about to land while one runs still has room is ``common_utils.room_to_write``'s,
a recording's frames through ``DiskCheckInterval``. Both read free space
through ``common_utils.check_disk_space_ok``, the one reading. Each site that
read the free space and decided for itself had its own threshold, its own
answer to a probe that failed, its own reason and its own words, so a
recording was refused one way and a run another for the same fact.

This walk over every production module refuses a call of
``check_disk_space_ok`` or of ``disk_usage`` (psutil's or shutil's) outside
the owners named below, each with why it reads, and refuses an owner named
here that no longer reads, so the walk is seen finding what it allows.

A second walk lists every production call of a file writer with the judge
that answers for it: its own ``room_to_write``, its build's or its
recording's ``room_to_start``, or why none asks. An upload and a manual
still wrote with no judge, and took the last of a drive a run's writes
needed. It lists; it cannot prove the judge is asked before the write, and
a new writer fails it until it is listed here with one.
"""

from __future__ import annotations

import ast

from tests.ast_seams import MemberNames, Words, iter_package_modules, parse_module, walk_defs

_COMMON = 'src/_lumascope/modules/common_utils.py'
_PROBE = MemberNames(_COMMON, {'check_disk_space_ok'})
_LIBRARY_READ = Words({'disk_usage'})
_READS = _PROBE | _LIBRARY_READ

# (module, function) -> what it reads, and why it may.
_OWNERS = {
    (_COMMON, 'check_disk_space_ok'): ('disk_usage', 'the one reading'),
    (_COMMON, 'room_to_start'): ('check_disk_space_ok', 'the start judge'),
    (_COMMON, 'room_to_write'): ('check_disk_space_ok', 'the running judge'),
    ('src/_lumascope/modules/host_resources.py', '_free_space'): (
        'check_disk_space_ok',
        "the startup notice's reader; its line is the host reading's",
    ),
    (_COMMON, 'get_extra_disks_info'): ('disk_usage', 'the support line, judging nothing'),
    ('src/_lumascope/modules/config_helpers.py', '_disk_line'): (
        'disk_usage',
        'the metrics line, judging nothing',
    ),
    ('src/_lumascope/modules/tech_support_report.py', 'TechSupportReport._step_disk_speed'): (
        'disk_usage',
        "the support report's disk speed test, judging nothing",
    ),
}


def _calls_in(node):
    """The names called in *node*'s own body, its nested defs left to themselves."""
    names = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.Call):
            func = child.func
            name = getattr(func, 'attr', None) or getattr(func, 'id', None)
            if name in _READS:
                names.append((name, child.lineno))
        stack.extend(ast.iter_child_nodes(child))
    return names


def _modules():
    yield from iter_package_modules(('src/_lumascope', 'ui'))
    yield 'lumaviewpro.py', parse_module('lumaviewpro.py')


def test_free_space_is_read_only_by_its_owners():
    seen = set()
    strays = []
    for rel_path, tree in _modules():
        for name, line in _calls_in(tree):
            strays.append(f'{rel_path}:{line} calls {name} at module level')
        for qualname, node in walk_defs(tree.body):
            for name, line in _calls_in(node):
                owner = _OWNERS.get((rel_path, qualname))
                if owner is not None and owner[0] == name:
                    seen.add((rel_path, qualname))
                else:
                    strays.append(f'{rel_path}:{line} {qualname} calls {name}')

    assert strays == [], (
        'free disk space is read outside its owners; a start asks '
        'common_utils.room_to_start, a write common_utils.room_to_write:\n' + '\n'.join(strays)
    )
    gone = sorted(f'{path} {name}' for path, name in set(_OWNERS) - seen)
    assert gone == [], 'owners named here that no longer read free space:\n' + '\n'.join(gone)


# The calls that write a file's bytes: the image and video writers, the
# writer of a new file, a matplotlib figure's save and a bytes write.
_WRITERS = Words(
    {
        'write_tiff',
        'write_hyperstack_tiff',
        'save_image',
        'write_new_file',
        'VideoWriter',
        'savefig',
        'write_bytes',
        'imwrite',
    }
)
_OWN = 'its own room_to_write'
_BUILD = "its build's room_to_start (PostProcessingAPI, writes_beside)"

# (module, function, writer) -> the judge that answers for the write, or why none asks.
_JUDGED = {
    ('src/_lumascope/modules/image_save.py', 'save_image', 'write_tiff'): (
        'the writer itself; each caller is listed with its judge'
    ),
    ('src/_lumascope/modules/image_save.py', 'save_image', 'write_bytes'): (
        "the writer itself, a JPEG's bytes; each caller is listed with its judge"
    ),
    ('src/_lumascope/modules/image_save.py', 'write_recorded_frame', 'write_tiff'): (
        "the recording's room_to_write (DiskCheckInterval) before each frame"
    ),
    ('src/_lumascope/modules/manual_capture.py', 'ManualCaptureController._write', 'save_image'): (
        _OWN
    ),
    (
        'src/_lumascope/modules/scope_session.py',
        'ScopeSession.put_live_folder_file',
        'write_new_file',
    ): (_OWN),
    (
        'src/_lumascope/modules/protocol_image_writer.py',
        'ProtocolImageWriter.write_capture',
        'save_image',
    ): (_OWN),
    (
        'src/_lumascope/modules/protocol_recording.py',
        'ProtocolVideoStep.run_blocking',
        'VideoWriter',
    ): ("its own room_to_write, and the run's room_to_start"),
    (
        'src/_lumascope/modules/manual_recording.py',
        'ManualRecordingController.start._publish_and_listen',
        'VideoWriter',
    ): ("the recording's room_to_start, then its room_to_write before each frame"),
    ('src/_lumascope/modules/quick_enhance.py', 'QuickEnhancer.export_file', 'write_tiff'): _OWN,
    (
        'src/_lumascope/modules/composite_generation.py',
        'CompositeGeneration._create_composite_image',
        'write_tiff',
    ): (_BUILD),
    (
        'src/_lumascope/modules/stack_builder.py',
        'StackBuilder._create_stack',
        'write_hyperstack_tiff',
    ): (f"{_BUILD}; a recording's own stack, the reserve its recording_write_mb keeps"),
    ('src/_lumascope/modules/stitching_core.py', '_write_output', 'write_tiff'): _BUILD,
    (
        'src/_lumascope/modules/video_builder.py',
        'VideoBuilder._create_video',
        'VideoWriter',
    ): _BUILD,
    ('src/_lumascope/modules/zprojector.py', 'ZProjector._zproject', 'write_tiff'): _BUILD,
    ('src/_lumascope/modules/post_processing_api.py', '_save_graph', 'savefig'): (
        'none: a graph at a path the person chose, maybe on another drive, written whole or not at all'
    ),
    (
        'src/_lumascope/modules/autofocus_runner.py',
        'AutofocusRunner._save_autofocus_data',
        'savefig',
    ): (
        "none: a diagnostic plot beside the characterization's CSV, which alone decides its answer"
    ),
    (
        'src/_lumascope/modules/tech_support_report.py',
        'TechSupportReport._step_live_settings',
        'write_bytes',
    ): ("none: the support bundle's settings, in its own temporary folder"),
    ('src/_lumascope/drivers/firmware_updater.py', '_write_backup', 'write_bytes'): (
        "none: a board's files backed up before an update, never into the save location"
    ),
    ('src/_lumascope/modules/app_environment.py', '_transcode_utf16_to_utf8', 'write_bytes'): (
        'none: a settings file rewritten in place at its own size'
    ),
    ('qt/bench/bench.py', 'main', 'write_bytes'): (
        'none: the live settings put back as they were, at their own size'
    ),
}


def _writer_calls_in(node):
    """The writers called in *node*'s own body, its nested defs left to themselves."""
    names = []
    stack = list(ast.iter_child_nodes(node))
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.Call):
            func = child.func
            name = getattr(func, 'attr', None) or getattr(func, 'id', None)
            if name in _WRITERS:
                names.append((name, child.lineno))
        stack.extend(ast.iter_child_nodes(child))
    return names


def _production_modules():
    yield from _modules()
    for rel_path, tree in iter_package_modules(('qt',)):
        if not rel_path.startswith('qt/tests/'):
            yield rel_path, tree


def test_every_file_writer_names_the_judge_of_its_room():
    seen = set()
    unjudged = []
    for rel_path, tree in _production_modules():
        for name, line in _writer_calls_in(tree):
            unjudged.append(f'{rel_path}:{line} calls {name} at module level')
        for qualname, node in walk_defs(tree.body):
            for name, line in _writer_calls_in(node):
                if (rel_path, qualname, name) in _JUDGED:
                    seen.add((rel_path, qualname, name))
                else:
                    unjudged.append(f'{rel_path}:{line} {qualname} calls {name}')

    assert unjudged == [], (
        'a file writer with no judge of its room named here; a write into the save '
        'location asks common_utils.room_to_write, or its build or recording '
        'room_to_start, and is listed in _JUDGED:\n' + '\n'.join(unjudged)
    )
    gone = sorted(' '.join(entry) for entry in set(_JUDGED) - seen)
    assert gone == [], 'writers named here that no longer write:\n' + '\n'.join(gone)
