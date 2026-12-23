# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A post-processing build tells whoever asked what it made, once.

Before, a build answered with a dict whose failure half was untyped prose
(`status: False`), a build where some groups failed answered 'Success.', a
video's missing frames were told only by a popup, and the loader posted its
own notices whenever it guessed nobody was watching -- so the stitcher
plugin, which also returns its result, reported twice, and the GUI's
z-projection told one failure twice.

Now `load_folder` returns only a complete result and raises everything
else: a refusal when the folder cannot yield the output, a failure naming
what is missing (and carrying what was produced) otherwise. It posts
nothing. The one build nobody waits on, the post-run hyperstack, announces
itself and answers under the same operation key. The GUI's buttons go
through the GUI boundary, so a failure is told once per press.
"""

import concurrent.futures
from unittest.mock import MagicMock

import pandas as pd
import pytest

from _lumascope.modules import post_derivation
import _lumascope.modules.stack_builder as stack_builder
from _lumascope.modules.common_utils import PostFunction
from _lumascope.modules.exceptions import (
    CaptureError,
    HyperstackNotBuiltError,
    Notice,
    PostProcessingFailedError,
    PostProcessingFaultError,
    PostProcessingOperation,
    PostProcessingRefusedError,
)
from _lumascope.modules.notification_center import NotificationCenter, Severity, notifications
from _lumascope.modules.protocol_post_processor import ProtocolPostProcessor
from _lumascope.modules.protocol_post_processing_result import PostProcResult
from tests.installation_fixtures import shipped_grids
from _lumascope.modules.channel_record import release_colors
from _lumascope.modules import gui_request


class _Processor(ProtocolPostProcessor):
    """Drives the base class's load_folder with scripted group outcomes."""

    def __init__(self, outcomes, post_function=PostFunction.HYPERSTACK):
        super().__init__(post_function=post_function, has_turret=False)
        self._outcomes = list(outcomes)

    def _get_groups(self, df):
        return [(key, group) for key, group in df.groupby('GroupKey')]

    def _generate_filename(self, df, **kwargs):
        return df.iloc[0]['OutName']

    def _filter_ignored_types(self, df):
        return df

    def _derivation_step(self, group, **kwargs):
        # a stand-in by design: this build has no settings of its own.
        return post_derivation.Step(self._post_function, None)

    def _places(self, group):
        return None

    def _group_algorithm(self, path, df, **kwargs):
        return self._outcomes.pop(0)

    def _add_record(self, protocol_post_record, alg_metadata, root_path, **kwargs):
        pass


def _images_df(groups):
    rows = []
    for g in range(groups):
        for i in range(2):  # two frames per group, so each group is eligible
            row = {'Filepath': f'g{g}_f{i}.tiff', 'GroupKey': g, 'OutName': f'out{g}.tiff'}
            row.update(post_derivation.raw_columns())
            rows.append(row)
    return pd.DataFrame(rows)


def _drive(processor, tmp_path, monkeypatch, *, helper=None, groups=2):
    post_record = MagicMock()
    post_record.file_exists_in_records.return_value = False
    answer = helper or {
        'status': True,
        'images_df': _images_df(groups),
        'root_path': tmp_path,
        'protocol_post_record': post_record,
        'protocol': None,
    }
    monkeypatch.setattr(processor._post_processing_helper, 'load_folder', lambda **kw: answer)
    return processor.load_folder(
        path=tmp_path, tiling_grids=shipped_grids(), channel_colors=release_colors()
    )


def _ok(**metadata):
    return PostProcResult.ok(significant_bits=8, record_metadata=metadata or None)


# ---------------------------------------------------------------------------
# load_folder: complete, or it raises
# ---------------------------------------------------------------------------


def test_a_build_where_some_groups_failed_raises_with_what_it_made(
    tmp_path, monkeypatch, centre_posts
):
    processor = _Processor(
        [_ok(), PostProcResult.failed('bad tile'), PostProcResult.failed('bad plane')]
    )

    with pytest.raises(PostProcessingFailedError) as raised:
        _drive(processor, tmp_path, monkeypatch, groups=3)

    fault = raised.value
    assert fault.reason == 'post_processing_incomplete'
    assert fault.title == 'Post-Processing Incomplete'
    assert fault.produced_paths == (str(tmp_path / 'Hyperstack' / 'out0.tiff'),)
    assert [cause for _, cause in fault.errors] == ['bad tile', 'bad plane']
    assert '2 of 3 hyperstack group(s) failed: bad tile (' in str(fault)
    assert 'log' not in str(fault)
    assert centre_posts == []


def test_groups_lost_to_one_cause_say_it_once_with_their_count(tmp_path, monkeypatch):
    full = 'No space left on device'
    processor = _Processor([_ok(), *(PostProcResult.failed(full) for _ in range(4))])

    with pytest.raises(PostProcessingFailedError) as raised:
        _drive(processor, tmp_path, monkeypatch, groups=5)

    told = str(raised.value)
    assert '4 of 5 hyperstack group(s) failed: No space left on device (4: ' in told, told
    assert told.count(full) == 1, told


def test_a_build_where_every_group_failed_names_every_error(tmp_path, monkeypatch):
    processor = _Processor([PostProcResult.failed('one'), PostProcResult.failed('two')])

    with pytest.raises(PostProcessingFailedError) as raised:
        _drive(processor, tmp_path, monkeypatch)

    fault = raised.value
    assert fault.reason == 'post_processing_failed'
    assert fault.title == 'Post-Processing Failed'
    assert fault.produced_paths == ()
    assert len(fault.errors) == 2
    assert 'Nothing was saved.' in str(fault)


def test_a_video_short_of_frames_raises_with_the_video(tmp_path, monkeypatch, centre_posts):
    unreadable = 'it will not decode as an image'
    dropped = tuple((f'frame{n}.tiff', unreadable) for n in range(3))
    processor = _Processor([_ok(dropped_frames=dropped), _ok()], post_function=PostFunction.VIDEO)

    with pytest.raises(PostProcessingFailedError) as raised:
        _drive(processor, tmp_path, monkeypatch)

    fault = raised.value
    assert len(fault.produced_paths) == 2
    assert '3 frame(s) could not be added' in str(fault)
    # One cause, said once, with how many frames it cost.
    assert f'{unreadable} (3: frame0.tiff, frame1.tiff, frame2.tiff)' in str(fault)
    assert centre_posts == []


def test_a_complete_build_returns_and_posts_nothing(tmp_path, monkeypatch, centre_posts):
    result = _drive(_Processor([_ok(), _ok()]), tmp_path, monkeypatch)

    assert result['status'] is True
    assert len(result['artifact_paths']) == 2
    assert centre_posts == []


def test_a_folder_with_no_images_is_refused(tmp_path, monkeypatch, centre_posts):
    helper = {
        'status': True,
        'images_df': _images_df(0),
        'root_path': tmp_path,
        'protocol_post_record': MagicMock(),
        'protocol': None,
    }

    with pytest.raises(PostProcessingRefusedError) as raised:
        _drive(_Processor([]), tmp_path, monkeypatch, helper=helper)

    assert raised.value.reason == 'no_images'
    assert raised.value.title == 'No Images Found'
    assert centre_posts == []


def test_the_helpers_own_sentence_reaches_the_refusal(tmp_path, monkeypatch):
    helper = {'status': False, 'message': 'Protocol and/or Protocol Record not found in folder'}

    with pytest.raises(PostProcessingRefusedError) as raised:
        _drive(_Processor([]), tmp_path, monkeypatch, helper=helper)

    assert raised.value.reason == 'protocol_data_unreadable'
    assert str(raised.value) == 'Hyperstack: Protocol and/or Protocol Record not found in folder'


def test_a_z_projection_with_no_z_stack_says_where_one_lives():
    refusal = PostProcessingRefusedError(
        operation=PostProcessingOperation.Z_PROJECTION,
        reason='no_data',
        message='No ZProject was generated.',
    )

    assert refusal.title == 'Needed Data Not Found'
    assert 'Please pick a folder that contains a Z-stack run' in str(refusal)


def test_another_operation_short_of_data_leads_with_itself_and_gets_no_z_stack_advice():
    """The Z-stack advice is the z-projection's alone: a stitch short of data
    is titled by its reason, and its words name the stitch and nothing else."""
    refusal = PostProcessingRefusedError(
        operation=PostProcessingOperation.STITCH, reason='no_data', message='No images.'
    )

    assert (refusal.title, str(refusal)) == ('Needed Data Not Found', 'Stitch: No images.')


# ---------------------------------------------------------------------------
# The post-run hyperstack: the one build nobody waits on
# ---------------------------------------------------------------------------


def _hyperstack_build(monkeypatch, tmp_path, answer):
    # A notice is reported through the reporter too; it is kept apart from
    # the reports, so the reports are what went wrong.
    notices = []
    reports = []

    def _report(exception, **kw):
        if isinstance(exception, Notice):
            notices.append(('notice', exception.title, kw))
        else:
            reports.append((exception, kw))

    monkeypatch.setattr(notifications, 'report_outcome', _report)

    def _submit():
        # a stand-in by design: the build's answer is the case, not how it was made
        settled = concurrent.futures.Future()
        if isinstance(answer, BaseException):
            settled.set_exception(answer)
        else:
            settled.set_result(answer)
        return settled

    stack_builder.build_hyperstacks_for_run(_submit, lambda: None)
    return notices, reports


def test_the_post_run_build_announces_then_answers_under_one_key(
    tmp_path, monkeypatch, centre_posts
):
    answer = {
        'status': True,
        'message': 'Success.',
        'nothing_to_combine': False,
        'output_folder': str(tmp_path),
        'artifact_paths': [],
        'accounting_note': '',
    }

    notices, reports = _hyperstack_build(monkeypatch, tmp_path, answer)

    assert [(m, t) for m, t, _ in notices] == [
        ('notice', 'Saving Hyperstacks'),
        ('notice', 'Hyperstacks Saved'),
    ]
    assert {kw['operation_key'] for _, _, kw in notices} == {'post-processing:Hyperstack'}
    assert reports == []
    assert centre_posts == []


def test_the_post_run_builds_failure_replaces_its_announcement_in_its_own_words(
    tmp_path, monkeypatch, centre_posts
):
    fault = HyperstackNotBuiltError(
        'Plane 3 of well A1 could not be read.', 'unreadable_input_frame'
    )

    notices, reports = _hyperstack_build(monkeypatch, tmp_path, fault)

    assert [(m, t) for m, t, _ in notices] == [('notice', 'Saving Hyperstacks')]
    assert centre_posts == []
    ((reported, kw),) = reports
    assert reported is fault
    assert kw['solicited'] is False
    assert kw['operation_key'] == 'post-processing:Hyperstack'


def test_report_outcome_hands_a_faults_operation_key_to_the_popup():
    center = NotificationCenter()
    shown = []
    center.add_listener(shown.append, min_severity=Severity.WARNING)

    center.report_outcome(
        PostProcessingFaultError(
            operation=PostProcessingOperation.STITCH, missing='2 of 9 stitch group(s) failed.'
        ),
        solicited=False,
        category='Post-processing',
        operation_key='post-processing:Stitched',
    )

    ((notification,),) = [shown]
    assert notification.operation_key == 'post-processing:Stitched'
    assert notification.title == 'Post-Processing Failed'
    assert notification.detail.startswith('Stitch: 2 of 9 stitch group(s) failed.')


# ---------------------------------------------------------------------------
# The callers that wait
# ---------------------------------------------------------------------------


def test_a_gui_build_that_raises_is_told_once_as_the_persons_request(monkeypatch):
    import ui.post_processing as post_processing

    reports = []
    monkeypatch.setattr(
        notifications, 'report_outcome', lambda exception, **kw: reports.append((exception, kw))
    )

    def _run_inline(call, redraw, label, **kw):
        gui_request._reported(call, label)
        redraw()

    monkeypatch.setattr(post_processing, 'submit_reported', _run_inline)
    monkeypatch.setattr(post_processing._app_ctx, 'ctx', MagicMock())
    refusal = PostProcessingRefusedError(
        operation=PostProcessingOperation.STITCH, reason='no_data', message='Nothing.'
    )
    popup = MagicMock()
    shown = []

    def _build(progress):
        raise refusal

    post_processing._run_build(_build, popup, 'RUN_STITCHER', on_done=shown.append)

    assert reports == [(refusal, {'solicited': True, 'category': 'UI:RUN_STITCHER'})]
    assert shown == [None]
    popup.dismiss.assert_called_once_with()


def test_the_stitcher_plugin_answers_a_typed_failure_in_its_words_with_its_outputs(
    tmp_path,
):
    from _lumascope.modules.plugins.builtin import stitcher_plugin

    fault = PostProcessingFaultError(
        operation=PostProcessingOperation.STITCH,
        missing='1 of 2 stitch group(s) failed (A1: bad tile).',
        produced_paths=[str(tmp_path / 'B1.tiff')],
        output_folder=str(tmp_path),
    )

    post_processing = MagicMock()
    post_processing.stitch.side_effect = fault

    result = stitcher_plugin._stitcher_processor(post_processing, str(tmp_path), {}, '')

    assert result.success is False
    assert result.message == str(fault)
    assert result.outputs == (str(tmp_path / 'B1.tiff'),)


def test_a_composite_run_carries_the_builders_own_reason(tmp_path, monkeypatch):
    import _lumascope.modules.composite_generation as composite_generation
    from tests.test_composite_run_e2e import headless_settings, open_composite_session

    def _refuse(self, path, **kwargs):
        raise PostProcessingRefusedError(
            operation=PostProcessingOperation.COMPOSITE,
            reason='excluded_inputs',
            message='Only composites here.',
        )

    monkeypatch.setattr(composite_generation.CompositeGeneration, 'load_folder', _refuse)

    with (
        open_composite_session(headless_settings(tmp_path)) as (_session, runner),
        pytest.raises(CaptureError) as raised,
    ):
        runner.run_composite(parent_dir=str(tmp_path))

    assert raised.value.reason == 'merge_raised'
    assert raised.value.merge_failure == 'excluded_inputs'


# ---------------------------------------------------------------------------
# The manual recording's video: the same contract as a protocol folder
# ---------------------------------------------------------------------------


def _manual_video(monkeypatch, tmp_path, video_result):
    import _lumascope.modules.video_builder as video_builder

    builder = video_builder.VideoBuilder(has_turret=False)
    monkeypatch.setattr(
        video_builder.image_utils, 'find_tiff_files', lambda path: [tmp_path / 'frame.tiff']
    )
    monkeypatch.setattr(video_builder.recording_frames, 'is_manual_video_frame', lambda n: True)
    monkeypatch.setattr(video_builder.recording_frames, 'frame_number', lambda n: 0)
    monkeypatch.setattr(
        builder,
        '_read_recording_manifest',
        lambda path: {'channel_color': None, 'measured_fps': None},
    )
    monkeypatch.setattr(builder, '_create_video', lambda **kwargs: video_result)
    return builder._build_manual_recording_video(
        tmp_path, frame_rate_fps=10, channel_colors=release_colors()
    )


def test_a_manual_video_that_failed_to_encode_raises(tmp_path, monkeypatch):
    with pytest.raises(PostProcessingFailedError) as raised:
        _manual_video(monkeypatch, tmp_path, {'status': False, 'error': 'encoder died'})

    assert 'encoder died' in str(raised.value)
    assert raised.value.produced_paths == ()


def test_a_manual_video_short_of_frames_raises_with_the_video(tmp_path, monkeypatch):
    video = tmp_path / 'rec.mp4'

    with pytest.raises(PostProcessingFailedError) as raised:
        _manual_video(
            monkeypatch,
            tmp_path,
            {
                'status': True,
                'actual_output_file_loc': video,
                'metadata': {
                    'dropped_frames': (
                        ('frame1.tiff', 'No space left on device'),
                        ('frame2.tiff', 'No space left on device'),
                    )
                },
            },
        )

    assert raised.value.produced_paths == (str(video),)
    assert '2 frame(s) could not be added' in str(raised.value)
    assert 'No space left on device (2: frame1.tiff, frame2.tiff)' in str(raised.value)
