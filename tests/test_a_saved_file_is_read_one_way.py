# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A saved file's record is read the same way whatever container holds it.

``image_utils.read_file_record`` is the one reader: a shaped, ImageJ or OME
still, and every recorded frame LVP has shipped, read into the same record
keys. Every case writes through the writer the release used and reads back
from disk. It is published as ``lumascope.read_file_record``, so a caller
reads back what a capture saved without parsing the file.
"""

from __future__ import annotations

import datetime
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
import tifffile as tf

import lumascope
from _lumascope.modules import image_utils
from _lumascope.modules.common_utils import max_decimal_precision
from _lumascope.modules.exceptions import InputFramesUnusableError
from _lumascope.modules.channel_record import GRAY, release_colors
from _lumascope.modules.scope_session import ScopeSession
from _lumascope.modules.stack_builder import StackBuilder
from tests.scope_fakes import home_sim_scope
from tests.settings_fixtures import complete_settings
from tests.ome_schema import q, valid_description
from tests.stock_channels import LED1

_A_TIME = datetime.datetime(2026, 10, 28, 12, 0, 0, 250000)


def _a_record(**overrides) -> dict:
    """A still's record with its Plane facts set; override any key by name."""
    return {
        'pixel_size_um': 0.65,
        'channel': LED1,
        'channel_display': 'Blue',
        'excitation_nm': 470.0,
        'filterset': 'FS-STOCK',
        'datetime': _A_TIME,
        'objective': {'id': '20x Oly', 'magnification': 20, 'working_distance_mm': 8.1},
        'plate_pos_mm': {'x': 12.5, 'y': 30.25},
        'z_um': 4321.0,
        'exposure_ms': 50.0,
        'gain_db': 3.0,
        'illumination_ma': 120.0,
        'frames_summed': 2,
        'binning': 1,
        'timestamp_iso': _A_TIME.isoformat(timespec='microseconds'),
        'timestamp_source': 'host_wallclock',
        'instrument': {'manufacturer': 'Etaluma', 'model': 'LS850', 'camera_model': 'cam'},
        'labware': {'id': '96 well microplate', 'rows': 8, 'columns': 12, 'well_label': 'A1'},
        **overrides,
    }


def _write(path, record, *, dtype=np.uint16, ome=False) -> pathlib.Path:
    image_utils.write_tiff(
        data=np.zeros((8, 8), dtype=dtype),
        file_loc=path,
        metadata=record,
        ome=ome,
        color=GRAY,
        significant_bits=8 if dtype == np.uint8 else 12,
        save_encoding='8bit' if dtype == np.uint8 else 'right_aligned',
        white_bits=None,
    )
    return path


def test_one_frame_in_every_container_reads_back_as_one_record(tmp_path):
    """The same frame saved as a shaped, an ImageJ and an OME TIFF reads back
    as one record: its scale, time, objective, channel, Plane facts,
    instrument, plate and well."""
    record = _a_record()
    shaped = image_utils.read_file_record(_write(tmp_path / 's.tiff', record, dtype=np.uint8))
    imagej = image_utils.read_file_record(_write(tmp_path / 'ij.tiff', record))
    ome = image_utils.read_file_record(_write(tmp_path / 'o.ome.tiff', record, ome=True))

    assert shaped == imagej == ome
    times = {
        name: image_utils.load_pixels_with_timestamp(path)[3]
        for name, path in (('imagej', tmp_path / 'ij.tiff'), ('ome', tmp_path / 'o.ome.tiff'))
    }
    assert times == {'imagej': _A_TIME, 'ome': _A_TIME}


def test_a_frames_time_reads_back_with_its_offset_from_every_container(tmp_path):
    """The file's time is its record's, with the UTC offset the TIFF DateTime
    tag has no field for: 01:10 standard time, in the hour a fall-back
    repeats, reads back as that instant and not the daylight pass."""
    when = datetime.datetime(
        2026, 11, 1, 1, 10, 0, 250000, tzinfo=datetime.timezone(datetime.timedelta(hours=-8))
    )
    record = _a_record(datetime=when, timestamp_iso=when.isoformat(timespec='microseconds'))
    for name, path in (
        ('shaped', _write(tmp_path / 's.tiff', record, dtype=np.uint8)),
        ('imagej', _write(tmp_path / 'ij.tiff', record)),
        ('ome', _write(tmp_path / 'o.ome.tiff', record, ome=True)),
    ):
        stated = image_utils.read_file_record(path)['datetime']
        assert (stated, stated.utcoffset()) == (when, when.utcoffset()), name


def test_a_file_whose_record_states_no_time_reads_its_tags_time_as_written(tmp_path):
    """A file written before the record carried its time states it only in
    the DateTime tag, with no offset, and reads back with none: no offset is
    guessed for it."""
    path = tmp_path / 'older.tiff'
    tf.imwrite(
        str(path),
        np.zeros((8, 8), dtype=np.uint8),
        metadata={'Channel': {'Name': [LED1]}, 'Plane': {}},
        datetime='2026:09:29 12:00:00',
    )

    stated = image_utils.read_file_record(path)['datetime']

    assert (stated, stated.utcoffset()) == (datetime.datetime(2026, 9, 29, 12, 0, 0), None)


def test_a_derived_files_time_states_its_offset():
    """A post-processing output's time is its build's, host local with its offset."""
    metadata = image_utils.build_postproc_output_metadata(
        [_a_record()], LED1, significant_bits=8, adds_frames=False
    )
    assert metadata['datetime'].utcoffset() is not None


def test_an_ome_still_with_no_position_or_exposure_states_its_scale_and_objective(tmp_path):
    """With no schema Plane attribute to write, tifffile writes no Plane
    element; the file still states its scale, channel and objective."""
    record = _a_record()
    for key in ('plate_pos_mm', 'z_um', 'exposure_ms'):
        del record[key]
    path = _write(tmp_path / 'o.ome.tiff', record, ome=True)

    read = image_utils.read_file_record(path)

    assert read is not None
    assert (read['pixel_size_um'], read['channel'], read['objective']['id']) == (
        0.65,
        LED1,
        '20x Oly',
    )


def _plane_times(tmp_path, times) -> list[float]:
    """The DeltaT each plane of a hyperstack states, built from one OME still
    per time in ``times``, each recording that time as its frame's."""
    rows = []
    for t, when in enumerate(times):
        name = f'frame_t{t}.ome.tiff'
        _write(
            tmp_path / name,
            _a_record(datetime=when, timestamp_iso=when.isoformat(timespec='microseconds')),
            dtype=np.uint8,
            ome=True,
        )
        rows.append(
            {
                'Filepath': name,
                'channel': LED1,
                'Scan Count': t,
                'Z-Slice': 0,
                'X': 12.5,
                'Y': 30.25,
                'Z': 4321.0,
            }
        )

    result = StackBuilder._create_stack(
        path=tmp_path,
        df=pd.DataFrame(rows),
        output_file_loc=pathlib.Path('out.ome.tiff'),
        save_encoding='8bit',
        channel_colors=release_colors(),
    )
    assert result['status'], result.get('error')

    with tf.TiffFile(str(tmp_path / 'out.ome.tiff')) as tif:
        xml = tif.ome_metadata
    return [float(v) for v in re.findall(r'DeltaT="([^"]+)"', xml)]


def test_a_hyperstack_built_from_ome_stills_states_its_plane_times(tmp_path):
    """Each plane's DeltaT is its frame's time from the earliest; an OME
    still's time is read as an ImageJ still's is."""
    times = [_A_TIME + datetime.timedelta(seconds=5 * t) for t in range(2)]
    assert _plane_times(tmp_path, times) == [0.0, 5.0]


_PDT = datetime.timezone(datetime.timedelta(hours=-7))
_PST = datetime.timezone(datetime.timedelta(hours=-8))


def test_plane_times_that_state_their_offsets_are_measured_between_instants(tmp_path):
    """Frames taken in the two passes through the hour a fall-back repeats
    (01:50 daylight time, then 01:10 standard time) are twenty minutes
    apart, which is what the planes state, not the wall times' difference."""
    times = [
        datetime.datetime(2026, 11, 1, 1, 50, tzinfo=_PDT),
        datetime.datetime(2026, 11, 1, 1, 10, tzinfo=_PST),
    ]
    assert _plane_times(tmp_path, times) == [0.0, 1200.0]


def test_plane_times_mixing_a_stated_offset_with_none_state_no_time(tmp_path):
    """A frame whose time states no offset cannot be measured against one
    that does without guessing its zone, so the stack states no plane time,
    as it does for a frame that states no time."""
    times = [
        _A_TIME,
        (_A_TIME + datetime.timedelta(seconds=5)).replace(tzinfo=_PDT),
    ]
    assert _plane_times(tmp_path, times) == []


def test_a_hyperstack_built_from_ome_stills_states_what_a_derived_file_does(tmp_path):
    """A hyperstack built on demand from a folder of OME stills names their
    instrument in the schema, and reads back the facts a derived file states
    of its frames (their instrument, plate, well, objective and, on one
    channel, the layer's settings), never a capture's own fact, from a
    schema-valid file with no private sidecar tag."""
    rows = []
    for z in range(2):
        name = f'frame_z{z}.ome.tiff'
        _write(tmp_path / name, _a_record(z_um=100.0 * z), ome=True)
        rows.append(
            {
                'Filepath': name,
                'channel': LED1,
                'Scan Count': 0,
                'Z-Slice': z,
                'X': 12.5,
                'Y': 30.25,
                'Z': 100.0 * z,
            }
        )
    StackBuilder._create_stack(
        path=tmp_path,
        df=pd.DataFrame(rows),
        output_file_loc=pathlib.Path('out.ome.tiff'),
        save_encoding='right_aligned',
        channel_colors=release_colors(),
    )
    out = tmp_path / 'out.ome.tiff'

    root = valid_description(out)
    record = image_utils.read_file_record(out)

    assert root.find(f'{q("Instrument")}/{q("Microscope")}').get('Model') == 'LS850'
    stated = _a_record()
    shared = ('instrument', 'labware', 'objective', 'filterset', 'binning')
    on_its_channel = ('exposure_ms', 'gain_db', 'excitation_nm', 'channel_display')
    assert {key: record.get(key) for key in shared + on_its_channel} == {
        key: image_utils.read_file_record(tmp_path / 'frame_z0.ome.tiff')[key]
        for key in shared + on_its_channel
    }
    assert record['instrument'] == stated['instrument']
    captured = [
        key for key in record if image_utils.FILE_FACTS[key].kind is image_utils.FactKind.CAPTURE
    ]
    assert captured == []
    with tf.TiffFile(str(out)) as tif:
        assert 51838 not in tif.pages[0].tags


def _hyperstack(path, record, *, channels, z_positions, positions=True):
    """A hyperstack of ``record``'s frame, one plane per Z per channel, its
    planes standing at ``z_positions`` (no Plane at all with no
    ``positions``)."""
    planes = len(channels) * len(z_positions)
    z_per_plane = [z for z in z_positions for _ in channels]
    unknown = [None] * planes
    image_utils.write_hyperstack_tiff(
        iter([np.zeros((8, 8), dtype=np.uint16)] * planes),
        path,
        (1, len(z_positions), len(channels), 8, 8),
        np.uint16,
        image_utils.build_hyperstack_output_metadata(
            [record],
            channel_names=channels,
            channel_colors=[GRAY] * len(channels),
            plane_positions={
                'PositionX': [12.5] * planes if positions else unknown,
                'PositionY': [30.25] * planes if positions else unknown,
                'PositionZ': z_per_plane if positions else unknown,
                'DeltaT': None,
            },
            significant_bits=12,
            pixel_size_um=0.65,
        ),
        {'photometric': 'minisblack'},
        white_bits=None,
    )
    return path


def test_a_hyperstacks_record_states_only_what_all_its_planes_agree_on(tmp_path):
    """A hyperstack's record states a Plane fact only when every Plane states
    it alike, and its channel only when it has one: a stack whose planes
    stand at different Z states no Z, never its first plane's; a stack of two
    channels names neither; a stack with no Plane element reads its own
    facts alone, the position its frames agree on among them, carried in its
    annotation since no Plane holds it. Each file is valid OME."""
    record = _a_record()
    paths = {
        'two Z': _hyperstack(
            tmp_path / 'z.ome.tiff', record, channels=[LED1], z_positions=[1500.0, 1510.0]
        ),
        'two channels': _hyperstack(
            tmp_path / 'c.ome.tiff', record, channels=[LED1, 'BF'], z_positions=[1500.0]
        ),
        'no Plane': _hyperstack(
            tmp_path / 'p.ome.tiff', record, channels=[LED1], z_positions=[1500.0], positions=False
        ),
    }
    roots = {case: valid_description(path) for case, path in paths.items()}
    read = {case: image_utils.read_file_record(path) for case, path in paths.items()}

    assert 'z_um' not in read['two Z']
    assert read['two Z']['plate_pos_mm'] == {'x': 12.5, 'y': 30.25}
    assert read['two Z']['channel'] == LED1
    assert 'channel' not in read['two channels']
    assert 'exposure_ms' not in read['two channels']
    assert read['two channels']['z_um'] == 1500.0
    assert roots['no Plane'].find(f'{q("Image")}/{q("Pixels")}/{q("Plane")}') is None
    assert read['no Plane']['plate_pos_mm'] == record['plate_pos_mm']
    assert (read['no Plane']['pixel_size_um'], read['no Plane']['instrument']) == (
        0.65,
        record['instrument'],
    )


def _legacy_frame(path, description, *, datetime_tag) -> pathlib.Path:
    """A recorded frame as the releases before v4.0.0-beta31 wrote it: its
    flat dict handed to tifffile as shaped metadata, with its DateTime tag."""
    with tf.TiffWriter(str(path)) as tif:
        tif.write(
            np.zeros((8, 8), dtype=np.uint16),
            metadata=description,
            datetime=datetime_tag,
            software='LumaViewPro',
        )
    return path


def test_a_recorded_frame_of_every_shipped_shape_reads_its_scale_and_time(tmp_path):
    """v2.3 and v3.0.0 wrote ``timestamp`` and ``frame_num``; v4.0.0-beta29
    and beta30 added ``timestamp_iso``, the scale and the camera's ticks,
    tick rate and frame id. Each reads back its time and its number under
    today's keys, and its scale and camera facts where it states them; its
    ``datetime``, the tag's text in the flat dict, reads as the time the tag
    states."""
    v2 = _legacy_frame(
        tmp_path / 'v2.tiff',
        {
            'datetime': _A_TIME.strftime('%Y:%m:%d %H:%M:%S'),
            'timestamp': _A_TIME.strftime('%Y:%m:%d %H:%M:%S.%f'),
            'frame_num': 3,
        },
        datetime_tag=_A_TIME.strftime('%Y:%m:%d %H:%M:%S'),
    )
    beta30 = _legacy_frame(
        tmp_path / 'beta30.tiff',
        {
            'datetime': _A_TIME.strftime('%Y:%m:%d %H:%M:%S'),
            'timestamp': _A_TIME.strftime('%Y:%m:%d %H:%M:%S.%f'),
            'timestamp_iso': _A_TIME.isoformat(timespec='microseconds'),
            'frame_num': 4,
            'pixel_size_um': 0.65,
            'timestamp_camera_ticks': 123,
            'timestamp_camera_tick_hz': 1_000_000_000,
            'frame_id': 9,
        },
        datetime_tag=_A_TIME.strftime('%Y:%m:%d %H:%M:%S'),
    )

    read = {
        name: image_utils.read_file_record(path) for name, path in (('v2', v2), ('b30', beta30))
    }

    assert {name: r['pixel_size_um'] for name, r in read.items()} == {'v2': None, 'b30': 0.65}
    assert {name: r['recording_frame'] for name, r in read.items()} == {'v2': 3, 'b30': 4}
    assert {
        key: read['b30'][key]
        for key in ('camera_timestamp_ticks', 'camera_timestamp_tick_hz', 'frame_id')
    } == {'camera_timestamp_ticks': 123, 'camera_timestamp_tick_hz': 1_000_000_000, 'frame_id': 9}
    assert {name: r['datetime'] for name, r in read.items()} == {
        name: _A_TIME.replace(microsecond=0) for name in read
    }
    assert [image_utils.load_pixels_with_timestamp(p)[3] for p in (v2, beta30)] == [_A_TIME] * 2


def test_an_ome_file_naming_its_labware_plate_reads_back_as_today_s(tmp_path):
    """From beta38 until beta48 an OME file stated its labware in its LVP
    annotation as ``plate``, its catalogue id as ``name`` (the shipped
    4.0.0-beta among them). Such a file reads back into the record a file
    written today states, ``labware`` with ``id``, its well and every other
    fact the same: read by today's key alone, it lost its labware and its
    well without a word, and a count of it wrote no well."""
    today = _write(tmp_path / 'today.ome.tiff', _a_record(), ome=True)
    description = tf.TiffFile(str(today)).pages[0].description
    as_shipped = description.replace('<M K="labware">{"id": ', '<M K="plate">{"name": ')
    as_shipped = as_shipped.replace('labware.id', 'plate.name').replace('labware.', 'plate.')
    assert as_shipped.count('<M K="plate">{"name": ') == 1, 'the file is the shipped shape'
    shipped = tmp_path / 'beta43.ome.tiff'
    shipped.write_bytes(today.read_bytes())
    tf.tiffcomment(str(shipped), as_shipped.encode())

    read = image_utils.read_file_record(shipped)

    assert read['labware'] == {
        'id': '96 well microplate',
        'rows': 8,
        'columns': 12,
        'well_label': 'A1',
    }
    assert read == image_utils.read_file_record(today)


def test_every_key_a_shipped_file_states_spells_one_fact():
    """A former key is one fact's alone, never a fact's own key or another's
    former key; every key read back from a shipped recorded frame names a
    fact; and a field a former key renames is read into a field its fact
    has: each break reads a file's value as the wrong fact or as none, and
    the table is refused where it is built."""
    planted = {
        'reused': {
            'recording_frame': image_utils.FILE_FACTS['recording_frame'],
            'frame_num': image_utils.FILE_FACTS['frame_id'],
        },
        'claimed twice': {
            'recording_frame': image_utils.FILE_FACTS['recording_frame'],
            'frame_id': image_utils.FileFact(
                image_utils.FactKind.CAPTURE,
                formerly=(image_utils.FormerKey('frame_num', 'a build'),),
            ),
        },
        'renamed into nothing': {
            'labware': image_utils.FileFact(
                image_utils.FactKind.SHARED,
                fields=('id', 'well_label'),
                formerly=(image_utils.FormerKey('plate', 'a build', fields=(('name', 'ident'),)),),
            ),
        },
    }
    refused = {}
    for name, facts in planted.items():
        with pytest.raises(ValueError) as caught:
            image_utils._spellings(facts, ())
        refused[name] = str(caught.value)
    with pytest.raises(ValueError) as unread:
        image_utils._spellings(image_utils.FILE_FACTS, ('frame_no',))

    assert refused == {
        'reused': "'frame_num' spells both 'recording_frame' and 'frame_num'",
        'claimed twice': "'frame_num' spells both 'recording_frame' and 'frame_id'",
        'renamed into nothing': "'plate'.name is read as 'labware'.ident, a field it does not have",
    }
    assert str(unread.value) == "['frame_no'] are read back but name no fact"


def test_an_unreadable_file_is_refused_and_a_file_with_no_record_answers_none(tmp_path):
    """A file that cannot be decoded is not a file that states nothing: the
    first is refused as unreadable, the second has no record."""
    cut_short = tmp_path / 'cut.tiff'
    whole = _write(tmp_path / 'whole.tiff', _a_record())
    cut_short.write_bytes(whole.read_bytes()[:6])
    bare = tmp_path / 'bare.tiff'
    tf.imwrite(str(bare), np.zeros((8, 8), dtype=np.uint16))

    with pytest.raises(InputFramesUnusableError) as refused:
        image_utils.read_file_record(cut_short)

    assert refused.value.reason == 'image_unreadable'
    assert image_utils.read_file_record(bare) is None


def test_a_record_whose_facts_do_not_parse_is_refused_by_both_record_readers(tmp_path):
    """A file whose record states a time or a scale that is no time or scale
    has a broken record, not a record stating nothing: the record's reader,
    and the pixel read that takes the frame's time with them, each refuse it
    as unreadable, naming it."""
    shaped = {'Channel': {'Name': ['BF']}}
    broken = {
        'scale.tiff': {**shaped, 'Plane': {}, 'PhysicalSizeX': 'wide'},
        'datetime.tiff': {**shaped, 'Plane': {}, 'DateTime': 'noon'},
        'plane_time.tiff': {**shaped, 'Plane': {'Timestamp': 'noon'}},
        'frame_time.tiff': {'timestamp': 'noon', 'frame_num': 3},
    }
    paths = [
        _legacy_frame(tmp_path / name, description, datetime_tag=None)
        for name, description in broken.items()
    ]

    misread = []
    for read in (image_utils.read_file_record, image_utils.load_pixels_with_timestamp):
        for path in paths:
            try:
                answer = read(path)
            except InputFramesUnusableError as refused:
                if refused.reason != 'image_unreadable' or path.name not in str(refused):
                    misread.append(f'{read.__name__} {path.name}: {refused.reason}: {refused}')
            except Exception as other:  # the answer under test, recorded
                misread.append(
                    f'{read.__name__} {path.name}: raised {type(other).__name__}: {other}'
                )
            else:
                misread.append(f'{read.__name__} {path.name}: read as {answer!r:.80}')

    assert misread == []


def test_a_saved_still_reads_back_its_record_through_the_published_reader(tmp_path):
    """A caller reads a still's record from its file through ``lumascope``,
    each fact typed as the capture knew it, with no TIFF parsing of its own."""
    session = ScopeSession.create(
        complete_settings(
            BF={'exposure_ms': 2.0, 'gain_db': 1.0, 'auto_gain': False},
            live_folder=str(tmp_path),
            separate_folder_per_channel=False,
        ),
        simulate=True,
    )
    try:
        home_sim_scope(session.scope)
        session.show_channel('BF')
        session.light_shown_channel(True)
        (still,) = session.manual_capture.start_save_still(bullseye=False, crosshairs=False).result(
            timeout=30
        )
        session.light_shown_channel(False)
        scale = session.scope.runtime_state.pixel_size_um

        record = lumascope.read_file_record(still.file)
    finally:
        session.shutdown()

    assert {key: record[key] for key in ('channel', 'dark', 'exposure_ms', 'gain_db')} == {
        'channel': 'BF',
        'dark': False,
        'exposure_ms': 2.0,
        'gain_db': 1.0,
    }
    # The file states the scale to the precision the writer keeps.
    assert record['pixel_size_um'] == round(scale, max_decimal_precision('pixel_size'))
    assert isinstance(record['datetime'], datetime.datetime)


def test_a_caller_catches_the_published_readers_refusal_by_its_published_class(tmp_path):
    damaged = tmp_path / 'damaged.tiff'
    damaged.write_bytes(b'not a tiff')
    with pytest.raises(lumascope.InputFramesUnusableError) as refused:
        lumascope.read_file_record(damaged)

    assert refused.value.reason == 'image_unreadable'
