"""Tests for ``_lumascope.modules.image_utils`` -- convert helpers + boundary wrappers."""

from __future__ import annotations

import ast
from typing import ClassVar

import numpy as np

import _lumascope.modules.image_utils as image_utils
from _lumascope.modules.image_utils import convert_12bit_to_8bit
from tests.ast_seams import REPO_ROOT, gui_files, tracked_files
from tests.stock_channels import LED0


class TestConvert12to8:
    """``convert_12bit_to_8bit`` answers a new 8-bit image, or the 8-bit image it was given."""

    def test_a_12_bit_image_answers_a_new_8_bit_one(self):
        src = np.array([[100, 200]], dtype=np.uint16)
        result = convert_12bit_to_8bit(src)
        assert result is not src
        assert result.dtype == np.uint8

    def test_uint8_input_short_circuits(self):
        src = np.array([[10, 20]], dtype=np.uint8)
        result = convert_12bit_to_8bit(src)
        assert result is src, 'uint8 input must short-circuit (no LUT, no copy)'


class TestIsColorShape:
    """is_color_shape is the one channel-count rule; is_color_image delegates to
    it so a caller holding only a shape tuple uses the same definition."""

    def test_three_channel_shape_is_color(self):
        assert image_utils.is_color_shape((8, 8, 3)) is True

    def test_mono_shape_is_not_color(self):
        assert image_utils.is_color_shape((8, 8)) is False
        assert image_utils.is_color_shape((8, 8, 1)) is False

    def test_is_color_image_delegates_to_shape(self):
        assert image_utils.is_color_image(np.zeros((4, 4, 3), dtype=np.uint8)) is True
        assert image_utils.is_color_image(np.zeros((4, 4), dtype=np.uint8)) is False


class TestTiffDiscovery:
    """is_tiff / find_tiff_files are the single answer to "is this a TIFF" and
    "which TIFFs are in this folder". The bug they exist to prevent: a folder
    scan that unions a `*.tiff` glob with a `*.ome.tiff` glob counts every
    OME-TIFF twice (its suffix is plain `.tiff`) while missing single-`f` `.tif`
    files entirely -- so a 4-tile OME capture loaded as 8 rows, four of them
    duplicates colliding on the stitcher's lattice key."""

    def _touch(self, directory, *names):
        for name in names:
            (directory / name).write_bytes(b'')

    def test_is_tiff_accepts_every_form(self, tmp_path):
        assert image_utils.is_tiff(tmp_path / 'a.tiff') is True
        assert image_utils.is_tiff(tmp_path / 'a.tif') is True
        assert image_utils.is_tiff(tmp_path / 'a.ome.tiff') is True
        assert image_utils.is_tiff(tmp_path / 'a.ome.tif') is True
        assert image_utils.is_tiff(tmp_path / 'A.TIFF') is True

    def test_is_tiff_rejects_non_tiff(self, tmp_path):
        assert image_utils.is_tiff(tmp_path / 'a.png') is False
        assert image_utils.is_tiff(tmp_path / 'a.jpg') is False

    def test_ome_tiff_counted_once(self, tmp_path):
        # The exact failure: an OME-TIFF must yield ONE path, not two.
        self._touch(tmp_path, 'tile.ome.tiff')
        found = image_utils.find_tiff_files(tmp_path)
        assert found == [tmp_path / 'tile.ome.tiff']

    def test_single_f_tif_is_found(self, tmp_path):
        # The other half: `.tif` must not be dropped (Quick Enhance writes it).
        self._touch(tmp_path, 'enhanced.tif')
        assert image_utils.find_tiff_files(tmp_path) == [tmp_path / 'enhanced.tif']

    def test_one_row_per_file_all_forms(self, tmp_path):
        self._touch(
            tmp_path,
            'a.tiff',
            'b.ome.tiff',
            'c.tif',
            'd.ome.tif',
            'skip.png',
        )
        found = {p.name for p in image_utils.find_tiff_files(tmp_path)}
        assert found == {'a.tiff', 'b.ome.tiff', 'c.tif', 'd.ome.tif'}

    def test_no_duplicates_ever(self, tmp_path):
        self._touch(tmp_path, 'x.ome.tiff', 'y.tiff', 'z.ome.tif')
        found = image_utils.find_tiff_files(tmp_path)
        assert len(found) == len(set(found)), 'find_tiff_files must not return a path twice'

    def test_recursive_flag(self, tmp_path):
        sub = tmp_path / LED0
        sub.mkdir()
        self._touch(tmp_path, 'top.tiff')
        self._touch(sub, 'nested.ome.tiff')
        flat = {p.name for p in image_utils.find_tiff_files(tmp_path, recursive=False)}
        deep = {p.name for p in image_utils.find_tiff_files(tmp_path, recursive=True)}
        assert flat == {'top.tiff'}
        assert deep == {'top.tiff', 'nested.ome.tiff'}


class TestTiffSuffixSingleSource:
    """TIFF-ness has ONE production answer: ``is_tiff`` / ``TIFF_SUFFIXES``.

    A hand-rolled suffix comparison silently drifts the moment the canonical
    set changes, so production source is scanned for the two shapes that
    reintroduce a second answer: (a) a comparison or endswith/startswith
    against a literal '.tif'/'.tiff', and (b) a re-declared container
    holding both suffixes. Filename CONSTRUCTION ('x_enhanced.tif',
    ``file_extension = '.tiff'``) is deliberately not flagged -- only
    classification is required to go through the canonical helper.
    """

    _SUFFIXES: ClassVar[frozenset[str]] = frozenset({'.tif', '.tiff'})

    @staticmethod
    def _production_files():
        files = [REPO_ROOT / rel for rel in gui_files()]
        for sub in ('src/_lumascope/modules', 'src/_lumascope/drivers'):
            files.extend([REPO_ROOT / rel for rel in tracked_files((sub,))])
        return REPO_ROOT, files

    @classmethod
    def _container_holds_suffix(cls, node) -> bool:
        return isinstance(node, (ast.Tuple, ast.List, ast.Set)) and any(
            isinstance(elt, ast.Constant) and elt.value in cls._SUFFIXES for elt in node.elts
        )

    @classmethod
    def _container_holds_both(cls, node) -> bool:
        if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return False
        values = {elt.value for elt in node.elts if isinstance(elt, ast.Constant)}
        return values >= cls._SUFFIXES

    @classmethod
    def _is_literal_suffix_classification(cls, node) -> bool:
        if isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                if not isinstance(op, (ast.In, ast.NotIn, ast.Eq, ast.NotEq)):
                    continue
                if isinstance(comparator, ast.Constant) and comparator.value in cls._SUFFIXES:
                    return True
                if cls._container_holds_suffix(comparator):
                    return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ('endswith', 'startswith')
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and arg.value in cls._SUFFIXES:
                    return True
                if cls._container_holds_suffix(arg):
                    return True
        return False

    def test_no_second_tiff_suffix_authority_in_production_source(self):
        root, files = self._production_files()
        canonical = root / 'src/_lumascope/modules' / 'image_utils.py'
        offenders = []
        for path in files:
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                hit = self._is_literal_suffix_classification(node) or (
                    path != canonical and self._container_holds_both(node)
                )
                if hit:
                    offenders.append(f'{path.relative_to(root)}:{node.lineno}')
        assert offenders == [], (
            'TIFF classification must go through image_utils.is_tiff / '
            'TIFF_SUFFIXES; hand-rolled suffix checks found at: ' + ', '.join(offenders)
        )


class TestImageSuffixSingleSource:
    """Image-ness has ONE production answer: ``is_image`` / ``IMAGE_SUFFIXES``.

    Five copies of the list once stood in production: two in modules (one
    compared case-sensitively, so a folder count skipped ``IMG.TIF`` without
    saying so) and three in file pickers (one offered TIFF alone, so a PNG
    the count accepts could not be picked). Outside image_utils, a literal
    list, tuple or set naming two or more image suffixes, or a string made
    only of suffixes naming two or more (a picker's filter), is a second
    answer. One suffix (a save dialog's single output type) is not a list.
    """

    _SUFFIXES: ClassVar[frozenset[str]] = image_utils.IMAGE_SUFFIXES

    @classmethod
    def _names_several(cls, node) -> bool:
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            values = {elt.value for elt in node.elts if isinstance(elt, ast.Constant)}
            return len(values & cls._SUFFIXES) >= 2
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            tokens = node.value.split()
            return (
                len(tokens) >= 2
                and all(t.startswith('.') for t in tokens)
                and len(set(tokens) & cls._SUFFIXES) >= 2
            )
        return False

    def test_no_second_image_suffix_authority_in_production_source(self):
        root, files = TestTiffSuffixSingleSource._production_files()
        canonical = root / 'src/_lumascope/modules' / 'image_utils.py'
        offenders = [
            f'{path.relative_to(root)}:{node.lineno}'
            for path in files
            if path != canonical
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
            if self._names_several(node)
        ]
        assert offenders == [], (
            'Image classification and pickers must go through image_utils.is_image / '
            'IMAGE_SUFFIXES; a second list found at: ' + ', '.join(offenders)
        )

    def test_is_image_is_case_blind(self, tmp_path):
        assert image_utils.is_image(tmp_path / 'IMG.TIF') is True
        assert image_utils.is_image(tmp_path / 'a.PNG') is True
        assert image_utils.is_image(tmp_path / 'a.ome.tiff') is True
        assert image_utils.is_image(tmp_path / 'a.tsv') is False
