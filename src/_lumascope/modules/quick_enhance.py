"""Deterministic, local image enhancements for visual inspection.

Quick Enhance deliberately creates derived files only.  It is not a
quantitative-processing path and must never be used by image acquisition or
the live display worker.
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import asdict, dataclass
from collections.abc import Callable

import cv2
import numpy as np

from _lumascope.lib.real_numbers import is_integer_number
from _lumascope.lvp_logger import logger
from _lumascope.modules import image_mode, image_utils, path_utils, wall_time
from _lumascope.modules.channel_record import ChannelColors, image_color
from _lumascope.modules.common_utils import causes_in_words, room_to_write
from _lumascope.modules.notification_center import cause_in_words
from _lumascope.modules.exceptions import (
    InputFramesUnusableError,
    PostProcessingFaultError,
    PostProcessingOperation,
    PostProcessingRefusedError,
    PostProcessingStoppedError,
)


PIPELINE_VERSION = '3'
# The operation's name as a person reads it, in its refusals and failures.
QUICK_ENHANCE_OPERATION = PostProcessingOperation.QUICK_ENHANCE
QUANTITATIVE_USE_WARNING = (
    'Quick Enhance is for visual inspection and derived exports. '
    'Use raw images for quantitative analysis. '
    'For AI-assisted, validated quantitative enhancement workflows, use LumaQuant Pro.'
)
MAX_IMAGE_PIXELS = 100_000_000


def recipe_of(image_path: pathlib.Path) -> pathlib.Path:
    """Where the recipe of *image_path* is, were it an enhance's copy.

    An enhance names its copy and the copy's recipe from one stem, so the
    recipe beside an image is what makes it a copy.
    """
    return image_path.with_name(f'{image_utils.name_without_format(image_path)}.recipe.json')


@dataclass(frozen=True, kw_only=True)
class QuickEnhanceSettings:
    """Fixed, non-AI recipe for deterministic visual enhancement.

    Each step runs on its own switch. The switches are the user's, stored in
    the live settings under ``quick_enhance``, and have no default here: the
    settings template is their one home, so every construction names them.
    The numbers are the recipe's own and are fixed.
    """

    auto_levels_enabled: bool
    gamma_enabled: bool
    illumination_correction_enabled: bool
    denoise_enabled: bool
    sharpen_enabled: bool
    low_percentile: float = 1.0
    high_percentile: float = 99.0
    gamma: float = 0.9
    # The upper share of the sampled brightness left out of the plane's fit,
    # so the objects themselves do not pull the plane toward them.
    illumination_fit_excludes_upper_percentile: float = 10.0
    # The fit samples the image on a stride of ceil(sqrt(size / target)), so
    # its sample count is near this number, not capped by it.
    illumination_fit_sample_target: int = 100_000
    denoise_kernel_size: int = 3
    sharpen_sigma_px: float = 1.0
    sharpen_gain: float = 0.65
    # Sharpening is gated to the signal: none at or below the background
    # percentile, full from the top percentile up.
    sharpen_gate_background_percentile: float = 65.0
    sharpen_gate_top_percentile: float = 95.0


class QuickEnhancer:
    """Apply and export a safe enhancement recipe without GUI dependencies."""

    def validate(
        self,
        settings: QuickEnhanceSettings,
        dtype: np.dtype,
        significant_bits: int,
    ) -> list[str]:
        errors = []
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            errors.append('Quick Enhance supports uint8 and uint16 images only.')
        container_bits = dtype.itemsize * 8
        if not is_integer_number(significant_bits) or not 1 <= significant_bits <= container_bits:
            errors.append(f'Significant bits must be between 1 and {container_bits}.')
        if not 0 <= settings.low_percentile < settings.high_percentile <= 100:
            errors.append('Low percentile must be below high percentile, within 0 to 100.')
        if not 0.5 <= settings.gamma <= 2.0:
            errors.append('Gamma must be between 0.5 and 2.0.')
        # The denoise runs on float pixels, which OpenCV's median filter takes
        # only at kernel 3 or 5; above 5 it requires 8-bit input and asserts.
        if settings.denoise_kernel_size not in (3, 5):
            errors.append('Denoise kernel must be 3 or 5 pixels.')
        if not 0 <= settings.illumination_fit_excludes_upper_percentile < 100:
            errors.append('The illumination fit must exclude from 0 to below 100 percent.')
        if (
            not is_integer_number(settings.illumination_fit_sample_target)
            or settings.illumination_fit_sample_target < 1
        ):
            errors.append(
                'The illumination fit sample target must be a whole number of at least 1.'
            )
        if not settings.sharpen_sigma_px > 0:
            errors.append('Sharpen sigma must be above 0 pixels.')
        if not settings.sharpen_gain >= 0:
            errors.append('Sharpen gain must be 0 or more.')
        if not (
            0
            <= settings.sharpen_gate_background_percentile
            < settings.sharpen_gate_top_percentile
            <= 100
        ):
            errors.append(
                'Sharpen gate background percentile must be below its top percentile, '
                'within 0 to 100.'
            )
        return errors

    @staticmethod
    def _legacy_false_color_channel(source_pixels: np.ndarray) -> tuple[str, int] | None:
        """Return the channel encoded by a legacy one-plane RGB TIFF, if any."""
        if source_pixels.ndim != 3 or source_pixels.shape[2] != 3:
            return None
        nonzero_channels = [index for index in range(3) if source_pixels[..., index].any()]
        if len(nonzero_channels) != 1:
            return None
        index = nonzero_channels[0]
        return ('Red', 'Green', 'Blue')[index], index

    @classmethod
    def _source_channel(
        cls,
        source_path: pathlib.Path,
        *,
        source_pixels: np.ndarray,
        source_record: dict | None,
    ) -> str | None:
        channel = source_record.get('channel') if source_record is not None else None
        if isinstance(channel, str) and channel:
            return channel
        legacy_channel = cls._legacy_false_color_channel(source_pixels)
        if legacy_channel is not None:
            return legacy_channel[0]
        # Foreign inputs only. This path admits PNG/JPG/BMP and third-party
        # TIFFs, none of which carry a channel field; files this application
        # writes always state theirs and are answered by the metadata branch
        # above. A channel may follow a numeric acquisition prefix (for example
        # ``0green_s``), so letters rather than digits form the conservative
        # filename boundary.
        channel_by_token = {
            'BF': 'BF',
            'PC': 'PC',
            'DF': 'DF',
            'BLUE': 'Blue',
            'GREEN': 'Green',
            'RED': 'Red',
            'LUMI': 'Lumi',
            'COMPOSITE': 'Composite',
        }
        for token, label in channel_by_token.items():
            if re.search(rf'(?<![A-Za-z]){token}(?![A-Za-z])', source_path.stem, re.IGNORECASE):
                return label
        return None

    @staticmethod
    def _apply_guarded_unsharp(
        channels: np.ndarray, is_mono: bool, settings: QuickEnhanceSettings
    ) -> np.ndarray:
        """Sharpen signal edges without amplifying the dark background."""
        if min(channels.shape[:2]) < 3:
            return channels
        intensity = channels if is_mono else channels.mean(axis=2)
        background, signal_top = (
            float(value)
            for value in np.percentile(
                intensity,
                (
                    settings.sharpen_gate_background_percentile,
                    settings.sharpen_gate_top_percentile,
                ),
            )
        )
        if signal_top <= background:
            signal_top = float(intensity.max())
        if signal_top <= background:
            return channels

        blurred = cv2.GaussianBlur(
            intensity.astype(np.float32, copy=False), (0, 0), settings.sharpen_sigma_px
        )
        signal_gate = np.clip(
            (intensity - background) / max(signal_top - background, 1.0 / 65535.0),
            0.0,
            1.0,
        )
        sharpened_intensity = np.clip(
            intensity + settings.sharpen_gain * (intensity - blurred) * signal_gate,
            0.0,
            1.0,
        )
        if is_mono:
            return sharpened_intensity
        gain = sharpened_intensity / np.maximum(intensity, 1.0 / 65535.0)
        return np.clip(channels * gain[..., np.newaxis], 0.0, 1.0)

    def apply(
        self,
        image: np.ndarray,
        settings: QuickEnhanceSettings,
        significant_bits: int,
    ) -> np.ndarray:
        """Return an enhanced copy at the source dtype and payload range."""
        if image.size == 0:
            raise ValueError('Quick Enhance cannot process an empty image.')
        is_mono = image.ndim == 2
        is_color = image.ndim == 3 and image.shape[2] in (3, 4)
        if not (is_mono or is_color):
            raise ValueError('Quick Enhance supports monochrome, RGB, and RGBA images only.')
        if image.size > MAX_IMAGE_PIXELS:
            raise MemoryError(
                'Image is too large for Quick Enhance. Please export a smaller region or use raw '
                'data.'
            )
        errors = self.validate(settings, image.dtype, significant_bits)
        if errors:
            raise ValueError(f'Invalid Quick Enhance settings: {" ".join(errors)}')

        source_max = float((1 << int(significant_bits)) - 1)
        # Work in float so illumination correction cannot wrap unsigned values.
        # RGB/RGBA uses one corrected luminance plane, then scales its source
        # RGB values together. This preserves colour relationships rather than
        # independently remapping channels into a new composite.
        # Every value is finite from here on: validate admits only uint8 and
        # uint16 sources, and each step divides by a floor above 0, clips, or
        # raises a value in [0, 1] to a power. Every scalar the steps take is a
        # Python float, so the work stays float32: a numpy float64 scalar
        # would promote each array it touches to float64, twice the memory.
        work = np.clip(image.astype(np.float32, copy=False), 0.0, source_max) / source_max
        source_channels = work if is_mono else work[..., :3]
        intensity = source_channels if is_mono else source_channels.mean(axis=2)

        # The size gates read the spatial size alone: a colour image's channel
        # axis is not a dimension a kernel or a fit runs along.
        if settings.illumination_correction_enabled and min(image.shape[:2]) >= 3:
            illumination = self._global_illumination_plane(intensity, settings)
            # The global plane corrects field-scale illumination drift without
            # following individual objects, so it cannot add dark edge halos.
            # The reference restores the scene's overall brightness.
            reference = float(np.median(illumination))
            intensity = np.clip(
                intensity / np.maximum(illumination, 1.0 / 65535.0) * reference,
                0.0,
                1.0,
            )

        if is_mono:
            channels = intensity
        else:
            original_intensity = source_channels.mean(axis=2)
            gain = intensity / np.maximum(original_intensity, 1.0 / 65535.0)
            channels = np.clip(source_channels * gain[..., np.newaxis], 0.0, 1.0)

        if settings.denoise_enabled and min(image.shape[:2]) >= settings.denoise_kernel_size:
            channels = cv2.medianBlur(channels, int(settings.denoise_kernel_size))

        # Gamma follows the stretch: a flat image, which auto-levels leaves as
        # it is, gamma leaves as it is too. With auto-levels off, gamma runs
        # on the image's own values.
        levels_found_a_range = True
        if settings.auto_levels_enabled:
            levels_source = channels if is_mono else channels.mean(axis=2)
            black, white = (
                float(value)
                for value in np.percentile(
                    levels_source, (settings.low_percentile, settings.high_percentile)
                )
            )
            levels_found_a_range = white > black
            if levels_found_a_range:
                channels = np.clip((channels - black) / (white - black), 0.0, 1.0)
        if settings.gamma_enabled and levels_found_a_range and settings.gamma != 1.0:
            channels = np.power(channels, float(settings.gamma), dtype=np.float32)
        if settings.sharpen_enabled:
            channels = self._apply_guarded_unsharp(channels, is_mono, settings)

        enhanced_channels = np.rint(np.clip(channels, 0.0, 1.0) * source_max).astype(
            image.dtype, copy=False
        )
        if is_mono:
            return enhanced_channels
        restored = image.copy()
        restored[..., :3] = enhanced_channels
        return restored

    @staticmethod
    def _global_illumination_plane(
        intensity: np.ndarray, settings: QuickEnhanceSettings
    ) -> np.ndarray:
        """Fit a robust field-scale illumination plane, never a local object map."""
        height, width = intensity.shape
        stride = max(
            1, int(np.ceil(np.sqrt(intensity.size / settings.illumination_fit_sample_target)))
        )
        sample = intensity[::stride, ::stride]
        values = sample.reshape(-1)
        if values.size < 3:
            return np.full_like(intensity, float(np.median(intensity)))
        cutoff = np.percentile(values, 100 - settings.illumination_fit_excludes_upper_percentile)
        fit_mask = values <= cutoff
        if fit_mask.sum() < 3:
            fit_mask = np.ones_like(fit_mask)
        sample_y = np.arange(0, height, stride, dtype=np.float32) / max(height - 1, 1)
        sample_x = np.arange(0, width, stride, dtype=np.float32) / max(width - 1, 1)
        x = np.broadcast_to(sample_x, sample.shape).reshape(-1)
        y = np.broadcast_to(sample_y[:, np.newaxis], sample.shape).reshape(-1)
        design = np.column_stack((x[fit_mask], y[fit_mask], np.ones(fit_mask.sum())))
        coefficients, *_ = np.linalg.lstsq(design, values[fit_mask], rcond=None)
        # Python floats, so the full-size plane is built in float32, never
        # built in float64 and cast.
        slope_x, slope_y, offset = (float(value) for value in coefficients)
        full_y = np.arange(height, dtype=np.float32) / max(height - 1, 1)
        full_x = np.arange(width, dtype=np.float32) / max(width - 1, 1)
        plane = slope_x * full_x[np.newaxis, :] + slope_y * full_y[:, np.newaxis] + offset
        return np.maximum(plane, 1.0 / 65535.0, out=plane)

    def recipe_dict(
        self,
        *,
        source_path: pathlib.Path,
        output_path: pathlib.Path,
        settings: QuickEnhanceSettings,
        input_dtype: np.dtype,
        output_dtype: np.dtype,
        significant_bits: int,
    ) -> dict:
        return {
            'source_filename': source_path.name,
            'derived_filename': output_path.name,
            'pipeline': 'Quick Enhance',
            'pipeline_version': PIPELINE_VERSION,
            'timestamp': wall_time.now().isoformat(timespec='seconds'),
            'input_dtype': np.dtype(input_dtype).name,
            'output_dtype': np.dtype(output_dtype).name,
            'significant_bits': int(significant_bits),
            'operations': {
                'auto_levels': {
                    'enabled': settings.auto_levels_enabled,
                    'low_percentile': settings.low_percentile,
                    'high_percentile': settings.high_percentile,
                },
                'gamma': {'enabled': settings.gamma_enabled, 'value': settings.gamma},
                'illumination_correction': {
                    'enabled': settings.illumination_correction_enabled,
                    'method': 'global_plane_normalization',
                    'fit_excludes_upper_percentile': (
                        settings.illumination_fit_excludes_upper_percentile
                    ),
                    'fit_sample_target': settings.illumination_fit_sample_target,
                },
                'denoise': {
                    'enabled': settings.denoise_enabled,
                    'kernel_size': settings.denoise_kernel_size,
                },
                'sharpen': {
                    'enabled': settings.sharpen_enabled,
                    'method': 'signal_gated_unsharp_mask',
                    'sigma_px': settings.sharpen_sigma_px,
                    'gain': settings.sharpen_gain,
                    'gate_background_percentile': settings.sharpen_gate_background_percentile,
                    'gate_top_percentile': settings.sharpen_gate_top_percentile,
                },
            },
            'settings': asdict(settings),
            'quantitative_use_warning': QUANTITATIVE_USE_WARNING,
        }

    def export_file(
        self,
        source_path: str | pathlib.Path,
        settings: QuickEnhanceSettings,
        display_callback: Callable[[np.ndarray, int], None] | None = None,
        *,
        channel_colors: ChannelColors,
        save_encoding: str,
    ) -> dict:
        """Enhance *source_path* to its own derived file and recipe beside it.

        The file is written as a capture under the image mode whose
        *save_encoding* this is: 8 bits under the 8-bit mode, the payload
        right-aligned or filling its container, and a channel's color
        applied by the writer as that mode applies it.

        Raises:
            PostProcessingRefusedError: ``'image_unreadable'``, the source cannot
                be read as an image.
            PostProcessingFaultError: the disk has no room for the enhanced
                file (``common_utils.room_to_write``); nothing was written.
                Its one ``errors`` pair is the source's name and why.
            OSError: the enhanced file or its recipe could not be written.
        """
        source_path = pathlib.Path(source_path)
        try:
            # The white is not used: the enhance stretches its output across
            # the depth's whole range, so the output is shown at its depth.
            source_pixels, significant_bits, _ = image_utils.load_pixels(
                source_path, collapse_legacy_false_color=False
            )
        except ValueError as e:
            # Refused as the cell count refuses the same file: what is wrong
            # is the file the caller chose, not the enhance.
            raise PostProcessingRefusedError(
                operation=QUICK_ENHANCE_OPERATION,
                reason='image_unreadable',
                # The reader's refusal is a sentence of its own, its period kept.
                message=f'{source_path.name} cannot be enhanced: {e}',
                detail=e.detail if isinstance(e, InputFramesUnusableError) else None,
            ) from e
        legacy_channel = self._legacy_false_color_channel(source_pixels)
        image = (
            source_pixels[..., legacy_channel[1]].copy()
            if legacy_channel is not None
            else source_pixels
        )
        output = self.apply(image, settings, significant_bits)
        output_path, recipe_path = self._next_output_paths(source_path)

        # Read once: the channel and the output's record both come from it.
        source_record = image_utils.read_file_record(source_path)
        channel = str(
            self._source_channel(
                source_path,
                source_pixels=source_pixels,
                source_record=source_record,
            )
            or 'Unknown'
        )
        output_for_write = output
        written_bits = significant_bits
        if save_encoding == image_mode.SAVE_ENCODING_8BIT and output.dtype != np.uint8:
            # As a capture under the 8-bit mode is brought to 8 bits: the
            # enhance stretches across the depth, so the depth is the white.
            output_for_write = image_utils.convert_to_8bit(output, significant_bits)
            written_bits = 8
        metadata = image_utils.build_postproc_output_metadata(
            input_records=[source_record],
            channel=channel,
            significant_bits=written_bits,
            adds_frames=False,
        )
        if output_for_write.ndim == 3 and output_for_write.shape[2] == 4:
            # The TIFF writer supports RGB samples, not RGBA. Alpha is a
            # display-only component for these composite inputs, so retain
            # the enhanced RGB data and preserve the Composite metadata.
            output_for_write = output_for_write[..., :3]
        # Judged as a run's write is, on the pixels it will write, before
        # anything is: a disk short of room for this image is short for the
        # images after it too.
        no_room = room_to_write(
            output_path.parent,
            f'the enhanced {source_path.name}',
            output_for_write.nbytes / (1024**2),
        )
        if no_room is not None:
            raise PostProcessingFaultError(
                operation=QUICK_ENHANCE_OPERATION,
                missing=no_room,
                errors=[(source_path.name, no_room)],
            )

        # The recipe takes its name first, inside the image's block.
        with path_utils.written_whole(output_path) as temp_output:
            render_color = image_color(channel, channel_colors)
            image_utils.write_tiff(
                data=output_for_write,
                file_loc=temp_output,
                metadata=metadata,
                # The format its name states, its source's.
                ome=image_utils.is_ome_tiff(output_path),
                color=render_color,
                significant_bits=written_bits,
                save_encoding=save_encoding,
                white_bits=None,
            )
            recipe = self.recipe_dict(
                source_path=source_path,
                output_path=output_path,
                settings=settings,
                input_dtype=image.dtype,
                output_dtype=output_for_write.dtype,
                # The depth the file is stamped with, after the encoding's fill.
                significant_bits=image_utils.written_significant_bits(
                    save_encoding,
                    written_bits,
                    output_for_write.dtype,
                    image_utils.is_color_image(output_for_write),
                ),
            )
            with path_utils.written_whole(recipe_path) as temp_recipe:
                temp_recipe.write_text(json.dumps(recipe, indent=2), encoding='utf-8')

        if display_callback is not None:
            try:
                display_callback(output_for_write, written_bits)
            except Exception:
                logger.warning(
                    '[QuickEnhance] Could not queue derived image for display', exc_info=True
                )

        return {'source_path': source_path, 'output_path': output_path, 'recipe_path': recipe_path}

    def export_folder(
        self,
        folder: str | pathlib.Path,
        settings: QuickEnhanceSettings,
        progress_callback: Callable[[int, int, pathlib.Path], None] | None = None,
        display_callback: Callable[[np.ndarray, int], None] | None = None,
        *,
        channel_colors: ChannelColors,
        save_encoding: str,
        stop_requested: Callable[[], bool] | None = None,
    ) -> dict:
        """Enhance every supported image in *folder*, each to its own derived file.

        Each is written as ``export_file`` writes it, in *save_encoding*.

        An enhance's own copy, the image with its recipe beside it
        (``recipe_of``), is not enhanced again.

        Returns only when every image was enhanced. An image that cannot be
        read, enhanced or written is skipped and the next is tried; the first
        the disk has no room for stops the folder there. *stop_requested* is
        asked before each image (None for an enhance that takes no stop):
        true ends the folder there.

        Raises:
            PostProcessingRefusedError: ``'no_images'``, the folder holds no
                image file to enhance; ``'no_data'``, none of its images is one this can
                enhance.
            PostProcessingFaultError: Some images could not be enhanced, or
                the enhance stopped at an image the disk had no room for,
                naming it and how many were not reached; what was saved
                rides along. An enhance stopped after an image could not be
                enhanced raises this, saying so.
            PostProcessingStoppedError: A stop ended the folder's enhance;
                what was saved rides along.
        """
        folder = pathlib.Path(folder)
        files = sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and image_utils.is_image(path) and not recipe_of(path).is_file()
        )
        if not files:
            raise PostProcessingRefusedError(
                operation=QUICK_ENHANCE_OPERATION,
                reason='no_images',
                message='The folder holds no image Quick Enhance can read.',
            )
        created = []
        skipped = []
        stopped = None
        asked_to_stop = False
        total = len(files)
        for completed, source_path in enumerate(files, start=1):
            if stop_requested is not None and stop_requested():
                asked_to_stop = True
                break
            try:
                created.append(
                    self.export_file(
                        source_path,
                        settings,
                        display_callback=display_callback,
                        channel_colors=channel_colors,
                        save_encoding=save_encoding,
                    )
                )
            except PostProcessingFaultError as no_room:
                # Raised below, after what was saved is gathered.
                stopped = no_room
                break
            except (PostProcessingRefusedError, OSError, ValueError, cv2.error, MemoryError) as exc:
                logger.warning('[QuickEnhance] Skipping %s: %s', source_path, exc, exc_info=True)
                skipped.append(
                    {
                        'source_path': source_path,
                        'error': cause_in_words(exc),
                        'refused': isinstance(exc, PostProcessingRefusedError),
                    }
                )
            if progress_callback is not None:
                progress_callback(completed, total, source_path)
        failures = [(item['source_path'].name, item['error']) for item in skipped]
        if stopped is not None:
            produced = [str(item['output_path']) for item in created]
            ((stopped_at, no_room_words),) = stopped.errors
            not_reached = total - len(created) - len(skipped) - 1
            skipped_note = (
                f' {len(skipped)} image(s) could not be enhanced: {causes_in_words(failures)}.'
                if skipped
                else ''
            )
            raise PostProcessingFaultError(
                operation=QUICK_ENHANCE_OPERATION,
                missing=(
                    f'{len(created)} of {total} image(s) were enhanced, and it stopped at '
                    f'{stopped_at}: {no_room_words} {not_reached} image(s) were not reached.'
                    f'{skipped_note}'
                ),
                produced_paths=produced,
                output_folder=str(folder),
                errors=[*failures, *stopped.errors],
            ) from stopped
        if asked_to_stop:
            produced = [str(item['output_path']) for item in created]
            if skipped:
                # A failure is never told as the quiet stop that followed it.
                raise PostProcessingFaultError(
                    operation=QUICK_ENHANCE_OPERATION,
                    missing=(
                        f'{len(skipped)} of {total} image(s) could not be enhanced: '
                        f'{causes_in_words(failures)}. The enhance was then stopped.'
                    ),
                    produced_paths=produced,
                    output_folder=str(folder),
                    errors=failures,
                )
            raise PostProcessingStoppedError(
                operation=QUICK_ENHANCE_OPERATION,
                produced_paths=produced,
                output_folder=str(folder),
            )
        # Nothing enhanced and nothing failed in the enhance itself: the
        # folder holds no image this can read, as the cell count says of it.
        if not created and all(item['refused'] for item in skipped):
            raise PostProcessingRefusedError(
                operation=QUICK_ENHANCE_OPERATION,
                reason='no_data',
                message=(
                    f'None of the {total} image(s) in the folder can be read by Quick '
                    f'Enhance: {causes_in_words(failures)}.'
                ),
            )
        if skipped:
            produced = [str(item['output_path']) for item in created]
            raise PostProcessingFaultError(
                operation=QUICK_ENHANCE_OPERATION,
                missing=(
                    f'{len(skipped)} of {total} image(s) could not be enhanced: '
                    f'{causes_in_words(failures)}.'
                ),
                produced_paths=produced,
                output_folder=str(folder),
                errors=failures,
            )
        return {
            'status': True,
            'created_count': len(created),
            'created': created,
            'skipped': skipped,
            'total': total,
        }

    @staticmethod
    def output_folder(result: dict) -> pathlib.Path | None:
        """Return the common derived-output folder from a completed export."""
        created = result.get('created') or []
        if not created:
            return None
        output_path = created[0].get('output_path')
        return pathlib.Path(output_path).parent if output_path is not None else None

    @staticmethod
    def _next_output_paths(source_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
        """Where an enhance of *source_path* is written, and its recipe.

        In its source's format: ``a.ome.tiff`` gives ``a_enhanced.ome.tiff``,
        anything else ``<name>_enhanced.tiff``. The name is the source's
        without its format's suffix -- ``.ome.tiff`` taken off whole, else
        only the last suffix, so ``exp1.5uM_BF.tiff`` keeps its ``.5uM``. A
        name is taken while the image in either format or the recipe exists,
        so ``a.tiff`` and ``a.ome.tiff`` in one folder never share a recipe.
        A taken name moves to ``<name>_enhanced_001`` and on
        (``path_utils.free_stem``).

        Raises:
            FileExistsError: ``<name>_enhanced`` and its first
                ``path_utils.MAX_COLLISION_SUFFIX`` numbered variants are all
                taken.
        """
        base = image_utils.name_without_format(source_path)
        if image_utils.is_ome_tiff(source_path):
            output_format = image_mode.OutputFormat.OME_TIFF
        else:
            output_format = image_mode.OutputFormat.TIFF
        suffix = image_utils.derived_file_suffix(output_format)
        stem = path_utils.free_stem(
            source_path.parent, f'{base}_enhanced', ('.ome.tiff', '.tiff', '.recipe.json')
        )
        return (
            source_path.with_name(f'{stem}{suffix}'),
            source_path.with_name(f'{stem}.recipe.json'),
        )
