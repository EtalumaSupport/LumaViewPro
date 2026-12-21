"""Image-mode: the single user choice that drives capture depth and save encoding.

One ``image_mode`` value replaces the former ``use_full_pixel_depth`` capture
toggle and ``false_color_16bit`` save toggle. It resolves to two derived facts
consumed across the capture, save, composite, and video paths:

  - ``capture_depth``: how many bits the camera is asked for (8, or 12 where it has them)
  - ``save_encoding``: how acquired pixels land on disk

The modes are ``ImageMode``'s, each with its meaning.

The 8-bit default preserves the shipped behavior: the retiring
``use_full_pixel_depth`` defaulted off, so an unmigrated install captures 8-bit.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Iterable

import numpy as np

from _lumascope.lvp_logger import logger
from _lumascope.modules.api_surface import api_fields
from _lumascope.modules.closed_sets import member_of
from _lumascope.modules.exceptions import ConfigurationDefectError


class ImageMode(enum.StrEnum):
    """The image mode captures are taken and saved in.

    Every mode is offered on every camera. A full-depth mode keeps the
    pixels at the depth the frame has: 12 bits where the camera delivers 12,
    8 on an 8-bit camera, and a sum at the bits it can reach.
    """

    meaning: str

    def __new__(cls, value: str, meaning: str) -> ImageMode:
        member = str.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        return member

    EIGHT_BIT = '8bit', 'an 8-bit capture, saved as 8-bit mono'
    SCIENTIFIC = (
        '12bit_scientific',
        'full depth, saved right-aligned, the file stating its significant bits',
    )
    SCALED = (
        '12bit_scaled',
        'full depth, saved shifted to fill the 16-bit container, the file stating '
        'its significant bits',
    )
    FALSE_COLOR_RGB = (
        '12bit_false_color_rgb',
        'full depth, saved shifted to fill the 16-bit container as the scaled mode '
        'is, and a channel shown in false color as 3-channel RGB in its color',
    )


class OutputFormat(enum.StrEnum):
    """The formats a capture is saved in.

    The values are spelled as the settings files hold them verbatim -- none
    can be renamed without a settings migration; the selectors show their
    own labels. ``HYPERSTACK`` swaps per-step TIFF writes for a post-run
    per-well stack build.
    """

    TIFF = 'TIFF'
    OME_TIFF = 'OME-TIFF'
    JPG = 'JPG'
    HYPERSTACK = 'OME-TIFF Hyperstack'


class RecordingFormat(enum.StrEnum):
    """The formats a recording is saved in, manual or a protocol's video step.

    A reader asks what a format does (``writes_frames``, ``builds_stack``),
    never which member it is, so a new format is a member and its answers.
    The values are spelled as the settings files hold them.
    """

    MP4 = 'mp4'
    FRAMES = 'frames'
    HYPERSTACK = 'hyperstack'

    @property
    def writes_frames(self) -> bool:
        """One TIFF per frame and the recording's manifest, not one MP4."""
        return self in (RecordingFormat.FRAMES, RecordingFormat.HYPERSTACK)

    @property
    def builds_stack(self) -> bool:
        """An OME-TIFF hyperstack built from the frames once they are written; the frames stay."""
        return self == RecordingFormat.HYPERSTACK


# The sequenced formats a post-run merge can read its per-channel frames
# back out of. JPG holds the display, lossy and with no capture facts; the
# hyperstack build leaves a per-well stack with no 2D per-channel frame to
# merge at all. A run whose product is a merge resolves to one of these.
MERGEABLE_SEQUENCED_FORMATS = frozenset({OutputFormat.TIFF, OutputFormat.OME_TIFF})

# Save-encoding tokens -- the derived on-disk shape, independent of the mode label.
SAVE_ENCODING_8BIT = '8bit'
SAVE_ENCODING_RIGHT_ALIGNED = 'right_aligned'
SAVE_ENCODING_MSB_ALIGNED = 'msb_aligned'
SAVE_ENCODING_RGB = 'rgb'

# Every save encoding a caller may legitimately pass to the save path. A value
# outside this set means a bad/typo'd encoding reached the writer, which would
# otherwise fall through to a plain mono write -- the save path validates
# against this set so that becomes a loud failure instead of a silent wrong file.
VALID_SAVE_ENCODINGS = frozenset(
    {
        SAVE_ENCODING_8BIT,
        SAVE_ENCODING_RIGHT_ALIGNED,
        SAVE_ENCODING_MSB_ALIGNED,
        SAVE_ENCODING_RGB,
    }
)

# The formats a live capture is saved in: a sequenced capture takes every
# OutputFormat, a live one all but the hyperstack, a post-run per-well stack
# build with no meaning for a single capture. A value outside its set means
# a stale or hand-edited setting reached a capture: the writer has no branch
# for it, so it falls through to a plain .tiff with ome=False and a run
# configured for a hyperstack quietly produces per-step files and no stack.
LIVE_OUTPUT_FORMATS = (OutputFormat.TIFF, OutputFormat.OME_TIFF, OutputFormat.JPG)

DEFAULT_IMAGE_MODE = ImageMode.EIGHT_BIT

# The depth every full-depth mode asks the camera for; the capability that
# states what such a mode keeps selects at this depth too.
FULL_DEPTH_CAPTURE_BITS = 12

_MODE_TABLE: dict[ImageMode, dict] = {
    ImageMode.EIGHT_BIT: {'capture_depth': 8, 'save_encoding': SAVE_ENCODING_8BIT},
    ImageMode.SCIENTIFIC: {
        'capture_depth': FULL_DEPTH_CAPTURE_BITS,
        'save_encoding': SAVE_ENCODING_RIGHT_ALIGNED,
    },
    ImageMode.SCALED: {
        'capture_depth': FULL_DEPTH_CAPTURE_BITS,
        'save_encoding': SAVE_ENCODING_MSB_ALIGNED,
    },
    ImageMode.FALSE_COLOR_RGB: {
        'capture_depth': FULL_DEPTH_CAPTURE_BITS,
        'save_encoding': SAVE_ENCODING_RGB,
    },
}


def resolve_image_mode(mode: str) -> dict:
    """Resolve an image_mode value to its derived capture depth and save encoding.

    Args:
        mode: an ``ImageMode``, or its plain string.

    Returns:
        A fresh dict with 'capture_depth' (int) and 'save_encoding' (str).
    """
    return dict(_MODE_TABLE[mode])


@dataclasses.dataclass(frozen=True)
class ImageCaptureConfig:
    """A run's image-capture intent: one image_mode plus its derived facts.

    The value object every capture and save decision inside a run reads.
    capture_depth and save_encoding exist only as derived facts of the one
    image_mode -- build instances with from_image_mode(), which derives the
    pair; a directly-constructed instance whose pair disagrees with its mode
    is refused at construction, so a config whose save disagrees with its
    capture is unrepresentable. Frozen, so the intent fixed at run start
    cannot drift mid-run.
    """

    image_mode: str
    capture_depth: int
    save_encoding: str
    output_format_live: OutputFormat = OutputFormat.TIFF
    output_format_run: OutputFormat = OutputFormat.TIFF
    jpg_quality: int = 90

    def __post_init__(self) -> None:
        derived = resolve_image_mode(self.image_mode)
        if (
            self.capture_depth != derived['capture_depth']
            or self.save_encoding != derived['save_encoding']
        ):
            raise ConfigurationDefectError(
                'capture_config_inconsistent',
                f'ImageCaptureConfig pair (capture_depth={self.capture_depth}, '
                f'save_encoding={self.save_encoding!r}) does not match '
                f'image_mode {str(self.image_mode)!r}; build via from_image_mode()',
            )
        # Refused here rather than at the writer, for the same reason the pair
        # above is: the writer's fallback is a silently valid plain .tiff, so
        # the only place the bad value can still be named is where it entered.
        # Raising at construction puts it at the API boundary, which is run
        # start, so a REST caller sees the failure exactly as the GUI does.
        for field_name, allowed in (
            ('output_format_live', LIVE_OUTPUT_FORMATS),
            ('output_format_run', tuple(OutputFormat)),
        ):
            value = getattr(self, field_name)
            member = member_of(OutputFormat, value)
            if member not in allowed:
                raise ConfigurationDefectError(
                    'settings_not_prepared',
                    f'ImageCaptureConfig {field_name}={value!r} is not a format '
                    f'this build writes; expected one of {", ".join(allowed)}. A run '
                    f'started with it would save plain TIFFs and no hyperstack, '
                    f'silently -- check image_output_format in the settings file.',
                )
            object.__setattr__(self, field_name, member)

        # Coerce here, not in from_image_mode, so a directly-constructed
        # config (JSON/UI text riding in as '85') fails or normalizes at
        # construction rather than at the JPG save on the file-IO thread.
        object.__setattr__(self, 'jpg_quality', int(self.jpg_quality))

    @classmethod
    def from_image_mode(
        cls,
        mode: str,
        *,
        output_format_live: OutputFormat = OutputFormat.TIFF,
        output_format_run: OutputFormat = OutputFormat.TIFF,
        jpg_quality: int = 90,
    ) -> ImageCaptureConfig:
        """Build a config from one image_mode, deriving its coupled pair.

        The documented constructor: capture_depth and save_encoding are
        derived together from the mode, so the config that drives capture
        also drives the matching save (a 12-bit-scaled capture cannot be
        paired with an 8-bit save that stores it right-aligned and dark).

        Raises:
            ConfigError: mode is not a recognized IMAGE_MODE_* value.
        """
        derived = resolve_image_mode(mode)
        return cls(
            image_mode=mode,
            capture_depth=derived['capture_depth'],
            save_encoding=derived['save_encoding'],
            output_format_live=output_format_live,
            output_format_run=output_format_run,
            jpg_quality=jpg_quality,
        )


def depth_truncation_warning_active(feature_count: int | None, image_mode_value: str) -> bool:
    """Whether to warn that summing/binning range is discarded at save time.

    Summing frames or sum-binning accumulates signal beyond a single frame's
    range, but an 8-bit save downconverts that accumulated range back to 8 bits,
    so the extra range is lost on disk. True when such a feature is active
    (count > 1) AND the active mode saves 8-bit -- the cue to pick a full-depth
    mode to keep the range.

    Args:
        feature_count: The sum or binning factor (1 or None means inactive).
        image_mode_value: The active image_mode (the SSOT value).

    Returns:
        True if the depth-loss warning should be shown.
    """
    if feature_count is None or feature_count <= 1:
        return False
    return resolve_image_mode(image_mode_value)['capture_depth'] == 8


def jpg_depth_warning_active(image_mode_value: str, output_formats: Iterable[OutputFormat]) -> bool:
    """Whether to warn that a JPG output does not keep the full-depth payload.

    A JPG is 8 bits, so in a full-depth mode the payload is kept only in a
    TIFF. True when the active mode keeps the payload's depth AND a JPG is
    among the selected output formats.

    Args:
        image_mode_value: The active image_mode (the SSOT value).
        output_formats: The selected output formats (live and sequenced).

    Returns:
        True if the JPG depth warning should be shown.
    """
    keeps_depth = resolve_image_mode(image_mode_value)['save_encoding'] != SAVE_ENCODING_8BIT
    return keeps_depth and OutputFormat.JPG in output_formats


@api_fields('summing', 'binning', 'jpg')
@dataclasses.dataclass(frozen=True)
class DepthAdvisories:
    """Which of the present settings save an image with fewer bits than it was taken with.

    LumaViewPro shows each as a hint beside its control: the channel's
    Sum, the binning, the output formats.

    Attributes:
        summing: The channel sums frames in an 8-bit mode, so the summed
            range is cut back to 8 bits when it is saved.
        binning: The camera bins in an 8-bit mode, so the binned range is
            cut back to 8 bits when it is saved.
        jpg: A JPG is among the output formats in a mode that keeps more
            than 8 bits, so a JPG keeps only 8 of them; a TIFF keeps all.
    """

    summing: bool
    binning: bool
    jpg: bool


def encoding_for_array(array: np.ndarray) -> str:
    """The save encoding for a derived data product that preserves its pixels.

    A projection / stitch / composite copies its inputs' values verbatim, so it
    saves them as-is rather than re-scaling: an 8-bit array stores 8bit, a
    right-aligned uint16 payload stores right_aligned (the depth tag, not a
    container-filling shift, carries the meaning). MSB-aligning here would alter
    the stored values relative to the right-aligned inputs the producer loaded.

    Args:
        array: The pixels about to be written.

    Returns:
        SAVE_ENCODING_8BIT for a uint8 array, SAVE_ENCODING_RIGHT_ALIGNED
        otherwise (a uint16 container holding a right-aligned payload).
    """
    if array.dtype == np.uint8:
        return SAVE_ENCODING_8BIT
    return SAVE_ENCODING_RIGHT_ALIGNED


def encoding_fills_container(save_encoding: str) -> bool:
    """Whether a save encoding left-justifies the payload to fill its container.

    The scaled (msb_aligned) and false-color (rgb) encodings both brighten a
    narrow payload to fill the 16-bit container so plain viewers render it
    bright; right_aligned and 8bit store the payload at its own width (the depth
    tag carries the scale). The false-color mode shares the scaled mode's
    brightening through this one predicate, so a false-color frame is brightened
    before it is colorized -- colorizing a still-narrow payload would store dark
    color that no plain viewer can show.
    """
    return save_encoding in (SAVE_ENCODING_MSB_ALIGNED, SAVE_ENCODING_RGB)


def migrate_legacy_settings(use_full_pixel_depth: bool, false_color_16bit: bool) -> str:
    """Map the two retiring settings keys onto a single image_mode value.

    8-bit capture has no 16-bit false color, so false_color_16bit is ignored
    when use_full_pixel_depth is False. No legacy combination maps to
    12bit_scaled -- that mode is new and reachable only by explicit selection.
    """
    if not use_full_pixel_depth:
        return ImageMode.EIGHT_BIT
    if false_color_16bit:
        return ImageMode.FALSE_COLOR_RGB
    return ImageMode.SCIENTIFIC


# Pixel formats that mean the camera can deliver a 12-bit payload. Match is
# format-exact: Mono12 / Mono12p (Pylon wire names) and Mono12g24IDS (the IDS
# packed 12-bit format) all qualify; Mono10g40IDS (10-bit packed) does NOT. A
# camera offering none (the FX2/MT9P031 in the LS560/620/720 streams only the
# top 8 bits) is asked for its 8-bit format in every mode, and a full-depth
# mode keeps what it delivers: 8 bits for a single frame, more for a sum.
_TWELVE_BIT_PIXEL_FORMATS = ('Mono12', 'Mono12p', 'Mono12g24IDS')


def available_modes() -> list[ImageMode]:
    """The image modes, in selector order: every one, on every camera.

    A mode is a save policy -- reduce to 8 bits, or keep the payload at the
    depth the frame has -- so every camera can honor every mode.
    """
    return list(ImageMode)


def select_capture_pixel_format(
    capture_depth: int, supported_pixel_formats: Iterable[str] | None
) -> str | None:
    """Choose a camera-native pixel format for a requested capture depth.

    Capability-based selection from the camera's actually-supported formats,
    so a caller never asks for a format the sensor lacks (the IMX676 exposes
    only Mono10/12 -- requesting bare 'Mono8' there logs a spurious
    'Unsupported pixel format' warning). 12-bit returns a supported 12-bit
    native; 8-bit prefers a native 8-bit format, else the lowest-bandwidth
    native the sensor offers (10-bit before 12-bit), with the 8-bit reduction
    done downstream. Returns None only when the camera reports no formats.
    """
    formats = tuple(supported_pixel_formats or ())
    if not formats:
        return None
    if capture_depth >= 12:
        for fmt in formats:
            if fmt in _TWELVE_BIT_PIXEL_FORMATS:
                return fmt
        # No 12-bit native present: an 8-bit camera in a full-depth mode
        # takes the format it has.
    for prefix in ('Mono8', 'Mono10', 'Mono12'):
        for fmt in formats:
            if fmt.startswith(prefix):
                return fmt
    return formats[0]


def migrate_settings_dict(settings: dict) -> bool:
    """Fold the two retiring keys into image_mode in-place, then drop them.

    A read of the file as loaded, before the template merge, and the one
    place the retired ``use_full_pixel_depth`` / ``false_color_16bit`` keys
    are read: an install saved with them (and no image_mode) keeps its
    capture/save choice instead of being reset to the merged-in default.
    Every other reader indexes the prepared store's ``image_mode``, which
    the merge fills and the writer's range check holds to a known mode.
    Returns whether the dict changed, so the caller can log the one-time
    migration.

    Args:
        settings: the loaded settings dict, mutated in place.

    Returns:
        True if image_mode was set or a legacy key was removed.
    """
    had_legacy = 'use_full_pixel_depth' in settings or 'false_color_16bit' in settings
    # The legacy keys, where present, are the person's choice. Without them a
    # mode present but unknown is the writer's rule to replace and report
    # after the merge, not a migration to coerce here.
    needs_mode = 'image_mode' not in settings or (
        had_legacy and settings['image_mode'] not in _MODE_TABLE
    )
    if not had_legacy and not needs_mode:
        return False
    if needs_mode:
        # A missing image_mode is a pre-consolidation install, migrated
        # silently from the legacy keys. A present-but-unrecognized value
        # beside them is a corrupt setting: surface it, because the
        # derivation below otherwise hides the data loss.
        if 'image_mode' in settings:
            logger.warning(
                f'[ImageMode] Stored image_mode {settings["image_mode"]!r} is not '
                'recognized; coercing to the legacy-derived default.'
            )
        settings['image_mode'] = migrate_legacy_settings(
            settings.get('use_full_pixel_depth', False),
            settings.get('false_color_16bit', False),
        )
    settings.pop('use_full_pixel_depth', None)
    settings.pop('false_color_16bit', None)
    return True
