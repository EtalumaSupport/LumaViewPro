# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

"""How many bits a sum of pixel values carries.

Here, in the layer every other layer may import, because a driver states the
depth of a frame it makes a sum, and may not import ``modules``.
"""


def summed_significant_bits(frames_summed: int, frame_bits: int) -> int:
    """The depth a sum of frames is tagged with: the bits its largest value needs.

    A sum of N frames of b bits reaches N x (2^b - 1), so that is the range its
    file claims -- 10 bits for four 8-bit frames, 14 for four 12-bit ones --
    up to the 16-bit container the sum is stored in, where it saturates. A
    single frame is its own depth. Tagging a sum with the container width
    instead would scale it against a range it never reaches and render it
    near-black wherever the tag sets the scale. A binned block's pixels
    summed into one are counted as frames are.

    Args:
        frames_summed: How many frames the sum holds; 1 for a single frame.
        frame_bits: The depth of each summed frame, as delivered.

    Returns:
        The significant bits the summed frame carries.
    """
    if frames_summed < 1:
        raise ValueError(f'a frame holds at least one capture, not {frames_summed}')
    return min(16, (frames_summed * ((1 << frame_bits) - 1)).bit_length())
