# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A number a person typed in a box is read as the box holds it, by ``finite_number.typed_number``.

The one parse of a typed number: surrounding spaces stripped, a leading sign
read, an empty box None; a whole number through ``whole_number_in``, so
digits ``int`` will not take are refused rather than raised on; a decimal
through ``float``, judged finite, since ``float`` reads ``'nan'`` and
``'inf'``. A text that spells no number of the box's kind is refused
``not_a_number``, naming the box.
"""

from _lumascope.modules.exceptions import ArgumentRefusedError
from _lumascope.modules.finite_number import typed_number


def test_a_box_reads_its_number_whole_or_decimal_signed_and_spaced_and_none_when_empty():
    read = {
        (' 3', True): 3,
        ('+3', True): 3,
        ('-3', True): -3,
        ('2.5', False): 2.5,
        (' -0.25 ', False): -0.25,
        ('7', False): 7.0,
        ('', True): None,
        ('   ', False): None,
    }

    assert {case: typed_number(case[0], 'Box', integer=case[1]) for case in read} == read


def test_a_text_that_spells_no_number_of_its_kind_is_refused_naming_the_box():
    refused = {}
    for text, integer in (
        ('abc', True),
        ('2.5', True),
        ('\u00b2', True),
        ('-', True),
        ('nan', False),
        ('inf', False),
        ('-infinity', False),
        ('1e', False),
    ):
        try:
            typed_number(text, 'Box', integer=integer)
        except ArgumentRefusedError as refusal:
            refused[text] = (refusal.reason, refusal.argument, refusal.value)
    assert refused == {
        text: ('not_a_number', 'Box', text)
        for text in ('abc', '2.5', '\u00b2', '-', 'nan', 'inf', '-infinity', '1e')
    }
