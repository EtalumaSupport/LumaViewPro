# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""A refusal's words are a sentence for a person, with no machine code in them; the code stays in its own field.

``DiagnosticRefusedError`` built its words as ``'<reason>: <sentence>'``, so
a person read ``scope_held:`` before the sentence; ``CompositeFailedError``
raised by ``run_composite`` read ``no composite was produced (merge_raised)``.
Each now says a sentence, its reason in ``reason``. The composite's words are
its type's, per reason, the same from every raise.
"""

from _lumascope.modules.exceptions import CompositeFailedError, DiagnosticRefusedError


def _a_sentence_without(words: str, code: str) -> bool:
    return code not in words and words[:1].isupper() and words.endswith('.')


def test_every_composite_failure_and_a_diagnostic_refusal_say_a_sentence_without_their_code():
    said = {reason: str(CompositeFailedError(reason)) for reason in CompositeFailedError.causes}
    diagnostic = DiagnosticRefusedError(
        'scope_held',
        'A run is using the microscope. Please let it finish, then start the diagnostic.',
    )
    said[f'diagnostic {diagnostic.reason}'] = str(diagnostic)

    wrong = {
        reason: words
        for reason, words in said.items()
        if not _a_sentence_without(words, reason.removeprefix('diagnostic '))
    }
    assert wrong == {}
    assert diagnostic.reason == 'scope_held'
