# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.
"""Every title a person reads is in Title Case: every outcome's, every run ending's.

A title crosses the wire on every problem and every ``Notification``, so a
client that shows one, or matches it, sees the register. Before the freeze
23 titles were in sentence case beside some 400 in Title Case
('Exposure at the maximum' beside 'Camera Did Not Answer'), with no rule a
new title could be held to.

The rule: the first and the last word, and every word between that is not
a small word, begin with a capital, and so does each part of a hyphenated
word ('Auto-Gain'); a small word -- an article, a short preposition or
conjunction -- between them is lower case ('Position Out of Range',
'One Objective at a Time'). A word that begins with no letter is not judged.

The titles are each outcome class's own (``title``, or ``titles`` for a
class whose title differs by reason) and each run ending's heading
(``ENDING_TITLES``).
"""

from _lumascope.modules.run_outcome import ENDING_TITLES
from tests.api_reference import outcome_classes
from tests.ast_seams import Words

SMALL_WORDS = Words(
    {
        'a',
        'an',
        'the',
        'and',
        'or',
        'of',
        'in',
        'on',
        'at',
        'to',
        'for',
        'by',
        'as',
        'from',
        'with',
        'per',
        'via',
    }
)


def _titles():
    """``{where: title}`` for every outcome class's own title and every run ending's."""
    found = {}
    for name, cls in outcome_classes().items():
        by_reason = cls.__dict__.get('titles')
        if by_reason:
            found.update(
                {f'{name}.titles[{reason!r}]': title for reason, title in by_reason.items()}
            )
        elif isinstance(cls.__dict__.get('title'), str):
            found[name] = cls.__dict__['title']
    found.update({f'RunEndReason({reason!r})': title for reason, title in ENDING_TITLES.items()})
    return found


def _miscased(title):
    """The words of ``title`` the rule would spell otherwise."""
    words = title.replace(' -- ', ' ').split()
    wrong = []
    for i, word in enumerate(words):
        if not word[0].isalpha():
            continue
        between = 0 < i < len(words) - 1
        if between and word.lower() in SMALL_WORDS:
            if word != word.lower():
                wrong.append(word)
        elif any(part and part[0].islower() for part in word.split('-')):
            wrong.append(word)
    return wrong


def test_every_title_is_in_title_case():
    titles = _titles()
    assert len(titles) > 100, f'the walk found {len(titles)} titles; it reads the wrong set'
    offenders = {
        where: (title, wrong) for where, title in titles.items() if (wrong := _miscased(title))
    }
    assert not offenders, (
        'a title is not in Title Case (capitalize each word and each part of a hyphenated '
        'word; a small word between the first and last is lower case): '
        + '; '.join(
            f'{where} {title!r}: {wrong}' for where, (title, wrong) in sorted(offenders.items())
        )
    )
