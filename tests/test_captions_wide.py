"""Checks of the 1..100 count captions for the fixed-direction scale."""

import collections

from clipfam import captions
from clipfam import captions_wide
from clipfam import dotarrays


def test_wide_captions_cross_every_count_format_noun_and_template():
    records = captions_wide.wide_count_captions()

    assert len(records) == 19_200
    assert tuple(range(1, 101)) == captions_wide.WIDE_N_VALUES
    assert len({record.text for record in records}) == 19_200
    cells = collections.Counter((record.n, record.format) for record in records)
    assert set(cells) == {
        (n, number_format)
        for n in range(1, 101)
        for number_format in captions.FORMATS
    }
    assert set(cells.values()) == {96}
    assert {record.noun for record in records} == set(captions.OBJECT_NOUNS)
    assert {record.template_index for record in records} == set(range(6))


def test_wide_captions_are_ordered_by_count_format_noun_and_template():
    records = captions_wide.wide_count_captions()

    keys = [
        (
            record.n,
            captions.FORMATS.index(record.format),
            captions.OBJECT_NOUNS.index(record.noun),
            record.template_index,
        )
        for record in records
    ]
    assert keys == sorted(keys)


def test_numerals_follow_the_caption_module():
    records = captions_wide.wide_count_captions()

    assert all(
        record.numeral == captions.numeral(record.n, record.format)
        for record in records
    )
    by_key = {
        (r.n, r.format, r.noun, r.template_index): r.text for r in records
    }
    assert by_key[(25, "word", "leaf", 1)] == "a photo of twenty-five leaves"
    assert by_key[(100, "digit", "cup", 5)] == "100 cups on a plain background"
    assert by_key[(100, "word", "dog", 0)] == "one hundred dogs"


def test_singular_agreement_at_one_matches_count_captions():
    records = captions_wide.wide_count_captions()
    narrow = {
        (c.n, c.format, c.noun, captions.COUNT_TEMPLATES.index(c.template)): (
            c.text
        )
        for c in captions.count_captions()
        if c.noun in captions.OBJECT_NOUNS
    }

    wide = {
        (r.n, r.format, r.noun, r.template_index): r.text
        for r in records
        if r.n in dotarrays.N_VALUES
    }
    assert wide == narrow
    ones = [r.text for r in records if r.n == 1]
    assert "there is one apple" in ones
    assert "1 shoe on a plain background" in ones
    assert not any("there are" in text for text in ones)
    assert not any("apples" in text for text in ones)
    assert "there are 2 apples" in {r.text for r in records}
