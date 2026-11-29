"""Checks of the caption sets."""

import collections

from clipfam import captions
from clipfam import dotarrays

_TEMPLATES = (
    "{n} {noun}",
    "a photo of {n} {noun}",
    "an image of {n} {noun}",
    "there are {n} {noun}",
    "a picture with {n} {noun}",
    "{n} {noun} on a plain background",
)


def test_noun_sets_are_disjoint_and_sized():
    assert captions.SHAPE_NOUNS == dotarrays.SHAPES
    assert len(captions.OBJECT_NOUNS) == 16
    assert len(set(captions.OBJECT_NOUNS)) == 16
    shape_forms = set(captions.SHAPE_NOUNS) | {
        captions.PLURALS[noun] for noun in captions.SHAPE_NOUNS
    }
    object_forms = set(captions.OBJECT_NOUNS) | {
        captions.PLURALS[noun] for noun in captions.OBJECT_NOUNS
    }
    assert shape_forms.isdisjoint(object_forms)
    assert captions.NOUNS == captions.SHAPE_NOUNS + captions.OBJECT_NOUNS


def test_numeral_is_the_digit_string_or_the_number_word():
    assert captions.numeral(7, "digit") == "7"
    assert captions.numeral(7, "word") == "seven"
    assert captions.numeral(25, "word") == "twenty-five"


def test_number_words_are_spelled_out():
    assert [captions.number_word(n) for n in dotarrays.N_VALUES] == [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "thirteen",
        "sixteen",
        "twenty",
        "twenty-five",
        "thirty-two",
        "forty",
        "fifty",
        "sixty-four",
        "eighty",
        "one hundred",
    ]


def test_count_captions_cross_n_format_noun_and_template():
    records = captions.count_captions()
    assert len(records) == 5760
    assert captions.COUNT_TEMPLATES == _TEMPLATES
    assert len({r.text for r in records}) == 5760
    keys = {(r.n, r.format, r.noun, r.template) for r in records}
    assert len(keys) == 5760
    assert {r.n for r in records} == set(dotarrays.N_VALUES)
    assert {r.format for r in records} == {"digit", "word"}
    assert {r.noun for r in records} == set(captions.NOUNS)
    assert {r.template for r in records} == set(_TEMPLATES)
    assert {r.kind for r in records} == {"count"}
    assert all(r.label is None for r in records)
    kinds = collections.Counter(r.noun_kind for r in records)
    assert kinds == {"shape": 1920, "object": 3840}


def test_count_captions_agree_in_number():
    records = {
        (r.n, r.format, r.noun, r.template): r.text
        for r in captions.count_captions()
    }
    assert records[(1, "digit", "dot", "{n} {noun}")] == "1 dot"
    assert records[(1, "word", "leaf", "there are {n} {noun}")] == (
        "there is one leaf"
    )
    assert records[(2, "word", "leaf", "there are {n} {noun}")] == (
        "there are two leaves"
    )
    assert records[(25, "digit", "cross", "a photo of {n} {noun}")] == (
        "a photo of 25 crosses"
    )
    assert records[
        (100, "word", "star", "{n} {noun} on a plain background")
    ] == ("one hundred stars on a plain background")
    for r in captions.count_captions():
        words = r.text.split()
        if r.n == 1:
            assert r.noun in words
            assert captions.PLURALS[r.noun] not in words
            assert "are" not in words
        else:
            assert captions.PLURALS[r.noun] in words
            assert "is" not in words


def test_readout_captions_use_the_phrases_and_are_never_counts():
    records = captions.readout_captions()
    assert captions.READOUT_PHRASES == (
        "a couple of",
        "a few",
        "several",
        "a dozen",
        "dozens of",
        "many",
        "hundreds of",
        "about 10",
        "about 20",
        "about 50",
        "about 100",
    )
    assert len(records) == 11 * 24 * 6
    assert {r.label for r in records} == set(captions.READOUT_PHRASES)
    assert all(r.n is None and r.kind == "readout" for r in records)
    assert {r.format for r in records} == {"phrase"}
    texts = {r.text for r in records}
    assert "there are a few apples" in texts
    assert "a photo of about 50 hearts" in texts
    assert "a dozen dots on a plain background" in texts


def test_plural_controls_pair_bare_singular_and_plural_nouns():
    records = captions.plural_captions()
    assert len(records) == 48
    assert {r.kind for r in records} == {"plural"}
    by_format = collections.defaultdict(set)
    for r in records:
        by_format[r.format].add(r.text)
        assert r.n is None
    assert by_format["singular"] == set(captions.NOUNS)
    assert by_format["plural"] == {captions.PLURALS[n] for n in captions.NOUNS}


def test_label_controls_put_n_in_non_count_contexts():
    records = captions.label_captions()
    assert captions.LABEL_TEMPLATES == (
        "page {n}",
        "room {n}",
        "the number {n}",
    )
    assert len(records) == 20 * 2 * 3
    assert {r.kind for r in records} == {"label"}
    assert all(r.noun is None for r in records)
    texts = {(r.n, r.format, r.template): r.text for r in records}
    assert texts[(1, "word", "page {n}")] == "page one"
    assert texts[(64, "digit", "the number {n}")] == "the number 64"
    assert texts[(100, "word", "room {n}")] == "room one hundred"
