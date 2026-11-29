"""Builds the caption sets for the number axis study.

Count captions cross every N of the image grid with digit and word formats,
24 nouns and 6 templates. Read-out phrases name approximate quantities and
are never used to fit a direction. Two control sets carry number without
counting: bare singular against plural nouns, and N used as a label.
"""

import dataclasses

from clipfam import dotarrays

SHAPE_NOUNS: tuple[str, ...] = dotarrays.SHAPES
OBJECT_NOUNS: tuple[str, ...] = (
    "apple",
    "ball",
    "bird",
    "boat",
    "book",
    "car",
    "chair",
    "coin",
    "cup",
    "dog",
    "flower",
    "key",
    "leaf",
    "pencil",
    "shoe",
    "tree",
)
"""Nouns of objects that never appear in the images."""

NOUNS: tuple[str, ...] = SHAPE_NOUNS + OBJECT_NOUNS
PLURALS: dict[str, str] = {
    noun: {"cross": "crosses", "leaf": "leaves"}.get(noun, noun + "s")
    for noun in NOUNS
}

COUNT_TEMPLATES: tuple[str, ...] = (
    "{n} {noun}",
    "a photo of {n} {noun}",
    "an image of {n} {noun}",
    "there are {n} {noun}",
    "a picture with {n} {noun}",
    "{n} {noun} on a plain background",
)
READOUT_PHRASES: tuple[str, ...] = (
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
LABEL_TEMPLATES: tuple[str, ...] = ("page {n}", "room {n}", "the number {n}")
FORMATS: tuple[str, ...] = ("digit", "word")

_ONES = (
    "zero",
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
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


@dataclasses.dataclass(frozen=True)
class Caption:
    """One caption and what it encodes.

    Attributes:
        text: The caption.
        kind: "count", "readout", "plural" or "label".
        n: The number it states, or None for read-out and plural captions.
        label: The read-out phrase, or None.
        noun: The singular noun, or None for label captions.
        noun_kind: "shape" or "object", or None for label captions.
        format: "digit" or "word" for numbers, "phrase" for read-outs, and
            "singular" or "plural" for the plural controls.
        template: The template the text was filled from.
    """

    text: str
    kind: str
    n: int | None
    label: str | None
    noun: str | None
    noun_kind: str | None
    format: str
    template: str


def number_word(n: int) -> str:
    """Spells out an integer from 1 to 100.

    Args:
        n: The integer.

    Returns:
        Its English name, such as "twenty-five" or "one hundred".

    Raises:
        ValueError: If n is outside 1 to 100.
    """
    if not 1 <= n <= 100:
        raise ValueError(f"no number word for {n}")
    if n == 100:
        return "one hundred"
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def numeral(n: int, number_format: str) -> str:
    """Writes a count the way a caption states it.

    Args:
        n: The count, from 1 to 100.
        number_format: "digit" for the digit string, any other format for
            the number word.

    Returns:
        "7" for the digit format, "seven" otherwise.
    """
    return str(n) if number_format == "digit" else number_word(n)


def _noun_kind(noun: str) -> str:
    return "shape" if noun in SHAPE_NOUNS else "object"


def count_captions() -> list[Caption]:
    """Builds the count captions.

    Nouns are singular at N = 1, where "there are" also becomes "there is".

    Returns:
        5,760 captions ordered by N, format, noun and template.
    """
    records = []
    for n in dotarrays.N_VALUES:
        for number_format in FORMATS:
            for noun in NOUNS:
                for template in COUNT_TEMPLATES:
                    filled = template
                    if n == 1:
                        filled = filled.replace("there are", "there is")
                    text = filled.format(
                        n=numeral(n, number_format),
                        noun=noun if n == 1 else PLURALS[noun],
                    )
                    records.append(
                        Caption(
                            text=text,
                            kind="count",
                            n=n,
                            label=None,
                            noun=noun,
                            noun_kind=_noun_kind(noun),
                            format=number_format,
                            template=template,
                        )
                    )
    return records


def readout_captions() -> list[Caption]:
    """Builds the read-out captions, the phrases in the count templates.

    Returns:
        1,584 captions ordered by phrase, noun and template.
    """
    return [
        Caption(
            text=template.format(n=phrase, noun=PLURALS[noun]),
            kind="readout",
            n=None,
            label=phrase,
            noun=noun,
            noun_kind=_noun_kind(noun),
            format="phrase",
            template=template,
        )
        for phrase in READOUT_PHRASES
        for noun in NOUNS
        for template in COUNT_TEMPLATES
    ]


def plural_captions() -> list[Caption]:
    """Builds the plural control: each noun bare, singular and plural.

    Returns:
        48 captions ordered by noun, singular first.
    """
    return [
        Caption(
            text=noun if grammatical == "singular" else PLURALS[noun],
            kind="plural",
            n=None,
            label=None,
            noun=noun,
            noun_kind=_noun_kind(noun),
            format=grammatical,
            template="{noun}",
        )
        for noun in NOUNS
        for grammatical in ("singular", "plural")
    ]


def label_captions() -> list[Caption]:
    """Builds the label control, where N names a thing instead of a count.

    Returns:
        120 captions ordered by N, format and template.
    """
    return [
        Caption(
            text=template.format(n=numeral(n, number_format)),
            kind="label",
            n=n,
            label=None,
            noun=None,
            noun_kind=None,
            format=number_format,
            template=template,
        )
        for n in dotarrays.N_VALUES
        for number_format in FORMATS
        for template in LABEL_TEMPLATES
    ]
