"""Builds the count captions of the fixed-direction scale analysis.

Every integer N from 1 to 100 in digit and word format, crossed with the 16
object nouns and the 6 count templates: 19,200 captions. The text of each
caption follows `captions.count_captions`, which stays untouched: nouns are
singular at N = 1, where "there are" also becomes "there is".
"""

import dataclasses

from clipfam import captions

WIDE_N_VALUES: tuple[int, ...] = tuple(range(1, 101))


@dataclasses.dataclass(frozen=True)
class WideCaption:
    """One count caption of the 1..100 set.

    Attributes:
        text: The caption.
        n: The count it states, from 1 to 100.
        format: "digit" or "word".
        noun: The singular object noun.
        template_index: Position of the template in
            `captions.COUNT_TEMPLATES`.
        numeral: The count as written in the caption, such as "25" or
            "twenty-five", for token counts and word frequencies.
    """

    text: str
    n: int
    format: str
    noun: str
    template_index: int
    numeral: str


def wide_count_captions() -> list[WideCaption]:
    """Builds the 1..100 count captions with the object nouns.

    Returns:
        19,200 captions ordered by N, format, noun and template.
    """
    records = []
    for n in WIDE_N_VALUES:
        for number_format in captions.FORMATS:
            written = captions.numeral(n, number_format)
            for noun in captions.OBJECT_NOUNS:
                for index, template in enumerate(captions.COUNT_TEMPLATES):
                    filled = template
                    if n == 1:
                        filled = filled.replace("there are", "there is")
                    records.append(
                        WideCaption(
                            text=filled.format(
                                n=written,
                                noun=noun if n == 1 else captions.PLURALS[noun],
                            ),
                            n=n,
                            format=number_format,
                            noun=noun,
                            template_index=index,
                            numeral=written,
                        )
                    )
    return records
