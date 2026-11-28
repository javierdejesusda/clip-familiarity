"""Derives lexical features from WordNet and general word frequency."""

from collections.abc import Iterable
import pathlib
from typing import Any

import nltk
import nltk.corpus
import pandas as pd
import wordfreq


def _load_wordnet(data_dir: pathlib.Path) -> Any:
    directory = str(data_dir.resolve())
    if directory not in nltk.data.path:
        nltk.data.path.insert(0, directory)
    for resource in ("corpora/wordnet", "corpora/wordnet.zip"):
        try:
            nltk.data.find(resource)
        except LookupError:
            continue
        break
    else:
        data_dir.mkdir(parents=True, exist_ok=True)
        nltk.download(
            "wordnet", download_dir=directory, quiet=True, raise_on_error=True
        )
    return nltk.corpus.wordnet


def wordnet_features(
    concepts: Iterable[str], data_dir: str | pathlib.Path = "data/nltk_data"
) -> pd.DataFrame:
    """Computes lexical controls with head-noun imputation.

    Args:
        concepts: Concept names in the desired row order.
        data_dir: Where to download WordNet if it is not already available.

    Returns:
        DataFrame with depth, polysemy, supersense, has_synset (full-name noun
        match), and has_head_synset (head-noun match only). If the full name
        has no match, use the last token for depth, polysemy and supersense.
        If neither matches, return zero depth and polysemy and no supersense.
    """
    wordnet = _load_wordnet(pathlib.Path(data_dir))
    rows = []
    for concept in concepts:
        tokens = concept.lower().replace("_", " ").split()
        synsets = wordnet.synsets("_".join(tokens), pos="n")
        has_synset = bool(synsets)
        if not has_synset and len(tokens) > 1:
            synsets = wordnet.synsets(tokens[-1], pos="n")
        depth = synsets[0].min_depth() if synsets else 0
        supersense = synsets[0].lexname() if synsets else None
        has_head_synset = not has_synset and bool(synsets)
        rows.append(
            (depth, len(synsets), supersense, has_synset, has_head_synset)
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "depth",
            "polysemy",
            "supersense",
            "has_synset",
            "has_head_synset",
        ],
    )
    return table.astype(
        {
            "depth": "int64",
            "polysemy": "int64",
            "has_synset": "bool",
            "has_head_synset": "bool",
        }
    )


def word_frequency(concepts: Iterable[str]) -> pd.DataFrame:
    """Looks up general English word frequency on the Zipf scale.

    Args:
        concepts: Normalized concept names in the desired row order.

    Returns:
        DataFrame with word_frequency, the Zipf frequency of the whole name
        under wordfreq's own tokenization and phrase handling, and
        has_word_frequency, whether that frequency is above zero.
    """
    values = [wordfreq.zipf_frequency(concept, "en") for concept in concepts]
    return pd.DataFrame(
        {
            "word_frequency": pd.Series(values, dtype="float64"),
            "has_word_frequency": pd.Series(
                [value > 0 for value in values], dtype="bool"
            ),
        }
    )
