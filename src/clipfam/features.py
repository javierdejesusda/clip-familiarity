"""Derives lexical features from the first WordNet noun sense."""

from collections.abc import Iterable
import pathlib
from typing import Any

import nltk
import nltk.corpus
import pandas as pd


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
    """Computes specificity, noun polysemy, and first noun supersense.

    Args:
        concepts: Concept names in the desired row order.
        data_dir: Where to download WordNet if it is not already available.

    Returns:
        DataFrame with depth, polysemy, and supersense columns. Depth is the
        minimum hypernym depth of the first noun sense. Without a noun sense,
        polysemy is zero and depth and supersense are missing.
    """
    wordnet = _load_wordnet(pathlib.Path(data_dir))
    rows = []
    for concept in concepts:
        lemma = "_".join(concept.lower().split())
        synsets = wordnet.synsets(lemma, pos="n")
        if synsets:
            rows.append(
                (synsets[0].min_depth(), len(synsets), synsets[0].lexname())
            )
        else:
            rows.append((None, 0, None))
    table = pd.DataFrame(rows, columns=["depth", "polysemy", "supersense"])
    return table.astype({"depth": "Int64", "polysemy": "int64"})
