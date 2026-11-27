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
    """Computes lexical controls with head-noun imputation.

    Args:
        concepts: Concept names in the desired row order.
        data_dir: Where to download WordNet if it is not already available.

    Returns:
        DataFrame with depth, polysemy, supersense and has_synset. The indicator
        identifies full-name noun matches. If the full name has no match, use
        the last token for depth and polysemy, or zero if it also has no match.
        Supersense describes the full name only.
    """
    wordnet = _load_wordnet(pathlib.Path(data_dir))
    rows = []
    for concept in concepts:
        tokens = concept.lower().replace("_", " ").split()
        synsets = wordnet.synsets("_".join(tokens), pos="n")
        has_synset = bool(synsets)
        supersense = synsets[0].lexname() if has_synset else None
        if not has_synset and len(tokens) > 1:
            synsets = wordnet.synsets(tokens[-1], pos="n")
        depth = synsets[0].min_depth() if synsets else 0
        rows.append((depth, len(synsets), supersense, has_synset))
    table = pd.DataFrame(
        rows, columns=["depth", "polysemy", "supersense", "has_synset"]
    )
    return table.astype(
        {"depth": "int64", "polysemy": "int64", "has_synset": "bool"}
    )
