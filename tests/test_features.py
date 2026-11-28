from types import SimpleNamespace

import pandas as pd

from clipfam import features


def test_wordnet_features_use_first_noun_depth_and_all_noun_senses(
    tmp_path, monkeypatch
):
    calls = []

    def synsets(name, pos):
        calls.append((name, pos))
        if name in {"sea_lion", "lion"}:
            return [
                SimpleNamespace(
                    min_depth=lambda: 8, lexname=lambda: "noun.animal"
                ),
                SimpleNamespace(
                    min_depth=lambda: 2, lexname=lambda: "noun.object"
                ),
            ]
        return []

    monkeypatch.setattr(
        features, "_load_wordnet", lambda _: SimpleNamespace(synsets=synsets)
    )
    table = features.wordnet_features(
        ["sea lion", "blue lion", "unknown"], tmp_path
    )
    assert calls == [
        ("sea_lion", "n"),
        ("blue_lion", "n"),
        ("lion", "n"),
        ("unknown", "n"),
    ]
    assert table["depth"].tolist() == [8, 8, 0]
    assert table["polysemy"].tolist() == [2, 2, 0]
    assert table["has_synset"].tolist() == [True, False, False]
    assert table["has_head_synset"].tolist() == [False, True, False]
    assert table.loc[0:1, "supersense"].tolist() == ["noun.animal"] * 2
    assert pd.isna(table.loc[2, "supersense"])


def test_wordnet_downloads_to_configured_directory_on_first_use(
    tmp_path, monkeypatch
):
    calls = []

    def find(resource):
        if not calls:
            raise LookupError(resource)
        return resource

    def download(name, download_dir, quiet, raise_on_error):
        calls.append((name, download_dir, quiet, raise_on_error))
        return True

    monkeypatch.setattr(features.nltk.data, "find", find)
    monkeypatch.setattr(features.nltk.data, "path", [])
    monkeypatch.setattr(features.nltk, "download", download)
    monkeypatch.setattr(features.nltk.corpus, "wordnet", object())
    features._load_wordnet(tmp_path)
    features._load_wordnet(tmp_path)
    assert calls == [("wordnet", str(tmp_path), True, True)]
    assert features.nltk.data.path == [str(tmp_path)]
