import math
from pathlib import Path

import pandas as pd
import pytest

from clipfam import concepts

FIXTURES = Path(__file__).parent / "fixtures" / "data" / "counts"


def test_load_counts_selects_smallest_group_and_independent_maximum():
    table, report = concepts.load_counts(FIXTURES, "lemmatized")
    assert table.columns.tolist() == [
        "concept",
        "name",
        "group",
        "count",
        "log_count",
    ]
    assert table["concept"].tolist() == ["blue jay", "oak", "zero"]
    entry = table.set_index("concept").loc["blue jay"]
    assert entry["name"] == " blue_jay "
    assert entry["group"] == "small"
    assert entry["count"] == 7
    assert entry["log_count"] == pytest.approx(math.log1p(7))
    assert table.set_index("concept").loc["zero", "log_count"] == 0
    assert report["duplicates"] == {"blue jay": ["large", "small"]}
    assert report["count_conflicts"] == {"blue jay": {"large": 7, "small": 2}}


def test_wag_labels_map_without_stripping_genuine_name_suffixes():
    table, _ = concepts.load_counts(FIXTURES, "lemmatized")
    names = concepts.read_class_list(FIXTURES / "let_it_wag_class_list.txt")
    assert names == ("blue_jay", "oak")
    mapping, report = concepts.map_let_it_wag_labels(
        ["Blue_Jay_bird", "oak_flowers", "zero", "missing_aircraft", "oak_dog"],
        table,
    )
    assert mapping == {
        "Blue_Jay_bird": "blue jay",
        "oak_flowers": "oak",
        "zero": "zero",
    }
    assert report == {"unmatched": ["missing_aircraft", "oak_dog"]}


def test_wag_texture_suffix_maps_to_dtd_count_key():
    table, _ = concepts.load_counts(FIXTURES, "lemmatized")
    mapping, report = concepts.map_let_it_wag_labels(["oak_texture"], table)
    assert mapping == {"oak_texture": "oak"}
    assert report == {"unmatched": []}


GATE_COUNTS = Path(__file__).parent / "fixtures" / "data" / "gate_counts"
GATE_DATASETS = ("small", "large")


def test_load_counts_default_ignores_other_corpora(tmp_path):
    for path in FIXTURES.glob("*.json"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "small_cc12m_lemmatized_search_counts.json").write_text(
        '{"blue_jay": 99, "ash": 1}', encoding="utf-8"
    )
    expected, expected_report = concepts.load_counts(FIXTURES, "lemmatized")
    table, report = concepts.load_counts(tmp_path, "lemmatized")
    pd.testing.assert_frame_equal(table, expected)
    assert report == expected_report


def test_load_counts_reads_another_corpus_for_selected_datasets():
    table, report = concepts.load_counts(
        GATE_COUNTS, "lowercased", corpus="cc12m", datasets=GATE_DATASETS
    )
    assert table["concept"].tolist() == ["blue jay", "elm", "oak", "pine"]
    indexed = table.set_index("concept")
    assert indexed.loc["oak", "count"] == 2
    assert indexed.loc["oak", "group"] == "small"
    assert indexed.loc["pine", "group"] == "large"
    assert report["count_conflicts"] == {}
    assert report["duplicates"] == {
        "blue jay": ["large", "small"],
        "oak": ["large", "small"],
    }


def test_load_counts_reports_missing_selected_datasets():
    with pytest.raises(FileNotFoundError, match="absent"):
        concepts.load_counts(
            GATE_COUNTS,
            "lowercased",
            corpus="yfcc15m",
            datasets=("small", "absent"),
        )


def test_shared_counts_intersect_corpora_and_report_conflicts():
    table, report = concepts.load_shared_counts(
        GATE_COUNTS,
        "lowercased",
        corpora=("cc12m", "yfcc15m", "laion400m"),
        datasets=GATE_DATASETS,
        group_corpus="laion400m",
    )
    assert table.columns.tolist() == [
        "concept",
        "name",
        "group",
        "count_cc12m",
        "log_count_cc12m",
        "count_yfcc15m",
        "log_count_yfcc15m",
        "count_laion400m",
        "log_count_laion400m",
    ]
    assert table["concept"].tolist() == ["blue jay", "elm", "oak"]
    assert table["group"].tolist() == ["small", "large", "small"]
    assert table["count_laion400m"].tolist() == [9, 1, 3]
    assert table["count_yfcc15m"].tolist() == [5, 3, 1]
    assert table["count_cc12m"].tolist() == [1, 0, 2]
    assert table["log_count_laion400m"].tolist() == pytest.approx(
        [math.log1p(9), math.log1p(1), math.log1p(3)]
    )
    assert report["corpora"]["laion400m"]["count_conflicts"] == {
        "blue jay": {"large": 9, "small": 7}
    }
    assert report["corpora"]["yfcc15m"]["count_conflicts"] == {
        "elm": {"small": 3, "large": 2}
    }
    assert report["corpora"]["cc12m"]["count_conflicts"] == {}
    assert report["not_shared"] == {
        "cc12m": ["pine"],
        "yfcc15m": [],
        "laion400m": ["pine"],
    }
    assert report["group_disagreements"] == {
        "blue jay": {
            "cc12m": "small",
            "yfcc15m": "large",
            "laion400m": "small",
        },
        "elm": {"cc12m": "large", "yfcc15m": "small", "laion400m": "large"},
    }


def test_shared_counts_require_the_group_corpus():
    with pytest.raises(ValueError, match="group corpus"):
        concepts.load_shared_counts(
            GATE_COUNTS,
            "lowercased",
            corpora=("cc12m",),
            datasets=GATE_DATASETS,
            group_corpus="laion400m",
        )
