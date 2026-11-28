import math
from pathlib import Path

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
