"""Tests for the real-benchmark loaders, the noun-phrase rule and prompts."""

import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
from pyarrow import parquet
import pytest

from clipfam import captions
from clipfam import features
from clipfam import phase3_registry as p3
from clipfam import realbench

_IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
_MEMO_STOP = (
    "are, is, were, was, do, does, did, can, could, have, has, had, will,"
    " would, should, in, on, at, of, that, who, which, with, shown, pictured,"
    " visible, appear, appears, there, here, you, we, they, it"
)
_MEMO_EXCLUDED = "the, a, an, s, t, or, not"
_SINGULAR = {
    "dogs": "dog",
    "cars": "car",
    "zebras": "zebra",
    "people": "people",
    "giraffes": "giraffe",
    "birds": "bird",
}


@pytest.fixture
def wordnet_dirs(monkeypatch: pytest.MonkeyPatch) -> list[pathlib.Path]:
    """Replaces WordNet with a small morphy table and records load calls."""
    calls: list[pathlib.Path] = []

    def load(data_dir: pathlib.Path) -> Any:
        calls.append(data_dir)
        return SimpleNamespace(
            morphy=lambda token, pos: (
                _SINGULAR.get(token) if pos == "n" else None
            )
        )

    monkeypatch.setattr(features, "_load_wordnet", load)
    return calls


@pytest.fixture
def no_whole_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails any attempt to load a whole parquet file into memory."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("whole-file read")

    monkeypatch.setattr(parquet, "read_table", refuse)
    monkeypatch.setattr(parquet.ParquetFile, "read", refuse)


def _write(path: pathlib.Path, columns: dict[str, pa.Array]) -> pathlib.Path:
    parquet.write_table(pa.table(columns), path, row_group_size=1)
    assert parquet.ParquetFile(path).metadata.num_row_groups > 1
    return path


def _pixmo(
    path: pathlib.Path, rows: list[tuple[bytes, str, int, str]]
) -> pathlib.Path:
    return _write(
        path,
        {
            "image_url": pa.array(["u"] * len(rows), pa.string()),
            "image_sha256": pa.array([row[1] for row in rows], pa.string()),
            "count": pa.array([row[2] for row in rows], pa.int32()),
            "label": pa.array([row[3] for row in rows], pa.string()),
            "image": pa.array(
                [{"bytes": row[0], "path": None} for row in rows], _IMAGE
            ),
            "question": pa.array(["q"] * len(rows), pa.string()),
            "answer": pa.array(["a"] * len(rows), pa.string()),
        },
    )


def _messages(question: str) -> str:
    return json.dumps(
        [
            {"role": "user", "content": f"<image>\n{question}"},
            {"role": "assistant", "content": "7"},
        ]
    )


def _tallyqa(
    path: pathlib.Path, rows: list[tuple[bytes, str, str, bool | None]]
) -> pathlib.Path:
    return _write(
        path,
        {
            "id": pa.array([str(i) for i in range(len(rows))], pa.string()),
            "media": pa.array(
                [[{"bytes": row[0], "path": None}] for row in rows],
                pa.list_(_IMAGE),
            ),
            "messages": pa.array([_messages(row[1]) for row in rows]),
            "answer": pa.array([row[2] for row in rows], pa.string()),
            "question_type": pa.array(["simple"] * len(rows), pa.string()),
            "is_simple": pa.array([row[3] for row in rows], pa.bool_()),
            "data_source": pa.array(["vg"] * len(rows), pa.string()),
        },
    )


def _countbench(
    path: pathlib.Path, rows: list[tuple[bytes, str, int]]
) -> pathlib.Path:
    return _write(
        path,
        {
            "image": pa.array(
                [{"bytes": row[0], "path": "x.png"} for row in rows], _IMAGE
            ),
            "text": pa.array(["t"] * len(rows), pa.string()),
            "question": pa.array([row[1] for row in rows], pa.string()),
            "number": pa.array([row[2] for row in rows], pa.int32()),
        },
    )


def _sha(data: bytes) -> str:
    return p3.image_sha256(data)


@pytest.mark.parametrize(
    ("question", "phrase"),
    [
        ("How many people are in the photo?", "people"),
        ("How many giraffes?", "giraffes"),
        ("how many giraffes", "giraffes"),
        ("How many red cars", "red cars"),
        ("How many zebras can you see?", "zebras"),
        ("How many birds on the wire?", "birds"),
        ("HOW   MANY dogs,  shown here", "dogs"),
        ("How many 3-legged stools?", "legged stools"),
        ("How many big red buses are visible?", "big red buses"),
    ],
)
def test_noun_phrase_keeps_the_tokens_before_stop_or_the_end(
    question: str, phrase: str
) -> None:
    assert realbench.noun_phrase(question) == (phrase, None)


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("What number of dogs are there?", "not_how_many"),
        ("Many dogs, how many?", "not_how_many"),
        ("How manydogs", "not_how_many"),
        ("how", "not_how_many"),
        ("How many are there?", "empty_phrase"),
        ("How many?", "empty_phrase"),
        ("How many of the dogs are white?", "empty_phrase"),
        ("How many big red double decker buses", "too_long"),
        ("How many the dogs", "excluded_token"),
        ("How many a dog", "excluded_token"),
        ("How many an apple", "excluded_token"),
        ("How many people's hats are there?", "excluded_token"),
        ("How many don't sit", "excluded_token"),
        ("How many cats or dogs?", "excluded_token"),
        ("How many not white", "excluded_token"),
    ],
)
def test_noun_phrase_reports_each_drop_condition(
    question: str, reason: str
) -> None:
    assert reason in realbench.DROP_REASONS
    assert realbench.noun_phrase(question) == (None, reason)


def test_stop_and_excluded_lists_match_the_design() -> None:
    assert frozenset(_MEMO_STOP.split(", ")) == realbench.STOP
    assert frozenset(_MEMO_EXCLUDED.split(", ")) == realbench.EXCLUDED_TOKENS
    assert realbench.MAX_PHRASE_TOKENS == 3
    for stop in realbench.STOP:
        assert realbench.noun_phrase(f"How many dogs {stop} cats") == (
            "dogs",
            None,
        )


def test_singular_phrase_uses_wordnet_on_the_last_token(
    wordnet_dirs: list[pathlib.Path],
) -> None:
    assert realbench.singular_phrase("red cars", data_dir="nl") == "red car"
    assert realbench.singular_phrase("people") == "person"
    assert realbench.singular_phrase("tall people") == "tall person"
    assert realbench.singular_phrase("ballons") == "ballons"
    assert wordnet_dirs[0] == pathlib.Path("nl")
    assert wordnet_dirs[1] == pathlib.Path(realbench.DEFAULT_NLTK_DIR)


def test_scan_pixmo_streams_items_with_slash_labels_and_hash_flags(
    tmp_path: pathlib.Path, no_whole_reads: None
) -> None:
    first = _pixmo(
        tmp_path / "a.parquet",
        [
            (b"i0", _sha(b"i0"), 2, "people"),
            (b"i1", _sha(b"i1"), 5, "cups/mugs"),
            (b"i2", "0" * 64, 3, "ballons"),
        ],
    )
    second = _pixmo(
        tmp_path / "b.parquet",
        [
            (b"i3", _sha(b"i3"), 10, "strawberrys"),
            (b"i4", "f" * 64, 7, "people"),
        ],
    )

    scan = realbench.scan_pixmo([first, second], "pixmo-test", batch_size=1)

    assert scan.benchmark == "pixmo-test"
    assert scan.items == (
        p3.CountItem(_sha(b"i0"), "people", 2, "people", "pixmo-test"),
        p3.CountItem(_sha(b"i1"), "cups or mugs", 5, "cups/mugs", "pixmo-test"),
        p3.CountItem(_sha(b"i2"), "ballons", 3, "ballons", "pixmo-test"),
        p3.CountItem(
            _sha(b"i3"), "strawberrys", 10, "strawberrys", "pixmo-test"
        ),
        p3.CountItem(_sha(b"i4"), "people", 7, "people", "pixmo-test"),
    )
    assert scan.hash_mismatches == (2, 4)
    assert scan.rows_read == 5
    assert scan.rows_considered == 5
    assert scan.dropped_count == 0
    assert scan.retention == 1.0
    assert scan.rows_merged == 0
    assert scan.rows_conflicting == 0


def test_scan_pixmo_rejects_a_non_pixmo_key(tmp_path: pathlib.Path) -> None:
    path = _pixmo(
        tmp_path / "a.parquet",
        [(b"i0", _sha(b"i0"), 2, "people"), (b"i1", _sha(b"i1"), 3, "dogs")],
    )
    with pytest.raises(ValueError, match="PixMo"):
        realbench.scan_pixmo([path], "tallyqa-simple")
    with pytest.raises(ValueError, match="batch_size"):
        realbench.scan_pixmo([path], "pixmo-val", batch_size=0)


def test_scan_tallyqa_filters_parses_merges_and_drops_conflicts(
    tmp_path: pathlib.Path,
    wordnet_dirs: list[pathlib.Path],
    no_whole_reads: None,
) -> None:
    first = _tallyqa(
        tmp_path / "a.parquet",
        [
            (b"a", "How many dogs are there?", "2", True),
            (b"a", "How many zebras?", "1", True),
            (b"b", "How many people are in the photo?", "3", True),
            (b"a", "How many dogs can you see?", "2", True),
            (b"c", "How many red cars?", "4", True),
            (b"c", "how many red cars", "5", True),
            (b"d", "How many birds are flying?", "2", False),
            (b"d", "How many birds?", "0", True),
            (b"d", "How many birds?", "11", True),
            (b"d", "How many birds?", "two", True),
            (b"d", "How many birds?", "2", None),
        ],
    )
    second = _tallyqa(
        tmp_path / "b.parquet",
        [
            (b"e", "What color is the sky?", "1", True),
            (b"e", "How many are there?", "1", True),
            (b"e", "How many big red double decker buses?", "1", True),
            (b"e", "How many of the cats?", "1", True),
            (b"e", "How many cats or dogs?", "1", True),
            (b"b", "How many people?", "3", True),
            (b"e", "How many giraffes?", "10", True),
        ],
    )

    scan = realbench.scan_tallyqa([first, second], batch_size=3)

    bench = "tallyqa-simple"
    assert scan.items == (
        p3.CountItem(_sha(b"a"), "dogs", 2, "dog", bench),
        p3.CountItem(_sha(b"a"), "zebras", 1, "zebra", bench),
        p3.CountItem(_sha(b"b"), "people", 3, "person", bench),
        p3.CountItem(_sha(b"e"), "giraffes", 10, "giraffe", bench),
    )
    assert scan.rows_read == 18
    assert scan.rows_considered == 13
    assert scan.dropped == (
        ("not_how_many", 1),
        ("empty_phrase", 2),
        ("too_long", 1),
        ("excluded_token", 1),
    )
    assert scan.dropped_count == 5
    assert scan.retention == pytest.approx(8 / 13)
    assert scan.rows_merged == 2
    assert scan.rows_conflicting == 2
    assert scan.hash_mismatches == ()
    assert wordnet_dirs == [pathlib.Path(realbench.DEFAULT_NLTK_DIR)]
    summary = scan.summary()
    assert summary == {
        "benchmark": bench,
        "items": 4,
        "rows_read": 18,
        "rows_considered": 13,
        "dropped": 5,
        "dropped_not_how_many": 1,
        "dropped_empty_phrase": 2,
        "dropped_too_long": 1,
        "dropped_excluded_token": 1,
        "retention": pytest.approx(8 / 13),
        "rows_merged": 2,
        "rows_conflicting": 2,
        "hash_mismatches": 0,
    }


def test_scan_tallyqa_order_is_deterministic(
    tmp_path: pathlib.Path, wordnet_dirs: list[pathlib.Path]
) -> None:
    rows = [
        (b"x", "How many dogs?", "2", True),
        (b"y", "How many cars?", "3", True),
        (b"x", "How many cars?", "1", True),
    ]
    path = _tallyqa(tmp_path / "a.parquet", rows)
    first = realbench.scan_tallyqa([path], batch_size=1)
    second = realbench.scan_tallyqa([path], batch_size=64)
    assert first == second
    assert [(item.noun_phrase, item.count) for item in first.items] == [
        ("dogs", 2),
        ("cars", 3),
        ("cars", 1),
    ]


@pytest.mark.parametrize(
    ("messages", "question"),
    [
        (_messages("How many dogs?"), "How many dogs?"),
        (
            json.dumps(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "How many cats?"},
                        ],
                    },
                    {"role": "assistant", "content": "3"},
                ]
            ),
            "How many cats?",
        ),
        (
            json.dumps(
                [
                    {
                        "role": "user",
                        "question": "How many people are there?",
                        "hint": "",
                        "options": {},
                        "choices": [],
                    }
                ]
            ),
            "How many people are there?",
        ),
        ("How many birds?", "How many birds?"),
        ("<image> How many birds?", "How many birds?"),
    ],
    ids=[
        "string-content",
        "text-parts",
        "question-key",
        "plain",
        "plain-with-markup",
    ],
)
def test_tallyqa_question_reads_the_user_turn(
    messages: str, question: str
) -> None:
    assert realbench.tallyqa_question(messages) == question


def test_scan_countbench_applies_the_rule_to_each_row(
    tmp_path: pathlib.Path,
    wordnet_dirs: list[pathlib.Path],
    no_whole_reads: None,
) -> None:
    path = _countbench(
        tmp_path / "c.parquet",
        [
            (b"p", "How many dogs are in the image?", 2),
            (b"q", "How many people are there?", 10),
            (b"r", "Count the cats.", 3),
            (b"p", "How many dogs are in the image?", 4),
        ],
    )

    scan = realbench.scan_countbench(path, batch_size=1)

    assert scan.items == (
        p3.CountItem(_sha(b"p"), "dogs", 2, "dog", "countbench"),
        p3.CountItem(_sha(b"q"), "people", 10, "person", "countbench"),
        p3.CountItem(_sha(b"p"), "dogs", 4, "dog", "countbench"),
    )
    assert scan.rows_read == 4
    assert scan.rows_considered == 4
    assert scan.dropped_count == 1
    assert dict(scan.dropped)["not_how_many"] == 1
    assert scan.rows_merged == 0


def test_iter_images_yields_each_wanted_image_once_in_order(
    tmp_path: pathlib.Path, no_whole_reads: None
) -> None:
    first = _tallyqa(
        tmp_path / "a.parquet",
        [
            (b"a", "How many dogs?", "2", True),
            (b"b", "How many dogs?", "2", True),
            (b"a", "How many cats?", "2", True),
        ],
    )
    second = _tallyqa(
        tmp_path / "b.parquet",
        [(b"c", "How many dogs?", "2", True), (b"b", "x", "1", True)],
    )
    images = list(
        realbench.iter_images([first, second], "tallyqa-simple", batch_size=1)
    )
    assert images == [
        (_sha(b"a"), b"a"),
        (_sha(b"b"), b"b"),
        (_sha(b"c"), b"c"),
    ]
    wanted = {_sha(b"c"), _sha(b"a")}
    assert list(
        realbench.iter_images([first, second], "tallyqa-simple", wanted=wanted)
    ) == [(_sha(b"a"), b"a"), (_sha(b"c"), b"c")]

    pixmo = _pixmo(
        tmp_path / "p.parquet",
        [(b"i0", "0" * 64, 2, "dogs"), (b"i1", "0" * 64, 3, "dogs")],
    )
    assert list(realbench.iter_images([pixmo], "pixmo-val")) == [
        (_sha(b"i0"), b"i0"),
        (_sha(b"i1"), b"i1"),
    ]
    bench = _countbench(
        tmp_path / "c.parquet", [(b"p", "q", 2), (b"p", "q", 3)]
    )
    assert list(realbench.iter_images([bench], "countbench")) == [
        (_sha(b"p"), b"p")
    ]


def test_tallyqa_question_ends_at_the_first_question_mark() -> None:
    messages = _messages("How many dogs?\nReply briefly.")
    question = realbench.tallyqa_question(messages)
    assert question == "How many dogs?"
    assert realbench.noun_phrase(question) == ("dogs", None)


def test_tallyqa_question_matches_the_role_case_insensitively() -> None:
    messages = json.dumps(
        [
            {"role": "System", "content": "Answer with a number."},
            {"role": "USER", "content": "How many cats?"},
        ]
    )
    assert realbench.tallyqa_question(messages) == "How many cats?"


def _scan(considered: int, dropped: int) -> realbench.BenchmarkScan:
    return realbench.BenchmarkScan(
        "tallyqa-simple",
        (),
        considered,
        considered,
        (("not_how_many", dropped),),
        0,
        0,
        (),
    )


def test_verify_tallyqa_scan_accepts_the_expected_rows() -> None:
    assert realbench.TALLYQA_EXPECTED_CONSIDERED == 22_262
    assert realbench.TALLYQA_MIN_RETENTION == 0.93
    realbench.verify_tallyqa_scan(_scan(22_262, 0))
    realbench.verify_tallyqa_scan(_scan(22_262, 1_558))


def test_verify_tallyqa_scan_rejects_a_different_row_count() -> None:
    with pytest.raises(ValueError, match=r"considered 22261, expected 22262"):
        realbench.verify_tallyqa_scan(_scan(22_261, 0))


def test_verify_tallyqa_scan_rejects_low_retention() -> None:
    with pytest.raises(ValueError, match=r"retention 0\.9200 is below 0\.93"):
        realbench.verify_tallyqa_scan(_scan(22_262, 1_782))


def test_iter_images_skips_unwanted_rows_before_validating_them(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "two.parquet"
    rows = [
        [{"bytes": b"a", "path": None}],
        [{"bytes": b"x", "path": None}, {"bytes": b"y", "path": None}],
        [{"bytes": b"c", "path": None}],
    ]
    parquet.write_table(
        pa.table({"media": pa.array(rows, pa.list_(_IMAGE))}),
        path,
        row_group_size=1,
    )
    wanted = {_sha(b"a"), _sha(b"c")}
    assert list(
        realbench.iter_images([path], "tallyqa-simple", wanted=wanted)
    ) == [(_sha(b"a"), b"a"), (_sha(b"c"), b"c")]
    with pytest.raises(ValueError, match="exactly one"):
        list(realbench.iter_images([path], "tallyqa-simple"))


def test_tallyqa_rows_need_exactly_one_embedded_image(
    tmp_path: pathlib.Path, wordnet_dirs: list[pathlib.Path]
) -> None:
    path = tmp_path / "bad.parquet"
    parquet.write_table(
        pa.table(
            {
                "media": pa.array([[]], pa.list_(_IMAGE)),
                "messages": pa.array([_messages("How many dogs?")]),
                "answer": pa.array(["2"]),
                "is_simple": pa.array([True]),
            }
        ),
        path,
    )
    with pytest.raises(ValueError, match="exactly one"):
        realbench.scan_tallyqa([path])


def test_scan_tallyqa_reads_the_mirror_question_layout(
    tmp_path: pathlib.Path, wordnet_dirs: list[pathlib.Path]
) -> None:
    path = tmp_path / "mirror.parquet"
    messages = json.dumps(
        [
            {
                "role": "user",
                "question": "How many people are there?",
                "hint": "",
                "options": {},
                "choices": [],
            }
        ]
    )
    parquet.write_table(
        pa.table(
            {
                "media": pa.array(
                    [[{"bytes": b"p", "path": None}]], pa.list_(_IMAGE)
                ),
                "messages": pa.array([messages]),
                "answer": pa.array(["3"]),
                "is_simple": pa.array([True]),
            }
        ),
        path,
    )

    scan = realbench.scan_tallyqa([path])

    assert scan.items == (
        p3.CountItem(_sha(b"p"), "people", 3, "person", "tallyqa-simple"),
    )
    assert scan.retention == 1.0


def test_single_prompt_is_one_word_format_photo_text(
    wordnet_dirs: list[pathlib.Path],
) -> None:
    assert realbench.class_prompts("red cars", 7, "single") == (
        "a photo of seven red cars",
    )
    assert realbench.class_prompts("people", 1, "single") == (
        "a photo of one person",
    )
    assert realbench.SINGLE_TEMPLATE == "a photo of {n} {noun}"


def test_ensemble_prompts_cross_formats_and_templates_in_order(
    wordnet_dirs: list[pathlib.Path],
) -> None:
    assert captions.COUNT_TEMPLATES[:5] == realbench.REAL_TEMPLATES
    assert realbench.class_prompts("dogs", 3, "ensemble") == (
        "3 dogs",
        "a photo of 3 dogs",
        "an image of 3 dogs",
        "there are 3 dogs",
        "a picture with 3 dogs",
        "three dogs",
        "a photo of three dogs",
        "an image of three dogs",
        "there are three dogs",
        "a picture with three dogs",
    )
    assert realbench.class_prompts("dogs", 1, "ensemble") == (
        "1 dog",
        "a photo of 1 dog",
        "an image of 1 dog",
        "there is 1 dog",
        "a picture with 1 dog",
        "one dog",
        "a photo of one dog",
        "an image of one dog",
        "there is one dog",
        "a picture with one dog",
    )
    with pytest.raises(ValueError, match="style"):
        realbench.class_prompts("dogs", 3, "swap")


def test_prompt_set_orders_phrases_and_counts(
    wordnet_dirs: list[pathlib.Path],
) -> None:
    prompts = realbench.build_prompts(
        ["zebras", "dogs", "zebras"], (1, 2), "single"
    )
    assert prompts.style == "single"
    assert prompts.noun_phrases == ("dogs", "zebras")
    assert prompts.counts == (1, 2)
    assert prompts.texts == (
        (("a photo of one dog",), ("a photo of two dogs",)),
        (("a photo of one zebra",), ("a photo of two zebras",)),
    )
    assert len(wordnet_dirs) == 1


def test_prompts_without_count_one_never_load_wordnet(
    wordnet_dirs: list[pathlib.Path],
) -> None:
    prompts = realbench.build_prompts(
        ["cups or mugs"], p3.CANDIDATE_COUNTS["pixmo-test"], "ensemble"
    )
    assert prompts.counts == tuple(range(2, 11))
    assert len(prompts.texts[0]) == 9
    assert all(len(texts) == 10 for texts in prompts.texts[0])
    assert prompts.texts[0][0][1] == "a photo of 2 cups or mugs"
    assert wordnet_dirs == []
