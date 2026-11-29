"""Tests for the CountBenchQA parquet loader and caption substitution."""

import io

from PIL import Image
import pyarrow as pa
from pyarrow import parquet
import pytest

from clipfam import countbench


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_parquet(path, rows):
    table = pa.table(
        {
            "image": pa.array(
                [
                    {"bytes": row[0], "path": f"{i}.png"}
                    for i, row in enumerate(rows)
                ],
                type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "text": pa.array([row[1] for row in rows], type=pa.string()),
            "question": pa.array([row[2] for row in rows], type=pa.string()),
            "number": pa.array([row[3] for row in rows], type=pa.int32()),
        }
    )
    parquet.write_table(table, path)


def test_candidate_captions_replaces_number_words_preserving_case():
    assert countbench.COUNTBENCH_COUNTS == (2, 3, 4, 5, 6, 7, 8, 9, 10)
    candidates = countbench.candidate_captions(
        "Three little pigs and three cats", 3
    )
    assert len(candidates) == 9
    assert candidates[0] == "Two little pigs and two cats"
    assert candidates[1] == "Three little pigs and three cats"
    assert candidates[8] == "Ten little pigs and ten cats"

    upper = countbench.candidate_captions("TWO apples", 2)
    assert upper[3] == "FIVE apples"

    boundary = countbench.candidate_captions("often written ten times", 10)
    assert boundary[0] == "often written two times"


def test_candidate_captions_rejects_invalid_count_or_missing_word():
    with pytest.raises(ValueError, match="supported count"):
        countbench.candidate_captions("one dog", 1)
    with pytest.raises(ValueError, match="not found"):
        countbench.candidate_captions("a photo of 3 dogs", 3)


def test_iter_countbench_rows_streams_decoded_rgb_images_and_metadata(
    tmp_path,
):
    shard = tmp_path / "countbench.parquet"
    _write_parquet(
        shard,
        [
            (_png_bytes((10, 20, 30)), "two cats", "How many cats?", 2),
            (_png_bytes((40, 50, 60)), "Ten birds", "How many birds?", 10),
        ],
    )
    rows = list(countbench.iter_countbench_rows(shard, batch_size=1))
    assert len(rows) == 2
    assert rows[0].text == "two cats"
    assert rows[0].question == "How many cats?"
    assert rows[0].number == 2
    assert rows[0].image.mode == "RGB"
    assert rows[0].image.getpixel((0, 0)) == (10, 20, 30)
    assert rows[1].number == 10
    assert rows[1].image.getpixel((0, 0)) == (40, 50, 60)


def test_iter_countbench_rows_rejects_bad_batch_size_count_or_bytes(tmp_path):
    shard = tmp_path / "bad_count.parquet"
    _write_parquet(shard, [(_png_bytes((1, 2, 3)), "one dog", "q", 1)])
    with pytest.raises(ValueError, match="batch_size"):
        list(countbench.iter_countbench_rows(shard, batch_size=0))
    with pytest.raises(ValueError, match="count"):
        list(countbench.iter_countbench_rows(shard))

    missing = tmp_path / "missing_bytes.parquet"
    _write_parquet(missing, [(None, "two dogs", "q", 2)])
    with pytest.raises(ValueError, match="embedded bytes"):
        list(countbench.iter_countbench_rows(missing))


def test_read_countbench_metadata_avoids_decoding_images(tmp_path):
    shard = tmp_path / "meta.parquet"
    _write_parquet(
        shard,
        [
            (b"not-a-valid-png", "two cats", "How many cats?", 2),
            (b"also-not-a-png", "Ten birds", "How many birds?", 10),
        ],
    )
    meta = countbench.read_countbench_metadata(shard)
    assert meta == [("two cats", 2), ("Ten birds", 10)]
