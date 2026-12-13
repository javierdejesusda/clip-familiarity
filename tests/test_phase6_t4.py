"""Tests for the Phase 6 sealed T4 (TallyQA-VG) benchmark builder and scorer."""

from collections.abc import Iterable
from collections.abc import Sequence
import io
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import pytest

from clipfam import countbench
from clipfam import phase4_registry as p4
from clipfam import phase6_t4 as t4


def _jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("question", "count", "expected"),
    [
        ("How many cars are parked?", 2, "two cars are parked."),
        ("How many people are there?", 5, "there are five people."),
        (
            "How many shelves are there in the bookshelf?",
            6,
            "there are six shelves in the bookshelf.",
        ),
        (
            "How many apples are on the table?",
            4,
            "four apples are on the table.",
        ),
        ("How many keyboards are visible?", 3, "three keyboards are visible."),
        ("How many shelves on the wall?", 7, "seven shelves on the wall."),
        (
            "How many CPUs can be seen in the picture?",
            2,
            "two CPUs can be seen in the picture.",
        ),
        ("How many birds can you see?", 8, "eight birds can be seen."),
        ("How many giraffes do you see?", 9, "nine giraffes are visible."),
    ],
)
def test_question_to_caption_produces_valid_swappable_caption(
    question: str, count: int, expected: str
) -> None:
    caption = t4.question_to_caption(question, count)
    assert caption == expected
    cands = countbench.candidate_captions(caption, count)
    assert len(cands) == 9
    assert len(set(cands)) == 9
    assert cands[count - 2] == caption


@pytest.mark.parametrize(
    ("question", "count"),
    [
        ("What color are the cars?", 3),
        ("How many cars are next to the two trucks?", 3),
        ("How many 2-door cars are parked?", 4),
        ("How many?", 2),
        ("How many dogs are there?", 1),
        ("How many dogs are there?", 11),
    ],
)
def test_question_to_caption_rejects_ambiguous_or_invalid_inputs(
    question: str, count: int
) -> None:
    assert t4.question_to_caption(question, count) is None


def test_build_t4_manifest_e_closure_balances_and_dedups() -> None:
    rows: list[t4.RawTallyRow] = []
    excluded_img = _jpeg(999)
    excluded_dhash = p4.difference_hash(p4.decode_rgb(excluded_img))
    rows.append(
        t4.RawTallyRow(
            shard=0,
            row_index=0,
            image_bytes=excluded_img,
            questions=(
                t4.RawQa(
                    "How many dogs are there?", 2, "imported_genome", True
                ),
            ),
        )
    )
    seed = 10
    for count in countbench.COUNTBENCH_COUNTS:
        for _idx in range(3):
            seed += 1
            img = _jpeg(seed)
            rows.append(
                t4.RawTallyRow(
                    shard=0,
                    row_index=seed,
                    image_bytes=img,
                    questions=(
                        t4.RawQa(
                            "How many cars are parked?",
                            count,
                            "imported_genome",
                            True,
                        ),
                        t4.RawQa(
                            "How many bikes are parked?",
                            count,
                            "imported_genome",
                            True,
                        ),
                    ),
                )
            )
    # Non-VG row ignored when data_sources=('imported_genome',)
    rows.append(
        t4.RawTallyRow(
            shard=0,
            row_index=500,
            image_bytes=_jpeg(500),
            questions=(t4.RawQa("How many cats are there?", 2, "amt", False),),
        )
    )
    manifest = t4.build_t4_manifest(
        rows,
        exclusion_hashes={"T2:0": excluded_dhash},
        per_count_quota=2,
        data_sources=("imported_genome",),
    )
    assert manifest.per_count_quota == 2
    assert len(manifest.items) == 18
    assert len({item.image_sha256 for item in manifest.items}) == 18
    assert manifest.e_closure_removed == 1
    for count in countbench.COUNTBENCH_COUNTS:
        assert sum(item.count == count for item in manifest.items) == 2
    # Deterministic on second call
    manifest2 = t4.build_t4_manifest(
        rows,
        exclusion_hashes={"T2:0": excluded_dhash},
        per_count_quota=2,
        data_sources=("imported_genome",),
    )
    assert [i.key for i in manifest.items] == [i.key for i in manifest2.items]


def test_build_t4_manifest_deduplicates_near_duplicate_selected_images() -> (
    None
):
    # Two distinct byte payloads with identical pixel content (different JPEG
    # quality -> identical dhash, different sha256) must not both be selected.
    rng = np.random.default_rng(77)
    arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    buf_hi, buf_lo = io.BytesIO(), io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf_hi, format="JPEG", quality=95)
    Image.fromarray(arr, mode="RGB").save(buf_lo, format="JPEG", quality=70)
    dup_a, dup_b = buf_hi.getvalue(), buf_lo.getvalue()
    assert dup_a != dup_b
    rows: list[t4.RawTallyRow] = [
        t4.RawTallyRow(
            shard=0,
            row_index=0,
            image_bytes=dup_a,
            questions=(
                t4.RawQa(
                    "How many cars are there?", 2, "imported_genome", True
                ),
            ),
        ),
        t4.RawTallyRow(
            shard=0,
            row_index=1,
            image_bytes=dup_b,
            questions=(
                t4.RawQa(
                    "How many cars are there?", 3, "imported_genome", True
                ),
            ),
        ),
    ]
    # Only counts 4..10 have extra unique images, so count 2 and count 3 must
    # compete for dup_a/dup_b and fail quota unless near-dup dedup is missing.
    for idx, count in enumerate(range(4, 11), start=10):
        rows.append(
            t4.RawTallyRow(
                shard=0,
                row_index=idx,
                image_bytes=_jpeg(idx),
                questions=(
                    t4.RawQa(
                        "How many dogs are there?",
                        count,
                        "imported_genome",
                        True,
                    ),
                ),
            )
        )
    with pytest.raises(ValueError, match="quota"):
        t4.build_t4_manifest(rows, exclusion_hashes={}, per_count_quota=1)


def test_build_t4_manifest_raises_when_quota_unmet() -> None:
    rows = [
        t4.RawTallyRow(
            shard=0,
            row_index=0,
            image_bytes=_jpeg(1),
            questions=(
                t4.RawQa(
                    "How many dogs are there?", 2, "imported_genome", True
                ),
            ),
        )
    ]
    with pytest.raises(ValueError, match="quota"):
        t4.build_t4_manifest(rows, exclusion_hashes={}, per_count_quota=2)


class _StubEncoder:
    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        out = np.zeros((len(texts), 9), dtype=np.float32)
        words = (
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
        )
        for i, text in enumerate(texts):
            low = text.lower()
            for j, w in enumerate(words):
                if f" {w} " in f" {low} " or low.startswith(f"{w} "):
                    out[i, j] = 1.0
                    break
        return out

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        imgs = list(images)
        out = np.zeros((len(imgs), 9), dtype=np.float32)
        for i, im in enumerate(imgs):
            # Encode target index in red channel of pixel (0, 0)
            r = int(im.getpixel((0, 0))[0])  # type: ignore[index]
            out[i, r % 9] = 1.0
        return out

    def logit_scale(self) -> float:
        return 10.0


def test_score_t4_computes_exact_caption_swap_accuracy(
    tmp_path: pathlib.Path,
) -> None:
    items = []
    images_by_sha: dict[str, bytes] = {}
    for idx, count in enumerate(countbench.COUNTBENCH_COUNTS):
        arr = np.full((16, 16, 3), fill_value=idx, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        raw = buf.getvalue()
        sha = f"{idx:064x}"
        images_by_sha[sha] = raw
        items.append(
            t4.T4Item(
                key=f"{sha}:0",
                image_sha256=sha,
                dhash=0,
                count=count,
                question="How many cars are parked?",
                caption=t4.question_to_caption(
                    "How many cars are parked?", count
                )
                or "",
                data_source="imported_genome",
                is_simple=True,
                shard=0,
                row_index=idx,
            )
        )
    manifest = t4.T4Manifest(
        revision=t4.TALLYQA_TEST_REVISION,
        per_count_quota=1,
        e_closure_removed=0,
        items=tuple(items),
        sha256="0" * 64,
    )
    record = t4.score_t4(
        towers=_StubEncoder(),
        token_counts=lambda texts: np.array([len(t.split()) for t in texts]),
        context_length=64,
        manifest=manifest,
        read_image=lambda sha: images_by_sha[sha],
        cache_path=tmp_path / "t4.npz",
        checkpoint_pin="stub:0",
        preprocess="stub",
    )
    assert record["correct"] == 9
    assert record["items"] == 9
    assert record["top1"] == pytest.approx(1.0)
    assert record["predictions"] == list(countbench.COUNTBENCH_COUNTS)
