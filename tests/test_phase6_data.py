"""Unit tests for Phase 6B CASP leakage-closed data, composites and sampler."""

import io
import json
import pathlib

import numpy as np
from PIL import Image
import pytest

from clipfam import countbench
from clipfam import phase4_registry as p4
from clipfam import phase6_data as p6d


def _jpeg_bytes(seed: int, size: tuple[int, int] = (48, 48)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_natural_templates_are_diverse_and_swappable() -> None:
    assert len(p6d.NATURAL_TEMPLATES) >= 20
    assert len(set(p6d.NATURAL_TEMPLATES)) == len(p6d.NATURAL_TEMPLATES)
    for idx in range(len(p6d.NATURAL_TEMPLATES)):
        cands = p6d.natural_count_captions("dog", 5, idx)
        assert len(cands) == 9
        assert len(set(cands)) == 9
        assert cands == countbench.candidate_captions(cands[3], 5)


@pytest.mark.parametrize(
    ("user", "assistant", "expected"),
    [
        (
            "How many chairs are pictured?\nGive a very brief answer.",
            "2.",
            ("How many chairs are pictured?", 2),
        ),
        (
            "How many dogs are there?\nAnswer with a single number.",
            "10",
            ("How many dogs are there?", 10),
        ),
        ("How many cars are parked?", " 7. ", ("How many cars are parked?", 7)),
        ("How many cats are there?", "1.", None),
        ("How many cats are there?", "11.", None),
        ("How many cats are there?", "many", None),
        ("What color is the dog?", "2", None),
    ],
)
def test_parse_cauldron_qa(
    user: str, assistant: str, expected: tuple[str, int] | None
) -> None:
    assert p6d.parse_cauldron_qa(user, assistant) == expected


@pytest.mark.parametrize(
    ("caption", "expected_count"),
    [
        ("A group of four people walking down a sunny street.", 4),
        ("Three brown horses standing near a wooden fence.", 3),
        ("There are nine apples arranged on the white table.", 9),
        ("Two dogs and three cats sitting together.", None),
        ("A photo of 5 cars parked outside.", None),
        ("One solitary bird sitting on a branch.", None),
        ("A bright red bicycle leaning against a wall.", None),
    ],
)
def test_extract_coco_natural_caption(
    caption: str, expected_count: int | None
) -> None:
    parsed = p6d.extract_coco_natural_caption(caption)
    if expected_count is None:
        assert parsed is None
    else:
        assert parsed is not None
        count, cands = parsed
        assert count == expected_count
        assert len(cands) == 9
        assert len(set(cands)) == 9
        assert cands[count - 2] == caption


def test_gaussian_density_map_integrates_to_exact_count() -> None:
    centers = ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.25, 0.75))
    density = p6d.gaussian_density_map(centers, grid=(24, 24), sigma=1.0)
    assert density.shape == (24, 24)
    assert density.dtype == np.float32
    assert float(density.min()) >= 0.0
    assert float(density.sum()) == pytest.approx(4.0, rel=1e-4)
    # Peak near (0.5, 0.5) should dominate neighboring distant patches.
    assert density[12, 12] > density[4, 20]

    empty = p6d.gaussian_density_map((), grid=(16, 16))
    assert empty.shape == (16, 16)
    assert float(empty.sum()) == 0.0


def test_render_composite_returns_canvas_and_separated_centers() -> None:
    crops = [
        Image.fromarray(
            np.full((40, 32, 3), fill_value=20 * i, dtype=np.uint8), mode="RGB"
        )
        for i in range(1, 6)
    ]
    rng1 = np.random.default_rng(42)
    img1, centers1 = p6d.render_composite(
        crops, count=9, canvas_size=384, rng=rng1
    )
    rng2 = np.random.default_rng(42)
    img2, centers2 = p6d.render_composite(
        crops, count=9, canvas_size=384, rng=rng2
    )
    assert img1.size == (384, 384)
    assert img1.mode == "RGB"
    assert len(centers1) == 9
    assert centers1 == centers2
    assert np.array_equal(np.asarray(img1), np.asarray(img2))
    for cx, cy in centers1:
        assert 0.0 < cx < 1.0
        assert 0.0 < cy < 1.0
    # Every pair of placed object centers is clearly separated.
    for i, (x1, y1) in enumerate(centers1):
        for x2, y2 in centers1[i + 1 :]:
            assert ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 > 0.12


def test_build_e6_index_requires_t4_cache(tmp_path: pathlib.Path) -> None:
    p5_cache = tmp_path / "p5"
    p6_cache = tmp_path / "p6"
    p5_cache.mkdir()
    p6_cache.mkdir()
    for name in ("imagenet", "flickr30k", "countbench"):
        (p5_cache / f"dhash-{name}.json").write_text(
            json.dumps({"hashes": {"0": "0000000000000001"}}),
            encoding="utf-8",
        )
    with pytest.raises(p4.IntegrityError, match="dhash-t4"):
        p6d.build_e6_index(
            phase5_cache_dir=p5_cache,
            phase6_cache_dir=p6_cache,
            base_hashes={"coco-fresh:1": 0x10},
        )
    (p6_cache / "dhash-t4.json").write_text(
        json.dumps({"hashes": {"abc": "ffffffffffffffff"}}),
        encoding="utf-8",
    )
    idx = p6d.build_e6_index(
        phase5_cache_dir=p5_cache,
        phase6_cache_dir=p6_cache,
        base_hashes={"coco-fresh:1": 0x10},
    )
    assert idx.near(0xFFFFFFFFFFFFFFFF)
    assert idx.near(0x10)
    assert idx.near(0x1)


def test_split_tallyqa_enforces_e6_and_d_closure() -> None:
    excl_raw = _jpeg_bytes(999)
    excl_hash = p4.difference_hash(p4.decode_rgb(excl_raw))
    e6_idx = p6d.index_from_hashes({"T4:0": excl_hash})
    dev_d_raw = _jpeg_bytes(998)
    dev_d_hash = p4.difference_hash(p4.decode_rgb(dev_d_raw))
    d_idx = p6d.index_from_hashes({"D:0": dev_d_hash})

    records: list[p6d.RawNaturalRecord] = [
        p6d.RawNaturalRecord(
            image_bytes=excl_raw,
            count=2,
            caption="there are two dogs.",
            source="tallyqa",
        ),
        p6d.RawNaturalRecord(
            image_bytes=dev_d_raw,
            count=2,
            caption="there are two cats.",
            source="tallyqa",
        ),
    ]
    seed = 10
    for count in countbench.COUNTBENCH_COUNTS:
        for _ in range(4):
            seed += 1
            word = countbench.candidate_captions("there are two cars.", 2)[
                count - 2
            ]
            records.append(
                p6d.RawNaturalRecord(
                    image_bytes=_jpeg_bytes(seed),
                    count=count,
                    caption=word,
                    source="tallyqa",
                )
            )
    d_nat, train = p6d.split_natural_dev_and_train(
        records,
        e6_index=e6_idx,
        extra_dev_index=d_idx,
        dev_per_count=1,
    )
    assert len(d_nat) == 9
    for count in countbench.COUNTBENCH_COUNTS:
        assert sum(it.count == count for it in d_nat) == 1
    # Zero leakage between train and E6, D, or D_nat at dhash <= 4.
    d_nat_hashes = [it.dhash for it in d_nat]
    for it in train:
        assert not p4.near_duplicate(it.dhash, excl_hash)
        assert not p4.near_duplicate(it.dhash, dev_d_hash)
        assert all(not p4.near_duplicate(it.dhash, h) for h in d_nat_hashes)
    assert len(train) == 27


def test_uniform_count_sampler_balances_n_2_to_10_every_step() -> None:
    pools: dict[str, dict[int, tuple[str, ...]]] = {
        "coco_grounded": {
            n: tuple(f"cg_{n}_{i}" for i in range(5))
            for n in countbench.COUNTBENCH_COUNTS
        },
        "composite": {
            n: tuple(f"cmp_{n}_{i}" for i in range(5))
            for n in countbench.COUNTBENCH_COUNTS
        },
        "tallyqa": {
            n: tuple(f"tq_{n}_{i}" for i in range(5))
            for n in countbench.COUNTBENCH_COUNTS
        },
        # Deliberately omit N=10 from coco_caption to verify graceful fallback.
        "coco_caption": {
            n: tuple(f"cc_{n}_{i}" for i in range(5)) for n in range(2, 10)
        },
    }
    sampler = p6d.UniformCountSampler(
        pools,
        source_weights={
            "coco_grounded": 0.35,
            "composite": 0.25,
            "tallyqa": 0.25,
            "coco_caption": 0.15,
        },
        per_count=6,
        seed=0,
    )
    seen_sources: set[str] = set()
    for _ in range(10):
        batch = sampler.draw()
        assert len(batch) == 54
        for n in countbench.COUNTBENCH_COUNTS:
            assert sum(item.count == n for item in batch) == 6
        seen_sources.update(item.source for item in batch)
    assert seen_sources == {
        "coco_grounded",
        "composite",
        "tallyqa",
        "coco_caption",
    }
