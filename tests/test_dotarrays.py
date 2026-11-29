"""Checks of the synthetic item-array stimuli."""

import dataclasses
import hashlib
import itertools
import json
import math

import numpy as np
import pytest
from scipy import ndimage

from clipfam import dotarrays


def test_grid_constants_match_the_design():
    assert (
        *range(1, 11),
        13,
        16,
        20,
        25,
        32,
        40,
        50,
        64,
        80,
        100,
    ) == dotarrays.N_VALUES
    assert tuple(range(1, 11)) == dotarrays.PRIMARY_N_VALUES
    assert dotarrays.SHAPES == (
        "dot",
        "square",
        "triangle",
        "star",
        "cross",
        "ring",
        "diamond",
        "heart",
    )
    assert len(dotarrays.PALETTE) == 6
    assert len(set(dotarrays.PALETTE)) == 6
    assert dotarrays.BACKGROUND not in dotarrays.PALETTE
    assert dotarrays.IMAGE_SIZE == 448
    assert dotarrays.REPLICATES == 5
    assert dotarrays.SEED == 0
    for levels in (dotarrays.SIZE_LEVELS, dotarrays.SPACING_LEVELS):
        assert len(levels) == 3
        assert levels[1] / levels[0] == 2.0
        assert levels[2] / levels[1] == 2.0


def test_grid_is_the_full_factorial():
    grid = list(dotarrays.grid_params())
    assert len(grid) == 7200
    assert sum(p.n <= 10 for p in grid) == 3600
    cells = {(p.n, p.size_level, p.spacing_level, p.shape) for p in grid}
    assert len(cells) == 20 * 9 * 8
    assert len({p.cell for p in grid}) == 20 * 9 * 8
    assert {p.replicate for p in grid} == set(range(5))
    assert {p.seed for p in grid} == {0}
    assert {p.color for p in grid} == set(dotarrays.PALETTE)


def test_log_n_is_orthogonal_to_log_size_and_log_spacing():
    grid = list(dotarrays.grid_params())
    log_n = np.log([p.n for p in grid])
    log_size = np.log([p.size for p in grid])
    log_spacing = np.log([p.spacing for p in grid])
    assert abs(np.corrcoef(log_n, log_size)[0, 1]) < 1e-12
    assert abs(np.corrcoef(log_n, log_spacing)[0, 1]) < 1e-12
    assert abs(np.corrcoef(log_size, log_spacing)[0, 1]) < 1e-12


def test_color_is_balanced_within_every_n():
    grid = list(dotarrays.grid_params())
    for n in dotarrays.N_VALUES:
        colors = [p.color for p in grid if p.n == n]
        counts = [colors.count(color) for color in dotarrays.PALETTE]
        assert counts == [counts[0]] * 6


def test_derived_geometry_matches_size_and_spacing():
    for p in dotarrays.grid_params():
        assert math.isclose(p.total_area, p.n * p.item_area)
        assert math.isclose(p.total_area * p.item_area, p.size)
        assert math.isclose(p.field_area * p.field_area / p.n, p.spacing)
        assert math.isclose(math.pi * p.field_radius**2, p.field_area)


_GRID = {
    (p.n, p.size_level, p.spacing_level, p.shape, p.replicate): p
    for p in dotarrays.grid_params()
}


def _cell(n, size_level, spacing_level, shape, replicate=0):
    return _GRID[(n, size_level, spacing_level, shape, replicate)]


def _assert_placed_without_overlap(p):
    centers = dotarrays.item_centers(p)
    assert centers.shape == (p.n, 2)
    middle = dotarrays.IMAGE_SIZE / 2
    reach = np.hypot(*(centers - middle).T) + p.item_radius
    assert np.all(reach <= p.field_radius + 1e-9)
    if p.n > 1:
        gaps = np.hypot(*(centers[:, None, :] - centers[None, :, :]).T)
        gaps = gaps[np.triu_indices(p.n, 1)] - 2 * p.item_radius
        assert gaps.min() >= dotarrays.ITEM_GAP


def _ink_mask(image):
    pixels = np.asarray(image)
    return np.any(pixels != dotarrays.BACKGROUND, axis=-1)


def test_placement_load_stays_below_the_limit_over_the_grid():
    loads = [dotarrays.placement_load(p) for p in _GRID.values()]
    assert max(loads) <= dotarrays.MAX_PLACEMENT_LOAD
    worst = max(_GRID.values(), key=dotarrays.placement_load)
    assert worst.n == 100
    assert worst.spacing_level == 0


def test_n100_is_placed_at_the_smallest_field():
    for shape in dotarrays.SHAPES:
        for size_level in range(3):
            _assert_placed_without_overlap(_cell(100, size_level, 0, shape))
    worst = max(_GRID.values(), key=dotarrays.placement_load)
    for replicate in range(dotarrays.REPLICATES):
        _assert_placed_without_overlap(
            dataclasses.replace(worst, replicate=replicate)
        )


def test_items_do_not_overlap_on_a_grid_sample():
    for p in list(_GRID.values())[::97]:
        _assert_placed_without_overlap(p)


def test_same_seed_gives_the_same_png_hashes():
    sample = [_cell(7, 1, 2, "star"), _cell(100, 2, 0, "heart", 3)]
    first = [dotarrays.png_sha256(dotarrays.render(p)) for p in sample]
    again = [dotarrays.png_sha256(dotarrays.render(p)) for p in sample]
    assert first == again
    other_seed = [
        dotarrays.png_sha256(dotarrays.render(dataclasses.replace(p, seed=1)))
        for p in sample
    ]
    assert set(first).isdisjoint(other_seed)


def test_render_draws_items_of_the_cell_color_on_gray():
    p = _cell(5, 2, 2, "square")
    image = dotarrays.render(p)
    assert image.mode == "RGB"
    assert image.size == (dotarrays.IMAGE_SIZE, dotarrays.IMAGE_SIZE)
    pixels = np.asarray(image)
    assert np.all(pixels[0, 0] == dotarrays.BACKGROUND)
    assert np.all(pixels == p.color, axis=-1).any()


def test_connected_components_equal_n_on_a_sample_of_cells():
    sample = [_cell(7, 2, 2, "star", 1), _cell(1, 2, 0, "ring", 2)]
    for shape in dotarrays.SHAPES:
        sample += [_cell(100, 2, 0, shape), _cell(100, 0, 0, shape, 4)]
    structure = np.ones((3, 3), dtype=bool)
    for p in sample:
        _, count = ndimage.label(_ink_mask(dotarrays.render(p)), structure)
        assert count == p.n, p


def test_manifest_record_holds_parameters_covariates_and_png_hash():
    p = _cell(13, 1, 2, "ring", 2)
    image = dotarrays.render(p)
    record = dotarrays.manifest_record(p, image)
    assert json.loads(json.dumps(record)) == record
    assert (
        record["sha256"]
        == hashlib.sha256(dotarrays.png_bytes(image)).hexdigest()
    )
    assert {
        "n": 13,
        "size_level": 1,
        "spacing_level": 2,
        "shape": "ring",
        "replicate": 2,
        "seed": 0,
        "cell": p.cell,
        "color": list(p.color),
    }.items() <= record.items()
    for key in ("size", "spacing", "item_area", "field_area", "item_radius"):
        assert record[key] == getattr(p, key)
    assert record["density"] == 13 / record["hull_area"]


def test_measured_covariates_track_the_nominal_geometry():
    for p in (
        _cell(1, 2, 0, "dot"),
        _cell(100, 0, 0, "star"),
        _cell(40, 2, 1, "cross", 3),
    ):
        record = dotarrays.manifest_record(p, dotarrays.render(p))
        assert record["ink_area"] == pytest.approx(p.total_area, rel=0.02)
        assert 0 < record["hull_area"] <= p.field_area
    single = _cell(1, 2, 2, "square")
    record = dotarrays.manifest_record(single, dotarrays.render(single))
    assert record["hull_area"] == pytest.approx(single.item_area, rel=0.1)


def test_iter_stimuli_renders_the_grid_lazily_in_order():
    pairs = itertools.islice(dotarrays.iter_stimuli(), 2)
    expected = itertools.islice(dotarrays.grid_params(), 2)
    for (params, image), p in zip(pairs, expected, strict=True):
        assert params == p
        assert dotarrays.png_sha256(image) == dotarrays.png_sha256(
            dotarrays.render(p)
        )


def test_item_centers_seed_order_is_seed_cell_replicate():
    p = _cell(1, 0, 0, "dot", replicate=3)
    assert p.cell != p.replicate
    rng = np.random.default_rng([p.seed, p.cell, p.replicate])
    reach = p.field_radius - p.item_radius
    distance = reach * np.sqrt(rng.random(dotarrays._BATCH))
    angle = 2 * math.pi * rng.random(dotarrays._BATCH)
    middle = dotarrays.IMAGE_SIZE / 2
    expected = [
        middle + distance[0] * math.cos(angle[0]),
        middle + distance[0] * math.sin(angle[0]),
    ]
    np.testing.assert_allclose(dotarrays.item_centers(p), [expected])


def test_manifest_record_hashes_the_given_png_bytes():
    p = next(dotarrays.grid_params())
    image = dotarrays.render(p)
    data = dotarrays.png_bytes(image)
    assert dotarrays.manifest_record(p, image, data) == (
        dotarrays.manifest_record(p, image)
    )
    record = dotarrays.manifest_record(p, image, b"other")
    assert record["sha256"] == hashlib.sha256(b"other").hexdigest()
