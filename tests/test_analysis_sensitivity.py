"""Synthetic checks of the held-out sensitivity analysis (R4)."""

import itertools

import numpy as np
import pytest

from clipfam import captions
from clipfam.analysis import number
from clipfam.analysis import seen
from clipfam.analysis import sensitivity

_DIM = 24
_COUNTS = tuple(range(1, 11))


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _caption_table():
    rows = list(
        itertools.product(
            _COUNTS,
            captions.FORMATS,
            captions.OBJECT_NOUNS,
            range(len(captions.COUNT_TEMPLATES)),
        )
    )
    n, formats, nouns, templates = (
        np.array(c) for c in zip(*rows, strict=True)
    )
    return n, formats, nouns, templates


def _embeddings(n, nouns, templates, *, axis_a=0, axis_b=0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.05, size=(len(n), _DIM))
    in_a = np.isin(nouns, sensitivity.NOUNS_A) & np.isin(
        templates, sensitivity.TEMPLATES_A
    )
    signal = np.log2(n.astype(float))
    x[in_a, axis_a] += signal[in_a]
    x[~in_a, axis_b] += signal[~in_a]
    return x


def test_halves_are_pinned_to_positions_of_the_caption_module():
    assert sensitivity.NOUNS_A == (
        "apple",
        "bird",
        "book",
        "chair",
        "cup",
        "flower",
        "leaf",
        "shoe",
    )
    assert sensitivity.NOUNS_B == (
        "ball",
        "boat",
        "car",
        "coin",
        "dog",
        "key",
        "pencil",
        "tree",
    )
    assert captions.OBJECT_NOUNS[0::2] == sensitivity.NOUNS_A
    assert captions.OBJECT_NOUNS[1::2] == sensitivity.NOUNS_B
    assert sensitivity.TEMPLATES_A == (0, 2, 4)
    assert sensitivity.TEMPLATES_B == (1, 3, 5)
    assert len(captions.COUNT_TEMPLATES) == 6


def test_split_half_on_a_shared_axis_reads_out_of_half():
    n, formats, nouns, templates = _caption_table()
    x = _embeddings(n, nouns, templates)

    result = sensitivity.split_half(x, n, nouns, formats, templates)

    groups = np.array([f"{a}|{b}" for a, b in zip(nouns, formats, strict=True)])
    full = number.count_direction(number.Captions(x, n, groups, nouns))
    np.testing.assert_allclose(result.w, full)
    assert result.cos_aa_bb > 0.95
    assert result.cos_aa_w > 0.95
    assert result.cos_bb_w > 0.95
    assert result.reading_bb_on_aa > 0.9
    assert result.reading_aa_on_bb > 0.9
    assert result.n_aa == result.n_bb == 480


def test_split_half_fits_each_direction_on_its_own_half_only():
    n, formats, nouns, templates = _caption_table()
    x = _embeddings(n, nouns, templates, axis_a=0, axis_b=1)

    result = sensitivity.split_half(x, n, nouns, formats, templates)

    assert result.w_aa[0] > 0.9
    assert result.w_bb[1] > 0.9
    assert abs(result.cos_aa_bb) < 0.2
    assert abs(result.reading_bb_on_aa) < 0.5
    assert abs(result.reading_aa_on_bb) < 0.5


def test_held_out_reading_is_the_within_noun_and_format_spearman():
    n, formats, nouns, _ = _caption_table()
    rng = np.random.default_rng(3)
    x = rng.normal(size=(len(n), _DIM))
    direction = _unit(rng.normal(size=_DIM))
    groups = np.array([f"{a}|{b}" for a, b in zip(nouns, formats, strict=True)])

    reading = sensitivity.held_out_reading(x, n, nouns, formats, direction)

    expected = seen.within_group_spearman(
        x @ direction, np.log2(n), groups, number.MIN_GROUP_SIZE
    ).mean
    assert reading == pytest.approx(expected)


def _null_inputs(seed=0):
    n, formats, nouns, templates = _caption_table()
    x = _embeddings(n, nouns, templates, seed=seed)
    groups = np.array([f"{a}|{b}" for a, b in zip(nouns, formats, strict=True)])
    rng = np.random.default_rng(11)
    items = rng.integers(1, 11, size=60)
    target = _unit(rng.normal(size=(60, _DIM)))

    def stat(projection):
        value = seen.spearman(projection, items)
        return np.nan if value is None else value

    return target, stat, x, n, groups


def test_null_bands_have_one_sample_per_draw_and_a_q95_each():
    target, stat, x, n, groups = _null_inputs()

    bands = sensitivity.null_bands(
        target, stat, x, n, groups, n_samples=40, seed=0
    )

    for name in ("random", "permuted_text", "covariance_matched"):
        samples = getattr(bands, f"{name}_samples")
        assert samples.shape == (40,)
        assert getattr(bands, name) == pytest.approx(
            np.quantile(np.abs(samples), 0.95)
        )
    assert bands.n_samples == 40
    assert bands.seed == 0
    assert bands.as_tuple() == (
        bands.random,
        bands.permuted_text,
        bands.covariance_matched,
    )


def test_null_bands_are_reproducible_from_the_seed_and_use_stream_one():
    target, stat, x, n, groups = _null_inputs()

    first = sensitivity.null_bands(
        target, stat, x, n, groups, n_samples=30, seed=5
    )
    again = sensitivity.null_bands(
        target, stat, x, n, groups, n_samples=30, seed=5
    )
    other = sensitivity.null_bands(
        target, stat, x, n, groups, n_samples=30, seed=6
    )

    for name in ("random", "permuted_text", "covariance_matched"):
        np.testing.assert_array_equal(
            getattr(first, f"{name}_samples"),
            getattr(again, f"{name}_samples"),
        )
        assert not np.array_equal(
            getattr(first, f"{name}_samples"),
            getattr(other, f"{name}_samples"),
        )
    directions = _unit(np.random.default_rng([5, 1]).normal(size=(30, _DIM)))
    np.testing.assert_allclose(
        first.random_samples,
        [stat(target @ direction) for direction in directions],
    )


def test_null_bands_skip_undefined_samples_and_report_none_when_empty():
    target, _, x, n, groups = _null_inputs()

    bands = sensitivity.null_bands(
        target, lambda projection: np.nan, x, n, groups, n_samples=10, seed=0
    )

    assert bands.random is None
    assert bands.permuted_text is None
    assert bands.covariance_matched is None
    assert np.isnan(bands.random_samples).all()


def test_floor_and_bands_needs_the_floor_and_strictly_every_band():
    check = sensitivity.floor_and_bands

    assert check(0.4, (0.1, 0.2, 0.3), floor=0.3) is True
    assert check(0.3, (0.1, 0.2, 0.25), floor=0.3) is True
    assert check(0.29, (0.1, 0.2, 0.25), floor=0.3) is False
    assert check(0.4, (0.1, 0.4, 0.2), floor=0.3) is False
    assert check(0.4, (0.1, None, 0.2), floor=0.3) is False
    assert check(None, (0.1, 0.2, 0.3), floor=0.3) is None


_SEEDS = (0, 1, 2)
_BENCHMARKS = ("pixmo-test", "tallyqa-simple")
_BANDS = {seed: (0.1, 0.2, 0.3) for seed in _SEEDS}


def _aggregate(rho_by_seed, bands_by_seed=None):
    return sensitivity.aggregate_seeds(
        rho_by_seed,
        _BANDS if bands_by_seed is None else bands_by_seed,
        required_seeds=_SEEDS,
        min_rho=0.30,
        seed_range_max=0.05,
    )


def test_seed_range_and_k3_flip():
    stable = _aggregate({0: 0.40, 1: 0.42, 2: 0.44})
    assert stable.rho_range == pytest.approx(0.04)
    assert stable.k3_by_seed == {0: True, 1: True, 2: True}
    assert stable.k3_flips is False
    assert stable.passes is True

    wide = _aggregate({0: 0.40, 1: 0.42, 2: 0.48})
    assert wide.rho_range == pytest.approx(0.08)
    assert wide.k3_flips is False
    assert wide.passes is False

    flip = _aggregate(
        {0: 0.31, 1: 0.32, 2: 0.33},
        {0: (0.1, 0.2, 0.3), 1: (0.1, 0.2, 0.3), 2: (0.1, 0.2, 0.34)},
    )
    assert flip.k3_by_seed == {0: True, 1: True, 2: False}
    assert flip.k3_flips is True
    assert flip.passes is False

    both_fail = _aggregate({0: 0.10, 1: 0.11, 2: 0.12})
    assert both_fail.k3_flips is False
    assert both_fail.passes is True


def test_seed_aggregation_fails_on_an_undefined_rho():
    result = _aggregate({0: 0.40, 1: None, 2: 0.41})

    assert result.rho_range is None
    assert result.k3_by_seed[1] is None
    assert result.k3_flips is None
    assert result.passes is False


def test_seed_aggregation_fails_on_a_missing_seed():
    result = _aggregate({0: 0.40, 1: 0.41})

    assert result.required_seeds == _SEEDS
    assert result.rho_by_seed[2] is None
    assert result.rho_range is None
    assert result.passes is False


def test_seed_aggregation_fails_on_missing_bands_of_a_seed():
    result = _aggregate(
        {0: 0.40, 1: 0.41, 2: 0.42}, {0: _BANDS[0], 1: _BANDS[1]}
    )

    assert result.k3_by_seed[2] is None
    assert result.k3_flips is None
    assert result.passes is False


def test_seed_aggregation_uses_only_the_required_seeds():
    result = _aggregate({0: 0.40, 1: 0.41, 2: 0.42, 3: 0.90})

    assert set(result.rho_by_seed) == set(_SEEDS)
    assert result.passes is True


def _outcomes(**changes):
    outcomes = {
        "pixmo-test": {"w": True, "w_aa": True, "w_bb": True},
        "tallyqa-simple": {"w": False, "w_aa": False, "w_bb": False},
    }
    for benchmark, value in changes.items():
        outcomes[benchmark.replace("_", "-")] = value
    return outcomes


def _flags(outcomes, readings, seeds=None):
    return sensitivity.p3_flags(
        outcomes,
        readings,
        _aggregate({0: 0.40, 1: 0.41, 2: 0.42}) if seeds is None else seeds,
        benchmarks=_BENCHMARKS,
        halves=sensitivity.HALVES,
        held_out_text_rho=0.50,
    )


def test_p3_flags_pass_when_all_three_hold():
    flags = _flags(_outcomes(), (0.6, 0.5))

    assert sensitivity.HALVES == ("w_aa", "w_bb")
    assert flags.same_p1_outcome is True
    assert flags.held_out_text is True
    assert flags.seeds is True
    assert flags.passes is True


@pytest.mark.parametrize(
    "outcomes",
    [
        _outcomes(pixmo_test={"w": True, "w_aa": False, "w_bb": True}),
        _outcomes(pixmo_test={"w": True, "w_aa": None, "w_bb": True}),
        _outcomes(pixmo_test={"w": None, "w_aa": None, "w_bb": None}),
        _outcomes(pixmo_test={"w_aa": True, "w_bb": True}),
        _outcomes(pixmo_test={"w": True, "w_aa": True}),
        {"pixmo-test": _outcomes()["pixmo-test"]},
        {},
    ],
    ids=[
        "differs",
        "undefined-half",
        "all-undefined",
        "missing-reference",
        "missing-half",
        "missing-benchmark",
        "empty",
    ],
)
def test_p3_flag_a_fails_on_a_changed_or_missing_outcome(outcomes):
    flags = _flags(outcomes, (0.6, 0.6))

    assert flags.same_p1_outcome is False
    assert flags.passes is False


@pytest.mark.parametrize(
    "readings",
    [(0.6, 0.49), (None, 0.6), (0.6,), (), (0.6, 0.6, 0.6)],
    ids=["low", "undefined", "one-missing", "none", "three"],
)
def test_p3_flag_b_fails_on_a_low_or_missing_reading(readings):
    flags = _flags(_outcomes(), readings)

    assert flags.held_out_text is False
    assert flags.passes is False


def test_p3_flag_c_follows_the_seed_aggregation():
    flags = _flags(
        _outcomes(), (0.6, 0.6), _aggregate({0: 0.40, 1: 0.50, 2: 0.42})
    )

    assert flags.seeds is False
    assert flags.passes is False


def test_object_noun_overlap_matches_singular_and_plural_forms():
    overlap = sensitivity.overlaps_object_noun(
        ["dogs", "dog", "people", "airplanes", "Books", "leaves", "keyboard"]
    )

    assert overlap.tolist() == [True, True, False, False, True, True, False]
