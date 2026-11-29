"""Synthetic checks of the number-axis measurements M1 to M6 and the S6 rule."""

import dataclasses
import itertools
import json
import types

import numpy as np
import pytest

from clipfam.analysis import known
from clipfam.analysis import number
from clipfam.analysis import seen

_DIM = 32
_SIGNAL = 0
_SIZE = 1
_SPACING = 2
_SHAPES = ("dot", "ring", "star")
_NOUNS = ("apple", "boat", "cup", "kite")
_FORMATS = ("digit", "word")


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _axis(index):
    return np.eye(_DIM)[index]


def _images(
    seed,
    *,
    kind="number",
    direction=_SIGNAL,
    offset=None,
    amplitude=1.0,
    clean=(),
    unit=True,
):
    rng = np.random.default_rng(seed)
    rows = list(
        itertools.product(range(1, 11), range(3), range(3), _SHAPES, range(2))
    )
    n = np.array([row[0] for row in rows])
    log_size = np.array([row[1] for row in rows], dtype=float)
    log_spacing = np.array([row[2] for row in rows], dtype=float)
    shapes = np.array([row[3] for row in rows])
    cells = np.array([f"{row[1]}-{row[2]}" for row in rows])
    base_rows = 0.5 * rng.normal(size=(3, _DIM))
    base_rows[:, list(clean)] = 0
    bases = dict(zip(_SHAPES, base_rows, strict=True))
    x = np.stack([bases[shape] for shape in shapes])
    x += 0.15 * rng.normal(size=x.shape)
    log_n = np.log2(n) - np.log2(n).mean()
    if kind == "number":
        x += amplitude * np.outer(log_n, _axis(direction))
        x += 0.3 * np.outer(log_size - 1, _axis(_SIZE))
        x += 0.3 * np.outer(log_spacing - 1, _axis(_SPACING))
    elif kind == "area":
        x += 0.5 * np.outer(log_n + log_size - 1, _axis(direction))
    elif kind == "plural":
        x += np.outer(n >= 2, _axis(direction))
    elif kind == "single":
        x -= 2 * np.outer(n == 1, _axis(direction))
    elif kind == "per_shape":
        for i, shape in enumerate(_SHAPES):
            rows = shapes == shape
            x[rows] += np.outer(log_n[rows], _axis(3 + i))
    if unit:
        x = _unit(x)
    if offset is not None:
        x = x + offset
    return number.Images(x, n, shapes, cells, log_size, log_spacing)


def _reader(images, **kwargs):
    return number.image_reader(
        images, n_permutations=50, n_resamples=300, **kwargs
    )


@pytest.fixture(scope="module")
def shared_images():
    return _images(1)


@pytest.fixture(scope="module")
def shared_reader(shared_images):
    return _reader(shared_images)


def test_image_reader_recovers_a_planted_number_direction(shared_reader):
    ridge = shared_reader.fits["ridge"]
    assert shared_reader.rho == ridge.within_group.mean
    assert shared_reader.rho > 0.9
    assert set(ridge.within_group.per_group) == set(_SHAPES)
    assert ridge.secondary.mean > 0.9
    assert shared_reader.fits["difference_of_means"].rho > 0.9
    assert shared_reader.rho > shared_reader.random_band.within_group.mean
    assert shared_reader.rho > shared_reader.permutation_band.within_group.mean


def test_axis_test_finds_number_nearest_for_a_number_signal(shared_reader):
    axis = shared_reader.axis
    assert axis.nearest == "number"
    assert axis.fraction == 1.0
    assert axis.passed
    assert axis.angles["number"] < 10
    assert sum(axis.nearest_counts.values()) == axis.n_resamples == 300


def test_area_only_signal_fails_the_axis_test():
    reader = _reader(_images(2, kind="area"))
    assert reader.rho > 0.5
    assert reader.axis.nearest == "total_area"
    assert reader.axis.angles["total_area"] < 10
    assert reader.axis.fraction < number.AXIS_MIN_FRACTION
    assert not reader.axis.passed


def test_constant_scores_never_pass_the_axis_test():
    images = _images(3)
    flat = number.axis_test(np.ones(len(images.n)), images, n_resamples=20)
    assert flat.nearest is None
    assert flat.fraction == 0
    assert not flat.passed


def test_pure_noise_image_reader_sits_inside_both_bands():
    reader = _reader(_images(4, kind="none"))
    assert abs(reader.rho) <= reader.random_band.within_group.mean
    assert abs(reader.rho) <= reader.permutation_band.within_group.mean


def test_image_reader_to_dict_is_json_ready(shared_reader):
    data = shared_reader.to_dict()
    json.dumps(data)
    assert data["rho"] == shared_reader.rho
    assert data["axis"]["passed"] is True
    assert set(data["fits"]) == {"ridge", "difference_of_means"}


def test_images_reject_misaligned_arrays():
    images = _images(5)
    with pytest.raises(ValueError, match="one row per image"):
        number.Images(
            images.x,
            images.n[:-1],
            images.shapes,
            images.cells,
            images.log_size,
            images.log_spacing,
        )


def _captions(seed, *, kind="number", direction=_SIGNAL, clean=()):
    rng = np.random.default_rng(seed)
    rows = list(itertools.product(range(1, 11), _NOUNS, _FORMATS, range(6)))
    n = np.array([row[0] for row in rows])
    nouns = np.array([row[1] for row in rows])
    groups = np.array([f"{row[1]}|{row[2]}" for row in rows])
    bases = {name: 0.5 * rng.normal(size=_DIM) for name in sorted(set(groups))}
    for base in bases.values():
        base[list(clean)] = 0
    x = np.stack([bases[group] for group in groups])
    x += 0.15 * rng.normal(size=x.shape)
    log_n = np.log2(n) - np.log2(n).mean()
    if kind == "number":
        x += np.outer(log_n, _axis(direction))
    elif kind == "plural":
        x = np.stack([bases[group] for group in groups])
        x += np.outer(n >= 2, _axis(direction))
    elif kind == "one_on_top":
        top = np.where(n == 1, log_n.max() + 1, log_n)
        x += np.outer(top, _axis(direction))
    elif kind == "identity":
        x += np.eye(_DIM)[10 + n - 1]
    return number.Captions(_unit(x), n, groups, nouns)


def _controls(captions, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(len(captions.n), 3))


_CONTROL_NAMES = ("token_count", "numeral_zipf", "norm")


def _text_reader(captions, controls, **kwargs):
    return number.text_reader(
        captions, controls, _CONTROL_NAMES, n_permutations=50, **kwargs
    )


@pytest.fixture(scope="module")
def shared_captions():
    return _captions(11)


@pytest.fixture(scope="module")
def shared_text_reader(shared_captions):
    return _text_reader(shared_captions, _controls(shared_captions, 12))


def test_text_reader_recovers_a_planted_number_direction(shared_text_reader):
    reader = shared_text_reader
    assert reader.rho == reader.fit.within_group.mean
    assert reader.rho > 0.9
    assert len(reader.fit.within_group.per_group) == 8
    assert reader.fit.secondary.mean > 0.9
    assert reader.rho > reader.random_band.within_group.mean
    assert reader.rho > reader.permutation_band.within_group.mean
    assert reader.control_names == _CONTROL_NAMES
    assert reader.partial_spearman > 0.9
    assert reader.partial_spearman_without_one > 0.9
    assert reader.within_group_without_one.mean > 0.9


def test_text_reader_partial_spearman_removes_a_control_that_is_the_count(
    shared_captions,
):
    controls = _controls(shared_captions, 13)
    controls[:, 0] = shared_captions.n
    reader = _text_reader(shared_captions, controls)
    assert reader.rho > 0.9
    assert reader.partial_spearman is None


def test_pure_noise_text_reader_sits_inside_both_bands():
    captions = _captions(14, kind="none")
    reader = _text_reader(captions, _controls(captions, 15))
    assert abs(reader.rho) <= reader.random_band.within_group.mean
    assert abs(reader.rho) <= reader.permutation_band.within_group.mean


def test_text_permutation_null_keeps_number_folds_and_group_strata():
    captions = _captions(16)
    reader = _text_reader(captions, _controls(captions, 17))
    samples = reader.permutation_band.per_group_samples
    assert set(samples) == set(captions.groups)
    assert all(len(values) == 50 for values in samples.values())


def test_text_reader_rejects_controls_that_do_not_match_names(
    shared_captions,
):
    with pytest.raises(ValueError, match="Control columns"):
        number.text_reader(
            shared_captions,
            _controls(shared_captions, 18)[:, :2],
            _CONTROL_NAMES,
        )


def test_text_reader_to_dict_is_json_ready(shared_text_reader):
    data = shared_text_reader.to_dict()
    json.dumps(data)
    assert data["rho"] == shared_text_reader.rho
    assert data["control_names"] == list(_CONTROL_NAMES)


def _shared(captions, images, comparisons=None, **kwargs):
    if comparisons is None:
        comparisons = {"plural": _axis(5), "page": _axis(6)}
    return number.shared_axis(
        captions,
        images,
        comparisons,
        n_random=2_000,
        n_permutations=50,
        n_covariance=50,
        **kwargs,
    )


def test_shared_direction_clears_every_cosine_band(
    shared_captions, shared_images
):
    shared = _shared(shared_captions, shared_images)
    band = shared.band
    assert shared.method == "difference_of_means"
    assert shared.cosine == band.cosine > 0.9
    assert band.cosine > band.random_abs_q95
    assert band.cosine > band.permutation_abs_q95
    assert band.cosine > band.covariance_abs_q95
    assert len(band.permutation_samples) == len(band.covariance_samples) == 50
    assert shared.text_direction[_SIGNAL] > 0.9
    assert shared.image_direction[_SIGNAL] > 0.9
    assert set(shared.comparisons) == {"plural", "page"}
    assert shared.exceeds_comparisons


def test_unrelated_directions_sit_inside_the_isotropic_band(shared_images):
    captions = _captions(21, direction=7)
    shared = _shared(captions, shared_images)
    assert abs(shared.cosine) < shared.band.random_abs_q95


def test_a_comparison_direction_as_close_as_c_is_not_exceeded(
    shared_captions, shared_images
):
    plain = _shared(shared_captions, shared_images)
    shared = _shared(
        shared_captions,
        shared_images,
        {"plural": -plain.image_direction, "room": _axis(6)},
    )
    assert shared.comparisons["plural"] == pytest.approx(-1)
    assert not shared.exceeds_comparisons


def test_plural_direction_points_from_singular_to_plural():
    rng = np.random.default_rng(22)
    singular = _unit(rng.normal(size=(24, _DIM)))
    plural = _unit(singular + 0.5 * _axis(4))
    direction = number.plural_direction(singular, plural)
    assert np.linalg.norm(direction) == pytest.approx(1)
    assert direction[4] > 0.9


def test_count_direction_fits_log2_n_toward_larger_n(shared_captions):
    for method in number.METHODS:
        direction = number.count_direction(shared_captions, method)
        assert direction[_SIGNAL] > 0.9


def test_shared_axis_to_dict_is_json_ready(shared_captions, shared_images):
    data = _shared(shared_captions, shared_images).to_dict()
    json.dumps(data)
    assert data["cosine"] == data["band"]["cosine"]
    assert isinstance(data["text_direction"], list)
    assert data["exceeds_comparisons"] is True


def _transfer(captions, images, reader, plural=None, **kwargs):
    return number.transfer(
        captions,
        images,
        reader,
        _axis(5) if plural is None else plural,
        n_permutations=50,
        n_covariance=50,
        n_resamples=300,
        **kwargs,
    )


@pytest.fixture(scope="module")
def shared_transfer(shared_captions, shared_images, shared_reader):
    return _transfer(shared_captions, shared_images, shared_reader)


def test_shared_direction_transfers_above_every_band(
    shared_transfer, shared_reader
):
    result = shared_transfer
    assert result.method == "difference_of_means"
    assert result.rho == result.within_group.mean > 0.9
    assert set(result.within_group.per_group) == set(_SHAPES)
    assert result.rho > result.random_band.within_group.mean
    assert result.rho > result.permuted_text_band.within_group.mean
    assert result.rho > result.covariance_band.within_group.mean
    expected = result.rho / shared_reader.fits["difference_of_means"].rho
    assert result.tau == pytest.approx(expected)
    assert result.tau > 0.9


def test_shared_direction_transfer_passes_axis_and_plural(shared_transfer):
    assert shared_transfer.axis.nearest == "number"
    assert shared_transfer.axis.passed
    assert shared_transfer.plural.rho > 0.9
    assert abs(shared_transfer.plural.plural_rho) < 0.2
    assert shared_transfer.plural.exceeds


def test_shared_direction_calibrates_in_every_gap_arm(shared_transfer):
    assert tuple(shared_transfer.calibration) == number.GAP_ARMS
    for arm in shared_transfer.calibration.values():
        assert arm.r2 > 0.5
        assert arm.mae < 0.5


def test_a_modality_mean_offset_moves_only_the_uncorrected_calibration(
    shared_captions, shared_images, shared_reader, shared_transfer
):
    shifted = _images(1, offset=0.5 * _axis(_SIGNAL))
    np.testing.assert_allclose(
        shifted.x - 0.5 * _axis(_SIGNAL), shared_images.x
    )
    result = _transfer(shared_captions, shifted, shared_reader)
    assert result.rho == pytest.approx(shared_transfer.rho)
    before = shared_transfer.calibration
    after = result.calibration
    assert after["none"].mae > before["none"].mae + 0.5
    for arm in ("centered", "centered_zscored"):
        assert after[arm].mae == pytest.approx(before[arm].mae)
        assert after[arm].r2 == pytest.approx(before[arm].r2)
        assert after[arm].mae < after["none"].mae


def test_pure_noise_transfer_sits_inside_every_band():
    images = _images(31, kind="none")
    reader = _reader(images)
    result = _transfer(_captions(32, kind="none"), images, reader)
    assert abs(result.rho) <= result.random_band.within_group.mean
    assert abs(result.rho) <= result.permuted_text_band.within_group.mean
    assert abs(result.rho) <= result.covariance_band.within_group.mean


def test_a_plural_only_signal_does_not_beat_the_plural_direction():
    captions = _captions(33, kind="plural", direction=4)
    images = _images(34, kind="plural", direction=4)
    plural = number.plural_direction(
        captions.x[captions.n == 1], captions.x[captions.n == 2]
    )
    result = _transfer(captions, images, _reader(images), plural)
    assert result.plural.rho == pytest.approx(result.plural.plural_rho)
    assert not result.plural.exceeds


def test_transfer_to_dict_is_json_ready(shared_transfer):
    data = shared_transfer.to_dict()
    json.dumps(data)
    assert data["rho"] == shared_transfer.rho
    assert data["tau"] == shared_transfer.tau
    assert data["axis"]["passed"] is True
    assert data["plural"]["exceeds"] is True
    assert set(data["calibration"]) == set(number.GAP_ARMS)


def _planted_positions(values, form, seed, *, noise=0.05, rows=40):
    rng = np.random.default_rng(seed)
    n = np.repeat(values, rows)
    centre = {"linear": n, "log": np.log2(n), "sqrt": np.sqrt(n)}[form]
    return centre + noise * rng.normal(size=len(n)), n


def test_scale_prefers_the_linear_form_for_linear_positions():
    scores, n = _planted_positions(np.arange(1, 11), "linear", 41)
    result = number.scale_from_scores(scores, n, n_resamples=200)
    assert result.n_values == tuple(range(1, 11))
    assert len(result.positions) == 10
    assert result.linear.r2 > 0.99
    assert result.linear.r2 > result.log.r2
    assert result.power.exponent == pytest.approx(1, abs=0.05)
    low, high = result.power.interval
    assert low < 1 < high
    assert result.d_prime_difference.r2 > result.d_prime_ratio.r2


def test_scale_prefers_the_log_form_on_the_wide_range():
    wide = np.array([1, 2, 3, 5, 8, 13, 20, 32, 50, 80, 100])
    scores, n = _planted_positions(wide, "log", 42)
    result = number.scale_from_scores(scores, n, n_resamples=200)
    assert result.n_values == tuple(wide)
    assert result.log.r2 > 0.99
    assert result.log.r2 > result.linear.r2
    assert result.power.exponent < 0.2
    assert result.d_prime_ratio.r2 > result.d_prime_difference.r2
    assert result.d_prime_ratio.slope > 0


def test_scale_recovers_a_power_exponent_with_its_interval():
    scores, n = _planted_positions(np.arange(1, 11), "sqrt", 43, noise=0.01)
    result = number.scale_from_scores(scores, n, n_resamples=200, seed=5)
    assert result.power.exponent == pytest.approx(0.5, abs=0.05)
    low, high = result.power.interval
    assert low < 0.5 < high
    assert result.power.r2 >= max(result.linear.r2, result.log.r2)
    assert result.power.n_resamples == 200
    assert result.power.seed == 5


def test_scale_lists_every_pair_once():
    scores, n = _planted_positions(np.arange(1, 6), "linear", 44)
    result = number.scale_from_scores(scores, n, n_resamples=10)
    assert [pair[:2] for pair in result.d_prime] == [
        (i, j) for i in range(1, 6) for j in range(i + 1, 6)
    ]
    assert all(pair[2] > 0 for pair in result.d_prime)


def test_scale_works_for_either_tower(shared_images, shared_captions):
    image = number.scale(
        shared_images.x, shared_images.n, shared_images.shapes, n_resamples=50
    )
    text = number.scale(
        shared_captions.x,
        shared_captions.n,
        shared_captions.nouns,
        n_resamples=50,
    )
    for result in (image, text):
        assert result.n_values == tuple(range(1, 11))
        assert result.log.r2 > result.linear.r2
        assert np.all(np.diff(result.positions) > 0)


def test_scale_needs_three_count_values():
    scores, n = _planted_positions(np.array([1, 2]), "linear", 45)
    with pytest.raises(ValueError, match="three"):
        number.scale_from_scores(scores, n, n_resamples=10)


def test_scale_to_dict_is_json_ready():
    scores, n = _planted_positions(np.arange(1, 6), "linear", 46)
    result = number.scale_from_scores(scores, n, n_resamples=10)
    data = json.loads(json.dumps(result.to_dict()))
    assert set(data["power"]) >= {"exponent", "interval", "r2"}
    assert data["n_values"] == [1, 2, 3, 4, 5]


def _one_hot_images(shift=0):
    images = _images(51)
    classes = np.eye(_DIM)[:10]
    x = classes[(images.n - 1 + shift) % 10]
    return dataclasses.replace(images, x=x), classes


def test_zero_shot_counting_is_exact_on_matching_class_texts():
    images, classes = _one_hot_images()
    result = number.zero_shot_counting(images, classes, 100.0, n_resamples=50)
    assert result.chance == pytest.approx(0.1)
    assert result.top1 == 1
    assert result.mean_deviation == 0
    assert result.within_group.mean == pytest.approx(1)
    assert set(result.within_group.per_group) == set(_SHAPES)
    assert result.axis.nearest == "number"
    assert result.axis.passed


def test_zero_shot_counting_measures_mean_deviation_of_the_top_class():
    images, classes = _one_hot_images(shift=1)
    result = number.zero_shot_counting(images, classes, 100.0, n_resamples=10)
    assert result.top1 == 0
    assert result.mean_deviation == pytest.approx((9 * 1 + 9) / 10)


def test_zero_shot_expected_count_reads_a_number_direction(shared_images):
    classes = np.stack(
        [
            shared_images.x[shared_images.n == k].mean(axis=0)
            for k in range(1, 11)
        ]
    )
    result = number.zero_shot_counting(
        shared_images, classes, 100.0, n_resamples=50
    )
    assert result.top1 > 2 * result.chance
    assert result.mean_deviation < 2
    assert result.within_group.mean > 0.8
    assert result.spearman > 0.8
    assert result.axis.passed


def test_zero_shot_counting_rejects_images_outside_the_classes():
    images, classes = _one_hot_images()
    with pytest.raises(ValueError, match="class"):
        number.zero_shot_counting(
            images, classes[:9], 100.0, class_n=range(1, 10)
        )


def test_zero_shot_counting_to_dict_is_json_ready():
    images, classes = _one_hot_images()
    result = number.zero_shot_counting(images, classes, 100.0, n_resamples=10)
    data = json.loads(json.dumps(result.to_dict()))
    assert data["top1"] == 1
    assert data["axis"]["passed"] is True
    assert data["class_n"] == list(range(1, 11))


def _null(q95):
    return seen.SpearmanBand(q95, seen.WithinGroup({}, q95), (), ())


def _axis_result(fraction):
    return number.AxisTest(
        (1.0, 0.0, 0.0),
        dict.fromkeys(number.FEATURE_AXES, 45.0) | {"number": 0.0},
        "number",
        fraction,
        {"number": round(1000 * fraction)},
        1000,
        0,
    )


def _fit(rho):
    return number.ReaderFit(
        seen.WithinGroup({}, rho), rho, seen.WithinGroup({}, rho)
    )


def _image_result(rho=0.7, random=0.1, permutation=0.1, fraction=1.0):
    return number.ImageReader(
        {"ridge": _fit(rho), "difference_of_means": _fit(rho)},
        _null(random),
        _null(permutation),
        _axis_result(fraction),
    )


def _text_result(rho=0.7, random=0.1, permutation=0.1):
    return number.TextReader(
        _fit(rho),
        _null(random),
        _null(permutation),
        None,
        None,
        seen.WithinGroup({}, None),
        (),
    )


def _shared_result(c=0.6, random=0.1, permutation=0.1, covariance=0.1):
    return number.SharedAxis(
        "difference_of_means",
        np.zeros(2),
        np.zeros(2),
        known.CosineBand(c, random, permutation, (), covariance, ()),
        {},
    )


def _transfer_result(
    rho=0.6,
    tau=0.8,
    random=0.1,
    permuted=0.1,
    covariance=0.1,
    fraction=1.0,
    many=0.5,
    plural=0.1,
):
    return number.Transfer(
        "difference_of_means",
        seen.WithinGroup({}, rho),
        tau,
        _null(random),
        _null(permuted),
        _null(covariance),
        _axis_result(fraction),
        number.PluralComparison(many, plural),
        {},
    )


def _decide(**overrides):
    inputs = {
        "reader": _image_result(),
        "text": _text_result(),
        "shared": _shared_result(),
        "transfer": _transfer_result(),
        "openai_shared": _shared_result(),
        "openai_transfer": _transfer_result(),
    }
    return number.decide_number(**(inputs | overrides))


_CONDITION_NAMES = (
    "K1",
    "K2",
    "K3",
    "K4",
    "K5",
    "C1_readers",
    "C2_transfer",
    "C3_shared_axis",
    "C4_openai",
)


def test_decision_continues_when_every_condition_holds():
    result = _decide()
    assert result.decision == number.CONTINUE == "continue"
    assert result.failed == ()
    assert tuple(item.name for item in result.conditions) == _CONDITION_NAMES
    assert {item.gate for item in result.conditions} == {"kill", "continue"}
    assert len(result.reasons) == len(_CONDITION_NAMES)


def test_decision_thresholds_are_the_preregistered_constants():
    assert number.KILL_RHO == 0.30
    assert number.CONTINUE_RHO == 0.50
    assert number.CONTINUE_TAU == 0.50


@pytest.mark.parametrize(
    "overrides",
    [
        {"reader": _image_result(rho=0.29)},
        {"text": _text_result(rho=0.29)},
    ],
)
def test_k1_kills_a_reader_below_the_floor(overrides):
    result = _decide(**overrides)
    assert result.decision == number.KILL == "kill"
    assert result.failed[0] == "K1"
    assert "below 0.30" in result.reasons[0]


def test_k1_floor_is_inclusive_at_the_threshold():
    result = _decide(reader=_image_result(rho=0.30))
    assert "K1" not in result.failed
    assert result.decision == number.HOLD


@pytest.mark.parametrize(
    "overrides",
    [
        {"reader": _image_result(rho=0.6, random=0.6)},
        {"reader": _image_result(rho=0.6, permutation=0.65)},
        {"text": _text_result(rho=0.6, random=0.6)},
        {"text": _text_result(rho=0.6, permutation=0.65)},
    ],
)
def test_k1_kills_a_reader_at_or_below_a_band(overrides):
    result = _decide(**overrides)
    assert result.decision == number.KILL
    assert result.failed == ("K1",)
    assert "at or below" in result.reasons[0]


def test_k2_kills_when_number_is_not_nearest_for_the_image_reader():
    result = _decide(reader=_image_result(fraction=0.94))
    assert result.decision == number.KILL
    assert result.failed == ("K2",)


def test_k3_kills_a_transfer_below_the_floor():
    result = _decide(transfer=_transfer_result(rho=0.29))
    assert result.decision == number.KILL
    assert "K3" in result.failed
    assert "C2_transfer" in result.failed


@pytest.mark.parametrize("band", ["random", "permuted", "covariance"])
def test_k3_kills_a_transfer_at_a_band(band):
    result = _decide(transfer=_transfer_result(**{band: 0.6}))
    assert result.decision == number.KILL
    assert result.failed == ("K3",)


def test_k4_kills_when_number_is_not_nearest_for_the_transfer():
    result = _decide(transfer=_transfer_result(fraction=0.5))
    assert result.decision == number.KILL
    assert result.failed == ("K4",)


def test_k5_kills_when_transfer_does_not_exceed_the_plural_direction():
    result = _decide(transfer=_transfer_result(many=0.3, plural=0.3))
    assert result.decision == number.KILL
    assert result.failed == ("K5",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"reader": _image_result(rho=0.45)},
        {"text": _text_result(rho=0.45)},
    ],
)
def test_c1_holds_a_reader_below_the_continue_floor(overrides):
    result = _decide(**overrides)
    assert result.decision == number.HOLD == "hold"
    assert result.failed == ("C1_readers",)


@pytest.mark.parametrize(
    "transfer", [_transfer_result(rho=0.45), _transfer_result(tau=0.45)]
)
def test_c2_holds_a_weak_transfer_or_tau(transfer):
    result = _decide(transfer=transfer)
    assert result.decision == number.HOLD
    assert result.failed == ("C2_transfer",)


@pytest.mark.parametrize(
    "shared",
    [
        _shared_result(c=-0.6),
        _shared_result(random=0.6),
        _shared_result(permutation=0.7),
        _shared_result(covariance=0.6),
    ],
)
def test_c3_holds_a_cosine_not_positive_or_not_above_a_band(shared):
    # The openai cosine keeps the same sign so only C3 can fail.
    openai = _shared_result(c=0.6 if shared.cosine > 0 else -0.6)
    result = _decide(shared=shared, openai_shared=openai)
    assert result.decision == number.HOLD
    assert result.failed == ("C3_shared_axis",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"openai_shared": _shared_result(c=-0.6)},
        {"openai_shared": _shared_result(covariance=0.6)},
        {"openai_transfer": _transfer_result(rho=-0.6)},
        {"openai_transfer": _transfer_result(permuted=0.6)},
    ],
)
def test_c4_holds_when_openai_misses_the_sign_or_a_band(overrides):
    result = _decide(**overrides)
    assert result.decision == number.HOLD
    assert result.failed == ("C4_openai",)


def test_decision_holds_and_lists_every_failed_condition():
    result = _decide(
        text=_text_result(rho=0.4),
        shared=_shared_result(c=0.05),
        openai_transfer=_transfer_result(covariance=0.7),
    )
    assert result.decision == number.HOLD
    assert result.failed == ("C1_readers", "C3_shared_axis", "C4_openai")
    assert [reason.split(":")[0] for reason in result.reasons] == list(
        result.failed
    )


def test_a_kill_also_lists_failed_continue_conditions():
    result = _decide(
        reader=_image_result(rho=0.2), shared=_shared_result(c=0.05)
    )
    assert result.decision == number.KILL
    assert result.failed == ("K1", "C1_readers", "C3_shared_axis")


def test_undefined_statistics_fail_their_conditions():
    result = _decide(
        reader=_image_result(rho=None), openai_shared=_shared_result(c=None)
    )
    assert result.decision == number.KILL
    assert result.failed == ("K1", "C1_readers", "C4_openai")


def test_decision_requires_the_primary_method():
    shared = dataclasses.replace(_shared_result(), method="ridge")
    with pytest.raises(ValueError, match="difference_of_means"):
        _decide(shared=shared)


def test_decision_to_dict_is_json_ready():
    data = json.loads(json.dumps(_decide(text=_text_result(rho=0.4)).to_dict()))
    assert data["decision"] == "hold"
    assert data["failed"] == ["C1_readers"]
    assert data["conditions"][0] == {
        "gate": "kill",
        "name": "K1",
        "passed": True,
        "detail": data["conditions"][0]["detail"],
    }


def test_text_permutation_null_is_centred_on_grouped_noise():
    captions = _captions(14, kind="none")
    reader = _text_reader(captions, _controls(captions, 15))
    band = reader.permutation_band
    samples = np.array(band.within_group_mean_samples, dtype=float)
    assert abs(samples.mean()) < 0.05
    assert band.within_group.mean < 0.2


def test_text_permutation_null_is_centred_under_a_planted_signal(
    shared_text_reader,
):
    band = shared_text_reader.permutation_band
    samples = np.array(band.within_group_mean_samples, dtype=float)
    assert abs(samples.mean()) < 0.05
    assert band.within_group.mean < 0.2


def test_text_reader_with_no_permutations_has_an_empty_band(shared_captions):
    reader = number.text_reader(
        shared_captions,
        _controls(shared_captions, 61),
        _CONTROL_NAMES,
        n_permutations=0,
    )
    assert reader.permutation_band == seen.SpearmanBand(
        None, seen.WithinGroup({}, None), (), ()
    )


def test_scale_without_any_defined_d_prime_reports_no_d_prime_fit():
    n = np.repeat(np.arange(1, 6), 4)
    result = number.scale_from_scores(n.astype(float), n, n_resamples=10)
    assert all(pair[2] is None for pair in result.d_prime)
    assert result.d_prime_ratio is None
    assert result.d_prime_difference is None
    assert result.linear.r2 == pytest.approx(1)
    json.dumps(result.to_dict(), allow_nan=False)


def test_zero_shot_counting_rejects_misaligned_or_repeated_classes():
    images, classes = _one_hot_images()
    with pytest.raises(ValueError, match="one class text per count"):
        number.zero_shot_counting(images, classes[:9], 100.0)
    with pytest.raises(ValueError, match="distinct"):
        number.zero_shot_counting(
            images, classes, 100.0, class_n=(1, 2, 3, 4, 5, 6, 7, 8, 9, 9)
        )


def test_z_scoring_beats_centering_when_image_amplitude_is_smaller():
    # Bases are zeroed on the count axis so group offsets do not swamp the
    # per-modality spread that z-scoring corrects.
    captions = _captions(75, clean=(_SIGNAL,))
    images = _images(62, amplitude=0.25, clean=(_SIGNAL,))
    result = _transfer(captions, images, _reader(images))
    calibration = result.calibration
    assert result.rho > 0.5
    assert calibration["centered_zscored"].mae < 0.5
    assert (
        calibration["centered_zscored"].mae < calibration["centered"].mae - 0.1
    )


def test_plural_comparison_ignores_a_signal_carried_only_by_n_of_one(
    shared_captions,
):
    images = _images(63, kind="single")
    result = _transfer(shared_captions, images, _reader(images))
    assert abs(result.plural.rho) < 0.1
    assert abs(result.plural.plural_rho) < 0.1


def test_text_sensitivity_without_one_drops_captions_at_n_of_one():
    # Captions at N = 1 sit beyond the largest count on the axis, so they
    # lower rho_X; leave-one-number-out cannot learn a step at N = 1 alone.
    captions = _captions(64, kind="one_on_top")
    reader = _text_reader(captions, _controls(captions, 65))
    assert reader.within_group_without_one.mean > reader.rho + 0.2
    assert reader.partial_spearman_without_one > 0.2


@pytest.mark.parametrize("name", list(number.FEATURE_AXES))
def test_axis_test_reports_each_planted_axis_as_nearest(name):
    images = _images(66)
    features = np.column_stack(
        (images.log_n, images.log_size, images.log_spacing)
    )
    scores = features @ np.array(number.FEATURE_AXES[name])
    result = number.axis_test(scores, images, n_resamples=50)
    assert result.nearest == name
    assert result.angles[name] == pytest.approx(0, abs=1e-5)
    assert result.passed == (name == "number")


def test_axis_test_does_not_read_a_negated_item_area_as_number():
    images = _images(67)
    scores = images.log_n - images.log_size
    result = number.axis_test(scores, images, n_resamples=50)
    assert result.nearest == "item_area"
    assert not result.passed


def test_axis_test_fails_an_exact_tie_between_number_and_total_area():
    images = _images(68)
    slope = np.array([1 + 1 / np.sqrt(2), 1 / np.sqrt(2), 0.0])
    features = np.column_stack(
        (images.log_n, images.log_size, images.log_spacing)
    )
    result = number.axis_test(features @ slope, images, n_resamples=50)
    assert result.angles["number"] == pytest.approx(22.5)
    assert result.angles["total_area"] == pytest.approx(22.5)
    assert result.nearest is None
    assert result.fraction == 0
    assert not result.passed


def test_image_reader_holds_out_whole_shapes():
    images = _images(71, kind="per_shape", clean=(3, 4, 5), unit=False)
    ridge = _reader(images).fits["ridge"]
    assert abs(ridge.rho) < 0.3
    assert ridge.secondary.mean > 0.8


def test_text_reader_holds_out_whole_numbers():
    captions = _captions(70, kind="identity", clean=tuple(range(10, 20)))
    reader = _text_reader(captions, _controls(captions, 71))
    assert abs(reader.rho) < 0.3
    assert reader.fit.secondary.mean > 0.8


def test_zero_shot_counting_applies_the_logit_scale():
    classes = np.eye(_DIM)[:10]
    near_one = _unit(classes[0] + 0.9 * classes[9])
    x = np.stack([near_one] * 20 + [classes[1]] * 20)
    n = np.repeat([1, 2], 20)
    zeros = np.zeros(40)
    images = number.Images(
        x, n, np.repeat(["dot"], 40), np.repeat(["c"], 40), zeros, zeros
    )
    sharp = number.zero_shot_counting(images, classes, 100.0, n_resamples=10)
    flat = number.zero_shot_counting(images, classes, 1.0, n_resamples=10)
    assert sharp.spearman == pytest.approx(1)
    assert flat.spearman == pytest.approx(-1)


def test_measurement_constants_are_the_specified_values():
    assert number.NULL_SAMPLES == 100
    assert number.ISOTROPIC_PAIRS == 10_000
    assert number.AXIS_RESAMPLES == 1_000
    assert number.AXIS_MIN_FRACTION == 0.95
    assert number.SCALE_RESAMPLES == 1_000


@pytest.mark.parametrize(
    "overrides",
    [
        {"text": _text_result(rho=0.30)},
        {"transfer": _transfer_result(rho=0.30)},
    ],
)
def test_kill_floor_is_inclusive_for_rho_x_and_rho_t(overrides):
    result = _decide(**overrides)
    assert "K1" not in result.failed
    assert "K3" not in result.failed
    assert result.decision == number.HOLD


def test_continue_floors_are_inclusive_at_the_thresholds():
    result = _decide(
        reader=_image_result(rho=0.50),
        text=_text_result(rho=0.50),
        transfer=_transfer_result(rho=0.50, tau=0.50),
        openai_transfer=_transfer_result(rho=0.50),
    )
    assert result.decision == number.CONTINUE


def test_axis_fraction_at_the_minimum_passes_k2_and_k4():
    result = _decide(
        reader=_image_result(fraction=0.95),
        transfer=_transfer_result(fraction=0.95),
    )
    assert result.decision == number.CONTINUE


def test_stratum_centering_is_a_no_op_for_the_real_text_fit(shared_captions):
    captions = shared_captions
    folds = captions.n.astype(str)
    centered = number._stratum_centered_scores(
        captions.x, captions.log_n[:, None], captions.groups, folds, 0
    )[:, 0]
    plain = seen.out_of_fold_scores(
        captions.x, captions.log_n, folds, "ridge", "logo"
    )
    np.testing.assert_allclose(centered, plain, atol=1e-10)


def test_subset_keeps_every_column_aligned(shared_images, shared_captions):
    rows = shared_images.n <= 3
    images = shared_images.subset(rows)
    assert set(images.n.tolist()) == {1, 2, 3}
    for field in dataclasses.fields(images):
        np.testing.assert_array_equal(
            getattr(images, field.name),
            getattr(shared_images, field.name)[rows],
        )
    texts = shared_captions.subset(shared_captions.nouns == "boat")
    assert set(texts.nouns.tolist()) == {"boat"}
    assert len(texts.groups) == len(texts.x) == 120


def test_captions_reject_misaligned_arrays(shared_captions):
    with pytest.raises(ValueError, match="one row per caption"):
        number.Captions(
            shared_captions.x,
            shared_captions.n[:-1],
            shared_captions.groups,
            shared_captions.nouns,
        )


def test_shared_text_refits_give_the_same_axis_and_transfer(
    shared_captions, shared_images, shared_reader, shared_transfer
):
    text_nulls = number.refit_nulls(
        shared_captions,
        shared_captions.groups,
        "difference_of_means",
        n_permutations=50,
        n_covariance=50,
        seed=0,
    )
    assert text_nulls[0].shape == text_nulls[1].shape == (50, _DIM)
    plain = _shared(shared_captions, shared_images)
    reused = _shared(shared_captions, shared_images, text_nulls=text_nulls)
    assert reused.to_dict() == plain.to_dict()
    again = _transfer(
        shared_captions, shared_images, shared_reader, text_nulls=text_nulls
    )
    assert again.to_dict() == shared_transfer.to_dict()


def test_transfer_reuses_the_image_reader_random_band(
    shared_transfer, shared_reader
):
    assert shared_transfer.random_band == shared_reader.random_band


def test_gap_projections_use_the_reference_statistics():
    rng = np.random.default_rng(0)
    fit = rng.normal(size=(30, 4)) + 2.0
    phrases = rng.normal(size=(5, 4)) - 1.0
    images = rng.normal(size=(20, 4)) + 0.5
    direction = _unit(rng.normal(size=4))

    def project(arm):
        return number._gap_projections(
            phrases, images, direction, arm, reference=fit
        )

    phrase, image = project("none")
    np.testing.assert_allclose(phrase, phrases @ direction)
    np.testing.assert_allclose(image, images @ direction)
    centered_phrases = _unit(phrases - fit.mean(axis=0)) @ direction
    centered_images = _unit(images - images.mean(axis=0)) @ direction
    phrase, image = project("centered")
    np.testing.assert_allclose(phrase, centered_phrases)
    np.testing.assert_allclose(image, centered_images)
    reference = _unit(fit - fit.mean(axis=0)) @ direction
    phrase, image = project("centered_zscored")
    np.testing.assert_allclose(
        phrase, (centered_phrases - reference.mean()) / reference.std()
    )
    np.testing.assert_allclose(
        image,
        (centered_images - centered_images.mean()) / centered_images.std(),
    )
    with pytest.raises(ValueError, match="gap arm"):
        project("other")


def test_gap_projections_default_to_their_own_text_statistics():
    rng = np.random.default_rng(1)
    texts = rng.normal(size=(30, 4)) + 2.0
    images = rng.normal(size=(20, 4)) + 0.5
    direction = _unit(rng.normal(size=4))
    for arm in number.GAP_ARMS:
        own = number._gap_projections(texts, images, direction, arm)
        explicit = number._gap_projections(
            texts, images, direction, arm, reference=texts
        )
        for left, right in zip(own, explicit, strict=True):
            np.testing.assert_array_equal(left, right)


def test_gap_zscore_treats_a_zero_spread_as_zeros():
    direction = _unit(np.array([1.0, 2.0, 2.0]))
    phrase, image = number._gap_projections(
        np.array([[1.0, 0.0, 3.0]]),
        np.ones((5, 3)),
        direction,
        "centered_zscored",
        reference=np.ones((4, 3)),
    )
    np.testing.assert_array_equal(phrase, np.zeros(1))
    np.testing.assert_array_equal(image, np.zeros(5))


def test_interpolated_n_is_log_linear_between_increasing_centroids():
    calibration = types.SimpleNamespace(
        n_values=(1, 2, 4), positions=(0.0, 1.0, 2.0)
    )
    assert number._interpolated_n(0.5, calibration) == pytest.approx(2**0.5)
    assert number._interpolated_n(2.0, calibration) == pytest.approx(4.0)
    assert number._interpolated_n(-0.1, calibration) is None
    assert number._interpolated_n(2.1, calibration) is None
    for positions in ((0.0, 2.0, 1.0), (0.0, 1.0, 1.0)):
        bent = types.SimpleNamespace(n_values=(1, 2, 4), positions=positions)
        assert number._interpolated_n(0.5, bent) is None


def test_log_fit_n_inverts_the_log_line():
    line = number.LineFit(slope=2.0, intercept=1.0, r2=None)
    assert number._log_fit_n(5.0, line) == pytest.approx(4.0)
    assert number._log_fit_n(-1.0, line) == pytest.approx(0.5)
    assert number._log_fit_n(1.0, number.LineFit(0.0, 1.0, None)) is None
    assert number._log_fit_n(3000.0, line) is None


def test_readout_places_each_phrase_on_the_image_calibration(
    shared_captions, shared_images
):
    direction = number.count_direction(shared_captions)
    rng = np.random.default_rng(81)
    phrase_x = _unit(rng.normal(size=(6, _DIM)))
    labels = np.array(["a few", "a few", "many", "many", "several", "a few"])
    result = number.readout(
        shared_captions.x,
        phrase_x,
        labels,
        shared_images,
        direction,
        n_resamples=10,
    )
    json.dumps(result, allow_nan=False)
    assert tuple(result) == number.GAP_ARMS
    for arm, body in result.items():
        phrase_scores, image_scores = number._gap_projections(
            phrase_x,
            shared_images.x,
            direction,
            arm,
            reference=shared_captions.x,
        )
        calibration = number.scale_from_scores(
            image_scores, shared_images.n, n_resamples=10
        )
        assert body["calibration"] == calibration.to_dict()
        assert list(body["phrases"]) == ["a few", "many", "several"]
        for phrase, values in body["phrases"].items():
            position = float(np.mean(phrase_scores[labels == phrase]))
            assert values == {
                "position": position,
                "interpolated_n": number._interpolated_n(position, calibration),
                "log_fit_n": number._log_fit_n(position, calibration.log),
            }


def _shape_captions():
    # Dot captions sit on their own class; ring captions sit one class off.
    classes = np.eye(_DIM)[:10]
    rows = [
        (noun, count)
        for noun in ("dot", "ring", "apple")
        for count in range(1, 11)
        for _ in range(2)
    ]
    x = np.stack(
        [
            classes[count % 10] if noun == "ring" else classes[count - 1]
            for noun, count in rows
        ]
    )
    nouns = np.array([noun for noun, _ in rows])
    n = np.array([count for _, count in rows])
    return number.Captions(x, n, nouns, nouns)


def test_pooled_zero_shot_weights_each_shape_by_its_images():
    images, _ = _one_hot_images()
    images = images.subset((images.shapes != "dot") | (images.log_size == 0))
    result = number.pooled_zero_shot(
        images, _shape_captions(), 100.0, n_resamples=10
    )
    json.dumps(result, allow_nan=False)
    shapes = result["shapes"]
    assert list(shapes) == ["dot", "ring"]
    assert shapes["dot"]["top1"] == 1
    assert shapes["ring"]["top1"] == 0
    assert shapes["ring"]["mean_deviation"] == pytest.approx(1.8)
    pooled = result["pooled"]
    assert list(pooled) == [
        "images",
        "chance",
        "top1",
        "mean_deviation",
        "within_shape_spearman",
        "shapes",
    ]
    assert pooled["images"] == 60 + 180
    assert pooled["chance"] == pytest.approx(0.1)
    assert pooled["top1"] == pytest.approx(60 / 240)
    assert pooled["mean_deviation"] == pytest.approx(180 * 1.8 / 240)
    assert pooled["within_shape_spearman"] == pytest.approx(
        np.mean([shapes[name]["spearman"] for name in ("dot", "ring")])
    )
    assert pooled["shapes"] == 2


def test_pooled_zero_shot_counts_each_shape_on_its_mean_class_texts():
    images, classes = _one_hot_images()
    result = number.pooled_zero_shot(
        images, _shape_captions(), 100.0, n_resamples=10
    )
    direct = number.zero_shot_counting(
        images.subset(images.shapes == "dot"), classes, 100.0, n_resamples=10
    )
    assert result["shapes"]["dot"] == direct.to_dict()


def _decide_model(**overrides):
    inputs = {
        "reader": _image_result(),
        "text": _text_result(),
        "shared": _shared_result(),
        "transfer": _transfer_result(),
    }
    return number.decide_number_model(**(inputs | overrides))


_MODEL_CONDITION_NAMES = (
    "K1",
    "K2",
    "K3",
    "K4",
    "K5",
    "C1_readers",
    "C2_transfer",
    "C3_shared_axis",
)

_FAMILIES = {
    "b16-laion400m-e32": "b16",
    "b16-openai": "b16",
    "l14-laion400m-e32": "l14",
    "l14-openai": "l14",
    "siglip-b16-webli": "siglip",
}


def _model_verdict(decision):
    if decision == number.CONTINUE:
        return _decide_model()
    if decision == number.HOLD:
        return _decide_model(text=_text_result(rho=0.45))
    return _decide_model(transfer=_transfer_result(random=0.7))


def test_replication_thresholds_are_the_preregistered_constants():
    assert number.REPLICATION_MIN_PASSING_MODELS == 3
    assert number.REPLICATION_MIN_PASSING_FAMILIES == 2


def test_model_decision_continues_when_all_eight_conditions_hold():
    result = _decide_model()
    assert result.decision == number.CONTINUE == "continue"
    assert result.failed == ()
    assert (
        tuple(item.name for item in result.conditions) == _MODEL_CONDITION_NAMES
    )
    assert {item.gate for item in result.conditions} == {"kill", "continue"}
    assert len(result.reasons) == len(_MODEL_CONDITION_NAMES)


@pytest.mark.parametrize(
    ("overrides", "expected_failed"),
    [
        ({"reader": _image_result(rho=0.29)}, ("K1", "C1_readers")),
        ({"text": _text_result(rho=0.29)}, ("K1", "C1_readers")),
        ({"reader": _image_result(rho=0.6, random=0.6)}, ("K1",)),
        ({"reader": _image_result(rho=0.6, permutation=0.65)}, ("K1",)),
        ({"text": _text_result(rho=0.6, random=0.6)}, ("K1",)),
        ({"text": _text_result(rho=0.6, permutation=0.65)}, ("K1",)),
        ({"reader": _image_result(fraction=0.94)}, ("K2",)),
        ({"transfer": _transfer_result(rho=0.29)}, ("K3", "C2_transfer")),
        ({"transfer": _transfer_result(random=0.6)}, ("K3",)),
        ({"transfer": _transfer_result(permuted=0.6)}, ("K3",)),
        ({"transfer": _transfer_result(covariance=0.6)}, ("K3",)),
        ({"transfer": _transfer_result(fraction=0.94)}, ("K4",)),
        ({"transfer": _transfer_result(many=0.3, plural=0.3)}, ("K5",)),
        ({"transfer": _transfer_result(many=0.2, plural=0.3)}, ("K5",)),
    ],
)
def test_model_decision_kills_on_each_kill_condition(
    overrides, expected_failed
):
    result = _decide_model(**overrides)
    assert result.decision == number.KILL == "kill"
    assert result.failed == expected_failed


@pytest.mark.parametrize(
    ("overrides", "expected_failed"),
    [
        ({"reader": _image_result(rho=0.45)}, ("C1_readers",)),
        ({"text": _text_result(rho=0.45)}, ("C1_readers",)),
        ({"transfer": _transfer_result(rho=0.45)}, ("C2_transfer",)),
        ({"transfer": _transfer_result(tau=0.45)}, ("C2_transfer",)),
        ({"shared": _shared_result(c=0.0)}, ("C3_shared_axis",)),
        ({"shared": _shared_result(c=-0.6)}, ("C3_shared_axis",)),
        ({"shared": _shared_result(random=0.6)}, ("C3_shared_axis",)),
        ({"shared": _shared_result(permutation=0.7)}, ("C3_shared_axis",)),
        ({"shared": _shared_result(covariance=0.6)}, ("C3_shared_axis",)),
    ],
)
def test_model_decision_holds_on_each_continue_condition(
    overrides, expected_failed
):
    result = _decide_model(**overrides)
    assert result.decision == number.HOLD == "hold"
    assert result.failed == expected_failed


def test_model_decision_boundaries_undefined_and_method_check():
    for overrides in (
        {"reader": _image_result(rho=0.30)},
        {"text": _text_result(rho=0.30)},
    ):
        at_floor = _decide_model(**overrides)
        assert "K1" not in at_floor.failed
        assert at_floor.decision == number.HOLD
    transfer_floor = _decide_model(transfer=_transfer_result(rho=0.30))
    assert "K3" not in transfer_floor.failed
    assert transfer_floor.decision == number.HOLD

    at_continue = _decide_model(
        reader=_image_result(rho=0.50, fraction=0.95),
        text=_text_result(rho=0.50),
        transfer=_transfer_result(rho=0.50, tau=0.50, fraction=0.95),
    )
    assert at_continue.decision == number.CONTINUE

    negative_band = _decide_model(
        transfer=_transfer_result(rho=-0.6, random=0.6)
    )
    assert negative_band.decision == number.KILL
    assert negative_band.failed == ("K3", "C2_transfer")

    missing_reader = _decide_model(reader=_image_result(rho=None))
    assert missing_reader.decision == number.KILL
    assert missing_reader.failed == ("K1", "C1_readers")

    missing_cosine = _decide_model(shared=_shared_result(c=None))
    assert missing_cosine.decision == number.HOLD
    assert missing_cosine.failed == ("C3_shared_axis",)

    with pytest.raises(ValueError, match="difference_of_means"):
        _decide_model(
            shared=dataclasses.replace(_shared_result(), method="ridge")
        )
    with pytest.raises(ValueError, match="difference_of_means"):
        _decide_model(
            transfer=dataclasses.replace(_transfer_result(), method="ridge")
        )


def test_replication_continues_with_three_models_across_two_families():
    verdicts = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "b16-openai": _model_verdict(number.KILL),
        "l14-laion400m-e32": _model_verdict(number.CONTINUE),
        "l14-openai": _model_verdict(number.CONTINUE),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    result = number.decide_number_replication(verdicts, _FAMILIES)
    assert result.decision == number.CONTINUE == "continue"
    assert result.failed == ()
    assert tuple(item.name for item in result.conditions) == (
        "RK1",
        "RC1_models",
        "RC2_families",
    )
    assert [item.gate for item in result.conditions] == [
        "kill",
        "continue",
        "continue",
    ]
    assert len(result.reasons) == 3
    assert result.surviving_models == (
        "b16-laion400m-e32",
        "l14-laion400m-e32",
        "l14-openai",
    )
    assert result.continuing_models == result.surviving_models
    assert result.continuing_families == ("b16", "l14")
    assert isinstance(result.models, types.MappingProxyType)
    assert isinstance(result.families, types.MappingProxyType)


def test_decide_number_replication_continues_when_all_five_continue():
    verdicts = {name: _model_verdict(number.CONTINUE) for name in _FAMILIES}
    result = number.decide_number_replication(verdicts, _FAMILIES)
    assert result.decision == number.CONTINUE
    assert result.failed == ()
    assert result.surviving_models == tuple(_FAMILIES)
    assert result.continuing_models == tuple(_FAMILIES)
    assert result.continuing_families == ("b16", "l14", "siglip")


def test_decide_number_replication_kills_when_fewer_than_three_survive():
    two_families = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "b16-openai": _model_verdict(number.KILL),
        "l14-laion400m-e32": _model_verdict(number.CONTINUE),
        "l14-openai": _model_verdict(number.KILL),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    result = number.decide_number_replication(two_families, _FAMILIES)
    assert result.decision == number.KILL == "kill"
    assert result.failed == ("RK1", "RC1_models")
    assert result.surviving_models == ("b16-laion400m-e32", "l14-laion400m-e32")
    assert result.continuing_families == ("b16", "l14")

    one_family = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "b16-openai": _model_verdict(number.CONTINUE),
        "l14-laion400m-e32": _model_verdict(number.KILL),
        "l14-openai": _model_verdict(number.KILL),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    one_fam_result = number.decide_number_replication(one_family, _FAMILIES)
    assert one_fam_result.decision == number.KILL
    assert one_fam_result.failed == ("RK1", "RC1_models", "RC2_families")

    two_continuing = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "l14-laion400m-e32": _model_verdict(number.CONTINUE),
    }
    too_few = number.decide_number_replication(
        two_continuing,
        {"b16-laion400m-e32": "b16", "l14-laion400m-e32": "l14"},
    )
    assert too_few.decision == number.KILL
    assert too_few.failed == ("RK1", "RC1_models")
    assert "killed:" not in too_few.conditions[0].detail


def test_replication_holds_when_three_survive_but_fewer_continue():
    two_continue_one_hold = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "b16-openai": _model_verdict(number.HOLD),
        "l14-laion400m-e32": _model_verdict(number.CONTINUE),
        "l14-openai": _model_verdict(number.KILL),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    first = number.decide_number_replication(two_continue_one_hold, _FAMILIES)
    assert first.decision == number.HOLD == "hold"
    assert first.failed == ("RC1_models",)
    assert first.surviving_models == (
        "b16-laion400m-e32",
        "b16-openai",
        "l14-laion400m-e32",
    )
    assert first.continuing_models == ("b16-laion400m-e32", "l14-laion400m-e32")
    assert first.continuing_families == ("b16", "l14")

    three_hold = {
        "b16-laion400m-e32": _model_verdict(number.HOLD),
        "b16-openai": _model_verdict(number.HOLD),
        "l14-laion400m-e32": _model_verdict(number.HOLD),
        "l14-openai": _model_verdict(number.KILL),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    second = number.decide_number_replication(three_hold, _FAMILIES)
    assert second.decision == number.HOLD
    assert second.failed == ("RC1_models", "RC2_families")
    assert second.continuing_models == ()
    assert second.continuing_families == ()


def test_decide_number_replication_holds_when_continuing_span_one_family():
    synthetic_families = {
        "m1": "f1",
        "m2": "f1",
        "m3": "f1",
        "m4": "f2",
        "m5": "f3",
    }
    verdicts = {
        "m1": _model_verdict(number.CONTINUE),
        "m2": _model_verdict(number.CONTINUE),
        "m3": _model_verdict(number.CONTINUE),
        "m4": _model_verdict(number.KILL),
        "m5": _model_verdict(number.KILL),
    }
    result = number.decide_number_replication(verdicts, synthetic_families)
    assert result.decision == number.HOLD
    assert result.failed == ("RC2_families",)
    assert result.continuing_models == ("m1", "m2", "m3")
    assert result.continuing_families == ("f1",)


def test_decide_number_replication_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="At least one"):
        number.decide_number_replication({}, {})
    verdicts = {name: _model_verdict(number.CONTINUE) for name in _FAMILIES}
    with pytest.raises(ValueError, match="families"):
        number.decide_number_replication(
            verdicts,
            {k: v for k, v in _FAMILIES.items() if k != "siglip-b16-webli"},
        )
    bad = dict(verdicts)
    bad["siglip-b16-webli"] = dataclasses.replace(
        bad["siglip-b16-webli"], decision="unclear"
    )
    with pytest.raises(ValueError, match="decision"):
        number.decide_number_replication(bad, _FAMILIES)


def test_replication_decision_to_dict_is_json_ready():
    verdicts = {
        "b16-laion400m-e32": _model_verdict(number.CONTINUE),
        "b16-openai": _model_verdict(number.HOLD),
        "l14-laion400m-e32": _model_verdict(number.CONTINUE),
        "l14-openai": _model_verdict(number.KILL),
        "siglip-b16-webli": _model_verdict(number.KILL),
    }
    result = number.decide_number_replication(verdicts, _FAMILIES)
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["decision"] == "hold"
    assert data["failed"] == ["RC1_models"]
    assert data["reasons"] == [f"RC1_models: {result.conditions[1].detail}"]
    assert len(data["conditions"]) == 3
    assert set(data["models"]) == set(_FAMILIES)
    assert data["models"]["b16-laion400m-e32"]["decision"] == "continue"
    assert data["families"] == _FAMILIES
    assert data["surviving_models"] == [
        "b16-laion400m-e32",
        "b16-openai",
        "l14-laion400m-e32",
    ]
    assert data["continuing_models"] == [
        "b16-laion400m-e32",
        "l14-laion400m-e32",
    ]
    assert data["continuing_families"] == ["b16", "l14"]
