"""Synthetic checks of the number-axis readers, shared axis and transfer."""

import itertools
import json

import numpy as np
import pytest

from clipfam.analysis import number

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


def _images(seed, *, kind="number", direction=_SIGNAL, offset=None):
    rng = np.random.default_rng(seed)
    rows = list(
        itertools.product(range(1, 11), range(3), range(3), _SHAPES, range(2))
    )
    n = np.array([row[0] for row in rows])
    log_size = np.array([row[1] for row in rows], dtype=float)
    log_spacing = np.array([row[2] for row in rows], dtype=float)
    shapes = np.array([row[3] for row in rows])
    cells = np.array([f"{row[1]}-{row[2]}" for row in rows])
    bases = dict(zip(_SHAPES, 0.5 * rng.normal(size=(3, _DIM)), strict=True))
    x = np.stack([bases[shape] for shape in shapes])
    x += 0.15 * rng.normal(size=x.shape)
    log_n = np.log2(n) - np.log2(n).mean()
    if kind == "number":
        x += np.outer(log_n, _axis(direction))
        x += 0.3 * np.outer(log_size - 1, _axis(_SIZE))
        x += 0.3 * np.outer(log_spacing - 1, _axis(_SPACING))
    elif kind == "area":
        x += 0.5 * np.outer(log_n + log_size - 1, _axis(direction))
    elif kind == "plural":
        x += np.outer(n >= 2, _axis(direction))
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


def _captions(seed, *, kind="number", direction=_SIGNAL):
    rng = np.random.default_rng(seed)
    rows = list(itertools.product(range(1, 11), _NOUNS, _FORMATS, range(6)))
    n = np.array([row[0] for row in rows])
    nouns = np.array([row[1] for row in rows])
    groups = np.array([f"{row[1]}|{row[2]}" for row in rows])
    bases = {name: 0.5 * rng.normal(size=_DIM) for name in sorted(set(groups))}
    x = np.stack([bases[group] for group in groups])
    x += 0.15 * rng.normal(size=x.shape)
    log_n = np.log2(n) - np.log2(n).mean()
    if kind == "number":
        x += np.outer(log_n, _axis(direction))
    elif kind == "plural":
        x = np.stack([bases[group] for group in groups])
        x += np.outer(n >= 2, _axis(direction))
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
        n_directions=50,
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
