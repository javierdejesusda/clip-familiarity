"""Tests for mechanistic diagnostics of scale, geometry, and text readers."""

import json

import numpy as np
import pytest

from clipfam.analysis import diagnostics
from clipfam.analysis import number


def _make_captions_with_formats(
    *,
    n_values: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    digit_power: float = 1.0,
    word_power: float = 0.05,
    seed: int = 0,
) -> tuple[number.Captions, np.ndarray]:
    rng = np.random.default_rng(seed)
    dim = 16
    axis = np.zeros(dim, dtype=np.float64)
    axis[0] = 1.0
    format_axis = np.zeros(dim, dtype=np.float64)
    format_axis[1] = 1.0
    base_axis = np.zeros(dim, dtype=np.float64)
    base_axis[dim - 1] = 1.0

    n_arr = np.asarray(n_values, dtype=np.float64)
    coords: dict[str, dict[int, float]] = {}
    for fmt, power in (("digit", digit_power), ("word", word_power)):
        raw = np.log2(n_arr) if power <= 0.05 else n_arr**power
        span = float(raw.max() - raw.min())
        scaled = (raw - raw.min()) / span - 0.5 if span > 0 else raw * 0.0
        coords[fmt] = {
            int(n): float(val) for n, val in zip(n_values, scaled, strict=True)
        }

    rows = []
    counts = []
    groups = []
    nouns = []
    formats = []
    noun_list = ("apple", "ball", "bird", "boat", "book", "car")
    for noun_idx, noun in enumerate(noun_list):
        noun_vec = np.zeros(dim, dtype=np.float64)
        noun_vec[2 + noun_idx] = 0.15
        for fmt in ("digit", "word"):
            fmt_sign = 0.1 if fmt == "digit" else -0.1
            for n in n_values:
                val = 0.7 * coords[fmt][n]
                for _ in range(3):
                    vec = (
                        axis * val
                        + base_axis * np.sqrt(max(0.1, 1.0 - val * val))
                        + format_axis * fmt_sign
                        + noun_vec
                        + 0.02 * rng.standard_normal(dim)
                    )
                    vec /= np.linalg.norm(vec)
                    rows.append(vec)
                    counts.append(n)
                    groups.append(f"{noun}|{fmt}")
                    nouns.append(noun)
                    formats.append(fmt)
    captions = number.Captions(
        x=np.asarray(rows, dtype=np.float64),
        n=np.asarray(counts, dtype=np.int64),
        groups=np.asarray(groups),
        nouns=np.asarray(nouns),
    )
    return captions, np.asarray(formats)


def _make_images(*, seed: int = 1) -> number.Images:
    rng = np.random.default_rng(seed)
    dim = 16
    axis = np.zeros(dim, dtype=np.float64)
    axis[0] = 1.0
    base_axis = np.zeros(dim, dtype=np.float64)
    base_axis[dim - 1] = 1.0
    n_arr = np.arange(1, 11, dtype=np.float64)
    log_vals = np.log2(n_arr)
    scaled = (log_vals - log_vals.min()) / (
        log_vals.max() - log_vals.min()
    ) - 0.5
    rows = []
    counts = []
    shapes = []
    cells = []
    log_sz = []
    log_sp = []
    for shape_idx, shape in enumerate(("dot", "square", "star", "triangle")):
        shape_vec = np.zeros(dim, dtype=np.float64)
        shape_vec[8 + shape_idx] = 0.15
        for idx, n in enumerate(range(1, 11)):
            val = 0.7 * float(scaled[idx])
            for rep in range(3):
                vec = (
                    axis * val
                    + base_axis * np.sqrt(max(0.1, 1.0 - val * val))
                    + shape_vec
                    + 0.02 * rng.standard_normal(dim)
                )
                vec /= np.linalg.norm(vec)
                rows.append(vec)
                counts.append(n)
                shapes.append(shape)
                cells.append(f"sz{rep}-sp0")
                log_sz.append(float(rep))
                log_sp.append(0.0)
    return number.Images(
        x=np.asarray(rows, dtype=np.float64),
        n=np.asarray(counts, dtype=np.int64),
        shapes=np.asarray(shapes),
        cells=np.asarray(cells),
        log_size=np.asarray(log_sz, dtype=np.float64),
        log_spacing=np.asarray(log_sp, dtype=np.float64),
    )


def test_format_scale_decomposition_separates_digit_and_word_exponents() -> (
    None
):
    wide_n = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 25, 50, 100)
    captions, formats = _make_captions_with_formats(
        n_values=wide_n,
        digit_power=1.0,
        word_power=0.05,
        seed=0,
    )
    result = diagnostics.format_scale_decomposition(
        captions,
        formats,
        primary_max_n=10,
        n_resamples=20,
        seed=0,
    )
    assert set(result.primary) == {"digit", "word"}
    assert set(result.wide) == {"digit", "word"}
    assert result.primary["digit"].n_values == tuple(range(1, 11))
    assert result.wide["word"].n_values == wide_n
    assert (
        result.wide["digit"].power.exponent > result.wide["word"].power.exponent
    )
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert "primary" in payload
    assert "wide" in payload


def test_format_scale_decomposition_rejects_mismatched_lengths() -> None:
    captions, _ = _make_captions_with_formats(seed=0)
    with pytest.raises(ValueError, match="formats"):
        diagnostics.format_scale_decomposition(
            captions, np.array(["digit"]), n_resamples=10, seed=0
        )


def test_method_geometry_reports_cosines_variance_fractions_and_eff_rank() -> (
    None
):
    captions, _ = _make_captions_with_formats(seed=0)
    images = _make_images(seed=1)
    result = diagnostics.method_geometry(captions, images)

    assert -1.0 <= result.text_dom_ridge_cosine <= 1.0
    assert -1.0 <= result.image_dom_ridge_cosine <= 1.0
    assert result.cross_dom_cosine > 0.7
    assert result.text_dom_in_text_var_frac is not None
    assert 0.0 <= result.text_dom_in_text_var_frac <= 1.0
    assert result.text_ridge_in_text_var_frac is not None
    assert 0.0 <= result.text_ridge_in_text_var_frac <= 1.0
    assert result.text_dom_in_image_var_frac is not None
    assert 0.0 <= result.text_dom_in_image_var_frac <= 1.0
    assert result.text_effective_rank >= 1.0
    assert result.image_effective_rank >= 1.0
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["cross_dom_cosine"] == pytest.approx(result.cross_dom_cosine)


def test_text_reader_diagnostics_compares_methods_and_formats() -> None:
    captions, formats = _make_captions_with_formats(seed=0)
    result = diagnostics.text_reader_diagnostics(
        captions, formats, min_size=5, seed=0
    )

    assert set(result.lono_within_group) == {"all", "digit", "word"}
    assert set(result.lonoun_within_group) == {"all", "digit", "word"}
    for split in ("all", "digit", "word"):
        for method in ("ridge", "difference_of_means"):
            score = result.lono_within_group[split][method]
            assert score is not None
            assert score > 0.8
            noun_score = result.lonoun_within_group[split][method]
            assert noun_score is not None
            assert noun_score > 0.8
    assert set(result.per_n_mean_score) == {"ridge", "difference_of_means"}
    assert set(result.per_n_mean_score["ridge"]) == {
        str(n) for n in range(1, 11)
    }
    assert set(result.per_n_spearman_without["ridge"]) == {
        str(n) for n in range(1, 11)
    }
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert "lono_within_group" in payload
    assert "per_n_spearman_without" in payload
