"""Tests for deterministic publication figure generation."""

import json
from pathlib import Path

import pytest

from clipfam import captions
from clipfam import figures


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )


def _scale_block(exponent: float, n_values: list[int]) -> dict[str, object]:
    positions = [float((n**exponent) * 0.1) for n in n_values]
    return {
        "n_values": n_values,
        "positions": positions,
        "linear": {"slope": 0.1, "intercept": 0.0, "r2": 0.85},
        "log": {"slope": 0.2, "intercept": 0.0, "r2": 0.95},
        "power": {
            "exponent": exponent,
            "slope": 0.1,
            "intercept": 0.0,
            "r2": 0.98,
            "interval": [max(0.01, exponent - 0.05), exponent + 0.05],
            "n_resamples": 100,
            "seed": 0,
        },
        "d_prime": [[1, 2, 1.0]],
        "d_prime_ratio": {"slope": 1.0, "intercept": 0.0, "r2": 0.95},
        "d_prime_difference": {"slope": 0.2, "intercept": 0.0, "r2": 0.75},
    }


def _number_payload(name: str, offset: float) -> dict[str, object]:
    rho_t = 0.72 + offset
    tau = 0.82 + offset * 0.5
    cosine = 0.24 + offset * 0.5
    phrases = {
        phrase: {
            "position": -1.0 + 0.2 * idx,
            "interpolated_n": None,
            "log_fit_n": 1.5 * (idx + 1),
        }
        for idx, phrase in enumerate(captions.READOUT_PHRASES)
    }
    return {
        "git_dirty": False,
        "git_sha": "abc123",
        "model": name,
        "metrics": {
            "primary": {
                "rho_I": 0.97,
                "rho_X": 0.85,
                "rho_T": rho_t,
                "tau": tau,
                "c": cosine,
            },
            "shared_axis": {
                "difference_of_means": {
                    "cosine": cosine,
                    "band": {
                        "cosine": cosine,
                        "random_abs_q95": 0.08,
                        "permutation_abs_q95": 0.09,
                        "covariance_abs_q95": 0.11,
                    },
                },
                "ridge": {
                    "cosine": 0.04,
                    "band": {
                        "cosine": 0.04,
                        "random_abs_q95": 0.08,
                        "permutation_abs_q95": 0.09,
                        "covariance_abs_q95": 0.11,
                    },
                },
            },
            "transfer": {
                "difference_of_means": {
                    "rho": rho_t,
                    "tau": tau,
                    "random_band": {"within_group": {"mean": 0.55}},
                    "permuted_text_band": {"within_group": {"mean": 0.62}},
                    "covariance_band": {"within_group": {"mean": 0.58}},
                    "axis": {
                        "angles": {
                            "number": 5.0 + offset * 10,
                            "total_area": 42.0,
                            "item_area": 48.0,
                            "field": 44.0,
                            "density": 46.0,
                            "coverage": 88.0,
                        },
                        "fraction": 1.0,
                        "nearest": "number",
                        "passed": True,
                    },
                },
                "ridge": {
                    "rho": 0.15,
                    "tau": 0.18,
                    "random_band": {"within_group": {"mean": 0.55}},
                    "permuted_text_band": {"within_group": {"mean": 0.62}},
                    "covariance_band": {"within_group": {"mean": 0.58}},
                },
            },
            "scale": {
                "image": {
                    "primary": _scale_block(0.12, list(range(1, 11))),
                    "wide": _scale_block(0.05, [1, 2, 5, 10, 25, 50, 100]),
                },
                "text": {
                    "primary": _scale_block(1.15, list(range(1, 11))),
                    "wide": _scale_block(0.15, [1, 2, 5, 10, 25, 50, 100]),
                },
            },
            "zero_shot": {
                "pooled": {"within_shape_spearman": 0.78 + offset * 0.4},
                "shapes": {},
            },
            "readout": {
                "direction": "difference_of_means",
                "arms": {
                    "centered_zscored": {
                        "calibration": {"slope": 0.3, "intercept": 0.0},
                        "phrases": phrases,
                    }
                },
            },
        },
    }


def _countbench_payload(name: str, offset: float) -> dict[str, object]:
    return {
        "git_dirty": False,
        "git_sha": "abc123",
        "model": name,
        "metrics": {
            "transfer": {
                "difference_of_means": {
                    "rho": 0.52 + offset,
                    "random_q95": 0.20,
                    "permuted_text_q95": 0.24,
                    "covariance_q95": 0.22,
                    "plural_rho": 0.30,
                    "image_reader_rho": 0.70,
                    "tau": 0.74,
                    "passed": True,
                }
            },
            "counting": {
                "primary_alpha": 0.5,
                "baseline": {"top1": 0.35, "mae": 1.60, "pred_spearman": 0.45},
                "gap_centered": {
                    "top1": 0.36,
                    "mae": 1.55,
                    "pred_spearman": 0.48,
                },
                "axis_log": {"top1": 0.30, "mae": 1.40, "pred_spearman": 0.55},
                "axis_linear": {
                    "top1": 0.25,
                    "mae": 1.65,
                    "pred_spearman": 0.50,
                },
                "rerank_log": {
                    "top1": 0.44 + offset * 0.2,
                    "mae": 1.25 - offset * 0.2,
                    "pred_spearman": 0.62,
                },
                "delta_top1": 0.09,
                "delta_top1_ci": [0.05, 0.13],
                "delta_mae": -0.35,
                "delta_mae_ci": [-0.45, -0.25],
                "random_top1_q95": 0.37,
                "random_mae_q05": 1.52,
                "repair_passed": True,
                "log_beats_linear": True,
            },
        },
    }


def _diagnostics_payload(name: str, offset: float) -> dict[str, object]:
    return {
        "git_dirty": False,
        "git_sha": "abc123",
        "model": name,
        "metrics": {
            "format_scale": {
                "primary": {
                    "digit": _scale_block(1.20 + offset, list(range(1, 11))),
                    "word": _scale_block(0.85 + offset, list(range(1, 11))),
                },
                "wide": {
                    "digit": _scale_block(0.18, [1, 2, 5, 10, 25, 50, 100]),
                    "word": _scale_block(0.10, [1, 2, 5, 10, 25, 50, 100]),
                },
            },
            "method_geometry": {
                "text_dom_ridge_cosine": 0.22,
                "image_dom_ridge_cosine": 0.40,
                "cross_dom_cosine": 0.28 + offset,
                "cross_ridge_cosine": 0.03,
                "text_dom_in_text_var_frac": 0.08,
                "text_ridge_in_text_var_frac": 0.005,
                "text_dom_in_image_var_frac": 0.06,
                "text_ridge_in_image_var_frac": 0.004,
                "image_dom_in_image_var_frac": 0.10,
                "image_ridge_in_image_var_frac": 0.01,
                "image_dom_in_text_var_frac": 0.03,
                "image_ridge_in_text_var_frac": 0.002,
                "text_effective_rank": 18.0,
                "image_effective_rank": 12.0,
            },
            "text_reader": {
                "lono_within_group": {
                    "all": {"ridge": 0.85, "difference_of_means": 0.90},
                    "digit": {"ridge": 0.86, "difference_of_means": 0.91},
                    "word": {"ridge": 0.80, "difference_of_means": 0.88},
                },
                "lonoun_within_group": {
                    "all": {"ridge": 0.95, "difference_of_means": 0.92},
                    "digit": {"ridge": 0.96, "difference_of_means": 0.93},
                    "word": {"ridge": 0.93, "difference_of_means": 0.90},
                },
            },
        },
    }


def _populate_results(root: Path) -> None:
    number_models = (
        "b32-laion400m-e32",
        "b32-openai",
        "b32-400m-3b",
        "b32-400m-13b",
        "b32-400m-34b",
    )
    rep_models = (
        "b16-laion400m-e32",
        "b16-openai",
        "l14-laion400m-e32",
        "l14-openai",
        "siglip-b16-webli",
    )
    for idx, name in enumerate(number_models):
        offset = idx * 0.02
        _write_json(
            root / "number" / f"{name}.json", _number_payload(name, offset)
        )
        _write_json(
            root / "countbench" / f"{name}.json",
            _countbench_payload(name, offset),
        )
        _write_json(
            root / "diagnostics" / f"{name}.json",
            _diagnostics_payload(name, offset),
        )
    for idx, name in enumerate(rep_models):
        offset = (idx + 5) * 0.015
        _write_json(
            root / "number-replication" / f"{name}.json",
            _number_payload(name, offset),
        )
        _write_json(
            root / "countbench" / f"{name}.json",
            _countbench_payload(name, offset),
        )
        _write_json(
            root / "diagnostics" / f"{name}.json",
            _diagnostics_payload(name, offset),
        )


def test_generate_figures_writes_all_png_and_pdf_files(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "figures"
    _populate_results(results_dir)

    written = figures.generate_figures(results_dir, out_dir)
    expected = {
        out_dir / f"{stem}.{ext}"
        for stem in figures.FIGURE_NAMES
        for ext in ("png", "pdf")
    }
    assert set(written) == expected
    for path in expected:
        assert path.is_file()
        assert path.stat().st_size > 1_000


def test_generate_figures_rejects_missing_results(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="results"):
        figures.generate_figures(tmp_path / "missing", tmp_path / "out")


def test_generate_figures_handles_none_optional_metrics_and_real_schema(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "figures"
    _populate_results(results_dir)

    num_path = results_dir / "number" / "b32-laion400m-e32.json"
    num_body = json.loads(num_path.read_text(encoding="utf-8"))
    num_body["metrics"]["primary"]["tau"] = None
    num_body["metrics"]["scale"]["image"]["primary"]["power"]["interval"] = [
        None,
        None,
    ]
    for key in num_body["metrics"]["transfer"]["difference_of_means"]["axis"][
        "angles"
    ]:
        num_body["metrics"]["transfer"]["difference_of_means"]["axis"][
            "angles"
        ][key] = None
    num_path.write_text(json.dumps(num_body), encoding="utf-8")

    cb_path = results_dir / "countbench" / "b32-laion400m-e32.json"
    cb_body = json.loads(cb_path.read_text(encoding="utf-8"))
    cb_body["metrics"]["transfer"]["difference_of_means"]["plural_rho"] = None
    cb_body["metrics"]["counting"]["random_mae_q05"] = None
    cb_path.write_text(json.dumps(cb_body), encoding="utf-8")

    written = figures.generate_figures(results_dir, out_dir)
    assert len(written) == len(figures.FIGURE_NAMES) * 2

    # Verify compatibility with the real committed number/ and
    # number-replication/ JSON artifacts in the repo.
    repo_results = Path(__file__).resolve().parents[1] / "results"
    if (repo_results / "number").is_dir() and (
        repo_results / "number-replication"
    ).is_dir():
        hybrid = tmp_path / "hybrid"
        for sub in ("number", "number-replication"):
            dest = hybrid / sub
            dest.mkdir(parents=True)
            for src in (repo_results / sub).glob("*.json"):
                dest.joinpath(src.name).write_bytes(src.read_bytes())
        for sub in ("countbench", "diagnostics"):
            dest = hybrid / sub
            dest.mkdir(parents=True)
            for src in (results_dir / sub).glob("*.json"):
                dest.joinpath(src.name).write_bytes(src.read_bytes())
        hybrid_written = figures.generate_figures(hybrid, tmp_path / "out2")
        assert len(hybrid_written) == len(figures.FIGURE_NAMES) * 2


def test_generate_figures_tolerates_nonfinite_counting_errors(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    _populate_results(results_dir)
    for path in (results_dir / "countbench").glob("*.json"):
        body = json.loads(path.read_text(encoding="utf-8"))
        if "metrics" not in body:
            continue
        body["metrics"]["counting"]["baseline"]["mae"] = float("nan")
        path.write_text(json.dumps(body), encoding="utf-8")

    written = figures.generate_figures(results_dir, tmp_path / "figures")

    assert len(written) == len(figures.FIGURE_NAMES) * 2
