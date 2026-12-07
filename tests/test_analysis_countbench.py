"""Tests for CountBench real-image transfer, AxisCount repair, and rules."""

import dataclasses
import itertools
import json

import numpy as np
import pytest

from clipfam.analysis import countbench as cb
from clipfam.analysis import number

_DIM = 32
_SIGNAL = 0
_PLURAL = 5
_COUNTS = tuple(range(2, 11))


def _unit(x: np.ndarray) -> np.ndarray:
    return np.asarray(
        x / np.linalg.norm(x, axis=-1, keepdims=True), dtype=np.float64
    )


def _axis(index: int) -> np.ndarray:
    return np.eye(_DIM)[index]


def _captions(seed: int) -> number.Captions:
    rng = np.random.default_rng(seed)
    nouns = ("apple", "boat", "cup", "kite")
    formats = ("digit", "word")
    rows = list(itertools.product(range(1, 11), nouns, formats, range(6)))
    n = np.array([row[0] for row in rows])
    noun_col = np.array([row[1] for row in rows])
    groups = np.array([f"{row[1]}|{row[2]}" for row in rows])
    bases = {g: 0.4 * rng.normal(size=_DIM) for g in sorted(set(groups))}
    x = np.stack([bases[g] for g in groups]) + 0.15 * rng.normal(
        size=(len(rows), _DIM)
    )
    log_n = np.log2(n) - np.log2(n).mean()
    x += np.outer(log_n, _axis(_SIGNAL))
    return number.Captions(_unit(x), n, groups, noun_col)


def _real_images(
    seed: int, *, kind: str = "log"
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = np.repeat(np.array(_COUNTS), 20)
    x = 0.25 * rng.normal(size=(len(n), _DIM))
    if kind == "log":
        centered = np.log2(n) - np.log2(n).mean()
        x += 1.2 * np.outer(centered, _axis(_SIGNAL))
    elif kind == "plural":
        centered = np.log2(n) - np.log2(n).mean()
        x += 1.2 * np.outer(centered, _axis(_PLURAL))
    return _unit(x), n


def test_countbench_constants_are_preregistered():
    assert cb.COUNTBENCH_COUNTS == (2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert cb.PRIMARY_ALPHA == 0.5
    assert cb.ALPHA_GRID == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert cb.MIN_TRANSFER_RHO == 0.30
    assert cb.MIN_PASSING_MODELS == 6
    assert cb.MIN_PASSING_FAMILIES == 3
    assert cb.BOOTSTRAP_RESAMPLES == 1_000
    assert cb.INTERVAL_LEVEL == 0.95


def test_real_image_transfer_recovers_planted_signal_above_all_bands():
    captions = _captions(1)
    image_x, image_n = _real_images(2, kind="log")
    result = cb.real_image_transfer(
        captions,
        image_x,
        image_n,
        _axis(_PLURAL),
        n_directions=50,
        n_permutations=50,
        n_covariance=50,
        seed=0,
    )
    assert result.method == "difference_of_means"
    assert result.rho is not None
    assert result.rho > 0.9
    assert result.random_q95 is not None
    assert result.rho > result.random_q95
    assert result.permuted_text_q95 is not None
    assert result.rho > result.permuted_text_q95
    assert result.covariance_q95 is not None
    assert result.rho > result.covariance_q95
    assert result.exceeds_plural is True
    assert result.image_reader_rho is not None
    assert result.image_reader_rho > 0.9
    assert result.tau is not None
    assert result.tau > 0.85
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["rho"] == pytest.approx(result.rho)


def test_real_image_transfer_pure_noise_sits_inside_all_bands():
    captions = _captions(3)
    image_x, image_n = _real_images(4, kind="none")
    result = cb.real_image_transfer(
        captions,
        image_x,
        image_n,
        _axis(_PLURAL),
        n_directions=50,
        n_permutations=50,
        n_covariance=50,
        seed=0,
    )
    assert result.rho is not None
    assert abs(result.rho) <= result.random_q95
    assert abs(result.rho) <= result.permuted_text_q95
    assert abs(result.rho) <= result.covariance_q95


def test_real_image_transfer_plural_signal_does_not_exceed_plural():
    captions = _captions(5)
    image_x, image_n = _real_images(6, kind="plural")
    result = cb.real_image_transfer(
        captions,
        image_x,
        image_n,
        _axis(_PLURAL),
        n_directions=30,
        n_permutations=30,
        n_covariance=30,
        seed=0,
    )
    assert result.exceeds_plural is False


def test_axis_counting_eval_improves_over_biased_baseline_and_linear_ablation():
    rng = np.random.default_rng(7)
    n = np.repeat(np.array(_COUNTS), 25)
    m = len(n)
    log_c = np.log2(n) - np.log2(n).mean()
    # Images encode log2(N) cleanly along axis 0 plus scene content in 1..15.
    scene = rng.normal(size=(m, _DIM))
    scene[:, 0] = 0.0
    image_x = _unit(scene + 0.35 * np.outer(log_c, _axis(_SIGNAL)))

    # Candidate captions share scene content + strong spurious numeral prior
    # favoring count 2, so raw cosine baseline is heavily biased toward 2.
    k_len = len(_COUNTS)
    cand = np.empty((m, k_len, _DIM), dtype=np.float64)
    prior_bias = np.linspace(0.35, -0.20, k_len)
    for i in range(m):
        for k_idx, k_val in enumerate(_COUNTS):
            vec = scene[i].copy()
            vec += 0.05 * (np.log2(k_val) - np.log2(5.5)) * _axis(_SIGNAL)
            vec += prior_bias[k_idx] * scene[i]
            vec += 0.15 * rng.normal(size=_DIM)
            cand[i, k_idx] = vec
    candidate_x = _unit(cand)

    result = cb.axis_counting_eval(
        image_x,
        candidate_x,
        n,
        _axis(_SIGNAL),
        logit_scale=50.0,
        n_random=40,
        n_resamples=200,
        seed=0,
    )
    assert result.axis_log.mae < result.axis_linear.mae
    assert result.rerank_log.mae < result.baseline.mae
    assert result.rerank_log.top1 > result.baseline.top1
    assert result.delta_mae_ci[1] < 0.0
    assert result.delta_top1_ci[0] > 0.0
    assert result.rerank_log.mae < result.random_mae_q05
    assert result.rerank_log.top1 > result.random_top1_q95
    assert set(result.alpha_sweep) == {"0.00", "0.25", "0.50", "0.75", "1.00"}
    assert result.alpha_sweep["0.00"].top1 == pytest.approx(
        result.baseline.top1
    )
    assert result.alpha_sweep["1.00"].top1 == pytest.approx(
        result.axis_log.top1
    )
    assert result.alpha_sweep["0.50"].mae == pytest.approx(
        result.rerank_log.mae
    )
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["baseline"]["top1"] == pytest.approx(result.baseline.top1)


def test_axis_counting_eval_rejects_bad_shapes_or_alpha():
    image_x, image_n = _real_images(8)
    cand = _unit(np.ones((len(image_n), len(_COUNTS), _DIM)))
    with pytest.raises(ValueError, match="candidate_text_x"):
        cb.axis_counting_eval(image_x, cand[:, :5, :], image_n, _axis(0), 10.0)
    with pytest.raises(ValueError, match="counts"):
        cb.axis_counting_eval(
            image_x, cand, np.ones(len(image_n), dtype=int), _axis(0), 10.0
        )
    with pytest.raises(ValueError, match="alpha"):
        cb.axis_counting_eval(image_x, cand, image_n, _axis(0), 10.0, alpha=1.5)


def _fake_model_eval(
    *,
    transfer_pass: bool = True,
    repair_pass: bool = True,
    log_wins: bool = True,
) -> tuple[cb.RealTransfer, cb.CountingEval]:
    transfer = cb.RealTransfer(
        method="difference_of_means",
        rho=0.60 if transfer_pass else 0.15,
        random_q95=0.10,
        permuted_text_q95=0.20,
        covariance_q95=0.20,
        plural_rho=0.05,
        image_reader_rho=0.70,
        tau=0.85 if transfer_pass else 0.21,
    )
    base = cb.CountMetrics(0.30, 1.50, 0.50, 0.55)
    gap = cb.CountMetrics(0.31, 1.48, 0.51, 0.56)
    ax_log = cb.CountMetrics(0.35, 1.10 if log_wins else 1.40, 0.65, None)
    ax_lin = cb.CountMetrics(0.32, 1.25, 0.60, None)
    rerank = cb.CountMetrics(
        0.42 if repair_pass else 0.29,
        1.05 if repair_pass else 1.55,
        0.70,
        None,
    )
    counting = cb.CountingEval(
        counts=_COUNTS,
        chance=1 / 9,
        primary_alpha=0.5,
        baseline=base,
        gap_centered=gap,
        axis_log=ax_log,
        axis_linear=ax_lin,
        rerank_log=rerank,
        delta_top1=0.12 if repair_pass else -0.01,
        delta_top1_ci=(0.06, 0.18) if repair_pass else (-0.05, 0.03),
        delta_mae=-0.45 if repair_pass else 0.05,
        delta_mae_ci=(-0.55, -0.35) if repair_pass else (-0.02, 0.12),
        random_top1_q95=0.33,
        random_mae_q05=1.40,
        alpha_sweep={"0.50": rerank},
        n_random=100,
        n_resamples=1_000,
        seed=0,
    )
    return transfer, counting


_ALL_FAMILIES = {
    "b32-laion400m-e32": "b32",
    "b32-openai": "b32",
    "b32-400m-3b": "b32",
    "b32-400m-13b": "b32",
    "b32-400m-34b": "b32",
    "b16-laion400m-e32": "b16",
    "b16-openai": "b16",
    "l14-laion400m-e32": "l14",
    "l14-openai": "l14",
    "siglip-b16-webli": "siglip",
}


def test_decide_countbench_continue_transfer_only_and_kill():
    passing_six = {
        "b32-laion400m-e32",
        "b32-openai",
        "b16-laion400m-e32",
        "l14-laion400m-e32",
        "l14-openai",
        "siglip-b16-webli",
    }
    both = {
        name: _fake_model_eval(
            transfer_pass=name in passing_six,
            repair_pass=name in passing_six,
            log_wins=name in passing_six,
        )
        for name in _ALL_FAMILIES
    }
    res_continue = cb.decide_countbench(both, _ALL_FAMILIES)
    assert res_continue.decision == cb.CONTINUE == "continue"
    assert res_continue.failed == ()
    assert len(res_continue.transfer_models) == 6
    assert len(res_continue.repair_models) == 6
    assert len(res_continue.transfer_families) == 4
    payload = json.loads(json.dumps(res_continue.to_dict(), allow_nan=False))
    assert payload["decision"] == "continue"

    transfer_only_inputs = {
        name: _fake_model_eval(
            transfer_pass=name in passing_six,
            repair_pass=name == "siglip-b16-webli",
            log_wins=False,
        )
        for name in _ALL_FAMILIES
    }
    res_to = cb.decide_countbench(transfer_only_inputs, _ALL_FAMILIES)
    assert res_to.decision == cb.TRANSFER_ONLY == "transfer_only"
    assert res_to.failed == ("CB_repair", "CB_log_vs_linear")

    # 6 passing transfer models across only 2 families fails CB_transfer -> kill
    two_fam_six = {
        "b32-laion400m-e32",
        "b32-openai",
        "b32-400m-3b",
        "b32-400m-13b",
        "b32-400m-34b",
        "b16-laion400m-e32",
    }
    kill_inputs = {
        name: _fake_model_eval(
            transfer_pass=name in two_fam_six,
            repair_pass=name in two_fam_six,
        )
        for name in _ALL_FAMILIES
    }
    res_kill = cb.decide_countbench(kill_inputs, _ALL_FAMILIES)
    assert res_kill.decision == cb.KILL == "kill"
    assert "CB_transfer" in res_kill.failed

    with pytest.raises(ValueError, match="At least one"):
        cb.decide_countbench({}, {})
    with pytest.raises(ValueError, match="families"):
        cb.decide_countbench(both, {"b32-openai": "b32"})

    # CONTINUE with CB_log_vs_linear failing must list all conditions.
    no_log = {
        name: _fake_model_eval(
            transfer_pass=True, repair_pass=True, log_wins=False
        )
        for name in _ALL_FAMILIES
    }
    res_no_log = cb.decide_countbench(no_log, _ALL_FAMILIES)
    assert res_no_log.decision == cb.CONTINUE
    assert len(res_no_log.reasons) == len(res_no_log.conditions)
    assert any(r.startswith("CB_transfer:") for r in res_no_log.reasons)
    assert any(r.startswith("CB_repair:") for r in res_no_log.reasons)
    assert any(r.startswith("CB_log_vs_linear:") for r in res_no_log.reasons)

    # Pre-registration guards reject non-primary method or alpha.
    bad_method = {
        **both,
        "b32-openai": (
            dataclasses.replace(both["b32-openai"][0], method="ridge"),
            both["b32-openai"][1],
        ),
    }
    with pytest.raises(ValueError, match="difference_of_means"):
        cb.decide_countbench(bad_method, _ALL_FAMILIES)

    bad_alpha = {
        **both,
        "b32-openai": (
            both["b32-openai"][0],
            dataclasses.replace(both["b32-openai"][1], primary_alpha=0.25),
        ),
    }
    with pytest.raises(ValueError, match="PRIMARY_ALPHA"):
        cb.decide_countbench(bad_alpha, _ALL_FAMILIES)


def test_count_predictions_take_the_argmax_candidate_count():
    scores = np.array([[0.1, 0.9, 0.3], [0.7, 0.2, 0.1], [0.2, 0.2, 0.5]])

    predictions = cb.count_predictions(scores, np.array([2, 3, 4]))

    np.testing.assert_array_equal(predictions, [3, 2, 4])
    assert predictions.dtype == np.int64


def test_baseline_top1_is_the_mean_of_correct_count_predictions():
    rng = np.random.default_rng(11)
    image_x = rng.normal(size=(30, _DIM))
    cand = rng.normal(size=(30, len(_COUNTS), _DIM))
    image_n = rng.choice(_COUNTS, size=30)

    result = cb.axis_counting_eval(
        image_x, cand, image_n, _axis(0), 10.0, n_resamples=0, n_random=0
    )

    x = _unit(image_x)
    s_base = np.einsum("md,mkd->mk", x, _unit(cand))
    predictions = cb.count_predictions(s_base, np.array(_COUNTS))
    assert result.baseline.top1 == float(np.mean(predictions == image_n))
    assert result.baseline.mae == float(np.mean(np.abs(predictions - image_n)))
