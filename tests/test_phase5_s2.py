"""Tests for the Phase 5 gate S2 heads, contrast and D_ref."""

import dataclasses
import json
import math

import numpy as np
from numpy import typing as npt
from PIL import Image
import pytest
from sklearn import linear_model
import torch

from clipfam import covariates
from clipfam import phase5_s2 as s2
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm
from clipfam.phase5_devsplit import CellItem
from clipfam.phase5_devsplit import DevItem

_COUNTS = tuple(range(2, 11))
_CATEGORIES = ("cat", "dog")
_QUOTAS = {"cat": 6, "dog": 6}
_TEXT = {"cat": np.array([1.0, 0.0, 0.0]), "dog": np.array([0.0, 1.0, 0.0])}


def _cells(per_cell: int, first_id: int) -> s2.CellTable:
    category, count, image = [], [], []
    next_id = first_id
    for name in _CATEGORIES:
        for n in _COUNTS:
            for _ in range(per_cell):
                category.append(name)
                count.append(n)
                image.append(next_id)
                next_id += 1
    return s2.CellTable(
        category=np.array(category),
        count=np.array(count),
        image_id=np.array(image),
    )


def _features(
    cells: s2.CellTable, signal: str, seed: int, m: int = 2, w: int = 4
) -> s2.Features:
    rng = np.random.default_rng(seed)
    n = len(cells.count)
    y = np.log2(cells.count) - np.log2(cells.count).mean()
    tokens = rng.normal(0.0, 0.05, size=(n, 3, m, w))
    block_means = rng.normal(0.0, 1.0, size=(n, 3, w))
    final = rng.normal(0.0, 1.0, size=(n, 6))
    if signal == "final":
        final[:, 0] = 5.0
        final[:, 1] = y + rng.normal(0.0, 0.05, size=n)
    elif signal == "means":
        block_means[:, 1, 0] = 5.0
        block_means[:, 1, 1] = y + rng.normal(0.0, 0.05, size=n)
    elif signal == "tokens":
        sign = np.where(cells.category == "cat", 1.0, -1.0)
        tokens[:, :, 0, 0] += (sign * y)[:, None]
        tokens[:, :, 0, 1] += 1.0
        tokens[:, :, 1, 0] += (-sign * y)[:, None]
        tokens[:, :, 1, 2] += 1.0
        block_means = tokens.mean(axis=2)
    order = rng.permutation(n)
    return s2.Features(
        tokens=tokens[order].astype(np.float16),
        block_means=block_means[order].astype(np.float32),
        final=(final / np.linalg.norm(final, axis=1, keepdims=True))[
            order
        ].astype(np.float32),
        image_ids=cells.image_id[order],
    )


def _set(per_cell: int, first_id: int, signal: str, seed: int) -> s2.CellSet:
    cells = _cells(per_cell, first_id)
    return s2.CellSet(_features(cells, signal, seed), cells)


def _rho(scores: npt.ArrayLike, cell_set: s2.CellSet) -> float:
    value = ps.rho_wc(cell_set.items(np.asarray(scores)), _QUOTAS)
    assert value is not None
    return value


def test_cell_table_reads_cell_and_dev_items():
    table = s2.CellTable.of(
        [CellItem("cat", 3, 11), DevItem("dog", 5, 12, "D_a")]
    )

    assert table.category.tolist() == ["cat", "dog"]
    assert table.count.tolist() == [3, 5]
    assert table.image_id.tolist() == [11, 12]


def test_cell_set_indexes_feature_rows_by_image_id():
    cells = s2.CellTable(
        category=np.array(["cat", "dog", "cat"]),
        count=np.array([2, 3, 4]),
        image_id=np.array([30, 10, 30]),
    )
    features = s2.Features(
        tokens=np.zeros((2, 3, 1, 2), dtype=np.float16),
        block_means=np.zeros((2, 3, 2), dtype=np.float32),
        final=np.eye(2, dtype=np.float32),
        image_ids=np.array([10, 30]),
    )

    cell_set = s2.CellSet(features, cells)

    assert cell_set.rows.tolist() == [1, 0, 1]
    np.testing.assert_allclose(cell_set.targets, np.log2([2, 3, 4]))


def test_cell_set_rejects_a_missing_image():
    cells = s2.CellTable(
        category=np.array(["cat"]), count=np.array([2]), image_id=np.array([7])
    )
    features = s2.Features(
        tokens=np.zeros((1, 3, 1, 2), dtype=np.float16),
        block_means=np.zeros((1, 3, 2), dtype=np.float32),
        final=np.ones((1, 2), dtype=np.float32),
        image_ids=np.array([8]),
    )

    with pytest.raises(ValueError, match="7"):
        s2.CellSet(features, cells)


def test_features_reject_inconsistent_shapes():
    with pytest.raises(ValueError, match="block"):
        s2.Features(
            tokens=np.zeros((2, 3, 1, 4), dtype=np.float16),
            block_means=np.zeros((2, 3, 5), dtype=np.float32),
            final=np.ones((2, 2), dtype=np.float32),
            image_ids=np.array([1, 2]),
        )
    with pytest.raises(ValueError, match="three blocks"):
        s2.Features(
            tokens=np.zeros((2, 2, 1, 4), dtype=np.float16),
            block_means=np.zeros((2, 2, 4), dtype=np.float32),
            final=np.ones((2, 2), dtype=np.float32),
            image_ids=np.array([1, 2]),
        )
    with pytest.raises(ValueError, match="unique"):
        s2.Features(
            tokens=np.zeros((2, 3, 1, 4), dtype=np.float16),
            block_means=np.zeros((2, 3, 4), dtype=np.float32),
            final=np.ones((2, 2), dtype=np.float32),
            image_ids=np.array([1, 1]),
        )


def test_select_best_takes_the_first_maximum_and_skips_undefined():
    assert s2.select_best([0.1, None, 0.3, 0.3, 0.2]) == 2
    with pytest.raises(ValueError, match="undefined"):
        s2.select_best([None, None])


def test_ridge_path_matches_sklearn_ridge_with_intercept():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 7))
    y = rng.normal(size=40)

    path = s2.ridge_path(x, y, (1e-2, 1.0, 100.0))

    for alpha, (coef, intercept) in zip((1e-2, 1.0, 100.0), path, strict=True):
        model = linear_model.Ridge(alpha=alpha, solver="svd").fit(x, y)
        np.testing.assert_allclose(coef, model.coef_, atol=1e-10)
        assert intercept == pytest.approx(model.intercept_, abs=1e-10)


def test_mid_inputs_concatenate_unit_normalized_block_means():
    cells = s2.CellTable(
        category=np.array(["cat"]), count=np.array([2]), image_id=np.array([1])
    )
    means = np.array([[[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]]], dtype=np.float32)
    features = s2.Features(
        tokens=np.zeros((1, 3, 1, 2), dtype=np.float16),
        block_means=means,
        final=np.array([[0.0, 2.0]], dtype=np.float32),
        image_ids=np.array([1]),
    )
    cell_set = s2.CellSet(features, cells)

    np.testing.assert_allclose(
        s2.mid_inputs(cell_set), [[0.6, 0.8, 0.0, 1.0, 1.0, 0.0]]
    )
    np.testing.assert_allclose(s2.lin_inputs(cell_set), [[0.0, 1.0]])


def test_h_lin_finds_a_linear_signal_in_the_final_embedding():
    fit = _set(20, 0, "final", seed=0)
    dev_a = _set(6, 10_000, "final", seed=1)
    dev_b = _set(6, 20_000, "final", seed=2)

    head = s2.fit_ridge("lin", fit, dev_a, _QUOTAS)

    assert len(head.curve) == len(ps.PROBE_ALPHAS)
    assert head.alpha == ps.PROBE_ALPHAS[s2.select_best(head.curve)]
    assert head.d_a == head.curve[s2.select_best(head.curve)]
    assert _rho(head.scores(dev_b), dev_b) > 0.9
    mid = s2.fit_ridge("mid", fit, dev_a, _QUOTAS)
    assert _rho(mid.scores(dev_b), dev_b) < 0.5


def test_h_mid_finds_a_signal_only_in_the_block_means():
    fit = _set(20, 0, "means", seed=0)
    dev_a = _set(6, 10_000, "means", seed=1)
    dev_b = _set(6, 20_000, "means", seed=2)

    mid = s2.fit_ridge("mid", fit, dev_a, _QUOTAS)
    lin = s2.fit_ridge("lin", fit, dev_a, _QUOTAS)

    assert mid.alpha == ps.PROBE_ALPHAS[s2.select_best(mid.curve)]
    assert _rho(mid.scores(dev_b), dev_b) > 0.9
    assert _rho(lin.scores(dev_b), dev_b) < 0.5


def test_fit_ridge_rejects_an_unknown_kind():
    fit = _set(2, 0, "final", seed=0)

    with pytest.raises(ValueError, match="kind"):
        s2.fit_ridge("nl", fit, fit, _QUOTAS)


def test_hnl_head_architecture_is_pinned():
    head = s2.HnlHead(token_width=4, text_width=3)

    assert head.token_projection.in_features == 4
    assert head.token_projection.out_features == 512
    assert head.text_projection.in_features == 3
    assert head.text_projection.out_features == 512
    assert tuple(head.queries.shape) == (4, 512)
    assert tuple(head.block_embedding.shape) == (3, 512)
    assert head.attention.num_heads == 8
    assert head.attention.embed_dim == 512
    assert head.attention.batch_first
    first, activation, second = head.mlp
    assert isinstance(first, torch.nn.Linear)
    assert (first.in_features, first.out_features) == (5 * 512, 512)
    assert isinstance(activation, torch.nn.GELU)
    assert isinstance(second, torch.nn.Linear)
    assert (second.in_features, second.out_features) == (512, 1)


def test_hnl_head_maps_cells_to_one_score_each():
    head = s2.HnlHead(token_width=4, text_width=3)
    tokens = torch.zeros(5, 3, 2, 4)
    text = torch.zeros(5, 3)

    assert tuple(head(tokens, text).shape) == (5,)


def test_hnl_head_adds_the_block_embedding_per_block():
    head = s2.HnlHead(token_width=4, text_width=3)
    tokens = torch.randn(2, 3, 2, 4)
    text = torch.randn(2, 3)
    before = head(tokens, text)

    with torch.no_grad():
        head.block_embedding[1].add_(1.0)

    assert not torch.allclose(before, head(tokens, text))


def test_hnl_head_initialization_is_seeded_and_leaves_the_global_rng():
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)

    first = s2.HnlHead(token_width=4, text_width=3)
    after = torch.rand(1)
    second = s2.HnlHead(token_width=4, text_width=3)

    assert torch.equal(after, expected)
    for a, b in zip(
        first.state_dict().values(), second.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)


def test_text_queries_use_the_protocol_plurals():
    assert s2.text_query("people") == "a photo of people."
    assert s2.text_queries(["person", "knife", "dog"]) == {
        "person": "a photo of people.",
        "knife": "a photo of knives.",
        "dog": "a photo of dogs.",
    }


def test_text_queries_take_other_plural_tables():
    plurals = {"building": "buildings"}

    assert s2.text_queries(["building"], plurals) == {
        "building": "a photo of buildings."
    }


def test_h_nl_learns_a_signal_that_needs_the_text_query():
    fit = _set(40, 0, "tokens", seed=0)
    dev_a = _set(6, 10_000, "tokens", seed=1)
    dev_b = _set(6, 20_000, "tokens", seed=2)

    nl = s2.fit_hnl(
        fit,
        dev_a,
        _TEXT,
        _QUOTAS,
        device="cpu",
        learning_rates=(1e-3,),
        epochs=8,
    )

    assert _rho(s2.hnl_scores(nl.head, dev_b, _TEXT, "cpu"), dev_b) > 0.7
    mid = s2.fit_ridge("mid", fit, dev_a, _QUOTAS)
    assert _rho(mid.scores(dev_b), dev_b) < 0.5


def test_h_nl_selects_learning_rate_and_epoch_jointly_and_keeps_the_state():
    fit = _set(10, 0, "tokens", seed=0)
    dev_a = _set(4, 10_000, "tokens", seed=1)

    nl = s2.fit_hnl(fit, dev_a, _TEXT, _QUOTAS, device="cpu", epochs=4)

    assert tuple(nl.curve) == s2.HNL_LEARNING_RATES
    assert all(len(values) == 4 for values in nl.curve.values())
    flat = [v for lr in s2.HNL_LEARNING_RATES for v in nl.curve[lr]]
    best = s2.select_best(flat)
    assert nl.learning_rate == s2.HNL_LEARNING_RATES[best // 4]
    assert nl.epoch == best % 4 + 1
    assert nl.d_a == flat[best]
    kept = s2.hnl_scores(nl.head, dev_a, _TEXT, "cpu")
    assert ps.rho_wc(dev_a.items(kept), _QUOTAS) == pytest.approx(nl.d_a)


def test_h_nl_is_deterministic_with_seed_zero():
    fit = _set(10, 0, "tokens", seed=0)
    dev_a = _set(4, 10_000, "tokens", seed=1)

    first = s2.fit_hnl(fit, dev_a, _TEXT, _QUOTAS, device="cpu", epochs=2)
    second = s2.fit_hnl(fit, dev_a, _TEXT, _QUOTAS, device="cpu", epochs=2)

    assert first.curve == second.curve
    np.testing.assert_array_equal(
        s2.hnl_scores(first.head, dev_a, _TEXT, "cpu"),
        s2.hnl_scores(second.head, dev_a, _TEXT, "cpu"),
    )


def test_hnl_scores_do_not_depend_on_the_batch_size():
    fit = _set(4, 0, "tokens", seed=0)
    head = s2.HnlHead(token_width=4, text_width=3)

    whole = s2.hnl_scores(head, fit, _TEXT, "cpu", batch_size=256)
    small = s2.hnl_scores(head, fit, _TEXT, "cpu", batch_size=7)

    np.testing.assert_allclose(whole, small, rtol=1e-5, atol=1e-6)


def test_hnl_scores_read_a_memmap_without_loading_it_whole(tmp_path):
    cell_set = _set(2, 0, "tokens", seed=0)
    path = tmp_path / "tokens.npy"
    np.save(path, cell_set.features.tokens)
    mapped = np.load(path, mmap_mode="r")
    features = dataclasses.replace(cell_set.features, tokens=mapped)
    head = s2.HnlHead(token_width=4, text_width=3)

    from_map = s2.hnl_scores(
        head, s2.CellSet(features, cell_set.cells), _TEXT, "cpu", batch_size=5
    )

    np.testing.assert_allclose(
        from_map, s2.hnl_scores(head, cell_set, _TEXT, "cpu"), rtol=1e-5
    )


def _scores(cell_set: s2.CellSet, noise: float, seed: int) -> npt.NDArray:
    rng = np.random.default_rng(seed)
    return cell_set.targets + rng.normal(0.0, noise, len(cell_set.targets))


def test_s2_contrast_wires_the_paired_bootstrap():
    dev_b = _set(3, 20_000, "final", seed=2)
    scores = {
        "H_lin": _scores(dev_b, 3.0, 0),
        "H_mid": _scores(dev_b, 3.0, 1),
        "H_nl": _scores(dev_b, 0.1, 2),
    }

    gate = s2.s2_contrast(scores, dev_b.cells, _QUOTAS, replicates=50)

    values = {
        name: ps.rho_wc(dev_b.items(value), _QUOTAS)
        for name, value in scores.items()
    }
    assert gate.values["H_nl"].weighted == values["H_nl"]
    lin, mid, nl = values["H_lin"], values["H_mid"], values["H_nl"]
    assert lin is not None
    assert mid is not None
    assert nl is not None
    assert gate.contrast.point == pytest.approx(nl - max(lin, mid))
    draws = pm.set_draws(dev_b.cells.image_id, 50)
    expected = pm.paired_contrast(
        lambda a, b, c: s2.gate_difference(a, b, c, _QUOTAS),
        draws,
        dev_b.items(scores["H_lin"]),
        dev_b.items(scores["H_mid"]),
        dev_b.items(scores["H_nl"]),
    )
    assert gate.contrast.replicates == expected.replicates
    assert gate.contrast.interval == expected.interval
    assert gate.contrast.interval.low is not None
    assert gate.contrast.interval.low > 0


def test_gate_difference_is_undefined_when_a_head_is_undefined():
    items = ps.Items(
        score=np.ones(4),
        count=np.array([2, 3, 2, 3]),
        category=np.array(["cat", "cat", "dog", "dog"]),
        image=np.arange(4),
    )
    good = dataclasses.replace(items, score=np.array([1.0, 2.0, 1.0, 2.0]))

    assert s2.gate_difference(items, good, good, _QUOTAS) is None
    assert s2.gate_difference(good, good, good, _QUOTAS) == 0.0


def test_s2_contrast_needs_the_three_heads():
    dev_b = _set(1, 0, "final", seed=0)

    with pytest.raises(ValueError, match="H_nl"):
        s2.s2_contrast(
            {"H_lin": dev_b.targets, "H_mid": dev_b.targets},
            dev_b.cells,
            _QUOTAS,
            replicates=2,
        )


def test_describe_scores_every_head_on_any_item_set():
    fit = _set(10, 0, "final", seed=0)
    dev_a = _set(4, 10_000, "final", seed=1)
    other = _set(4, 30_000, "final", seed=3)
    heads = s2.fit_heads(fit, dev_a, _TEXT, _QUOTAS, device="cpu", epochs=1)

    described = s2.describe(heads, other, _TEXT, _QUOTAS, device="cpu")

    assert set(described) == {"H_lin", "H_mid", "H_nl"}
    scores = s2.head_scores(heads, other, _TEXT, device="cpu")
    for name, value in described.items():
        assert value == pm.rho_wc_report(other.items(scores[name]), _QUOTAS)
    assert described["H_lin"].weighted is not None
    assert described["H_lin"].weighted > 0.9


def _raw(
    scores: list[float], boxes: list[list[float]]
) -> covariates.RawDetections:
    return covariates.RawDetections(
        scores=np.array(scores, dtype=np.float64),
        boxes=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        objectness_logits=np.zeros(len(scores)),
        width=100,
        height=100,
    )


def test_kept_scores_count_like_summarize_detections_at_every_threshold():
    rng = np.random.default_rng(4)
    for _ in range(20):
        p = 30
        corner = rng.uniform(-10, 90, size=(p, 2))
        size = rng.uniform(0, 30, size=(p, 2))
        boxes = np.concatenate([corner, corner + size], axis=1)
        raw = _raw(rng.uniform(0, 1, size=p).tolist(), boxes.tolist())
        kept = s2.kept_scores(raw)
        for threshold in s2.DREF_THRESHOLDS:
            expected = covariates.summarize_detections(
                raw, det_score=threshold, nms_iou=0.5, objectness=0.3
            ).det_count
            counts = s2.dref_counts([kept], threshold)
            assert counts.tolist() == [expected]


def test_dref_thresholds_are_the_pinned_grid():
    assert s2.DREF_THRESHOLDS[0] == 0.01
    assert s2.DREF_THRESHOLDS[-1] == 0.99
    assert len(s2.DREF_THRESHOLDS) == 99
    assert list(s2.DREF_THRESHOLDS) == sorted(s2.DREF_THRESHOLDS)


def _detections(cells: s2.CellTable, seed: int) -> list[npt.NDArray]:
    rng = np.random.default_rng(seed)
    kept = []
    for n in cells.count:
        distractors = rng.integers(0, 12)
        kept.append(
            np.concatenate([np.full(n, 0.6), np.full(distractors, 0.2)])
        )
    return kept


def test_tune_dref_picks_the_first_best_threshold_on_d_a():
    cells_a = _cells(4, 0)
    kept_a = _detections(cells_a, seed=0)

    fit = s2.tune_dref(kept_a, cells_a, _QUOTAS)

    assert len(fit.curve) == len(s2.DREF_THRESHOLDS)
    assert fit.threshold == 0.21
    assert fit.d_a == pytest.approx(1.0)
    assert fit.curve[s2.DREF_THRESHOLDS.index(0.61)] is None
    cells_b = _cells(4, 1000)
    value = s2.dref_rho(_detections(cells_b, 1), cells_b, _QUOTAS, 0.21)
    assert value.weighted == pytest.approx(1.0)


class _StubDetector:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def detect(
        self,
        images: list[Image.Image],
        queries: list[str],
        *,
        batch_size: int = 8,
    ) -> list[covariates.RawDetections]:
        self.queries.extend(queries)
        return [
            _raw([0.9, 0.8, 0.05], [[0, 0, 10, 10], [1, 1, 10, 10], [50] * 4])
            for _ in images
        ]


def test_detect_kept_queries_each_category_and_keeps_nms_scores():
    detector = _StubDetector()
    images = [Image.new("RGB", (100, 100)) for _ in range(2)]

    kept = s2.detect_kept(detector, images, ["dog", "wine glass"])

    assert detector.queries == ["a photo of dog", "a photo of wine glass"]
    assert [k.tolist() for k in kept] == [[0.9], [0.9]]


def test_detect_kept_needs_one_category_per_image():
    with pytest.raises(ValueError, match="category"):
        s2.detect_kept(_StubDetector(), [Image.new("RGB", (4, 4))], [])


def test_s2_record_is_json_ready():
    fit = _set(4, 0, "final", seed=0)
    dev_a = _set(3, 10_000, "final", seed=1)
    dev_b = _set(3, 20_000, "final", seed=2)
    heads = s2.fit_heads(fit, dev_a, _TEXT, _QUOTAS, device="cpu", epochs=2)
    gate = s2.s2_contrast(
        s2.head_scores(heads, dev_b, _TEXT, device="cpu"),
        dev_b.cells,
        _QUOTAS,
        replicates=20,
    )
    descriptive = {
        "T1": s2.describe(heads, dev_b, _TEXT, _QUOTAS, device="cpu")
    }
    kept_a = _detections(dev_a.cells, 0)
    dref = s2.tune_dref(kept_a, dev_a.cells, _QUOTAS)
    dref_b = s2.dref_rho(
        _detections(dev_b.cells, 1), dev_b.cells, _QUOTAS, dref.threshold
    )

    record = s2.s2_record(heads, gate, descriptive, dref, dref_b)

    round_trip = json.loads(json.dumps(record, allow_nan=False))
    assert round_trip["heads"]["H_lin"]["alpha"] == heads.lin.alpha
    assert round_trip["heads"]["H_lin"]["d_a_curve"] == list(heads.lin.curve)
    assert round_trip["heads"]["H_nl"]["learning_rate"] == (
        heads.nl.learning_rate
    )
    assert round_trip["heads"]["H_nl"]["epoch"] == heads.nl.epoch
    assert round_trip["heads"]["H_nl"]["d_a_curve"] == {
        str(lr): list(v) for lr, v in heads.nl.curve.items()
    }
    assert round_trip["d_b"]["H_mid"] == dataclasses.asdict(
        gate.values["H_mid"]
    )
    assert round_trip["contrast"]["point"] == gate.contrast.point
    assert round_trip["contrast"]["interval"] == dataclasses.asdict(
        gate.contrast.interval
    )
    assert round_trip["contrast"]["replicates"] == 20
    assert round_trip["descriptive"]["T1"]["H_nl"] == dataclasses.asdict(
        descriptive["T1"]["H_nl"]
    )
    assert round_trip["d_ref"]["threshold"] == dref.threshold
    assert round_trip["d_ref"]["d_a"] == dref.d_a
    assert round_trip["d_ref"]["d_b"] == dataclasses.asdict(dref_b)
    assert not math.isnan(round_trip["heads"]["H_nl"]["d_a"])
