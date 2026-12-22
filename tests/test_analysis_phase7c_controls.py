"""Tests for the pure functions behind the Stage 7C controls."""

import json

import numpy as np
import numpy.typing as npt
import pytest

from clipfam import captions
from clipfam import phase5_sampler
from clipfam import phase6_data
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7c_decision as rules


def _softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    out: npt.NDArray[np.float64] = shifted / shifted.sum(axis=1, keepdims=True)
    return out


def _biased_set(
    seed: int, items: int = 450
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Cosines of a model that sees the count but overrates "five"."""
    rng = np.random.default_rng(seed)
    truth = np.tile(np.arange(2, 11), items // 9)
    cosines = rng.normal(0.0, 0.01, size=(len(truth), 9))
    cosines[np.arange(len(truth)), truth - 2] += 0.02
    cosines[:, 3] += 0.05
    return cosines, truth


def test_swap_set_shares_captions_and_keeps_the_grid() -> None:
    grid = [
        tuple(f"{n} dogs" for n in range(2, 11)),
        tuple(f"{n} cats" for n in range(2, 11)),
        tuple(f"{n} dogs" for n in range(2, 11)),
    ]

    swap = ctl.swap_set(grid, counts=[2, 10, 4], image_row=[0, 1, 1])

    assert len(swap.texts) == 18
    rebuilt = [[swap.texts[i] for i in row] for row in swap.index]
    assert rebuilt == [list(row) for row in grid]
    assert swap.truth.tolist() == [2, 10, 4]
    assert swap.image_row.tolist() == [0, 1, 1]


def test_swap_set_refuses_malformed_items() -> None:
    row = tuple(str(n) for n in range(2, 11))
    with pytest.raises(ValueError, match="nine captions"):
        ctl.swap_set([row[:8]], counts=[2], image_row=[0])
    with pytest.raises(ValueError, match="2 to 10"):
        ctl.swap_set([row], counts=[11], image_row=[0])
    with pytest.raises(ValueError, match="one count and one image"):
        ctl.swap_set([row], counts=[2, 3], image_row=[0])


def test_item_cosines_pick_each_items_image_and_captions() -> None:
    rng = np.random.default_rng(0)
    grid = [tuple(f"{n} {w}" for n in range(2, 11)) for w in "ab"]
    swap = ctl.swap_set(
        [grid[0], grid[1], grid[0]], counts=[2, 3, 4], image_row=[1, 0, 0]
    )
    image_x = rng.normal(size=(2, 5))
    text_x = rng.normal(size=(18, 5))

    similarity = image_x @ text_x.T
    cosines = ctl.item_cosines(swap, similarity)

    assert cosines.shape == (3, 9)
    for item, (image, word) in enumerate([(1, "a"), (0, "b"), (0, "a")]):
        for column, n in enumerate(range(2, 11)):
            text = swap.texts.index(f"{n} {word}")
            assert cosines[item, column] == pytest.approx(
                image_x[image] @ text_x[text]
            )


def test_correct_count_reads_columns_as_counts_two_to_ten() -> None:
    cosines = np.eye(9)

    assert ctl.correct_count(cosines, np.arange(2, 11)) == 9
    assert ctl.correct_count(cosines, np.full(9, 10)) == 1
    assert ctl.predictions(cosines).tolist() == list(range(2, 11))


def test_offsets_match_the_label_frequencies_at_the_optimum() -> None:
    cosines, truth = _biased_set(0)
    scale = 100.0

    offsets = ctl.fit_offsets(cosines, truth, scale)

    assert offsets.shape == (9,)
    assert offsets[0] == 0.0
    # First-order condition of a free intercept per number: the mean
    # predicted probability of each number equals its share of the items.
    fitted = _softmax(scale * cosines + offsets).mean(axis=0)
    assert np.allclose(fitted, np.full(9, 1 / 9), atol=1e-6)
    assert np.array_equal(offsets, ctl.fit_offsets(cosines, truth, scale))


def test_offsets_repair_a_number_bias_on_held_out_items() -> None:
    dev, dev_truth = _biased_set(0)
    test, test_truth = _biased_set(1)

    offsets = ctl.fit_offsets(dev, dev_truth, 100.0)
    before = ctl.correct_count(test, test_truth)
    after = ctl.correct_count(100.0 * test + offsets, test_truth)

    assert before == 50 + ctl.correct_count(
        test[test_truth != 5], test_truth[test_truth != 5]
    )
    assert after > before + 100


def test_offsets_need_every_number_among_the_fitting_items() -> None:
    cosines, truth = _biased_set(0)
    keep = truth != 7

    with pytest.raises(ValueError, match="every number"):
        ctl.fit_offsets(cosines[keep], truth[keep], 100.0)


def _blind_case(
    *, prior: bool
) -> tuple[ctl.SwapSet, npt.NDArray[np.float64], int]:
    """Items whose caption alone (prior) or image alone gives the count."""
    items = 90
    truth = np.tile(np.arange(2, 11), items // 9)
    grid = [
        tuple(f"{n} things {item}" for n in range(2, 11))
        for item in range(items)
    ]
    swap = ctl.swap_set(grid, counts=truth, image_row=np.arange(items))
    similarity = np.zeros((items, len(swap.texts)))
    if prior:
        similarity[:, swap.index[np.arange(items), truth - 2]] = 1.0
    else:
        for image in range(items):
            similarity[image, swap.index[:, truth[image] - 2]] = 1.0
    return swap, similarity, items


def test_blind_record_finds_a_text_prior() -> None:
    swap, similarity, items = _blind_case(prior=True)

    record = ctl.blind_record(swap, similarity, shuffles=50)

    assert record["seen_correct"] == items
    assert record["mean_image_correct"] == items
    assert record["mean_image_text_prior"] is True
    assert record["shuffle_mean_correct"] == items
    assert record["threshold"] == rules.blind_threshold(items)


def test_blind_record_is_at_chance_when_only_the_image_tells() -> None:
    swap, similarity, items = _blind_case(prior=False)

    record = ctl.blind_record(swap, similarity, shuffles=400)

    assert record["seen_correct"] == items
    # The mean image is the same for every item, so it names one number.
    assert record["mean_image_correct"] == items // 9
    assert record["mean_image_text_prior"] is False
    assert abs(record["shuffle_mean_correct"] - items / 9) < 1.0
    low, high = record["shuffle_ci95"]
    assert low < items / 9 < high


def test_blind_record_holds_aggregates_only_and_repeats() -> None:
    swap, similarity, items = _blind_case(prior=False)

    record = ctl.blind_record(swap, similarity, shuffles=20)

    assert record == ctl.blind_record(swap, similarity, shuffles=20)
    for value in record.values():
        assert isinstance(value, (bool, int, float, list))
        if isinstance(value, list):
            assert len(value) == 2
    assert items not in {
        len(value) for value in record.values() if isinstance(value, list)
    }
    json.dumps(record)


def _ranking_items(noise: float, seed: int) -> tuple[ps.Items, dict[str, int]]:
    rng = np.random.default_rng(seed)
    count = np.tile(np.arange(2, 11), 20)
    category = np.repeat(np.array(["cat", "dog"]), 90)
    score = np.log2(count) + rng.normal(0.0, noise, size=len(count))
    items = ps.Items(
        score=score, count=count, category=category, image=np.arange(180)
    )
    return items, {"cat": 10, "dog": 10}


def test_paired_gain_is_the_difference_with_a_paired_interval() -> None:
    base, quotas = _ranking_items(3.0, 0)
    model, _ = _ranking_items(0.5, 1)
    draws = ps.image_draws(base.image, 200)

    base_reps = ctl.rho_replicates(base, quotas, draws)
    model_reps = ctl.rho_replicates(model, quotas, draws)
    gain = ctl.paired_gain(base_reps, model_reps)

    first, second = ps.rho_wc(model, quotas), ps.rho_wc(base, quotas)
    assert first is not None
    assert second is not None
    assert gain["value"] == pytest.approx(first - second)
    assert 0 < gain["low"] < gain["value"] < gain["high"]


def test_paired_gain_of_a_model_over_itself_is_exactly_zero() -> None:
    base, quotas = _ranking_items(1.0, 0)
    reps = ctl.rho_replicates(base, quotas, ps.image_draws(base.image, 50))

    gain = ctl.paired_gain(reps, reps)

    assert (gain["value"], gain["low"], gain["high"]) == (0.0, 0.0, 0.0)
    assert rules.decide_templates({"t": (gain["low"], gain["high"])})[
        "verdict"
    ] == ("template_dependent")


def _wording(template: str) -> str:
    return template.replace("{noun}", "{plural}").strip(" .").lower()


def test_unseen_templates_are_in_no_training_or_readout_wording() -> None:
    seen = {
        _wording(template)
        for template in (
            *phase6_data.NATURAL_TEMPLATES,
            *phase5_sampler.TEMPLATES,
            *captions.COUNT_TEMPLATES,
            pm.READOUT_TEMPLATE,
        )
    }

    unseen = {_wording(t) for t in ctl.UNSEEN_TEMPLATES.values()}

    assert len(unseen) == 5
    assert not unseen & seen
    assert next(iter(ctl.UNSEEN_TEMPLATES)) == ctl.PRIMARY_TEMPLATE


def test_template_grids_spell_numbers_except_in_the_digit_wording() -> None:
    grids = ctl.template_grids(["dogs", "red cars"])

    assert set(grids) == {ctl.READOUT, *ctl.UNSEEN_TEMPLATES, ctl.DIGITS}
    assert grids[ctl.READOUT][0] == pm.readout_captions("dogs")
    assert grids[ctl.DIGITS][1][8] == "a photo of 10 red cars."
    assert grids[ctl.PRIMARY_TEMPLATE][1][0] == "the photo shows two red cars."
    for rows in grids.values():
        assert [len(set(row)) for row in rows] == [9, 9]


def test_log2_expectation_equals_the_registered_readout() -> None:
    rng = np.random.default_rng(1)
    image_x = rng.normal(size=(6, 8))
    text_x = rng.normal(size=(6, 9, 8))
    image_x /= np.linalg.norm(image_x, axis=-1, keepdims=True)
    text_x /= np.linalg.norm(text_x, axis=-1, keepdims=True)

    scores = ctl.log2_expectation(np.einsum("id,ikd->ik", image_x, text_x), 40)

    np.testing.assert_allclose(scores, pm.readout_s(image_x, text_x, 40))
