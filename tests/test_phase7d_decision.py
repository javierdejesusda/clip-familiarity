"""Tests for the pre-launch decision rules of Phase 7 Stage 7D."""

import json
import pathlib

import pytest

from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7c_decision as rules_c
from clipfam.analysis import phase7d_decision as rules

RESULTS = pathlib.Path(__file__).parents[1] / "results"


def test_the_balanced_reference_is_the_committed_stage_7c_result() -> None:
    path = RESULTS / "phase7-stage7c" / "controls.json"
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    arms = [models[f"p7c-std-lora-seed{seed}"] for seed in rules.SEEDS]

    assert rules.SEEDS == rules_c.SEEDS == (1, 2, 3)
    assert (
        tuple(arm["t2"]["correct"] for arm in arms) == rules.BALANCED_T2_CORRECT
    )
    assert (
        tuple(arm["t2"]["with_offsets"] for arm in arms)
        == rules.BALANCED_T2_WITH_OFFSETS
    )
    assert (
        tuple(
            arm["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE] for arm in arms
        )
        == rules.BALANCED_PIXMO_CORRECT
    )
    assert {arm["pixmo_count"]["items"] for arm in arms} == {962}


@pytest.mark.parametrize(
    ("t2", "pixmo", "go_on"),
    [
        (424, 582, True),
        (425, 582, False),
        (448, 582, False),
        (449, 582, True),
        (436, 542, True),
        (436, 543, False),
        (436, 622, False),
        (436, 623, True),
    ],
)
def test_one_seed_goes_on_only_when_far_from_the_balanced_mean(
    t2: int, pixmo: int, go_on: bool
) -> None:
    check = rules.check_first_seed(t2_correct=t2, pixmo_correct=pixmo)

    assert check["go_on"] is go_on
    assert check["t2_gap_items"] == pytest.approx(1309 / 3 - t2)
    assert check["pixmo_gap_items"] == pytest.approx(1747 / 3 - pixmo)


def _natural(
    t2: tuple[int, ...] = (410, 414, 412),
    offsets: tuple[int, ...] = (408, 412, 410),
    pixmo: tuple[int, ...] = (480, 490, 485),
) -> list[rules.NaturalSeed]:
    return [
        rules.NaturalSeed(*row, in10k_pct=85.4, flickr_pct=84.5)
        for row in zip(t2, offsets, pixmo, strict=True)
    ]


def test_lower_natural_seeds_show_that_balance_helps() -> None:
    decision = rules.decide_balance(_natural())

    assert decision["primary"]["verdict"] == "balance_helps"
    assert decision["primary"]["mean_difference_items"] == pytest.approx(
        1309 / 3 - 412
    )
    assert decision["share_of_gain"] == pytest.approx(
        (1309 / 3 - 412) / (1309 / 3 - 407)
    )
    assert decision["with_offsets"]["verdict"] == "balance_helps"
    assert decision["pixmo_count"]["verdict"] == "balance_helps"


def test_higher_natural_seeds_show_that_balance_hurts() -> None:
    decision = rules.decide_balance(_natural(t2=(460, 462, 461)))

    assert decision["primary"]["verdict"] == "balance_hurts"
    assert decision["share_of_gain"] is None


def test_equal_or_wide_natural_seeds_claim_no_cause() -> None:
    same = rules.decide_balance(_natural(t2=(436, 437, 436)))
    wide = rules.decide_balance(_natural(t2=(405, 440, 420)))

    assert same["primary"]["verdict"] == "equivalent"
    assert wide["primary"]["verdict"] == "unresolved"
    assert same["share_of_gain"] is None
    assert wide["share_of_gain"] is None


def test_the_primary_test_is_alone_and_the_secondary_pair_shares_holm() -> None:
    decision = rules.decide_balance(_natural())
    primary, offsets, pixmo = (
        decision[key] for key in ("primary", "with_offsets", "pixmo_count")
    )

    assert primary["p_holm"] == primary["p_welch"]
    assert [offsets["p_holm"], pixmo["p_holm"]] == rules_c.holm(
        [offsets["p_welch"], pixmo["p_welch"]]
    )


def test_pixmo_count_reports_no_equivalence() -> None:
    decision = rules.decide_balance(_natural(pixmo=(582, 583, 582)))

    assert decision["pixmo_count"]["verdict"] == "unresolved"


def test_retention_of_the_natural_recipe_is_reported_per_cap() -> None:
    seeds = _natural()
    broken = rules.NaturalSeed(410, 408, 480, in10k_pct=84.0, flickr_pct=84.5)

    assert rules.decide_balance(seeds)["natural_caps"] == {
        "in10k": True,
        "flickr": True,
    }
    assert rules.decide_balance([broken, *seeds[1:]])["natural_caps"] == {
        "in10k": False,
        "flickr": True,
    }


@pytest.mark.parametrize("n", [1, 2, 4])
def test_the_decision_needs_exactly_three_seeds(n: int) -> None:
    with pytest.raises(ValueError, match="expected 3 seeds"):
        rules.decide_balance((_natural() * 2)[:n])
