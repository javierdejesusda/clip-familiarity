"""Tests for the Stage 7D runner on small result files."""

import json
import pathlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from clipfam import phase5_run
from clipfam import phase6_t4 as t4
from clipfam import phase7c_run as run7c
from clipfam import phase7d_run as run7d
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7d_decision as rules

ROOT = pathlib.Path(__file__).parents[1]
T2 = phase5_run.T2_SET
ARMS = tuple(f"p7d-natural-count-seed{seed}" for seed in (1, 2, 3))
REMOVED = 3


def _cosines(
    truth: npt.NDArray[np.int64], correct: int
) -> npt.NDArray[np.float64]:
    """Scores the first `correct` items right and the others one too high."""
    column = truth - 2
    wrong = np.arange(len(truth)) >= correct
    table: npt.NDArray[np.float64] = np.eye(9)[(column + wrong) % 9]
    return table


def _arrays(t2: int, pixmo: int) -> dict[str, npt.NDArray[Any]]:
    """Saved cosines; the removed PixMo-Count items are all right."""

    def truth(items: int) -> npt.NDArray[np.int64]:
        return 2 + np.arange(items) % 9

    pixmo_truth = truth(962 + REMOVED)
    return {
        f"{T2}.truth": truth(491),
        f"{T2}.{ctl.READOUT}": _cosines(truth(491), t2),
        f"{run7c.D_NAT}.truth": truth(90),
        f"{run7c.D_NAT}.{ctl.READOUT}": _cosines(truth(90), 60),
        f"{run7c.PIXMO}.truth": pixmo_truth,
        f"{run7c.PIXMO}.image_sha256": np.array(
            [f"image{i}" for i in range(len(pixmo_truth))]
        ),
        **{
            f"{run7c.PIXMO}.{wording}": _cosines(
                pixmo_truth,
                REMOVED + (pixmo if wording == ctl.PRIMARY_TEMPLATE else 100),
            )
            for wording in ctl.template_grids([])
        },
    }


@pytest.fixture
def stage(tmp_path: pathlib.Path) -> SimpleNamespace:
    dirs = {
        "out_dir": tmp_path / "stage7d",
        "casp_dir": tmp_path / "casp",
        "stage7c_dir": tmp_path / "stage7c",
    }
    overlap = dirs["stage7c_dir"] / run7c.OVERLAP_FILE
    run7c._write_json(
        overlap,
        {"removed_image_sha256": [f"image{i}" for i in range(REMOVED)]},
    )

    def add(
        arm: str, t2: int, pixmo: int, controls_t2: int | None = None
    ) -> None:
        run7c._write_arrays(
            dirs["out_dir"] / "scores" / f"{arm}.npz",
            _arrays(t2 if controls_t2 is None else controls_t2, pixmo),
        )
        run7c._write_json(
            dirs["out_dir"] / "controls" / f"{arm}.json",
            {
                "adapter": {"run_name": arm},
                "logit_scale": 1.0,
                "image_blind": {t4.T4_SET: {"seen_correct": 150}},
            },
        )
        run7c._write_json(
            dirs["casp_dir"] / arm / "eval_merged.json",
            {
                "scores": {
                    "t2": {"correct": t2},
                    "imagenet_10k": {"top1": 85.2},
                    "flickr_1k": {"r1": 84.1},
                }
            },
        )

    return SimpleNamespace(add=add, dirs=dirs, overlap=overlap)


def _saved(stage: SimpleNamespace, name: str) -> Any:
    return json.loads((stage.dirs["out_dir"] / name).read_text("utf-8"))


@pytest.mark.parametrize(
    ("t2", "pixmo", "advice"),
    [
        (424, 582, "go"),
        (425, 543, "stop"),
        (436, 542, "go"),
        (436, 622, "stop"),
        (449, 582, "go"),
    ],
)
def test_the_gate_applies_the_committed_check_to_seed_1(
    stage: SimpleNamespace, t2: int, pixmo: int, advice: str
) -> None:
    stage.add(ARMS[0], t2, pixmo)

    record = run7d.run_gate(**stage.dirs)

    assert record["advice"] == advice
    assert record["arm"] == ARMS[0]
    assert (record["t2_correct"], record["pixmo_correct"]) == (t2, pixmo)
    assert (record["in10k_pct"], record["flickr_pct"]) == (85.2, 84.1)
    check = rules.check_first_seed(t2_correct=t2, pixmo_correct=pixmo)
    assert record["check"] == check
    assert _saved(stage, run7d.GATE_FILE) == record


def test_the_registered_evaluation_decides_t2(stage: SimpleNamespace) -> None:
    stage.add(ARMS[0], 424, 582, controls_t2=425)

    assert run7d.run_gate(**stage.dirs)["advice"] == "go"


def test_other_items_than_the_reference_are_refused(
    stage: SimpleNamespace,
) -> None:
    stage.add(ARMS[0], 424, 582)
    run7c._write_json(stage.overlap, {"removed_image_sha256": []})

    with pytest.raises(ValueError, match="965 PixMo-Count items"):
        run7d.run_gate(**stage.dirs)


def test_the_gate_command_prints_one_line_for_the_reader(
    stage: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stage.add(ARMS[0], 424, 582)
    root = stage.overlap.parents[1]
    monkeypatch.chdir(root)
    (root / "results").mkdir()
    for name in ("stage7c", "stage7d", "casp"):
        (root / name).rename(root / "results" / f"phase7-{name}")

    assert run7d.main(["--stage", "gate"]) == 0

    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("GATE {")
    assert json.loads(line.removeprefix("GATE "))["advice"] == "go"
    assert (root / "results" / "phase7-stage7d" / "gate.json").is_file()


def test_one_seed_leaves_the_comparison_open(stage: SimpleNamespace) -> None:
    stage.add(ARMS[0], 430, 580)

    decision = run7d.run_summary(**stage.dirs)

    assert decision["seeds"] == [1]
    assert decision["first_seed"] == rules.check_first_seed(
        t2_correct=430, pixmo_correct=580
    )
    assert decision["first_seed"]["go_on"] is False
    assert decision["balance"] is None
    assert decision["rules_commit"] == "e249c14"
    assert decision["post_hoc"] is True
    assert _saved(stage, run7c.DECISION_FILE) == decision


def test_three_seeds_get_the_committed_comparison(
    stage: SimpleNamespace,
) -> None:
    values = ((410, 480), (414, 490), (412, 485))
    for arm, (t2, pixmo) in zip(ARMS, values, strict=True):
        stage.add(arm, t2, pixmo)

    decision = run7d.run_summary(**stage.dirs)

    table = _saved(stage, run7c.CONTROLS_FILE)["models"]
    assert set(table) == set(ARMS)
    assert table[ARMS[1]]["pixmo_count"]["items"] == 962
    assert table[ARMS[1]]["adapter"] == {"run_name": ARMS[1]}
    assert decision["seeds"] == [1, 2, 3]
    expected = rules.decide_balance(
        [
            rules.NaturalSeed(
                t2_correct=t2,
                t2_with_offsets=table[arm]["t2"]["with_offsets"],
                pixmo_correct=pixmo,
                in10k_pct=85.2,
                flickr_pct=84.1,
            )
            for arm, (t2, pixmo) in zip(ARMS, values, strict=True)
        ]
    )
    assert decision["balance"] == expected
    assert decision["balance"]["primary"]["verdict"] == "balance_helps"


def test_a_seed_without_its_evaluation_is_not_counted(
    stage: SimpleNamespace,
) -> None:
    for arm in ARMS:
        stage.add(arm, 410, 480)
    (stage.dirs["casp_dir"] / ARMS[2] / "eval_merged.json").unlink()

    decision = run7d.run_summary(**stage.dirs)

    assert decision["seeds"] == [1, 2]
    assert decision["balance"] is None


def test_the_summary_needs_a_finished_seed(stage: SimpleNamespace) -> None:
    with pytest.raises(FileNotFoundError, match="natural-count"):
        run7d.run_summary(**stage.dirs)


def test_the_balanced_reference_is_the_registered_evaluation() -> None:
    correct = [
        json.loads(
            (
                ROOT / "results/phase7-casp" / name / "eval_merged.json"
            ).read_text("utf-8")
        )["scores"]["t2"]["correct"]
        for name in run7c.STD_LORA_ARMS
    ]

    assert tuple(correct) == rules.BALANCED_T2_CORRECT
