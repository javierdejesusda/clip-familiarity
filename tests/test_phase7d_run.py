"""Tests for the Stage 7D runner on small result files."""

import importlib
import json
import pathlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from clipfam import phase5_run
from clipfam import phase6_t4 as t4
from clipfam import phase7_casp as casp7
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
        **{
            f"{name}.{part}": _cosines(truth(items), 300)
            for name, items in ((T2, 491), (run7c.PIXMO, 962 + REMOVED))
            for part in ("vision_only", "text_only", "step200")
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
                "image_blind": {
                    name: {
                        "items": items,
                        "seen_correct": 150,
                        "mean_image_correct": 44,
                    }
                    for name, items in ((T2, 491), (t4.T4_SET, 450))
                },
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


def _tables(
    stage: SimpleNamespace, arms: tuple[str, ...], monkeypatch: Any
) -> dict[str, Any]:
    """Builds T17 from the summary of `stage` and committed stand-ins."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "paper"))
    tables = importlib.import_module("paper_tables")
    real = tables.Results(ROOT)
    run7d.run_summary(**stage.dirs)
    pools = {
        "natural": {n: ["x"] * (12 - n) for n in range(2, 11)},
        "coco_grounded": {2: ["y"]},
    }
    files = {
        f"results/phase7-stage7d/{name}": _saved(stage, name)
        for name in (run7c.CONTROLS_FILE, run7c.DECISION_FILE)
    }
    path = "results/phase7-stage7c/controls.json"
    files[path] = real.json(path)
    for arm in arms:
        record = real.json(
            "results/phase7-casp/p7c-std-lora-seed2/eval_merged.json"
        )
        record = json.loads(json.dumps(record))
        record["meta"]["run_name"] = arm
        folder = f"results/phase7-casp/{arm}"
        files[f"{folder}/eval_merged.json"] = record
        spec = casp7.ARMS_BY_NAME[arm]
        sampler = casp7.count_sampler(spec, pools)
        files[f"{folder}/sampling.json"] = casp7.sampling_record(
            spec, pools, [sampler.draw() for _ in range(spec.steps)]
        )
    built = tables.t17_phase7_stage7d(SimpleNamespace(json=files.get))
    return {table.name: table for table in built}


def test_paper_tables_compare_three_natural_seeds_with_the_balanced_ones(
    stage: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    for arm, t2, pixmo in zip(
        ARMS, (410, 414, 412), (480, 490, 485), strict=True
    ):
        stage.add(arm, t2, pixmo)

    built = _tables(stage, ARMS, monkeypatch)

    assert [row[0] for row in built["t17a_stage7d_arms"].rows] == [*ARMS]
    controls = built["t17b_stage7d_controls"]
    rows = {
        row[0]: dict(zip(controls.columns, row, strict=True))
        for row in controls.rows
    }
    assert list(rows) == [*run7c.STD_LORA_ARMS, *ARMS]
    assert rows[run7c.STD_LORA_ARMS[2]]["t2_correct"] == "441/491"
    assert rows[run7c.STD_LORA_ARMS[2]]["pixmo_correct"] == "587/962"
    assert rows[ARMS[1]]["t2_correct"] == "414/491"
    assert rows[ARMS[1]]["pixmo_correct"] == "490/962"
    assert rows[ARMS[1]]["count_sampling"] == "natural"
    sampling = built["t17c_stage7d_sampling"]
    assert sampling.columns[-3:] == tuple(
        f"drawn_pct_seed{seed}" for seed in (1, 2, 3)
    )
    assert [row[:3] for row in sampling.rows[:2]] == [
        ("2", "10", "1"),
        ("3", "9", "0"),
    ]
    for column in (-3, -2, -1):
        drawn = [float(row[column]) for row in sampling.rows]
        assert sum(drawn) == pytest.approx(100, abs=0.1)
        assert drawn[0] > 45
    decided = {row[0]: row for row in built["t17d_stage7d_decisions"].rows}
    primary = decided["primary: T2, balanced minus natural"]
    assert primary[1].startswith("+24.3 [")
    assert "; p = " in primary[1]
    assert primary[2] == "balance_helps"
    assert "Holm p = " in decided["secondary: PixMo-Count"][1]
    share = decided["share of the T2 gain that natural counts lack"]
    assert share[1].startswith("82.9")


def test_paper_tables_show_a_stop_after_seed_1(
    stage: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage.add(ARMS[0], 430, 580)

    built = _tables(stage, ARMS[:1], monkeypatch)

    assert len(built["t17a_stage7d_arms"].rows) == 1
    assert len(built["t17b_stage7d_controls"].rows) == 4
    decided = [row[1:] for row in built["t17d_stage7d_decisions"].rows]
    assert decided == [
        ("T2 +6.3 items (limit 12); PixMo-Count +2.3 (limit 40)", "stop"),
        ("-", "not tested"),
        ("-", "not tested"),
        ("-", "not tested"),
    ]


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
