"""Tests for the Stage 7C runner, with stand-in towers and small sets."""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import pathlib
from types import SimpleNamespace
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image
import pytest

from clipfam import phase4_registry as p4
from clipfam import phase5_run
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_t4 as t4
from clipfam import phase6_train_run as p6_train
from clipfam import phase7c_run as run7c
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7c_decision as rules

T1, T2, T3 = phase5_run.T1_SET, phase5_run.T2_SET, phase5_run.T3_SET
DIM = 24


class _Towers:
    """Embeds a text by its hash and an image by its grey level."""

    def __init__(self, salt: int = 0) -> None:
        self.salt = salt
        self.texts: list[str] = []

    def _row(self, *key: int) -> npt.NDArray[np.float32]:
        rng = np.random.default_rng((self.salt, *key))
        return rng.normal(size=DIM).astype(np.float32)

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        self.texts.extend(texts)
        return np.stack([self._row(1, *text.encode()) for text in texts])

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        return np.stack(
            [self._row(2, cast(int, im.getpixel((0, 0)))) for im in images]
        )

    def logit_scale(self) -> float:
        return 50.0


def _loaded(salt: int = 0) -> phase5_run.LoadedEncoder:
    return cast(
        phase5_run.LoadedEncoder,
        SimpleNamespace(
            towers=_Towers(salt), checkpoint_pin=f"pin{salt}", preprocess="p"
        ),
    )


def _control(name: str, items: int = 18, *, wordings: bool) -> run7c.ControlSet:
    counts = [2 + i % 9 for i in range(items)]
    phrases = [f"{name} thing {'ab'[i % 2]}" for i in range(items)]
    variants = run7c._swap_variants(phrases, counts, range(items))
    if not wordings:
        variants = {ctl.READOUT: variants[ctl.READOUT]}
    return run7c.ControlSet(
        name=name,
        identity=(name,),
        rows=items,
        images=lambda: (Image.new("L", (4, 4), i) for i in range(items)),
        variants=variants,
    )


def _all_controls() -> list[run7c.ControlSet]:
    return [
        _control(T2, wordings=False),
        _control(t4.T4_SET, wordings=False),
        _control(run7c.D_NAT, wordings=False),
        _control(run7c.PIXMO, wordings=True),
        _control(T1, wordings=True),
        _control(T3, wordings=True),
    ]


def _cache_in(root: pathlib.Path) -> Callable[[str], pathlib.Path]:
    return lambda name: root / f"{name}.npz"


def test_scores_hold_every_wording_and_no_item_of_the_sealed_set(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _loaded()

    scores = run7c.score_model(loaded, _all_controls(), _cache_in(tmp_path))

    assert not [name for name in scores.arrays if name.startswith(t4.T4_SET)]
    assert t4.T4_SET not in scores.split_x
    wordings = {ctl.READOUT, *ctl.UNSEEN_TEMPLATES, ctl.DIGITS}
    for name in (T1, T3, run7c.PIXMO):
        saved = {
            key.split(".", 1)[1]
            for key in scores.arrays
            if key.startswith(f"{name}.")
        }
        assert saved == {*wordings, "truth"}
    assert set(scores.blind) == {T2, t4.T4_SET}
    for value in scores.blind[t4.T4_SET].values():
        assert np.size(value) <= 2


def test_saved_cosines_equal_a_direct_calculation(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _loaded()
    control = _control(run7c.PIXMO, wordings=True)

    scores = run7c.score_model(loaded, [control], _cache_in(tmp_path))

    towers = _Towers()
    item, column = 7, 4
    text = "the photo shows six PixMo-Count thing b."
    image = towers.embed_images([Image.new("L", (4, 4), item)])[0]
    caption = towers.embed_texts([text])[0]
    expected = image @ caption / np.linalg.norm(image) / np.linalg.norm(caption)
    got = scores.arrays[f"{run7c.PIXMO}.{ctl.PRIMARY_TEMPLATE}"]
    assert got[item, column] == pytest.approx(expected, abs=1e-6)
    sent = cast(_Towers, loaded.towers).texts
    assert len(sent) == len(set(sent))


def test_split_towers_moves_only_the_named_tower(
    tmp_path: pathlib.Path,
) -> None:
    control = _control(T2, wordings=False)
    swap = control.variants[ctl.READOUT]
    base = run7c.embed_control_set(_loaded(0), control, tmp_path / "a.npz")
    adapted = run7c.embed_control_set(_loaded(1), control, tmp_path / "b.npz")

    mixed = run7c.split_towers(base, adapted)

    np.testing.assert_array_equal(
        mixed["vision_only"].similarity(swap),
        adapted.image_x @ base.text_x.T,
    )
    np.testing.assert_array_equal(
        mixed["text_only"].similarity(swap),
        base.image_x @ adapted.text_x.T,
    )
    other = dataclasses.replace(adapted, texts=adapted.texts[::-1])
    with pytest.raises(ValueError, match="different items"):
        run7c.split_towers(base, other)


def test_embeddings_survive_the_file_and_a_missing_base_is_named(
    tmp_path: pathlib.Path,
) -> None:
    control = _control(T2, wordings=False)
    x = run7c.embed_control_set(_loaded(), control, tmp_path / "x.npz")

    run7c._save_embeddings(tmp_path / "split.npz", x)
    read = run7c._load_embeddings(tmp_path / "split.npz")

    assert read.texts == x.texts
    np.testing.assert_array_equal(read.text_x, x.text_x)
    np.testing.assert_array_equal(read.image_x, x.image_x)
    with pytest.raises(FileNotFoundError, match=run7c.BASE):
        run7c._load_embeddings(tmp_path / "none.npz")


def test_overlap_reports_each_pool_and_ignores_far_images() -> None:
    images = {"a": 0b0, "b": 0b11111111, "c": (1 << 64) - 1}

    near = run7c.overlap_by_pool(
        images,
        {"one": [0b1, 0b111], "two": iter([0b11111110]), "three": []},
    )

    assert near == {"one": ["a"], "two": ["b"], "three": []}


def test_replay_check_allows_two_items_and_no_more() -> None:
    blind = {T2: {"seen_correct": 405}, t4.T4_SET: {"seen_correct": 118}}

    run7c.check_replay(blind, {T2: 407, t4.T4_SET: 118})
    with pytest.raises(ValueError, match="registered 408"):
        run7c.check_replay(blind, {T2: 408, t4.T4_SET: 118})


def test_models_map_to_their_adapters(tmp_path: pathlib.Path) -> None:
    assert run7c.adapter_path(run7c.BASE, tmp_path) is None
    arm = run7c.STD_LORA_ARMS[0]
    assert run7c.adapter_path(arm, tmp_path) == (
        tmp_path / arm / "selected_inference.pt"
    )
    with pytest.raises(ValueError, match="unknown Stage 7C model"):
        run7c.adapter_path("p7-abl-std-lora", tmp_path)


def _ranking(items: int = 90) -> dict[str, p5_b.ScoringSet]:
    counts = tuple(2 + i % 9 for i in range(items))
    return {
        name: p5_b.ScoringSet(
            name=name,
            category=("dog",) * items,
            count=counts,
            image=tuple(range(items)),
            image_ids=tuple(range(items)),
            image_sha256=("",) * items,
            read=lambda _: b"",
            plurals={"dog": "dogs"},
            quotas={"dog": items // 9},
        )
        for name in (T1, T3)
    }


def _arrays(
    skill: float, seed: int, items: int = 90
) -> dict[str, npt.NDArray[Any]]:
    """Cosines of a model that adds `skill` to the true caption."""
    rng = np.random.default_rng(seed)
    truth = np.array([2 + i % 9 for i in range(items)])

    def cosines() -> npt.NDArray[np.float64]:
        x = rng.normal(0.0, 0.02, size=(items, 9))
        x[np.arange(items), truth - 2] += skill
        return x

    out: dict[str, npt.NDArray[Any]] = {}
    wordings = tuple(ctl.template_grids([]))
    for name in (T1, T3, run7c.PIXMO):
        out |= {f"{name}.{wording}": cosines() for wording in wordings}
    for name in (T2, run7c.D_NAT):
        out[f"{name}.{ctl.READOUT}"] = cosines()
    for name in (T1, T2, T3, run7c.PIXMO, run7c.D_NAT):
        out[f"{name}.truth"] = truth
    out[f"{run7c.PIXMO}.image_sha256"] = np.array(
        [f"image{i}" for i in range(items)]
    )
    return out


def test_pixmo_images_near_training_data_leave_every_score() -> None:
    arrays = _arrays(1.0, seed=0)
    wrong = f"{run7c.PIXMO}.{ctl.PRIMARY_TEMPLATE}"
    arrays[wrong] = arrays[wrong].copy()
    arrays[wrong][0] = np.eye(9)[8]

    every = run7c.counting_controls(arrays, 50.0, frozenset())
    kept = run7c.counting_controls(arrays, 50.0, frozenset({"image0"}))

    assert every["pixmo_count"]["items"] == 90
    assert every["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE] == 89
    assert kept["pixmo_count"]["items"] == 89
    assert set(kept["pixmo_count"]["correct"].values()) == {89}
    assert kept["t2"]["correct"] == every["t2"]["correct"] == 90


def test_offsets_come_from_dev_and_are_scored_on_t2() -> None:
    arrays = _arrays(0.05, seed=1)
    for name in (T2, run7c.D_NAT):
        arrays[f"{name}.{ctl.READOUT}"][:, 3] += 0.2

    table = run7c.counting_controls(arrays, 50.0, frozenset())["t2"]

    assert table["correct"] < 30
    assert table["with_offsets"] > 60
    assert table["offsets"][3] < min(table["offsets"][:3])


def test_ranking_controls_pair_every_model_with_the_base() -> None:
    scores = {run7c.BASE: _arrays(0.0, 0), run7c.CASP_R1: _arrays(0.05, 1)}
    scales = {run7c.BASE: 50.0, run7c.CASP_R1: 50.0}

    table = run7c.ranking_controls(scores, scales, _ranking(), replicates=50)

    assert table[run7c.BASE][T1]["gain_over_base"] == {}
    gains = table[run7c.CASP_R1][T3]["gain_over_base"]
    assert set(gains) == set(ctl.template_grids([]))
    assert all(gain["low"] > 0 for gain in gains.values())
    assert table[run7c.CASP_R1][T1]["exact_acc"] > 0.8
    assert table[run7c.CASP_R1][T1]["count_aware_mrr"] is not None
    scores[run7c.CASP_R1][f"{T1}.truth"] = np.arange(90)
    with pytest.raises(ValueError, match="items differ"):
        run7c.ranking_controls(scores, scales, _ranking(), replicates=5)


def _blind(seen: int, blind: int) -> dict[str, dict[str, int]]:
    record = {"seen_correct": seen, "mean_image_correct": blind}
    return {T2: record, t4.T4_SET: record}


def _write_model(
    out_dir: pathlib.Path, name: str, skill: float, seed: int, blind: int
) -> None:
    run7c._write_arrays(
        out_dir / "scores" / f"{name}.npz", _arrays(skill, seed)
    )
    run7c._write_json(
        out_dir / "controls" / f"{name}.json",
        {
            "adapter": None,
            "logit_scale": 50.0,
            "image_blind": _blind(150 if skill else 118, blind),
        },
    )


def _write_evaluation(
    casp_dir: pathlib.Path, name: str, correct: int, in50k: float | None
) -> None:
    run7c._write_json(
        casp_dir / name / "eval_merged.json",
        {
            "scores": {
                "t2": {"correct": correct},
                "imagenet_10k": {"top1": 85.2},
                "imagenet_50k": None if in50k is None else {"top1": in50k},
                "flickr_1k": {"r1": 85.0},
            }
        },
    )


@pytest.fixture
def stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    monkeypatch.setattr(run7c, "ranking_sets", lambda *_: _ranking())
    out_dir, casp_dir = tmp_path / "stage", tmp_path / "casp"
    run7c._write_json(
        out_dir / run7c.OVERLAP_FILE, {"removed_image_sha256": ["image0"]}
    )
    _write_model(out_dir, run7c.BASE, 0.0, 0, blind=50)
    return SimpleNamespace(
        out_dir=out_dir,
        casp_dir=casp_dir,
        run=lambda: run7c.run_summary(
            out_dir=out_dir, casp_dir=casp_dir, replicates=40
        ),
    )


def test_summary_leaves_a_rule_empty_until_its_runs_exist(
    stage: SimpleNamespace,
) -> None:
    for seed, arm in enumerate(run7c.STD_LORA_ARMS[:2], start=1):
        _write_model(stage.out_dir, arm, 0.05, seed, blind=52)
        _write_evaluation(stage.casp_dir, arm, 430, 84.9)

    decisions = stage.run()

    for rule in (
        "primary_gain",
        "recipes",
        "calibration",
        "outside_set",
        "t4_headline_std_lora",
        "wordings_std_lora",
    ):
        assert decisions[rule] is None
    assert set(decisions["t4_headline"]) == set(run7c.STD_LORA_ARMS[:2])


def test_summary_applies_every_rule_when_the_runs_are_complete(
    stage: SimpleNamespace,
) -> None:
    arms = (*run7c.STD_LORA_ARMS, *run7c.SINGLE_NEGATIVE_ARMS)
    for seed, arm in enumerate(arms, start=1):
        std_lora = arm in run7c.STD_LORA_ARMS
        blind = 90 if arm == run7c.STD_LORA_ARMS[2] else 52
        _write_model(stage.out_dir, arm, 0.05, seed, blind=blind)
        _write_evaluation(
            stage.casp_dir,
            arm,
            (430 if std_lora else 412) + seed % 3,
            84.9 if seed == 1 else None,
        )

    decisions = stage.run()

    assert decisions["post_hoc"] is True
    assert decisions["primary_gain"]["verdict"] == "gain_within_caps"
    assert decisions["primary_gain"]["mean_gain_items"] == pytest.approx(24.0)
    assert set(decisions["recipes"]) == {
        "std_lora_minus_casp",
        "std_lora_minus_single_negative",
    }
    single = decisions["recipes"]["std_lora_minus_single_negative"]
    assert single["mean_difference_items"] == pytest.approx(18.0)
    assert single["verdict"] == "first_better"
    assert single["p_holm"] == pytest.approx(2 * single["p_welch"])
    assert decisions["outside_set"]["verdict"] == "transfers"
    headline = decisions["t4_headline"]
    assert headline[arms[0]]["verdict"] == "t4_stays"
    assert headline[arms[2]]["verdict"] == "t4_leaves_abstract"
    assert decisions["t4_headline_std_lora"] == "t4_leaves_abstract"
    assert decisions["wordings_std_lora"] == {T1: "robust", T3: "robust"}
    saved = json.loads(
        (stage.out_dir / run7c.DECISION_FILE).read_text(encoding="utf-8")
    )
    assert saved == decisions
    controls = json.loads(
        (stage.out_dir / run7c.CONTROLS_FILE).read_text(encoding="utf-8")
    )
    assert controls["models"][arms[0]]["pixmo_count"]["items"] == 89


def test_an_undefined_interval_never_passes_a_wording() -> None:
    interval = run7c._interval({"low": None, "high": None})

    verdict = rules.decide_templates({"x": interval})["verdict"]

    assert verdict == "template_dependent"


def test_summary_needs_the_base(stage: SimpleNamespace) -> None:
    (stage.out_dir / "controls" / f"{run7c.BASE}.json").unlink()

    with pytest.raises(FileNotFoundError, match=run7c.BASE):
        stage.run()


def test_base_dev_writes_the_record_without_teacher_embeddings(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics: Mapping[str, float] = {"d_nat_correct": 130, "d_ret_r1": 73.4}
    monkeypatch.setattr(
        p6_train, "load_phase6_base", lambda *_, **__: (_loaded(), 64)
    )
    monkeypatch.setattr(p6_train, "load_d_ret", lambda _: ((), {}))
    monkeypatch.setattr(p6_train, "_load_natural_items", lambda *_: ())
    monkeypatch.setattr(p6_train, "_load_clean_d_b", lambda **_: None)
    monkeypatch.setattr(
        p6_train,
        "evaluate_dev_suite",
        lambda *_, **__: SimpleNamespace(as_dict=lambda: dict(metrics)),
    )

    run7c.run_base_dev(data_dir=tmp_path, cache_dir=tmp_path, device="cpu")

    teacher = tmp_path / "teacher" / run7c.BASE
    assert [path.name for path in teacher.iterdir()] == ["base_dev.json"]
    record = json.loads((teacher / "base_dev.json").read_text("utf-8"))
    assert record["dev_suite"]["d_ret_r1"] == 73.4
    monkeypatch.setattr(p6_train, "load_phase6_base", None)
    again = run7c.run_base_dev(data_dir=tmp_path, cache_dir=tmp_path)
    assert again == record


def test_pixmo_images_out_of_item_order_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = [
        SimpleNamespace(image_sha256=name, noun_phrase="dogs", count=2)
        for name in ("a", "b", "a")
    ]
    monkeypatch.setattr(
        run7c, "pixmo_images", lambda *_: iter([("b", b""), ("a", b"")])
    )

    control = run7c._pixmo_control({}, cast(Any, items))

    assert control.rows == 2
    assert control.variants[ctl.READOUT].image_row.tolist() == [0, 1, 0]
    with pytest.raises(p4.IntegrityError, match="item order"):
        list(control.images())
