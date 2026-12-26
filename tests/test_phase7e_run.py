"""Tests for the Phase 7 Stage 7E runner, controls, gate, and summary."""

from __future__ import annotations

import io
import pathlib
from typing import Any
from typing import cast

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import models
from clipfam import phase5_replay
from clipfam import phase5_run
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_data as data6
from clipfam import phase6_t4 as t4
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_run as run7
from clipfam import phase7c_run as run7c
from clipfam import phase7e_lora as lora7e
from clipfam import phase7e_run as run7e
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7e_decision as rules_e
from tests.test_phase7e_lora import _TinyNativeClip


def _jpeg_bytes(color: tuple[int, int, int] = (120, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_build_stage7e_batch_supports_replay_and_norep() -> None:
    img_bytes = _jpeg_bytes()
    cell = p6_train.GroundedCell(
        image_id=10,
        category="dog",
        count=3,
        centers=((0.2, 0.2), (0.5, 0.5), (0.8, 0.8)),
    )
    nat = data6.NaturalItem(
        key="n1",
        image_sha256="abc",
        dhash=0,
        count=5,
        caption="five dogs",
        candidates=tuple(f"{n} dogs" for n in range(2, 11)),
        source="coco",
        image_bytes=img_bytes,
    )
    slots = (
        data6.SampledSlot("coco_grounded", 3, "g:0"),
        data6.SampledSlot("natural", 5, "n1"),
    )
    replay = [phase5_replay.Sample("r0", img_bytes, "a dog in grass")]

    def prep(_img: Image.Image) -> torch.Tensor:
        return torch.zeros(3, 4, 4)

    def tok(texts: list[str]) -> torch.Tensor:
        return torch.ones(len(texts), 6, dtype=torch.long)

    with_rep = run7e.build_stage7e_batch(
        slots=slots,
        grounded_by_key={"g:0": cell},
        natural_by_key={"n1": nat},
        read_coco=lambda _id: img_bytes,
        replay_samples=replay,
        preprocess=prep,
        tokenize=tok,
        rng=np.random.default_rng(0),
    )
    assert with_rep.count_images.shape == (2, 3, 4, 4)
    assert with_rep.count_tokens.shape == (2, 9, 6)
    assert with_rep.count_target.tolist() == [1, 3]
    assert with_rep.replay_images.shape == (1, 3, 4, 4)
    assert with_rep.replay_tokens.shape == (1, 6)

    no_rep = run7e.build_stage7e_batch(
        slots=slots,
        grounded_by_key={"g:0": cell},
        natural_by_key={"n1": nat},
        read_coco=lambda _id: img_bytes,
        replay_samples=[],
        preprocess=prep,
        tokenize=tok,
        rng=np.random.default_rng(0),
    )
    assert no_rep.replay_images.shape[0] == 0
    assert no_rep.replay_tokens.shape[0] == 0


def test_error_metrics_and_cv_offsets_recover_shifted_priors() -> None:
    rng = np.random.default_rng(42)
    truth = np.repeat(np.arange(2, 11, dtype=np.int64), 20)
    cos = rng.normal(0.0, 0.01, size=(truth.size, 9))
    for i, c in enumerate(truth):
        cos[i, c - 2] += 0.08
    # Add a huge column bias to count=2 so raw argmax fails badly, while CV
    # offsets undo it cleanly.
    cos[:, 0] += 0.20

    raw = run7e.error_metrics(cos, truth)
    assert raw["items"] == 180
    assert raw["correct"] < 60
    assert raw["mae"] > 1.0
    assert sum(raw["bin_items"].values()) == 180

    cv_ok = run7e.cv_offset_correct(cos, truth, logit_scale=50.0, folds=5)
    assert cv_ok >= 170


def test_counting_controls_7e_reads_step200_step400_and_splits() -> None:
    rng = np.random.default_rng(7)
    n_t2 = 90
    n_px = 99
    truth_t2 = np.tile(np.arange(2, 11, dtype=np.int64), n_t2 // 9)
    truth_px = np.tile(np.arange(2, 11, dtype=np.int64), n_px // 9)
    truth_dev = np.tile(np.arange(2, 11, dtype=np.int64), 10)

    def _perfect(y: np.ndarray, boost: float = 0.2) -> np.ndarray:
        arr = rng.normal(0.0, 0.01, size=(y.size, 9))
        arr[np.arange(y.size), y - 2] += boost
        return arr

    arrays: dict[str, np.ndarray] = {
        f"{phase5_run.T2_SET}.{ctl.READOUT}": _perfect(truth_t2),
        f"{phase5_run.T2_SET}.truth": truth_t2,
        f"{phase5_run.T2_SET}.vision_only": _perfect(truth_t2),
        f"{phase5_run.T2_SET}.text_only": _perfect(truth_t2, boost=0.0),
        f"{phase5_run.T2_SET}.step200": _perfect(truth_t2, boost=0.1),
        f"{phase5_run.T2_SET}.step400": _perfect(truth_t2, boost=0.2),
        f"{run7c.D_NAT}.{ctl.READOUT}": _perfect(truth_dev),
        f"{run7c.D_NAT}.truth": truth_dev,
        f"{run7c.PIXMO}.truth": truth_px,
        f"{run7c.PIXMO}.image_sha256": np.array(
            [f"sha_{i}" for i in range(n_px)], dtype=np.str_
        ),
        f"{run7c.PIXMO}.vision_only": _perfect(truth_px),
        f"{run7c.PIXMO}.text_only": _perfect(truth_px, boost=0.0),
        f"{run7c.PIXMO}.step200": _perfect(truth_px, boost=0.1),
        f"{run7c.PIXMO}.step400": _perfect(truth_px, boost=0.2),
    }
    for wording in ctl.template_grids([]):
        arrays[f"{run7c.PIXMO}.{wording}"] = _perfect(truth_px)

    out = run7e.counting_controls_7e(
        arrays,
        logit_scale=30.0,
        removed=frozenset({"sha_0", "sha_1", "sha_2"}),
        cv_folds=5,
    )
    assert out["t2"]["items"] == n_t2
    assert out["t2"]["correct"] == n_t2
    assert out["t2"]["mae"] == 0.0
    assert out["t2"]["within_1"] == 1.0
    assert out["t2"]["step200"] <= n_t2
    assert out["t2"]["step400"] == n_t2
    assert "vision_only" in out["t2"]
    assert "text_only" in out["t2"]
    assert out["pixmo_count"]["items"] == n_px - 3
    assert out["pixmo_count"]["primary_metrics"]["correct"] == n_px - 3
    assert out["pixmo_count"]["step400"] == n_px - 3


def test_load_merged_stage7e_encoder_reloads_transformer_text_lora(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(9)
    base_model = _TinyNativeClip(width=8, n_vis=2, n_txt=2)
    base_copy = _TinyNativeClip(width=8, n_vis=2, n_txt=2)
    base_copy.load_state_dict(base_model.state_dict())

    handle = lora7e.apply_native_clip_lora(
        base_model, rank=2, alpha=4.0, adapt_text=True, seed=0
    )
    with torch.no_grad():
        for mod in base_model.modules():
            if hasattr(mod, "lora_b"):
                cast(torch.Tensor, mod.lora_b).fill_(0.05)
    state = lora7e.native_clip_state_dict(base_model, handle)
    inf_path = tmp_path / "selected_inference.pt"
    torch.save(
        {
            "base_name": rules_e.L14_OPENAI,
            "run_name": "p7e-l14-core-seed1",
            "checkpoint_step": 400,
            "alpha_vis": 0.9,
            "alpha_text": 0.75,
            "lora": state["lora"],
            "meta": state["meta"],
        },
        inf_path,
    )

    def _fake_load_base(
        base_name: str, *, device: str, batch_size: int
    ) -> tuple[phase5_run.LoadedEncoder, int]:
        del device, batch_size
        mh = models.ModelHandle(
            model=cast(models.ClipTower, base_copy),
            preprocess=lambda _im: torch.zeros(3, 2, 2),
            tokenizer=cast(
                models.ClipTokenizer,
                lambda ts: torch.zeros(len(ts), 4, dtype=torch.long),
            ),
            logit_scale=12.0,
            device="cpu",
        )
        return (
            phase5_run.LoadedEncoder(
                towers=cast(Any, mh),
                token_counts=lambda ts: [4] * len(ts),
                checkpoint_pin=f"{base_name}:pin",
                preprocess="prep",
                params=(10, 10, 20),
                handle=mh,
            ),
            77,
        )

    monkeypatch.setattr(run7e, "load_stage7e_base", _fake_load_base)
    loaded, meta, ctx = run7e.load_merged_stage7e_encoder(
        inf_path, device="cpu", batch_size=8
    )
    assert ctx == 77
    assert meta["adapt_text"] is True
    assert meta["removed_parametrizations"] == 16
    assert meta["merged_param_count"] == meta["base_param_count"]
    assert "merged:av0.9:at0.75" in loaded.checkpoint_pin


def _write_fake_model_artifacts(
    out_dir: pathlib.Path,
    stage7c_dir: pathlib.Path,
    *,
    model: str,
    base_name: str,
    t2_ok: int,
    px_ok: int,
    in10k: float,
    flickr: float,
    in50k: float | None,
) -> None:
    t2_truth = np.tile(np.arange(2, 11, dtype=np.int64), 55)[: rules_e.T2_ITEMS]
    px_truth = np.tile(np.arange(2, 11, dtype=np.int64), 107)[
        : rules_e.PIXMO_ITEMS
    ]
    dev_truth = np.tile(np.arange(2, 11, dtype=np.int64), 12)

    def _scores_with(y: np.ndarray, n_ok: int) -> np.ndarray:
        arr = np.zeros((y.size, 9), dtype=np.float64)
        for i, c in enumerate(y):
            if i < n_ok:
                arr[i, c - 2] = 1.0
            else:
                arr[i, (c - 1) % 9] = 1.0
        return arr

    arrays: dict[str, np.ndarray] = {
        f"{phase5_run.T2_SET}.{ctl.READOUT}": _scores_with(t2_truth, t2_ok),
        f"{phase5_run.T2_SET}.truth": t2_truth,
        f"{run7c.D_NAT}.{ctl.READOUT}": _scores_with(dev_truth, dev_truth.size),
        f"{run7c.D_NAT}.truth": dev_truth,
        f"{run7c.PIXMO}.truth": px_truth,
        f"{run7c.PIXMO}.image_sha256": np.array(
            [f"px_{i}" for i in range(rules_e.PIXMO_ITEMS)], dtype=np.str_
        ),
    }
    for wording in ctl.template_grids([]):
        arrays[f"{run7c.PIXMO}.{wording}"] = _scores_with(px_truth, px_ok)

    run7c._write_arrays(out_dir / "scores" / f"{model}.npz", arrays)
    run7c._write_json(
        out_dir / "controls" / f"{model}.json",
        {
            "post_hoc": True,
            "model": model,
            "base_name": base_name,
            "adapter": None if model == base_name else {"run_name": model},
            "logit_scale": 10.0,
            "image_blind": {
                t4.T4_SET: {"seen_correct": 120, "mean_image_correct": 50},
                phase5_run.T2_SET: {
                    "seen_correct": t2_ok,
                    "mean_image_correct": 50,
                },
            },
        },
    )
    score_block: dict[str, Any] = {
        "t2": {"correct": t2_ok, "items": rules_e.T2_ITEMS},
        "t4": {"correct": 120, "items": 450},
        "imagenet_10k": {"top1": in10k},
        "flickr_1k": {"r1": flickr},
        "imagenet_50k": {"top1": in50k} if in50k is not None else None,
    }
    if model == base_name:
        run7c._write_json(
            out_dir / "base" / f"{base_name}.json",
            {"base_name": base_name, "scores": score_block},
        )
    else:
        run7c._write_json(
            out_dir / "arms" / model / "eval_merged.json",
            {"arm": {"run_name": model}, "scores": score_block},
        )
    if not (stage7c_dir / run7c.OVERLAP_FILE).is_file():
        run7c._write_json(
            stage7c_dir / run7c.OVERLAP_FILE,
            {"removed_image_sha256": []},
        )


def test_run_gate_writes_go_and_stop_advices(tmp_path: pathlib.Path) -> None:
    out_dir = tmp_path / "p7e"
    s7c_dir = tmp_path / "p7c"
    _write_fake_model_artifacts(
        out_dir,
        s7c_dir,
        model=rules_e.L14_OPENAI,
        base_name=rules_e.L14_OPENAI,
        t2_ok=155,
        px_ok=220,
        in10k=75.8,
        flickr=65.0,
        in50k=75.54,
    )
    _write_fake_model_artifacts(
        out_dir,
        s7c_dir,
        model="p7e-l14-core-seed1",
        base_name=rules_e.L14_OPENAI,
        t2_ok=275,
        px_ok=440,
        in10k=75.3,
        flickr=64.2,
        in50k=75.1,
    )
    gate = run7e.run_gate(out_dir=out_dir, stage7c_dir=s7c_dir)
    assert gate["advice"] == "go"
    assert gate["rules_commit"] == run7e.RULES_COMMIT
    assert (out_dir / run7e.GATE_FILE).is_file()

    # Overwrite seed 1 with T2 == 201 -> must stop.
    _write_fake_model_artifacts(
        out_dir,
        s7c_dir,
        model="p7e-l14-core-seed1",
        base_name=rules_e.L14_OPENAI,
        t2_ok=201,
        px_ok=300,
        in10k=75.3,
        flickr=64.2,
        in50k=75.1,
    )
    stopped = run7e.run_gate(out_dir=out_dir, stage7c_dir=s7c_dir)
    assert stopped["advice"] == "stop"
    assert stopped["check"]["reasons"] == ["t2_not_above_threshold"]


def test_strip_t4_predictions_never_leaks_per_item_t4_array() -> None:
    raw = {
        "t2": {"correct": 250, "predictions": [2, 3]},
        "t4": {"correct": 140, "items": 450, "predictions": [4, 5]},
    }
    cleaned = run7e._strip_t4_predictions(raw)
    assert "predictions" not in cleaned["t4"]
    assert cleaned["t4"]["correct"] == 140
    assert cleaned["t2"]["predictions"] == [2, 3]


def test_run_train_arm_enforces_passing_seed1_gate_for_follow_on_arms(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(RuntimeError, match="requires"):
        run7e.run_train_arm("p7e-l14-core-seed2", out_dir=tmp_path)

    run7c._write_json(
        tmp_path / run7e.GATE_FILE,
        {"advice": "stop", "check": {"go_on": False}},
    )
    with pytest.raises(RuntimeError, match="did not pass"):
        run7e.run_train_arm("p7e-l14-core-seed2", out_dir=tmp_path)


def test_run_eval_arm_reuses_cache_for_non_50k_arm(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm_name = "p7e-l14-core-seed2"
    arm_dir = tmp_path / "arms" / arm_name
    arm_dir.mkdir(parents=True)
    inf_path = arm_dir / "selected_inference.pt"
    inf_path.write_bytes(b"fake-checkpoint-bytes")
    inf_sha = run7._file_sha256(inf_path)

    run7c._write_json(
        tmp_path / "base" / f"{rules_e.L14_OPENAI}.json",
        {
            "base_name": rules_e.L14_OPENAI,
            "scores": {
                "imagenet_10k": {"top1": 75.8},
                "imagenet_50k": {"top1": 75.54},
                "flickr_1k": {"r1": 65.0},
            },
        },
    )

    calls = {"load": 0}

    def _fake_load(*_a: Any, **_kw: Any) -> tuple[Any, dict[str, Any], int]:
        calls["load"] += 1
        return object(), {"inf_ckpt_sha256": inf_sha}, 77

    def _fake_score(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {
            "t2": {"correct": 270, "items": rules_e.T2_ITEMS},
            "t4": {
                "correct": 120,
                "items": 450,
                "predictions": [2] * 450,
            },
            "t1_stats": {"rho_wc": 0.4},
            "paired_tests": {},
            "imagenet_10k": {"top1": 75.4},
            "imagenet_50k": None,
            "flickr_1k": {"r1": 64.5},
        }

    monkeypatch.setattr(run7e, "load_merged_stage7e_encoder", _fake_load)
    monkeypatch.setattr(run7, "_score_endpoints_fast", _fake_score)

    first = run7e.run_eval_arm(
        arm_name, out_dir=tmp_path, p5_step_a_dir=tmp_path / "no-p5a"
    )
    second = run7e.run_eval_arm(
        arm_name, out_dir=tmp_path, p5_step_a_dir=tmp_path / "no-p5a"
    )
    assert calls["load"] == 1
    assert first["retention_guards"] is None
    assert first["retention_guards_10k"]["passes_10k_and_flickr"] is True
    assert "predictions" not in first["scores"]["t4"]
    assert second == first


def test_run_summary_end_to_end_writes_controls_and_decision(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "p7e"
    s7c_dir = tmp_path / "p7c"
    t1_truth = np.tile(np.arange(2, 11, dtype=np.int64), 3)
    t1_img = tuple(f"im_{i}" for i in range(t1_truth.size))
    t1_cat = ("dog",) * t1_truth.size
    fake_scoring = p5_b.ScoringSet(
        name=phase5_run.T1_SET,
        image_ids=t1_img,
        image_sha256=t1_img,
        category=t1_cat,
        count=tuple(int(c) for c in t1_truth),
        image=t1_img,
        quotas={"dog": 3},
        plurals={"dog": "dogs"},
        read=lambda _id: b"",
    )
    monkeypatch.setattr(
        run7c,
        "ranking_sets",
        lambda _m, _d: {phase5_run.T1_SET: fake_scoring},
    )

    def _add_t1(model: str, boost: float) -> None:
        path = out_dir / "scores" / f"{model}.npz"
        arrs = run7c._read_arrays(path)
        rng = np.random.default_rng(abs(hash(model)) % (2**31))
        for wording in ctl.template_grids([]):
            grid = rng.normal(0.0, 0.01, size=(t1_truth.size, 9))
            grid[np.arange(t1_truth.size), t1_truth - 2] += boost
            arrs[f"{phase5_run.T1_SET}.{wording}"] = grid
        arrs[f"{phase5_run.T1_SET}.truth"] = t1_truth
        run7c._write_arrays(path, arrs)

    _write_fake_model_artifacts(
        out_dir,
        s7c_dir,
        model=rules_e.L14_OPENAI,
        base_name=rules_e.L14_OPENAI,
        t2_ok=155,
        px_ok=220,
        in10k=75.8,
        flickr=65.0,
        in50k=75.54,
    )
    _add_t1(rules_e.L14_OPENAI, boost=0.01)

    _write_fake_model_artifacts(
        out_dir,
        s7c_dir,
        model=rules_e.DFN_L14,
        base_name=rules_e.DFN_L14,
        t2_ok=309,
        px_ok=350,
        in10k=81.4,
        flickr=75.0,
        in50k=81.41,
    )
    _add_t1(rules_e.DFN_L14, boost=0.01)

    for s, t2_ok in ((1, 274), (2, 276), (3, 278)):
        m = f"p7e-l14-core-seed{s}"
        _write_fake_model_artifacts(
            out_dir,
            s7c_dir,
            model=m,
            base_name=rules_e.L14_OPENAI,
            t2_ok=t2_ok,
            px_ok=440 + s,
            in10k=75.5,
            flickr=64.5,
            in50k=75.2 if s == 1 else None,
        )
        _add_t1(m, boost=0.25)

    for s, t2_ok in ((1, 240), (2, 242), (3, 244)):
        m = f"p7e-l14-nat-seed{s}"
        _write_fake_model_artifacts(
            out_dir,
            s7c_dir,
            model=m,
            base_name=rules_e.L14_OPENAI,
            t2_ok=t2_ok,
            px_ok=380 + s,
            in10k=75.4,
            flickr=64.4,
            in50k=None,
        )
        _add_t1(m, boost=0.20)

    for s, t2_ok in ((1, 273), (2, 275), (3, 277)):
        m = f"p7e-l14-norep-seed{s}"
        _write_fake_model_artifacts(
            out_dir,
            s7c_dir,
            model=m,
            base_name=rules_e.L14_OPENAI,
            t2_ok=t2_ok,
            px_ok=438 + s,
            in10k=73.0,
            flickr=60.0,
            in50k=72.9 if s == 1 else None,
        )
        _add_t1(m, boost=0.22)

    for s, t2_ok in ((1, 360), (2, 364), (3, 362)):
        m = f"p7e-dfn-core-seed{s}"
        _write_fake_model_artifacts(
            out_dir,
            s7c_dir,
            model=m,
            base_name=rules_e.DFN_L14,
            t2_ok=t2_ok,
            px_ok=510 + s,
            in10k=81.1,
            flickr=74.4,
            in50k=81.0 if s == 1 else None,
        )
        _add_t1(m, boost=0.25)

    decision = run7e.run_summary(
        out_dir=out_dir,
        stage7c_dir=s7c_dir,
        replicates=20,
        workers=1,
        cv_folds=2,
    )
    assert (out_dir / run7e.CONTROLS_FILE).is_file()
    assert (out_dir / run7e.DECISION_FILE).is_file()
    assert decision["rules_commit"] == run7e.RULES_COMMIT
    assert decision["seed1_gate"]["advice"] == "go"
    assert decision["l14_openai"]["transfer_gain"]["verdict"] == (
        "gain_within_caps"
    )
    assert decision["l14_openai"]["calibration_dev_offsets"]["verdict"] == (
        "gain_exceeds_calibration"
    )
    assert decision["l14_openai"]["calibration_cv_offsets"]["verdict"] == (
        "gain_exceeds_calibration"
    )
    assert decision["l14_openai_balance"]["verdict"] == (
        "balance_helps_beyond_prior"
    )
    assert decision["l14_openai_replay"]["verdict"] == (
        "replay_protects_retention"
    )
    assert decision["dfn_l14"]["transfer_gain"]["verdict"] == (
        "gain_within_caps"
    )
    assert decision["dfn_l14"]["calibration_dev_offsets"]["verdict"] == (
        "gain_exceeds_calibration"
    )
    assert decision["dfn_l14"]["calibration_cv_offsets"]["verdict"] == (
        "gain_exceeds_calibration"
    )
