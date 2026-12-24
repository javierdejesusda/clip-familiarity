"""Tests for Phase 7 CLI runner and sealed-T4 isolation guarantees."""

from collections.abc import Sequence
import dataclasses
import inspect
import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from clipfam import phase4_registry as p4
from clipfam import phase5_replay
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_casp as casp7
from clipfam import phase7_run as run7


def test_diag_overlap_reads_only_dhash_cache_never_t4_manifest(
    tmp_path: pathlib.Path,
) -> None:
    dhash_t4 = tmp_path / "dhash-t4.json"
    dhash_t4.write_text(
        json.dumps(
            {
                "pins": {"manifest_sha256": "deadbeef"},
                "hashes": {
                    "s1": "0000000000000000",
                    "s2": "ffffffffffffffff",
                },
            }
        ),
        encoding="utf-8",
    )
    ref_inv = tmp_path / "reference_inventory.json"
    ref_inv.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "benchmark": "tallyqa-simple",
                        "dhash": "0000000000000001",
                        "sha256": "abc",
                    },
                    {
                        "benchmark": "countbench",
                        "dhash": "5555555555555555",
                        "sha256": "def",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "out" / "t4-phase3-overlap.json"

    report = run7.run_diag_overlap(
        dhash_t4_path=dhash_t4,
        reference_inventory_path=ref_inv,
        out_path=out_path,
    )

    assert out_path.is_file()
    assert report["t4_count"] == 2
    assert report["by_benchmark"]["tallyqa-simple"]["near_le_max"] == 1
    assert report["by_benchmark"]["tallyqa-simple"]["exact_d0"] == 0
    assert report["by_benchmark"]["countbench"]["near_le_max"] == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["by_benchmark"]["tallyqa-simple"]["near_le_max"] == 1


def test_phase5a_t4_backfill_targets_exclude_phase6a_anchor() -> None:
    targets = run7.phase5a_t4_backfill_targets()

    assert len(targets) == 25
    assert "siglip2-so400m-384" not in targets
    assert "siglip2-b16-webli" in targets
    assert "PE-Core-G14-448" in targets
    assert "vismin-l14" in targets


def test_summarize_phase7a_audit_ranks_models_and_compares_to_casp() -> None:
    records = [
        {
            "encoder": "tipsv2-g14",
            "corpus": "WebLI",
            "license_id": "apache-2.0",
            "parity_passed": True,
            "t2": {"correct": 390, "items": 491, "top1": 390 / 491},
            "t4": {"correct": 120, "items": 450, "top1": 120 / 450},
            "t1": {"s": {"weighted": 0.31}},
            "t3": {"s": {"weighted": 0.21}},
            "flickr_1k": {"r1": 85.0},
            "parity": {"measured_top1": 80.5},
        },
        {
            "encoder": "mobileclip2-s4",
            "corpus": "DataCompDR-2B",
            "license_id": "apple-amlr",
            "parity_passed": True,
            "t2": {"correct": 350, "items": 491, "top1": 350 / 491},
            "t4": {"correct": 100, "items": 450, "top1": 100 / 450},
            "t1": {"s": {"weighted": 0.25}},
            "t3": {"s": {"weighted": 0.15}},
            "flickr_1k": {"r1": 79.0},
            "parity": {"measured_top1": 81.8},
        },
    ]

    summary = run7.summarize_phase7a_records(
        records, frozen_leader_t2=407, casp_t2=438, casp_t4=152
    )

    assert summary["best_phase7a_t2"]["encoder"] == "tipsv2-g14"
    assert not summary["any_beats_frozen_siglip2_gopt_t2"]
    assert not summary["any_beats_casp_t2"]
    assert not summary["any_beats_casp_t4"]
    assert [row["encoder"] for row in summary["rows"]] == [
        "tipsv2-g14",
        "mobileclip2-s4",
    ]


def test_cli_parser_accepts_all_phase7_stages() -> None:
    parser = run7.build_parser()
    args = parser.parse_args(
        [
            "--stage",
            "train-arm",
            "--arm",
            "p7-abl-no-spatial",
            "--device",
            "cpu",
        ]
    )
    assert args.stage == "train-arm"
    assert args.arm == "p7-abl-no-spatial"
    assert args.device == "cpu"


def test_should_run_full_in50k_triggers_at_frozen_leader_thresholds() -> None:
    assert not run7.should_run_full_in50k(406, 128)
    assert run7.should_run_full_in50k(407, 100)
    assert run7.should_run_full_in50k(350, 129)
    assert run7.should_run_full_in50k(410, 135)


def test_axis_manifest_filters_unavailable_and_missing_pixmo_boundary(
    tmp_path: pathlib.Path,
) -> None:
    from clipfam import phase4_pipeline as pipe
    from clipfam import phase5_run

    unavailable_id = phase5_run.T3_UNAVAILABLE_IMAGES[0]
    pixmo_dir = tmp_path / "pixmo"
    pixmo_dir.mkdir(parents=True)
    (pixmo_dir / "rank_ok").write_bytes(b"img")
    manifest = pipe.Manifest(
        set_name="pixmo-points",
        status="available",
        quotas={"cat": 2},
        items=(
            {"image_id": unavailable_id, "ranking": True, "boundary": False},
            {"image_id": "rank_ok", "ranking": True, "boundary": True},
            {"image_id": "bound_missing", "ranking": False, "boundary": True},
        ),
        sha256="c" * 64,
    )

    filtered = run7._axis_manifest_for_set(
        "pixmo-points", manifest, phase4_data_dir=tmp_path
    )

    assert [it["image_id"] for it in filtered.items] == ["rank_ok"]


def test_image_byte_hashes_returns_real_sha256_digests() -> None:
    import hashlib

    blobs = {10: b"img-bytes-a", 20: b"img-bytes-b"}
    hashes = run7.image_byte_hashes([10, 20], lambda i: blobs[i])

    assert hashes == [
        hashlib.sha256(b"img-bytes-a").hexdigest(),
        hashlib.sha256(b"img-bytes-b").hexdigest(),
    ]


def test_eval_arm_cache_valid_checks_digest_in50k_and_stats() -> None:
    cached = {
        "meta": {"inf_ckpt_sha256": "abc123"},
        "scores": {
            "imagenet_50k": None,
            "t1_stats": {"rho_wc": {"value": 0.4}},
        },
        "retention_guards": None,
    }
    assert run7.eval_arm_cache_valid(
        cached, inf_sha256="abc123", require_in50k=False
    )
    assert not run7.eval_arm_cache_valid(
        cached, inf_sha256="different", require_in50k=False
    )
    assert not run7.eval_arm_cache_valid(
        cached, inf_sha256="abc123", require_in50k=True
    )
    assert not run7.eval_arm_cache_valid(
        {"meta": {"inf_ckpt_sha256": "abc123"}, "scores": {}},
        inf_sha256="abc123",
        require_in50k=False,
    )


def test_eval_arm_cache_valid_requires_retention_guards_with_in50k() -> None:
    base_cached = {
        "meta": {"inf_ckpt_sha256": "abc123"},
        "scores": {
            "imagenet_50k": {"top1": 84.5},
            "t1_stats": {"rho_wc": {"value": 0.4}},
        },
    }
    full_guards = run7.compute_retention_guard_verdicts(
        base_in50k_top1=84.50,
        base_flickr_r1=84.08,
        arm_in50k_top1=84.45,
        arm_flickr_r1=84.02,
    )
    partial_guards = {k: v for k, v in full_guards.items() if k != "in50k_drop"}
    assert not run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": None},
        inf_sha256="abc123",
        require_in50k=True,
    )
    assert not run7.eval_arm_cache_valid(
        base_cached,
        inf_sha256="abc123",
        require_in50k=True,
    )
    assert not run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": {"passes_both_guards": True}},
        inf_sha256="abc123",
        require_in50k=True,
    )
    assert not run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": partial_guards},
        inf_sha256="abc123",
        require_in50k=True,
    )
    assert not run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": partial_guards},
        inf_sha256="abc123",
        require_in50k=False,
    )
    assert not run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": "invalid"},
        inf_sha256="abc123",
        require_in50k=False,
    )
    assert run7.eval_arm_cache_valid(
        {**base_cached, "retention_guards": full_guards},
        inf_sha256="abc123",
        require_in50k=True,
    )


def test_eval_arm_cache_valid_requires_phase5a_anchor_when_requested(
    tmp_path: pathlib.Path,
) -> None:
    base_cached = {
        "meta": {"inf_ckpt_sha256": "abc123"},
        "scores": {
            "imagenet_50k": None,
            "t1_stats": {"rho_wc": {"value": 0.4}},
            "paired_tests": {
                "t2_mcnemar_vs_base": {"p_value": 1e-4},
            },
        },
        "retention_guards": None,
    }
    assert run7.eval_arm_cache_valid(
        base_cached,
        inf_sha256="abc123",
        require_in50k=False,
        require_phase5a_t2_mcnemar=False,
    )
    assert not run7.eval_arm_cache_valid(
        base_cached,
        inf_sha256="abc123",
        require_in50k=False,
        require_phase5a_t2_mcnemar=True,
    )
    empty_p5a = {
        **base_cached,
        "scores": {
            **base_cached["scores"],
            "paired_tests": {
                "t2_mcnemar_vs_base": {"p_value": 1e-4},
                "t2_mcnemar_vs_base_phase5a": {},
            },
        },
    }
    assert not run7.eval_arm_cache_valid(
        empty_p5a,
        inf_sha256="abc123",
        require_in50k=False,
        require_phase5a_t2_mcnemar=True,
    )
    bool_p5a = {
        **base_cached,
        "scores": {
            **base_cached["scores"],
            "paired_tests": {
                "t2_mcnemar_vs_base": {"p_value": 1e-4},
                "t2_mcnemar_vs_base_phase5a": {"p_value": True},
            },
        },
    }
    assert not run7.eval_arm_cache_valid(
        bool_p5a,
        inf_sha256="abc123",
        require_in50k=False,
        require_phase5a_t2_mcnemar=True,
    )
    with_p5a = {
        **base_cached,
        "scores": {
            **base_cached["scores"],
            "paired_tests": {
                "t2_mcnemar_vs_base": {"p_value": 1e-4},
                "t2_mcnemar_vs_base_phase5a": {"p_value": 2e-4},
            },
        },
    }
    assert run7.eval_arm_cache_valid(
        with_p5a,
        inf_sha256="abc123",
        require_in50k=False,
        require_phase5a_t2_mcnemar=True,
    )

    p5_dir = tmp_path / "phase5-step-a"
    p5_dir.mkdir()
    assert not run7.has_phase5a_t2_anchor("siglip2-so400m-384", p5_dir)
    (p5_dir / "siglip2-so400m-384.json").write_text(
        json.dumps({"t2": {"predictions": [2, 3]}}),
        encoding="utf-8",
    )
    assert run7.has_phase5a_t2_anchor("siglip2-so400m-384", p5_dir)
    assert "p5_step_a_dir" in inspect.signature(run7.run_eval_arm).parameters
    assert (
        "p5_step_a_dir"
        in inspect.signature(run7._score_endpoints_fast).parameters
    )


def test_compute_base_paired_tests_records_phase5a_anchor_for_so400m(
    tmp_path: pathlib.Path,
) -> None:
    p6_dir = tmp_path / "phase6-audit"
    p5_dir = tmp_path / "phase5-step-a"
    p6_dir.mkdir()
    p5_dir.mkdir()
    (p6_dir / "siglip2-so400m-384.json").write_text(
        json.dumps(
            {
                "t2": {"predictions": [2, 2, 4, 4]},
                "t4": {"predictions": [2, 3, 5]},
            }
        ),
        encoding="utf-8",
    )
    (p5_dir / "siglip2-so400m-384.json").write_text(
        json.dumps({"t2": {"predictions": [2, 3, 4, 4]}}),
        encoding="utf-8",
    )

    paired = run7.compute_base_paired_tests(
        base_name="siglip2-so400m-384",
        t2_preds=[2, 3, 4, 5],
        t4_preds=[2, 3, 4],
        t2_truth=[2, 3, 4, 5],
        t4_truth=[2, 3, 4],
        p6_audit_dir=p6_dir,
        p5_step_a_dir=p5_dir,
        casp_r1_confirmatory_path=tmp_path / "missing.json",
    )

    assert paired["t2_mcnemar_vs_base"]["other"] == "siglip2-so400m-384"
    assert paired["t2_mcnemar_vs_base"]["other_correct"] == 2
    assert (
        paired["t2_mcnemar_vs_base_phase5a"]["other"]
        == "siglip2-so400m-384:phase5a"
    )
    assert paired["t2_mcnemar_vs_base_phase5a"]["other_correct"] == 3
    assert paired["t4_mcnemar_vs_base"]["other_correct"] == 2
    assert "t2_mcnemar_vs_casp_r1" not in paired


def test_compute_base_paired_tests_includes_casp_r1_for_gopt(
    tmp_path: pathlib.Path,
) -> None:
    p6_dir = tmp_path / "phase6-audit"
    p5_dir = tmp_path / "phase5-step-a"
    p6_dir.mkdir()
    p5_dir.mkdir()
    (p6_dir / "siglip2-gopt-384.json").write_text(
        json.dumps(
            {
                "t2": {"predictions": [2, 2, 4, 4]},
                "t4": {"predictions": [2, 2, 4]},
            }
        ),
        encoding="utf-8",
    )
    casp_path = tmp_path / "confirmatory.json"
    casp_path.write_text(
        json.dumps(
            {
                "t2": {"predictions": [2, 3, 4, 4]},
                "t4": {"predictions": [2, 3, 4]},
            }
        ),
        encoding="utf-8",
    )

    paired = run7.compute_base_paired_tests(
        base_name="siglip2-gopt-384",
        t2_preds=[2, 3, 4, 5],
        t4_preds=[2, 3, 4],
        t2_truth=[2, 3, 4, 5],
        t4_truth=[2, 3, 4],
        p6_audit_dir=p6_dir,
        p5_step_a_dir=p5_dir,
        casp_r1_confirmatory_path=casp_path,
    )

    assert paired["t2_mcnemar_vs_base"]["other_correct"] == 2
    assert paired["t2_mcnemar_vs_casp_r1"]["other_correct"] == 3
    assert paired["t4_mcnemar_vs_casp_r1"]["other_correct"] == 3
    assert "t2_mcnemar_vs_base_phase5a" not in paired


def test_compute_retention_guard_verdicts_checks_thresholds() -> None:
    passing = run7.compute_retention_guard_verdicts(
        base_in50k_top1=84.50,
        base_flickr_r1=84.60,
        arm_in50k_top1=84.10,
        arm_flickr_r1=83.80,
    )
    assert passing["passes_in50k_guard"] is True
    assert passing["passes_flickr_guard"] is True
    assert passing["passes_both_guards"] is True

    failing = run7.compute_retention_guard_verdicts(
        base_in50k_top1=84.50,
        base_flickr_r1=84.60,
        arm_in50k_top1=83.00,
        arm_flickr_r1=82.50,
    )
    assert failing["passes_in50k_guard"] is False
    assert failing["passes_flickr_guard"] is False
    assert failing["passes_both_guards"] is False


def test_assert_dev_reference_matches_detects_drift() -> None:
    ref = {
        "d_nat_top1": 0.44,
        "d_b_top1": 0.23577235772357724,
        "d_b_rho": 0.5145742169784553,
        "d_ret_r1": 73.0,
    }
    run7.assert_dev_reference_matches(dict(ref), ref)
    drifted = dict(ref)
    drifted["d_nat_top1"] = 0.435
    with pytest.raises(ValueError, match="d_nat_top1"):
        run7.assert_dev_reference_matches(drifted, ref)


def test_compute_paired_mcnemar_returns_aggregate_counts() -> None:
    res = run7.compute_paired_mcnemar(
        arm_preds=[2, 3, 4, 5],
        ref_preds=[2, 2, 4, 4],
        truth=[2, 3, 5, 5],
        other_name="base",
    )
    assert res["other"] == "base"
    assert res["arm_only"] == 2
    assert res["other_only"] == 0
    assert res["arm_correct"] == 3
    assert res["other_correct"] == 1
    assert "p_value" in res


def test_cli_parser_accepts_audit_so400m_50k_stage() -> None:
    parser = run7.build_parser()
    args = parser.parse_args(["--stage", "audit-so400m-50k", "--device", "cpu"])
    assert args.stage == "audit-so400m-50k"


class _Pool:
    """A replay pool that records how many samples each read asks for."""

    def __init__(self, size: int) -> None:
        self.samples = [
            phase5_replay.Sample(key=f"{i:04d}", image=b"", caption=f"c{i}")
            for i in range(size)
        ]
        self.reads: list[int] = []

    def __len__(self) -> int:
        return len(self.samples)

    def pairs(self, start: int, n: int) -> list[phase5_replay.Sample]:
        self.reads.append(n)
        return [self.samples[(start + i) % len(self.samples)] for i in range(n)]


def _arm(name: str, *, replay_batch: int = 4) -> casp7.Phase7ArmSpec:
    return dataclasses.replace(
        casp7.ARMS_BY_NAME[name], steps=3, replay_batch=replay_batch
    )


def _keys(samples: Sequence[phase5_replay.Sample]) -> list[int]:
    return [int(sample.key) for sample in samples]


def test_std_lora_replay_needs_no_teacher_and_never_reads_the_whole_pool(
    tmp_path: pathlib.Path,
) -> None:
    pool = _Pool(100)

    replay = run7.ReplayStream.open(
        _arm("p7c-std-lora-seed2"),
        pool,
        tmp_path / "missing.pt",
        checkpoint_pin="pin",
    )
    samples, f0, g0 = replay.batch(1)

    assert pool.reads == [4]
    assert _keys(samples) == [28, 29, 30, 31]
    assert f0.shape[0] == g0.shape[0] == 4
    assert not f0.any()
    assert not g0.any()


def test_casp_replay_pairs_each_sample_with_its_teacher_row(
    tmp_path: pathlib.Path,
) -> None:
    pool = _Pool(10)
    rows = torch.arange(10, dtype=torch.float32)[:, None]
    torch.save(
        {
            "checkpoint_pin": "pin",
            "keys_sha256": p6_train._replay_keys_sha256(pool.samples),
            "f0": rows,
            "g0": -rows,
        },
        tmp_path / "replay_embeds.pt",
    )

    replay = run7.ReplayStream.open(
        _arm("p7-abl-no-spatial"),
        pool,
        tmp_path / "replay_embeds.pt",
        checkpoint_pin="pin",
    )
    samples, f0, g0 = replay.batch(2)

    assert _keys(samples) == [8, 9, 0, 1]
    assert f0[:, 0].tolist() == [8.0, 9.0, 0.0, 1.0]
    assert g0[:, 0].tolist() == [-8.0, -9.0, 0.0, -1.0]


def test_casp_replay_still_requires_its_teacher_cache(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(p4.IntegrityError, match="Missing teacher"):
        run7.ReplayStream.open(
            _arm("p7-abl-no-spatial"),
            _Pool(10),
            tmp_path / "missing.pt",
            checkpoint_pin="pin",
        )


def test_the_slot_plan_is_repeatable_and_leaves_a_record(
    tmp_path: pathlib.Path,
) -> None:
    arm = _arm("p7d-natural-count-seed1")
    pools = {
        source: {n: [f"{source}:{n}"] for n in range(2, 11)}
        for source in ("natural", "coco_grounded", "composite")
    }

    schedule = run7.plan_slots(arm, pools, tmp_path / "run")

    assert [len(slots) for slots in schedule] == [36, 36, 36]
    assert schedule == run7.plan_slots(arm, pools, tmp_path / "again")
    record = json.loads((tmp_path / "run" / "sampling.json").read_text("utf-8"))
    assert record == casp7.sampling_record(arm, pools, schedule)


@pytest.mark.parametrize(
    "name", ["p7c-std-lora-seed1", "p7d-natural-count-seed1"]
)
def test_training_reads_its_batches_from_the_slot_plan_of_its_arm(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, cache = tmp_path / "data", tmp_path / "cache"
    teacher = cache / "teacher" / "siglip2-gopt-384"
    cell = {"image_id": 1, "category": "dog", "centers": [[0.5, 0.5]]}
    natural = [
        {"key": f"{n}-{i}", "count": n, "image_sha256": "x"}
        for n in range(2, 11)
        for i in range(12 - n)
    ]
    for path, content in (
        (teacher / "base_dev.json", {"dev_suite": {"d_ret_r1": 73.4}}),
        (
            data / "coco_grounded.json",
            {"cells": [{**cell, "count": n} for n in (2, 2, 5)]},
        ),
        (data / "natural_train.json", {"items": natural}),
        (data / "crops_index.json", {"categories": {}}),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")
    base = SimpleNamespace(checkpoint_pin="pin")
    handle = SimpleNamespace(
        model=torch.nn.Identity(), preprocess=None, tokenizer=None
    )
    clean = SimpleNamespace(read=None, image_ids=())
    loops: list[dict[str, Any]] = []
    for module, attribute, value in (
        (p6_train, "load_phase6_base", (base, 64)),
        (p6_train, "_require_open_clip_handle", handle),
        (p6_train, "_vision_grid_and_size", ((1, 1), 8, 4)),
        (p6_train, "_load_natural_items", ()),
        (p6_train, "_load_clean_d_b", clean),
        (p6_train, "load_d_ret", ((), {})),
        (p6_train, "_materialized_natural", None),
        (run7.casp, "apply_casp_adapters", None),
        (run7.p5_b, "ReplayPool", _Pool(4)),
        (run7.p5_b, "preprocessed_images", []),
    ):
        monkeypatch.setattr(
            module, attribute, lambda *_, _value=value, **__: _value
        )
    monkeypatch.setattr(p6_train, "build_casp_batch", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        casp7, "train_phase7_loop", lambda **kwargs: loops.append(kwargs) or {}
    )

    run7.run_train_arm(
        name,
        data_dir=data,
        cache_dir=cache,
        out_root=tmp_path / "out",
        device="cpu",
    )

    (loop,) = loops
    arm = casp7.ARMS_BY_NAME[name]
    pools: dict[str, dict[int, list[str]]] = {
        "coco_grounded": {2: ["g:0", "g:1"], 5: ["g:2"]},
        "natural": {
            n: [f"{n}-{i}" for i in range(12 - n)] for n in range(2, 11)
        },
        "composite": {n: [] for n in range(2, 11)},
    }
    expected = run7.plan_slots(arm, pools, tmp_path / "expected")
    assert loop["arm"] == arm
    for step in (0, 7, 399):
        assert loop["batch_for_step"](step)["slots"] == expected[step]
    record = (tmp_path / "out" / name / "sampling.json").read_text("utf-8")
    assert json.loads(record) == casp7.sampling_record(arm, pools, expected)


def test_the_evaluation_of_a_stage_7d_arm_saves_no_sealed_item_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "p7d-natural-count-seed1"
    run_dir = tmp_path / name
    run_dir.mkdir()
    (run_dir / "selected_inference.pt").write_bytes(b"adapter")
    scores = {
        "t2": {"correct": 1, "predictions": [2, 3]},
        "t4": {"correct": 1, "items": 2, "predictions": [4, 5]},
        "imagenet_50k": None,
    }
    monkeypatch.setattr(
        run7,
        "_load_merged_casp_encoder",
        lambda *_, **__: (object(), {"run_name": name}, 64),
    )
    monkeypatch.setattr(run7, "_score_endpoints_fast", lambda *_, **__: scores)

    run7.run_eval_arm(name, out_root=tmp_path, device="cpu")

    saved = json.loads((run_dir / "eval_merged.json").read_text("utf-8"))
    assert saved["scores"]["t4"] == {"correct": 1, "items": 2}
    assert saved["scores"]["t2"] == scores["t2"]
    assert saved["arm"]["count_sampling"] == casp7.SAMPLING_NATURAL


@pytest.mark.parametrize(
    "name",
    [arm.run_name for arm in (*casp7.STAGE7C_ARMS, *casp7.STAGE7D_ARMS)],
)
def test_later_stage_records_keep_no_sealed_item_prediction(name: str) -> None:
    scores = {
        "t2": {"correct": 2, "predictions": [2, 3]},
        "t4": {"correct": 1, "items": 2, "predictions": [4, 5]},
    }

    kept = run7.recorded_scores(casp7.ARMS_BY_NAME[name], scores)

    assert kept["t4"] == {"correct": 1, "items": 2}
    assert kept["t2"] == scores["t2"]
    assert "predictions" in scores["t4"]
    old = run7.recorded_scores(casp7.ARMS_BY_NAME["p7-abl-std-lora"], scores)
    assert old == scores
