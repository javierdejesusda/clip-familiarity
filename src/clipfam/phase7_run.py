"""Phase 7 CLI runner: 2025-2026 audit, T4 backfill, diagnostics, and Stage 7B.

Executable via `python -m clipfam.phase7_run --stage <stage>` with resumable
stages:
  - `audit-2026`: Evaluates the 6 unbenchmarked 2025-2026 dual encoders on T1,
    T2, T3, sealed T4, ImageNet-1k 10k parity, and Flickr30k 1k.
  - `t4-backfill`: Evaluates all 25 remaining Phase 5A encoders (23 frozen +
    2 tuned) on sealed T4 so all 35 frozen + 2 tuned dual encoders have T4.
  - `diag-merged`: Physically merges `casp-r1` LoRA deltas into base weights
    and verifies zero-FLOP / latency / prediction parity (`JD-S05`).
  - `diag-axis`: Evaluates Phase 1-4 fixed caption axis `w` and `A_12` on
    frozen `siglip2-gopt-384` vs merged `casp-r1` (`JD-C07`).
  - `diag-tied-alpha`: Evaluates tied WiSE-FT `(0.9, 0.9)` vs `(0.9, 1.0)`
    on `casp-r1` step-200 weights (`JD-S19`).
  - `diag-probes`: Fits matched-data `H_lin` and `H_nl` probes on frozen
    `siglip2-gopt-384` across both the 19,569-cell Phase 5 split and the full
    111,266-cell Phase 6B COCO grounded pool (`JD-C09`).
  - `diag-overlap`: Cross-phase aggregate dhash overlap audit between
    `cache/phase6/dhash-t4.json` and `reference_inventory.json`
    (never reads `t4-manifest.json`; `JD-S14`).
  - `diag-params`: Exact component-level parameter accounting (`JD-C06`).
  - `train-arm`: Trains one Stage 7B, 7C or 7D arm (`--arm <name>`).
  - `eval-arm`: Evaluates a trained arm with physically merged weights on T1,
    T2, T3, T3-5cat, sealed T4, Flickr30k 1k, and ImageNet-1k (`JD-C01`).
"""

import argparse
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import gc
import hashlib
import json
import logging
import math
import pathlib
import shutil
from typing import Any
from typing import Protocol
from typing import cast

import numpy as np
from PIL import Image
import torch
from torch import nn

from clipfam import countbench
from clipfam import models
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_guards as guards
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_replay
from clipfam import phase5_run
from clipfam import phase5_s2
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase5_tokens as p5_tok
from clipfam import phase6_audit_run as audit6
from clipfam import phase6_casp as casp
from clipfam import phase6_data as data6
from clipfam import phase6_t4 as t4
from clipfam import phase6_train_run as p6_train
from clipfam import phase7_casp as casp7
from clipfam import phase7_diagnostics as diag7
from clipfam import phase7_registry as reg7
from clipfam.analysis import phase5_step_b_decision as dec_b

_LOG = logging.getLogger(__name__)

AUDIT7_DIR = pathlib.Path("results/phase7-audit")
DIAG7_DIR = pathlib.Path("results/phase7-diagnostics")
CASP7_DIR = pathlib.Path("results/phase7-casp")
CACHE7_DIR = pathlib.Path("cache/phase7")


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(phase4_run._read(path))
    return loaded


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def image_byte_hashes(
    ids: Sequence[Any], reader: Callable[[Any], bytes]
) -> list[str]:
    """Computes real SHA-256 hex digests of raw image bytes in `ids` order.

    Args:
        ids: Sequence of image identifiers.
        reader: Callable returning raw bytes for each identifier.

    Returns:
        List of 64-character lowercase SHA-256 hex digests matching `ids`.
    """
    return [hashlib.sha256(reader(img_id)).hexdigest() for img_id in ids]


REQUIRED_RETENTION_GUARD_KEYS: tuple[str, ...] = (
    "base_in50k_top1",
    "arm_in50k_top1",
    "in50k_drop",
    "max_in50k_drop",
    "passes_in50k_guard",
    "base_flickr_r1",
    "arm_flickr_r1",
    "flickr_drop",
    "max_flickr_drop",
    "passes_flickr_guard",
    "passes_both_guards",
)


def has_phase5a_t2_anchor(
    base_name: str | None,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
) -> bool:
    """Returns True when a Phase 5A record with T2 predictions exists.

    Args:
        base_name: Frozen base encoder name, or None.
        p5_step_a_dir: Phase 5 Step A results directory.

    Returns:
        True iff `<p5_step_a_dir>/<base_name>.json` exists with
        `t2.predictions`.
    """
    if base_name is None:
        return False
    p5_anchor_path = p5_step_a_dir / f"{base_name}.json"
    if not p5_anchor_path.is_file():
        return False
    p5_doc = _read_json(p5_anchor_path)
    t2 = p5_doc.get("t2")
    return isinstance(t2, Mapping) and "predictions" in t2


def eval_arm_cache_valid(
    cached: Mapping[str, Any],
    *,
    inf_sha256: str,
    require_in50k: bool,
    require_phase5a_t2_mcnemar: bool = False,
) -> bool:
    """Checks whether a cached Stage 7B `eval_merged.json` can be reused.

    Args:
        cached: Parsed `eval_merged.json` dictionary.
        inf_sha256: SHA-256 hex digest of the current `selected_inference.pt`.
        require_in50k: Whether full 50k ImageNet-1k evaluation and complete
            retention guard verdicts are required.
        require_phase5a_t2_mcnemar: Whether `t2_mcnemar_vs_base_phase5a` must
            be present in `scores.paired_tests`.

    Returns:
        True iff checkpoint digest, enriched endpoint statistics, and any
        required 50k retention guard and Phase 5A anchor paired-test fields
        are present.
    """
    meta = cached.get("meta")
    scores = cached.get("scores")
    if not isinstance(meta, Mapping) or not isinstance(scores, Mapping):
        return False
    if meta.get("inf_ckpt_sha256") != inf_sha256:
        return False
    if "t1_stats" not in scores:
        return False
    rg = cached.get("retention_guards")
    if rg is not None and (
        not isinstance(rg, Mapping)
        or not all(k in rg for k in REQUIRED_RETENTION_GUARD_KEYS)
    ):
        return False
    if require_in50k and (scores.get("imagenet_50k") is None or rg is None):
        return False
    paired = scores.get("paired_tests")
    p5a = (
        paired.get("t2_mcnemar_vs_base_phase5a")
        if isinstance(paired, Mapping)
        else None
    )
    if p5a is not None:
        if not isinstance(p5a, Mapping):
            return False
        p_val = p5a.get("p_value")
        if (
            not isinstance(p_val, (int, float))
            or isinstance(p_val, bool)
            or not math.isfinite(p_val)
        ):
            return False
    return not (require_phase5a_t2_mcnemar and p5a is None)


def compute_retention_guard_verdicts(
    *,
    base_in50k_top1: float,
    base_flickr_r1: float,
    arm_in50k_top1: float,
    arm_flickr_r1: float,
    max_in50k_drop: float = guards.IMAGENET_MAX_DROP,
    max_flickr_drop: float = guards.FLICKR_MAX_DROP,
) -> dict[str, Any]:
    """Computes Phase 5/6 retention-guard drops and pass flags.

    Args:
        base_in50k_top1: Frozen base full 50k ImageNet-1k top-1 percentage.
        base_flickr_r1: Frozen base Flickr30k 1k T2I R@1 percentage.
        arm_in50k_top1: Adapted arm full 50k ImageNet-1k top-1 percentage.
        arm_flickr_r1: Adapted arm Flickr30k 1k T2I R@1 percentage.
        max_in50k_drop: Maximum permitted ImageNet-1k drop in percentage points.
        max_flickr_drop: Maximum permitted Flickr30k drop in percentage points.

    Returns:
        Dict of base/arm values, signed drops, and guard pass booleans.
    """
    in_drop = float(base_in50k_top1 - arm_in50k_top1)
    fl_drop = float(base_flickr_r1 - arm_flickr_r1)
    pass_in = in_drop <= float(max_in50k_drop) + 1e-12
    pass_fl = fl_drop <= float(max_flickr_drop) + 1e-12
    return {
        "base_in50k_top1": float(base_in50k_top1),
        "arm_in50k_top1": float(arm_in50k_top1),
        "in50k_drop": in_drop,
        "max_in50k_drop": float(max_in50k_drop),
        "passes_in50k_guard": pass_in,
        "base_flickr_r1": float(base_flickr_r1),
        "arm_flickr_r1": float(arm_flickr_r1),
        "flickr_drop": fl_drop,
        "max_flickr_drop": float(max_flickr_drop),
        "passes_flickr_guard": pass_fl,
        "passes_both_guards": pass_in and pass_fl,
    }


def assert_dev_reference_matches(
    measured: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    atol: float = 1e-6,
) -> None:
    """Asserts that Dev Suite metrics reproduce a locked Phase 6B reference.

    Args:
        measured: Measured Dev Suite metrics dict.
        reference: Locked Phase 6B `wise_ft.json` selected metrics dict.
        atol: Absolute floating-point tolerance per metric.

    Raises:
        ValueError: Any of `d_nat_top1`, `d_b_top1`, `d_b_rho`, or `d_ret_r1`
            diverges beyond `atol`.
    """
    for key in ("d_nat_top1", "d_b_top1", "d_b_rho", "d_ret_r1"):
        got = float(measured[key])
        exp = float(reference[key])
        if not math.isclose(got, exp, rel_tol=0.0, abs_tol=atol):
            raise ValueError(
                f"Dev Suite mismatch on {key}: measured={got:.8f}, "
                f"locked={exp:.8f}, diff={abs(got - exp):.8f} > {atol}"
            )


def compute_paired_mcnemar(
    arm_preds: Sequence[int],
    ref_preds: Sequence[int],
    truth: Sequence[int],
    *,
    other_name: str,
    level: float = 0.05,
) -> dict[str, Any]:
    """Computes aggregate exact McNemar statistics from count predictions.

    Args:
        arm_preds: Predicted counts for the adapted arm.
        ref_preds: Predicted counts for the reference comparator.
        truth: Ground-truth counts aligned to the same items.
        other_name: Label of the reference comparator.
        level: Two-sided significance level.

    Returns:
        Aggregate McNemar dictionary (`dec_b.mcnemar(...).as_dict()`).
    """
    truth_arr = np.asarray(truth, dtype=np.int64)
    arm_ok = np.asarray(arm_preds, dtype=np.int64) == truth_arr
    ref_ok = np.asarray(ref_preds, dtype=np.int64) == truth_arr
    return dec_b.mcnemar(
        arm_ok, ref_ok, other=other_name, level=level
    ).as_dict()


def compute_base_paired_tests(
    *,
    base_name: str | None,
    t2_preds: Sequence[int],
    t4_preds: Sequence[int],
    t2_truth: Sequence[int],
    t4_truth: Sequence[int],
    p6_audit_dir: pathlib.Path,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    casp_r1_confirmatory_path: pathlib.Path = pathlib.Path(
        "results/phase6-casp/casp-r1/confirmatory.json"
    ),
) -> dict[str, Any]:
    """Computes paired McNemar tests against the frozen base and `casp-r1`.

    When a Phase 5 Step A record exists for `base_name` (such as
    `siglip2-so400m-384`, whose Stage 6A re-run recorded 377/491 on T2 vs
    378/491 in the canonical Phase 5A anchor), records both
    `t2_mcnemar_vs_base` (Stage 6A) and `t2_mcnemar_vs_base_phase5a`.

    Args:
        base_name: Frozen base encoder name, or None to skip paired tests.
        t2_preds: Predicted counts on CountBench-491 (T2).
        t4_preds: Predicted counts on sealed TallyQA-VG (T4).
        t2_truth: Ground-truth T2 counts.
        t4_truth: Ground-truth T4 counts.
        p6_audit_dir: Stage 6A audit directory.
        p5_step_a_dir: Phase 5 Step A directory for canonical T2 anchors.
        casp_r1_confirmatory_path: Path to Phase 6 `casp-r1` confirmatory JSON.

    Returns:
        Dictionary of paired exact McNemar test records.
    """
    paired_tests: dict[str, Any] = {}
    if base_name is None:
        return paired_tests
    base_audit_path = p6_audit_dir / f"{base_name}.json"
    if base_audit_path.is_file():
        base_doc = _read_json(base_audit_path)
        paired_tests["t2_mcnemar_vs_base"] = compute_paired_mcnemar(
            t2_preds,
            base_doc["t2"]["predictions"],
            t2_truth,
            other_name=base_name,
        )
        paired_tests["t4_mcnemar_vs_base"] = compute_paired_mcnemar(
            t4_preds,
            base_doc["t4"]["predictions"],
            t4_truth,
            other_name=base_name,
        )
    p5_anchor_path = p5_step_a_dir / f"{base_name}.json"
    if p5_anchor_path.is_file():
        p5_doc = _read_json(p5_anchor_path)
        if "t2" in p5_doc and "predictions" in p5_doc["t2"]:
            paired_tests["t2_mcnemar_vs_base_phase5a"] = compute_paired_mcnemar(
                t2_preds,
                p5_doc["t2"]["predictions"],
                t2_truth,
                other_name=f"{base_name}:phase5a",
            )
    if base_name == "siglip2-gopt-384" and casp_r1_confirmatory_path.is_file():
        casp_doc = _read_json(casp_r1_confirmatory_path)
        paired_tests["t2_mcnemar_vs_casp_r1"] = compute_paired_mcnemar(
            t2_preds,
            casp_doc["t2"]["predictions"],
            t2_truth,
            other_name="casp-r1",
        )
        paired_tests["t4_mcnemar_vs_casp_r1"] = compute_paired_mcnemar(
            t4_preds,
            casp_doc["t4"]["predictions"],
            t4_truth,
            other_name="casp-r1",
        )
    return paired_tests


def phase5a_t4_backfill_targets() -> tuple[str, ...]:
    """Returns the 25 Phase 5A encoders lacking a Stage 6A T4 measurement."""
    return tuple(
        name for name in p5_reg.ENCODERS if name != audit6.ANCHOR_ENCODER
    )


def should_run_full_in50k(
    t2_correct: int,
    t4_correct: int,
    *,
    frozen_leader_t2: int = 407,
    frozen_leader_t4: int = 129,
) -> bool:
    """Returns True if a Stage 7A candidate matches or beats frozen leaders."""
    return t2_correct >= frozen_leader_t2 or t4_correct >= frozen_leader_t4


def summarize_phase7a_records(
    records: Sequence[Mapping[str, Any]],
    *,
    frozen_leader_t2: int = 407,
    casp_t2: int = 438,
    casp_t4: int = 152,
) -> dict[str, Any]:
    """Ranks Phase 7A 2025-2026 frozen encoders against frozen leader & CASP."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        t2_c = int(rec["t2"]["correct"])
        t2_n = int(rec["t2"]["items"])
        t4_c = int(rec["t4"]["correct"])
        t4_n = int(rec["t4"]["items"])
        rows.append(
            {
                "encoder": str(rec["encoder"]),
                "corpus": str(rec["corpus"]),
                "license_id": str(rec["license_id"]),
                "parity_passed": bool(rec.get("parity_passed", True)),
                "t2_correct": t2_c,
                "t2_items": t2_n,
                "t2_top1": t2_c / max(1, t2_n),
                "t4_correct": t4_c,
                "t4_items": t4_n,
                "t4_top1": t4_c / max(1, t4_n),
                "t1_s_weighted": rec.get("t1", {}).get("s", {}).get("weighted"),
                "t3_s_weighted": rec.get("t3", {}).get("s", {}).get("weighted"),
                "in10k_top1": rec.get("parity", {}).get("measured_top1"),
                "flickr_r1": rec.get("flickr_1k", {}).get("r1"),
            }
        )
    rows.sort(
        key=lambda r: (
            r["t2_correct"],
            r["t4_correct"],
            r["t1_s_weighted"] or -1.0,
        ),
        reverse=True,
    )
    best_t2 = rows[0] if rows else None
    best_t4 = max(rows, key=lambda r: r["t4_correct"]) if rows else None
    return {
        "frozen_leader_t2_ref": frozen_leader_t2,
        "casp_r1_t2_ref": casp_t2,
        "casp_r1_t4_ref": casp_t4,
        "best_phase7a_t2": best_t2,
        "best_phase7a_t4": best_t4,
        "any_beats_frozen_siglip2_gopt_t2": any(
            r["t2_correct"] > frozen_leader_t2 for r in rows
        ),
        "any_beats_casp_t2": any(r["t2_correct"] > casp_t2 for r in rows),
        "any_beats_casp_t4": any(r["t4_correct"] > casp_t4 for r in rows),
        "rows": rows,
    }


def run_diag_overlap(
    *,
    dhash_t4_path: pathlib.Path = pathlib.Path("cache/phase6/dhash-t4.json"),
    reference_inventory_path: pathlib.Path = pathlib.Path(
        "results/phase4-fetch/reference_inventory.json"
    ),
    out_path: pathlib.Path = DIAG7_DIR / "t4-phase3-overlap.json",
    max_distance: int = 4,
) -> dict[str, Any]:
    """Runs cross-phase dhash overlap audit without reading T4 manifest."""
    dhash_doc = _read_json(dhash_t4_path)
    inv_doc = _read_json(reference_inventory_path)
    report = diag7.compute_dhash_overlap(
        dhash_doc["hashes"],
        inv_doc["entries"],
        max_distance=max_distance,
    )
    report["t4_manifest_sha256"] = dhash_doc.get("pins", {}).get(
        "manifest_sha256"
    )
    _write_json(out_path, report)
    return report


def run_audit_2026(
    *,
    candidates: Sequence[str] | None = None,
    audit_dir: pathlib.Path = AUDIT7_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    cache_dir: pathlib.Path = CACHE7_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    device: str = "cuda",
    batch_size: int = 32,
    run_full_in50k: bool = False,
) -> dict[str, Any]:
    """Evaluates the 6 unbenchmarked 2025-2026 encoders on T1-T4 + guards.

    `candidates` may also name the Stage 7C model. Its record holds no
    per-item output on the sealed set T4, and the summary leaves it out.
    """
    t4_manifest = t4.load_t4_manifest(p6_audit_dir / audit6.T4_MANIFEST_FILE)
    cb_shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    cb_data = phase5_run.countbench_rows((cb_shard,))
    t1_manifest = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3_manifest = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    imagenet = phase5_run.ImageNetSubsets(phase5_imagenet_dir)
    flickr_zip, flickr_csv = (
        phase5_data.DEFAULT_SOURCES.fetch(pin)
        for pin in phase5_data.FLICKR_FILES
    )
    names = (
        tuple(candidates)
        if candidates is not None
        else tuple(c.name for c in reg7.CANDIDATES)
    )
    records: list[dict[str, Any]] = []
    for name in names:
        out_path = audit_dir / f"{name}.json"
        if out_path.is_file():
            _LOG.info("Keeping existing Phase 7A record %s", out_path)
            records.append(_read_json(out_path))
            continue
        entry = reg7.BY_NAME[name]
        _LOG.info("Evaluating Phase 7A 2025-2026 encoder %s", name)
        loaded = reg7.load_candidate(
            entry,
            device=device,
            batch_size=batch_size,
            tulip_cache_dir=cache_dir / "tulip",
        )
        enc_cache = cache_dir / "embeddings" / name
        t2_rec = audit6._t2_record_for_loaded(
            loaded,
            context_length=entry.context_length,
            cb_data=cb_data,
            cache_path=enc_cache / "t2.npz",
        )
        t4_rec = t4.score_t4(
            towers=loaded.towers,
            token_counts=loaded.token_counts,
            context_length=entry.context_length,
            manifest=t4_manifest,
            read_image=lambda sha: (t4_images_dir / f"{sha}.bin").read_bytes(),
            cache_path=enc_cache / "t4.npz",
            checkpoint_pin=loaded.checkpoint_pin,
            preprocess=loaded.preprocess,
        )
        t1_rec = phase5_run.readout_record(
            loaded,
            t1_manifest,
            named_set=phase5_run.T1_SET,
            plurals=p5_reg.PLURALS,
            read_image=audit6._phase4_reader(phase4_data_dir, p4.COCO_FRESH),
            cache_path=enc_cache / "t1.npz",
        )
        t3_rec = phase5_run.readout_record(
            loaded,
            t3_manifest,
            named_set=phase5_run.T3_SET,
            plurals=p5_reg.T3_PLURALS,
            read_image=audit6._phase4_reader(phase4_data_dir, p4.PIXMO_POINTS),
            cache_path=enc_cache / "t3.npz",
        )
        parity_rec: dict[str, Any]
        parity_passed = True
        if entry.imagenet_top1 is not None:
            templates = parity.choose_templates(None, None)
            p_res = parity.check_parity(
                loaded.towers,
                name,
                imagenet.rows(phase5_run.FULL_CHECK),
                published=entry.imagenet_top1,
                templates=templates,
                revision=imagenet.revision,
            )
            parity_rec = p_res.as_dict()
            parity_passed = bool(p_res.passed)
        else:
            in10k = guards.imagenet_top1(
                loaded.towers,
                imagenet.rows(phase5_run.FULL_CHECK),
                expected_images=phase5_run.FULL_CHECK,
            )
            parity_rec = {
                "encoder": name,
                "measured_top1": in10k.top1,
                "n_correct": in10k.n_correct,
                "n_images": in10k.n_images,
                "published_top1": None,
                "passed": True,
                "subset_size": phase5_run.FULL_CHECK,
            }
        flickr_rec = guards.flickr_text_to_image_r1(
            loaded.towers, flickr_zip, flickr_csv
        ).as_dict()
        do_50k = run_full_in50k or should_run_full_in50k(
            int(t2_rec["correct"]), int(t4_rec["correct"])
        )
        in50k_rec = (
            guards.imagenet_top1(loaded.towers).as_dict() if do_50k else None
        )
        vision_p, text_p, total_p = loaded.params
        record = {
            "encoder": name,
            "protocol_id": entry.protocol_id,
            "revision": entry.revision,
            "corpus": entry.corpus,
            "license_id": entry.license_id,
            "checkpoint_pin": loaded.checkpoint_pin,
            "preprocess": loaded.preprocess,
            "params": {"vision": vision_p, "text": text_p, "total": total_p},
            "parity": parity_rec,
            "parity_passed": parity_passed,
            "parity_status": (
                "verified"
                if entry.imagenet_top1 is not None
                else "measured_only"
            ),
            "flickr_1k": flickr_rec,
            "imagenet_50k": in50k_rec,
            "t2": t2_rec,
            "t4": (
                t4_rec if entry in reg7.CANDIDATES else _aggregates_only(t4_rec)
            ),
            "t1": t1_rec,
            "t3": t3_rec,
        }
        _write_json(out_path, record)
        records.append(record)
        del loaded
        _free_memory()

    all_records = [
        _read_json(audit_dir / f"{cand.name}.json")
        for cand in reg7.CANDIDATES
        if (audit_dir / f"{cand.name}.json").is_file()
    ]
    summary = summarize_phase7a_records(all_records or records)
    _write_json(audit_dir / "summary.json", summary)
    return summary


def run_t4_backfill(
    *,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    out_path: pathlib.Path = AUDIT7_DIR / "t4-phase5a.json",
    cache_dir: pathlib.Path = CACHE7_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores sealed T4 on all 25 remaining Phase 5A encoders."""
    t4_manifest = t4.load_t4_manifest(p6_audit_dir / audit6.T4_MANIFEST_FILE)
    existing: dict[str, Any] = (
        _read_json(out_path) if out_path.is_file() else {"encoders": {}}
    )
    encoders_map: dict[str, Any] = dict(existing.get("encoders", {}))
    for name in phase5a_t4_backfill_targets():
        if name in encoders_map:
            _LOG.info("Keeping existing Phase 5A T4 score for %s", name)
            continue
        p5_enc = p5_reg.ENCODERS[name]
        _LOG.info("Scoring sealed T4 for Phase 5A encoder %s", name)
        loaded = phase5_run.load_encoder(
            p5_enc, 0, device=device, batch_size=batch_size
        )
        t4_rec = t4.score_t4(
            towers=loaded.towers,
            token_counts=loaded.token_counts,
            context_length=p5_enc.text.context_length,
            manifest=t4_manifest,
            read_image=lambda sha: (t4_images_dir / f"{sha}.bin").read_bytes(),
            cache_path=cache_dir / "embeddings" / name / "t4.npz",
            checkpoint_pin=loaded.checkpoint_pin,
            preprocess=loaded.preprocess,
        )
        encoders_map[name] = {
            "encoder": name,
            "group": p5_enc.group,
            "corpus": p5_enc.corpus,
            "t4": t4_rec,
        }
        _write_json(
            out_path,
            {
                "t4_manifest_sha256": t4_manifest.sha256,
                "count": len(encoders_map),
                "encoders": encoders_map,
            },
        )
        del loaded
        _free_memory()
    return _read_json(out_path)


def run_audit_so400m_50k(
    *,
    out_path: pathlib.Path = AUDIT7_DIR / "so400m-frozen-50k.json",
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Computes the locked frozen 50k ImageNet-1k baseline for `so400m-384`.

    Args:
        out_path: Output JSON path for the frozen SO400M 50k baseline.
        p6_audit_dir: Committed Stage 6A audit directory.
        p5_step_a_dir: Committed Phase 5A audit directory.
        device: Torch device string.
        batch_size: Image batch size for full 50k ImageNet-1k scoring.

    Returns:
        Dict containing full 50k ImageNet-1k score plus locked Stage 6A and
        Phase 5A reference anchors for `siglip2-so400m-384`.
    """
    if out_path.is_file():
        cached = _read_json(out_path)
        if cached.get("imagenet_50k") is not None:
            _LOG.info("Keeping existing SO400M 50k baseline %s", out_path)
            return cached
    base_name = "siglip2-so400m-384"
    loaded, context_len = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    in50k = guards.imagenet_top1(loaded.towers).as_dict()
    p6_doc = _read_json(p6_audit_dir / f"{base_name}.json")
    p5_doc = _read_json(p5_step_a_dir / f"{base_name}.json")
    record = {
        "encoder": base_name,
        "checkpoint_pin": loaded.checkpoint_pin,
        "preprocess": loaded.preprocess,
        "context_length": context_len,
        "imagenet_50k": in50k,
        "flickr_1k": p6_doc["flickr_1k"],
        "t4_stage6a": {
            "correct": int(p6_doc["t4"]["correct"]),
            "items": int(p6_doc["t4"]["items"]),
            "top1": float(p6_doc["t4"]["top1"]),
        },
        "t2_phase5a_anchor": {
            "correct": int(p5_doc["t2"]["correct"]),
            "items": int(p5_doc["t2"]["items"]),
            "top1": float(p5_doc["t2"]["top1"]),
        },
        "t2_stage6a_audit": {
            "correct": int(p6_doc["t2"]["correct"]),
            "items": int(p6_doc["t2"]["items"]),
            "top1": float(p6_doc["t2"]["top1"]),
        },
    }
    _write_json(out_path, record)
    del loaded
    _free_memory()
    return record


def _load_merged_casp_encoder(
    inf_path: pathlib.Path,
    *,
    device: str,
    batch_size: int,
    override_alpha_vis: float | None = None,
    override_alpha_text: float | None = None,
) -> tuple[phase5_run.LoadedEncoder, dict[str, Any], int]:
    """Loads base open_clip encoder and physically merges CASP LoRA weights."""
    inf_ckpt = torch.load(inf_path, map_location="cpu", weights_only=True)
    base_name = str(inf_ckpt["base_name"])
    loaded, context_len = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    handle_model = p6_train._require_open_clip_handle(loaded, base_name)
    model = cast(nn.Module, handle_model.model)
    rank = int(inf_ckpt["meta"]["rank"].item())
    alpha = float(inf_ckpt["meta"]["alpha"].item())
    adapt_text = any(k.startswith("text.") for k in inf_ckpt["lora"])
    casp_handle = casp.apply_casp_adapters(
        model, rank=rank, alpha=alpha, adapt_text=adapt_text
    )
    av = (
        float(override_alpha_vis)
        if override_alpha_vis is not None
        else float(inf_ckpt["alpha_vis"])
    )
    at = (
        float(override_alpha_text)
        if override_alpha_text is not None
        else float(inf_ckpt["alpha_text"])
    )
    removed = diag7.merge_casp_weights(
        model,
        casp_handle,
        {"lora": inf_ckpt["lora"], "attn_pool": inf_ckpt["attn_pool"]},
        alpha_vis=av,
        alpha_text=at,
    )
    model.eval()
    pin = (
        f"{p6_train.inference_checkpoint_pin(inf_path, inf_ckpt)}:"
        f"merged:av{av}:at{at}"
    )
    return (
        dataclasses.replace(loaded, checkpoint_pin=pin),
        {
            "base_name": base_name,
            "run_name": str(inf_ckpt["run_name"]),
            "checkpoint_step": int(inf_ckpt["checkpoint_step"]),
            "alpha_vis": av,
            "alpha_text": at,
            "context_length": context_len,
            "removed_parametrizations": removed,
            "merged_param_count": sum(p.numel() for p in model.parameters()),
            "inf_ckpt_sha256": _file_sha256(inf_path),
        },
        context_len,
    )


def _score_endpoints_fast(
    loaded: phase5_run.LoadedEncoder,
    *,
    context_len: int,
    cache_dir: pathlib.Path,
    p6_audit_dir: pathlib.Path,
    t4_images_dir: pathlib.Path,
    phase4_data_dir: pathlib.Path,
    phase5_imagenet_dir: pathlib.Path,
    manifests_dir: pathlib.Path,
    run_full_in50k: bool = False,
    base_name: str | None = None,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    casp_r1_confirmatory_path: pathlib.Path = pathlib.Path(
        "results/phase6-casp/casp-r1/confirmatory.json"
    ),
    replicates: int = 2000,
) -> dict[str, Any]:
    """Scores T1, T2, T3, T3-5cat, T4, Flickr30k 1k, IN-10k (+ optional 50k)."""
    cb_shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    cb_data = phase5_run.countbench_rows((cb_shard,))
    t2_rec = audit6._t2_record_for_loaded(
        loaded,
        context_length=context_len,
        cb_data=cb_data,
        cache_path=cache_dir / "t2.npz",
    )
    t4_manifest = t4.load_t4_manifest(p6_audit_dir / audit6.T4_MANIFEST_FILE)
    t4_rec = t4.score_t4(
        towers=loaded.towers,
        token_counts=loaded.token_counts,
        context_length=context_len,
        manifest=t4_manifest,
        read_image=lambda sha: (t4_images_dir / f"{sha}.bin").read_bytes(),
        cache_path=cache_dir / "t4.npz",
        checkpoint_pin=loaded.checkpoint_pin,
        preprocess=loaded.preprocess,
    )
    t1_manifest = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3_manifest = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    read_p4 = phase4_run.ImageStore(phase4_data_dir).read
    t1_set = p5_b.manifest_set("T1", t1_manifest, read_p4, controls=True)
    t3_set = p5_b.manifest_set("T3", t3_manifest, read_p4)
    t1_x = p5_b.embed_set(
        loaded.towers,
        t1_set,
        cache=cache_dir / "t1.npz",
        checkpoint_pin=loaded.checkpoint_pin,
        preprocess=loaded.preprocess,
    )
    t3_x = p5_b.embed_set(
        loaded.towers,
        t3_set,
        cache=cache_dir / "t3.npz",
        checkpoint_pin=loaded.checkpoint_pin,
        preprocess=loaded.preprocess,
    )
    t1_rd = p5_b.readout(loaded.towers, t1_set, t1_x)
    t3_rd = p5_b.readout(loaded.towers, t3_set, t3_x)
    tr_set = set(dec_b.TRANSFER_CATEGORIES)
    tr_quotas = {k: v for k, v in t3_set.quotas.items() if k in tr_set}
    tr_mask = np.isin(t3_rd.items.category, sorted(tr_set))
    t3_tr_items = p6_train._subset_items(t3_rd.items, tr_set)
    t3_tr_sim = t3_rd.similarity[tr_mask]
    from clipfam.analysis import phase4_stats as ps

    t1_stats = diag7.summarize_ranking_endpoint(
        t1_rd.items,
        t1_rd.similarity,
        t1_set.quotas,
        replicates=replicates,
        include_partial=True,
        include_mrr=True,
    )
    t3_stats = diag7.summarize_ranking_endpoint(
        t3_rd.items,
        t3_rd.similarity,
        t3_set.quotas,
        replicates=replicates,
        include_partial=False,
        include_mrr=False,
    )
    t3_5cat_stats = diag7.summarize_ranking_endpoint(
        t3_tr_items,
        t3_tr_sim,
        tr_quotas,
        replicates=replicates,
        include_partial=False,
        include_mrr=False,
    )

    t2_truth = [int(c) for c in cb_data.counts]
    t4_truth = [int(it.count) for it in t4_manifest.items]
    paired_tests = compute_base_paired_tests(
        base_name=base_name,
        t2_preds=t2_rec["predictions"],
        t4_preds=t4_rec["predictions"],
        t2_truth=t2_truth,
        t4_truth=t4_truth,
        p6_audit_dir=p6_audit_dir,
        p5_step_a_dir=p5_step_a_dir,
        casp_r1_confirmatory_path=casp_r1_confirmatory_path,
    )

    imagenet = phase5_run.ImageNetSubsets(phase5_imagenet_dir)
    in10k = guards.imagenet_top1(
        loaded.towers,
        imagenet.rows(phase5_run.FULL_CHECK),
        expected_images=phase5_run.FULL_CHECK,
    ).as_dict()
    flickr_zip, flickr_csv = (
        phase5_data.DEFAULT_SOURCES.fetch(pin)
        for pin in phase5_data.FLICKR_FILES
    )
    flickr_rec = guards.flickr_text_to_image_r1(
        loaded.towers, flickr_zip, flickr_csv
    ).as_dict()
    in50k = (
        guards.imagenet_top1(loaded.towers).as_dict()
        if run_full_in50k
        else None
    )
    t1_preds = np.asarray(t1_rd.similarity.argmax(axis=1) + 2, dtype=np.int64)
    t3_preds = np.asarray(t3_rd.similarity.argmax(axis=1) + 2, dtype=np.int64)
    return {
        "t2": t2_rec,
        "t4": t4_rec,
        "t1_rho_wc": ps.rho_wc(t1_rd.items, t1_set.quotas),
        "t1_exact_acc": float(np.mean(t1_preds == t1_rd.items.count)),
        "t1_stats": t1_stats,
        "t3_rho_wc": ps.rho_wc(t3_rd.items, t3_set.quotas),
        "t3_exact_acc": float(np.mean(t3_preds == t3_rd.items.count)),
        "t3_stats": t3_stats,
        "t3_5cat_rho_wc": ps.rho_wc(t3_tr_items, tr_quotas),
        "t3_5cat_stats": t3_5cat_stats,
        "paired_tests": paired_tests,
        "imagenet_10k": in10k,
        "imagenet_50k": in50k,
        "flickr_1k": flickr_rec,
    }


def run_diag_merged(
    *,
    inf_path: pathlib.Path = pathlib.Path(
        "results/phase6-casp/casp-r1/selected_inference.pt"
    ),
    out_path: pathlib.Path = DIAG7_DIR / "merged-parity.json",
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    cache_dir: pathlib.Path = CACHE7_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Verifies physically merged `casp-r1` matches unmerged + base latency."""
    inf_ckpt = torch.load(inf_path, map_location="cpu", weights_only=True)
    base_name = str(inf_ckpt["base_name"])

    # Load unmerged parametrized model to measure exact embedding parity.
    unmerged, context_len = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    h_un = p6_train._require_open_clip_handle(unmerged, base_name)
    m_un = cast(nn.Module, h_un.model)
    base_param_count = sum(p.numel() for p in m_un.parameters())
    rank = int(inf_ckpt["meta"]["rank"].item())
    alpha = float(inf_ckpt["meta"]["alpha"].item())
    adapt_text = any(k.startswith("text.") for k in inf_ckpt["lora"])
    c_handle = casp.apply_casp_adapters(
        m_un, rank=rank, alpha=alpha, adapt_text=adapt_text
    )
    casp.apply_wise_ft(
        m_un,
        c_handle,
        {"lora": inf_ckpt["lora"], "attn_pool": inf_ckpt["attn_pool"]},
        alpha_vis=float(inf_ckpt["alpha_vis"]),
        alpha_text=float(inf_ckpt["alpha_text"]),
    )
    m_un.eval()
    cb_shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    cb_data = phase5_run.countbench_rows((cb_shard,))
    t4_manifest = t4.load_t4_manifest(p6_audit_dir / audit6.T4_MANIFEST_FILE)
    all_t2_imgs = list(cb_data.images())
    all_t2_texts = list(dict.fromkeys(cb_data.texts))
    sample_imgs = all_t2_imgs[:32]
    sample_texts = list(cb_data.texts[:64])

    def _t4_img_iter() -> Any:
        for item in t4_manifest.items:
            yield p4.decode_rgb(
                (t4_images_dir / f"{item.image_sha256}.bin").read_bytes()
            )

    unmerged_t2_im = np.asarray(
        unmerged.towers.embed_images(all_t2_imgs), dtype=np.float32
    )
    unmerged_t2_tx = np.asarray(
        unmerged.towers.embed_texts(all_t2_texts), dtype=np.float32
    )
    unmerged_t4_im = np.asarray(
        unmerged.towers.embed_images(_t4_img_iter()), dtype=np.float32
    )
    del unmerged, m_un
    _free_memory()

    merged, meta, context_len = _load_merged_casp_encoder(
        inf_path, device=device, batch_size=batch_size
    )
    merged_t2_im = np.asarray(
        merged.towers.embed_images(all_t2_imgs), dtype=np.float32
    )
    merged_t2_tx = np.asarray(
        merged.towers.embed_texts(all_t2_texts), dtype=np.float32
    )
    merged_t4_im = np.asarray(
        merged.towers.embed_images(_t4_img_iter()), dtype=np.float32
    )
    max_im_diff = float(np.max(np.abs(merged_t2_im - unmerged_t2_im)))
    max_tx_diff = float(np.max(np.abs(merged_t2_tx - unmerged_t2_tx)))
    max_t4_im_diff = float(np.max(np.abs(merged_t4_im - unmerged_t4_im)))

    scores = _score_endpoints_fast(
        merged,
        context_len=context_len,
        cache_dir=cache_dir / "diag_merged",
        p6_audit_dir=p6_audit_dir,
        t4_images_dir=t4_images_dir,
        phase4_data_dir=phase4_data_dir,
        phase5_imagenet_dir=phase5_imagenet_dir,
        manifests_dir=manifests_dir,
        run_full_in50k=False,
        base_name=base_name,
    )

    base_loaded, _ = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    latency = diag7.benchmark_inference_latency(
        base_loaded.towers,
        merged.towers,
        sample_images=sample_imgs,
        sample_texts=sample_texts,
        warmup=10,
        iters=100,
        device=device,
    )
    del base_loaded, merged
    _free_memory()

    conf_path = inf_path.parent / "confirmatory.json"
    t2_pred_exact_match: bool | None = None
    t4_agg_exact_match: bool | None = None
    if conf_path.is_file():
        conf_doc = _read_json(conf_path)
        t2_pred_exact_match = list(scores["t2"]["predictions"]) == list(
            conf_doc["t2"]["predictions"]
        )
        t4_agg_exact_match = int(scores["t4"]["correct"]) == int(
            conf_doc["t4"]["correct"]
        ) and list(scores["t4"]["predictions"]) == list(
            conf_doc["t4"]["predictions"]
        )

    record = {
        "meta": meta,
        "base_param_count": base_param_count,
        "param_count_exact_match": (
            meta["merged_param_count"] == base_param_count
        ),
        "n_t2_images_checked": len(all_t2_imgs),
        "n_t2_unique_texts_checked": len(all_t2_texts),
        "n_t4_images_checked": len(t4_manifest.items),
        "max_abs_image_embed_diff": max_im_diff,
        "max_abs_text_embed_diff": max_tx_diff,
        "max_abs_t4_image_embed_diff": max_t4_im_diff,
        "t2_predictions_exact_match": t2_pred_exact_match,
        "t4_predictions_exact_match": t4_agg_exact_match,
        "latency": latency,
        "scores": scores,
    }
    _write_json(out_path, record)
    return record


def _axis_manifest_for_set(
    set_name: str,
    manifest: pipe.Manifest,
    *,
    phase4_data_dir: pathlib.Path,
) -> pipe.Manifest:
    """Prepares a Phase 4 manifest for fixed-axis evaluation on available blobs.

    Drops pinned unavailable PixMo URLs (`phase5_run.T3_UNAVAILABLE_IMAGES`).
    If boundary-only (`ranking=False`) PixMo images are not present under
    `phase4_data_dir`, falls back to the ranking subset (`N = 2..10`) without
    ever dropping available ranking items.
    """
    filtered = manifest
    if set_name == p4.PIXMO_POINTS:
        filtered = phase5_run.without_images(
            filtered, phase5_run.T3_UNAVAILABLE_IMAGES
        )
        pixmo_dir = phase4_data_dir / "pixmo"
        bound_only_missing = any(
            not bool(it.get("ranking", False))
            and not (pixmo_dir / str(it["image_id"])).is_file()
            for it in filtered.items
        )
        if bound_only_missing:
            _LOG.info(
                "PixMo boundary-only (N=1) blobs absent under %s; evaluating "
                "pixmo-points ranking subset (N=2..10) for fixed-axis bridge",
                pixmo_dir,
            )
            filtered = phase5_run.ranking_manifest(filtered)
    return filtered


def run_diag_axis(
    *,
    inf_path: pathlib.Path = pathlib.Path(
        "results/phase6-casp/casp-r1/selected_inference.pt"
    ),
    out_path: pathlib.Path = DIAG7_DIR / "fixed-axis-bridge.json",
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    cache_dir: pathlib.Path = CACHE7_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores Phase 1-4 fixed axis `w` & `A_12` on base vs merged `casp-r1`."""
    manifests = {
        name: _axis_manifest_for_set(
            name,
            pipe.load_manifest(manifests_dir / f"manifest-{name}.json"),
            phase4_data_dir=phase4_data_dir,
        )
        for name in (p4.COCO_FRESH, p4.PIXMO_POINTS)
    }
    store = phase4_run.ImageStore(phase4_data_dir)
    out: dict[str, Any] = {}

    def _load_frozen() -> phase5_run.LoadedEncoder:
        return p6_train.load_phase6_base(
            "siglip2-gopt-384", device=device, batch_size=batch_size
        )[0]

    def _load_merged() -> phase5_run.LoadedEncoder:
        return _load_merged_casp_encoder(
            inf_path, device=device, batch_size=batch_size
        )[0]

    targets: tuple[tuple[str, Callable[[], phase5_run.LoadedEncoder]], ...] = (
        ("frozen_siglip2_gopt_384", _load_frozen),
        ("merged_casp_r1", _load_merged),
    )

    def _reader_for(set_name: str) -> Callable[[str], bytes]:
        def _read(img_id: str) -> bytes:
            return store.read(set_name, img_id)

        return _read

    for label, loader in targets:
        loaded = loader()
        imgs = {
            name: pipe.embed_set(
                loaded.towers,
                manifest,
                read_image=_reader_for(name),
                cache_path=cache_dir / "diag_axis" / label / f"{name}.npz",
                checkpoint_pin=loaded.checkpoint_pin,
                preprocess=loaded.preprocess,
            )
            for name, manifest in manifests.items()
        }
        out[label] = diag7.evaluate_fixed_axis_bridge(
            loaded.towers, manifests=manifests, images=imgs
        )
        del loaded
        _free_memory()

    _write_json(out_path, out)
    return out


def run_diag_tied_alpha(
    *,
    inf_path: pathlib.Path = pathlib.Path(
        "results/phase6-casp/casp-r1/selected_inference.pt"
    ),
    out_path: pathlib.Path = DIAG7_DIR / "tied-alpha-control.json",
    p6_data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    p6_cache_dir: pathlib.Path = p6_train.PHASE6_CACHE_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    cache_dir: pathlib.Path = CACHE7_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Compares tied `(0.9, 0.9)` vs decoupled `(0.9, 1.0)` on Dev & T1-T4.

    Evaluates Dev Suite first via the exact Phase 6B parametrized LoRA
    pathway and asserts locked `wise_ft.json` reproduction for `(0.9, 1.0)`,
    then physically merges weights to score both merged Dev Suite and T1-T4.
    """
    inf_ckpt = torch.load(inf_path, map_location="cpu", weights_only=True)
    base_name = str(inf_ckpt["base_name"])
    rank = int(inf_ckpt["meta"]["rank"].item())
    alpha = float(inf_ckpt["meta"]["alpha"].item())
    adapt_text = any(k.startswith("text.") for k in inf_ckpt["lora"])
    casp_state = {"lora": inf_ckpt["lora"], "attn_pool": inf_ckpt["attn_pool"]}

    d_nat = p6_train._load_natural_items(
        p6_data_dir / "d_nat.json", p6_data_dir / "nat_images"
    )
    d_b = p6_train._load_clean_d_b(
        split_dir=split_dir,
        phase5_data_dir=phase5_data_dir,
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=p6_cache_dir,
    )
    d_ret_samples, _ = p6_train.load_d_ret(p6_data_dir / "d_ret.parquet")
    d_ret_caps = [s.caption for s in d_ret_samples]

    # Exact Phase 6B parametrized Dev Suite evaluation pathway.
    param_loaded, _ = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    handle_model = p6_train._require_open_clip_handle(param_loaded, base_name)
    m_param = cast(nn.Module, handle_model.model)
    casp_handle = casp.apply_casp_adapters(
        m_param, rank=rank, alpha=alpha, adapt_text=adapt_text
    )
    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    first_nat_blob: dict[str, bytes] = {}
    for it in d_nat:
        if it.image_sha256 not in first_nat_blob:
            first_nat_blob[it.image_sha256] = it.image_bytes
    d_nat_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(first_nat_blob[s]))
            for s in unique_nat_shas
        ],
    )
    d_b_pre = cast(
        list[Image.Image],
        p5_b.preprocessed_images(
            handle_model.preprocess, d_b.read, d_b.image_ids
        ),
    )
    d_ret_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(s.image))
            for s in d_ret_samples
        ],
    )
    locked_tok = p5_b.LockedTokenizer(handle_model.tokenizer)
    torch_device = torch.device(device)

    def _eval_dev_for_model(m: nn.Module) -> dict[str, Any]:
        eval_handle = dataclasses.replace(
            handle_model,
            model=cast(models.ClipTower, m),
            preprocess=p5_b._already_preprocessed,
            tokenizer=cast(models.ClipTokenizer, locked_tok),
        )
        towers = p6_train.AutocastEncoder(
            phase5_run.HandleEncoder(
                eval_handle, batch_size, phase5_run.TEXT_BATCH
            ),
            torch_device,
        )
        return p6_train.evaluate_dev_suite(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
        ).as_dict()

    param_dev_by_label: dict[str, dict[str, Any]] = {}
    for label, av, at in (
        ("tied_0.9_0.9", 0.9, 0.9),
        ("decoupled_0.9_1.0", 0.9, 1.0),
    ):
        casp.apply_wise_ft(
            m_param, casp_handle, casp_state, alpha_vis=av, alpha_text=at
        )
        m_param.eval()
        param_dev_by_label[label] = _eval_dev_for_model(m_param)

    wise_ft_ref_path = inf_path.parent / "wise_ft.json"
    locked_ref_verified = False
    if wise_ft_ref_path.is_file():
        locked_ref = _read_json(wise_ft_ref_path)["selected"]
        assert_dev_reference_matches(
            param_dev_by_label["decoupled_0.9_1.0"], locked_ref
        )
        locked_ref_verified = True

    del param_loaded, m_param
    _free_memory()

    points: dict[str, Any] = {}
    for label, av, at in (
        ("tied_0.9_0.9", 0.9, 0.9),
        ("decoupled_0.9_1.0", 0.9, 1.0),
    ):
        loaded, meta, context_len = _load_merged_casp_encoder(
            inf_path,
            device=device,
            batch_size=batch_size,
            override_alpha_vis=av,
            override_alpha_text=at,
        )
        merged_handle = p6_train._require_open_clip_handle(loaded, base_name)
        merged_dev = _eval_dev_for_model(cast(nn.Module, merged_handle.model))
        ep_scores = _score_endpoints_fast(
            loaded,
            context_len=context_len,
            cache_dir=cache_dir / "diag_tied_alpha" / label,
            p6_audit_dir=p6_audit_dir,
            t4_images_dir=t4_images_dir,
            phase4_data_dir=phase4_data_dir,
            phase5_imagenet_dir=phase5_imagenet_dir,
            manifests_dir=manifests_dir,
            run_full_in50k=False,
            base_name=base_name,
        )
        points[label] = {
            "meta": meta,
            "locked_ref_verified": locked_ref_verified,
            "dev_suite": param_dev_by_label[label],
            "dev_suite_parametrized": param_dev_by_label[label],
            "dev_suite_merged": merged_dev,
            "endpoints": ep_scores,
        }
        del loaded
        _free_memory()

    _write_json(out_path, points)
    return points


def run_diag_probes(
    *,
    base_name: str = "siglip2-gopt-384",
    out_path: pathlib.Path = DIAG7_DIR / "matched-probes-gopt.json",
    p6_data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    cache_dir: pathlib.Path = CACHE7_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Fits `H_lin` and `H_nl` on 19,569 vs 111,266 cells for `gopt-384`."""
    loaded, _ = p6_train.load_phase6_base(
        base_name, device=device, batch_size=batch_size
    )
    handle = p6_train._require_open_clip_handle(loaded, base_name)
    read_coco = phase5_run.coco_reader(phase5_data_dir)
    read_p4 = phase4_run.ImageStore(phase4_data_dir).read

    split = phase5_data.load_split(split_dir)
    d_a_set = p5_b.dev_set(split.dev, "D_a", read_coco)
    fit_p5_set = p5_b.fit_set(split.fitting, read_coco)

    t1_manifest = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3_manifest = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    t1_sc = p5_b.manifest_set("T1", t1_manifest, read_p4, controls=True)
    t3_sc = p5_b.manifest_set("T3", t3_manifest, read_p4)

    # Build Phase 6B full E6/D-closed grounded cell table.
    grounded_raw = _read_json(p6_data_dir / "coco_grounded.json")["cells"]
    p6_cats = np.array([str(r["category"]) for r in grounded_raw])
    p6_counts = np.array(
        [int(r["count"]) for r in grounded_raw], dtype=np.int64
    )
    p6_img_ids = np.array([int(r["image_id"]) for r in grounded_raw])
    p6_table = phase5_s2.CellTable(p6_cats, p6_counts, p6_img_ids)
    p6_unique_ids = np.unique(p6_img_ids)

    tok_root = cache_dir / "probe_tokens" / base_name
    pin = loaded.checkpoint_pin
    prep = loaded.preprocess

    def _extract_tokens(
        name: str,
        ids: Sequence[Any],
        reader: Any,
        *,
        image_sha256: Sequence[str] | None = None,
        h: models.ModelHandle = handle,
        ckpt_pin: str = pin,
        prep_str: str = prep,
    ) -> phase5_s2.Features:
        ids_list = list(ids)
        sha_list = (
            list(image_sha256)
            if image_sha256 is not None
            else image_byte_hashes(ids_list, reader)
        )
        arrs = p5_tok.extract(
            h,
            (p4.decode_rgb(reader(i)) for i in ids_list),
            path=tok_root / name,
            set_name=name,
            image_ids=np.asarray(ids_list),
            image_sha256=sha_list,
            checkpoint_pin=ckpt_pin,
            preprocess=prep_str,
            batch_size=batch_size,
        )
        return phase5_s2.Features(
            tokens=arrs.tokens,
            block_means=arrs.block_means,
            final=arrs.final,
            image_ids=arrs.image_ids,
        )

    f_da = _extract_tokens(
        "D_a",
        d_a_set.image_ids,
        d_a_set.read,
        image_sha256=d_a_set.image_sha256,
    )
    f_t1 = _extract_tokens(
        "T1", t1_sc.image_ids, t1_sc.read, image_sha256=t1_sc.image_sha256
    )
    f_t3 = _extract_tokens(
        "T3", t3_sc.image_ids, t3_sc.read, image_sha256=t3_sc.image_sha256
    )

    # Category text embeddings for H_nl.
    all_plurals = {**p5_reg.PLURALS, **p5_reg.T3_PLURALS}
    queries = phase5_s2.text_queries(sorted(all_plurals), all_plurals)
    q_names = sorted(queries)
    q_vecs = loaded.towers.embed_texts([queries[k] for k in q_names])
    text_emb = {k: q_vecs[i] for i, k in enumerate(q_names)}

    da_cells = phase5_s2.CellTable(
        np.asarray(d_a_set.category, dtype=np.str_),
        np.asarray(d_a_set.count, dtype=np.int64),
        np.asarray(d_a_set.image),
    )
    p5_cells = phase5_s2.CellTable(
        np.asarray(fit_p5_set.category, dtype=np.str_),
        np.asarray(fit_p5_set.count, dtype=np.int64),
        np.asarray(fit_p5_set.image),
    )
    t1_cells = phase5_s2.CellTable(
        np.asarray(t1_sc.category, dtype=np.str_),
        np.asarray(t1_sc.count, dtype=np.int64),
        np.asarray(t1_sc.image),
    )
    t3_cat_arr = np.asarray(t3_sc.category, dtype=np.str_)
    t3_cnt_arr = np.asarray(t3_sc.count, dtype=np.int64)
    t3_img_arr = np.asarray(t3_sc.image)
    t3_cells = phase5_s2.CellTable(t3_cat_arr, t3_cnt_arr, t3_img_arr)
    tr_mask = np.isin(t3_cat_arr, sorted(dec_b.TRANSFER_CATEGORIES))
    t3_5_cells = phase5_s2.CellTable(
        t3_cat_arr[tr_mask], t3_cnt_arr[tr_mask], t3_img_arr[tr_mask]
    )
    tr_quotas = {
        k: v for k, v in t3_sc.quotas.items() if k in dec_b.TRANSFER_CATEGORIES
    }
    eval_sets = {
        "T1": (phase5_s2.CellSet(f_t1, t1_cells), t1_sc.quotas),
        "T3": (phase5_s2.CellSet(f_t3, t3_cells), t3_sc.quotas),
        "T3_5cat": (phase5_s2.CellSet(f_t3, t3_5_cells), tr_quotas),
    }
    da_cs = phase5_s2.CellSet(f_da, da_cells)

    # Extract and fit the 19k Phase 5 split first, then release its token cache
    # before writing the Phase 6 pool cache to avoid disk/RAM pressure.
    f_p5 = _extract_tokens(
        "fit_p5",
        fit_p5_set.image_ids,
        fit_p5_set.read,
        image_sha256=fit_p5_set.image_sha256,
    )
    model_obj = cast(nn.Module, handle.model)
    model_obj.to(torch.device("cpu"))
    _free_memory()
    res_p5 = diag7.fit_and_score_matched_probes(
        fit_set=phase5_s2.CellSet(f_p5, p5_cells),
        d_a_set=da_cs,
        d_a_quotas=d_a_set.quotas,
        eval_sets=eval_sets,
        text_embeddings=text_emb,
        device=device,
        on_progress=lambda partial: _write_json(
            out_path,
            {
                "base_name": base_name,
                "phase5_split_19k": partial,
                "phase6_pool_111k": None,
            },
        ),
    )
    _write_json(
        out_path,
        {
            "base_name": base_name,
            "phase5_split_19k": res_p5,
            "phase6_pool_111k": None,
        },
    )
    del f_p5
    _free_memory()
    shutil.rmtree(tok_root / "fit_p5", ignore_errors=True)

    disk_free_gb = shutil.disk_usage(tok_root.parent).free / (1024**3)
    est_tokens_gb = (len(p6_unique_ids) * 1_351_680) / (1024**3)
    _LOG.info(
        "Stage 7A-2 diag-probes preflight: fit_p6 cells=%d unique_images=%d "
        "est_cache=%.1f GiB free_disk=%.1f GiB",
        len(p6_table.count),
        len(p6_unique_ids),
        est_tokens_gb,
        disk_free_gb,
    )
    model_obj.to(torch.device(device))
    f_p6 = _extract_tokens("fit_p6", p6_unique_ids.tolist(), read_coco)
    del loaded, handle, model_obj
    _free_memory()

    res_p6 = diag7.fit_and_score_matched_probes(
        fit_set=phase5_s2.CellSet(f_p6, p6_table),
        d_a_set=da_cs,
        d_a_quotas=d_a_set.quotas,
        eval_sets=eval_sets,
        text_embeddings=text_emb,
        device=device,
        on_progress=lambda partial: _write_json(
            out_path,
            {
                "base_name": base_name,
                "phase5_split_19k": res_p5,
                "phase6_pool_111k": partial,
            },
        ),
    )
    del f_p6
    _free_memory()
    shutil.rmtree(tok_root / "fit_p6", ignore_errors=True)
    record = {
        "base_name": base_name,
        "phase5_split_19k": res_p5,
        "phase6_pool_111k": res_p6,
    }
    _write_json(out_path, record)
    return record


def run_diag_params(
    *,
    out_path: pathlib.Path = DIAG7_DIR / "param-accounting.json",
    device: str = "cpu",
) -> dict[str, Any]:
    """Computes exact CASP parameter counts for `gopt-384` and `so400m-384`."""
    out: dict[str, Any] = {}
    for base_name in ("siglip2-gopt-384", "siglip2-so400m-384"):
        loaded, _ = p6_train.load_phase6_base(
            base_name, device=device, batch_size=8
        )
        handle_model = p6_train._require_open_clip_handle(loaded, base_name)
        model = cast(nn.Module, handle_model.model)
        casp_handle = casp.apply_casp_adapters(model, seed=0)
        _, _, width = p6_train._vision_grid_and_size(model)
        head = casp7.make_seeded_density_head(width=width, seed=0)
        out[base_name] = diag7.count_casp_parameters(model, casp_handle, head)
        del loaded, model, head
        _free_memory()
    _write_json(out_path, out)
    return out


class ReplayPool(Protocol):
    """The part of the replay pool that training reads."""

    def __len__(self) -> int:
        """Returns the number of replay pairs."""

    def pairs(self, start: int, n: int) -> list[phase5_replay.Sample]:
        """Returns `n` pairs from position `start`, wrapping at the end."""


@dataclasses.dataclass(frozen=True, eq=False)
class ReplayStream:
    """The replay pairs of one arm with their frozen-teacher embeddings.

    The standard-LoRA loss does not read the teacher, so its arms run without
    the teacher cache and get zero rows of width 1.

    Attributes:
        arm: The arm, for its replay order.
        pool: The replay pool.
        teacher: Image and text teacher embeddings in pool order, or None.
    """

    arm: casp7.Phase7ArmSpec
    pool: ReplayPool
    teacher: tuple[torch.Tensor, torch.Tensor] | None

    @classmethod
    def open(
        cls,
        arm: casp7.Phase7ArmSpec,
        pool: ReplayPool,
        teacher_path: pathlib.Path,
        *,
        checkpoint_pin: str,
    ) -> "ReplayStream":
        """Opens the stream, with the teacher cache when the arm needs it.

        Args:
            arm: The arm.
            pool: The replay pool.
            teacher_path: The teacher cache of the arm's base.
            checkpoint_pin: Identifier of the frozen base weights.

        Returns:
            The stream.

        Raises:
            IntegrityError: The arm needs the teacher cache and it is missing
                or was built for other weights or pairs.
        """
        if arm.mode == casp7.MODE_STD_LORA:
            return cls(arm, pool, None)
        teacher = p6_train.load_teacher_replay_cache(
            teacher_path,
            pool.pairs(0, len(pool)),
            checkpoint_pin=checkpoint_pin,
        )
        return cls(arm, pool, teacher)

    def batch(
        self, step: int
    ) -> tuple[list[phase5_replay.Sample], torch.Tensor, torch.Tensor]:
        """Returns the pairs of a step with their teacher rows.

        Args:
            step: 0-based training step.

        Returns:
            The samples and their image and text teacher embeddings.
        """
        n = self.arm.replay_batch
        start = casp7.replay_start(self.arm, step, len(self.pool))
        samples = self.pool.pairs(start, n)
        if self.teacher is None:
            return samples, torch.zeros(n, 1), torch.zeros(n, 1)
        rows = [(start + i) % len(self.pool) for i in range(n)]
        f0, g0 = self.teacher
        return samples, f0[rows], g0[rows]


def plan_slots(
    arm: casp7.Phase7ArmSpec,
    pools: Mapping[str, Mapping[int, Sequence[str]]],
    out_dir: pathlib.Path,
) -> list[tuple[data6.SampledSlot, ...]]:
    """Draws the count items of every step and records their counts.

    Args:
        arm: The arm.
        pools: Item IDs per source and count.
        out_dir: Directory of the arm, which receives `sampling.json`.

    Returns:
        The slots per step, the same in a resumed run.
    """
    sampler = casp7.count_sampler(arm, pools)
    schedule = [sampler.draw() for _ in range(arm.steps)]
    _write_json(
        out_dir / "sampling.json", casp7.sampling_record(arm, pools, schedule)
    )
    return schedule


def run_train_arm(
    arm_name: str,
    *,
    data_dir: pathlib.Path = p6_train.PHASE6_DATA_DIR,
    cache_dir: pathlib.Path = p6_train.PHASE6_CACHE_DIR,
    out_root: pathlib.Path = CASP7_DIR,
    phase5_data_dir: pathlib.Path = pathlib.Path("data/phase5"),
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    split_dir: pathlib.Path = pathlib.Path("results") / phase5_data.SPLIT_RUN,
    device: str = "cuda",
    eval_batch_size: int = 64,
) -> dict[str, Any]:
    """Trains one Stage 7B, 7C or 7D arm using Phase 6B prepared data."""
    arm = casp7.ARMS_BY_NAME[arm_name]
    out_dir = out_root / arm.run_name
    if (out_dir / "selected_inference.pt").is_file() and (
        out_dir / "train_summary.json"
    ).is_file():
        _LOG.info("Keeping completed Stage 7B arm %s", arm.run_name)
        return _read_json(out_dir / "train_summary.json")

    torch_device = torch.device(device)
    loaded, _ = p6_train.load_phase6_base(
        arm.base_name, device=device, batch_size=eval_batch_size
    )
    handle_model = p6_train._require_open_clip_handle(loaded, arm.base_name)
    model = cast(nn.Module, handle_model.model)
    if arm.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        cast(Any, model).set_grad_checkpointing(True)

    casp_handle = casp.apply_casp_adapters(
        model,
        rank=arm.rank,
        alpha=arm.alpha,
        adapt_text=arm.adapt_text,
        seed=arm.seed,
    )
    grid, canvas_size, width = p6_train._vision_grid_and_size(model)
    density_head = casp7.make_seeded_density_head(
        width=width, seed=arm.seed
    ).to(torch_device)

    teacher_dir = cache_dir / "teacher" / arm.base_name
    base_dev_rec = _read_json(teacher_dir / "base_dev.json")
    base_d_ret = float(base_dev_rec["dev_suite"]["d_ret_r1"])
    replay = ReplayStream.open(
        arm,
        p5_b.ReplayPool(data_dir / "replay"),
        teacher_dir / "replay_embeds.pt",
        checkpoint_pin=loaded.checkpoint_pin,
    )

    read_coco = phase5_run.coco_reader(phase5_data_dir)
    grounded_raw = _read_json(data_dir / "coco_grounded.json")["cells"]
    grounded_by_key: dict[str, p6_train.GroundedCell] = {}
    grounded_by_n: dict[int, list[str]] = defaultdict(list)
    for idx, row in enumerate(grounded_raw):
        cell = p6_train.GroundedCell.from_dict(row)
        key = f"g:{idx}"
        grounded_by_key[key] = cell
        grounded_by_n[cell.count].append(key)

    nat_meta = p6_train._load_natural_meta_lazy(
        data_dir / "natural_train.json", data_dir / "nat_images"
    )
    nat_by_n: dict[int, list[str]] = defaultdict(list)
    for key, (row, _) in nat_meta.items():
        nat_by_n[int(row["count"])].append(key)

    crops_idx = _read_json(data_dir / "crops_index.json")["categories"]
    crops_by_cat: dict[str, tuple[Image.Image, ...]] = {
        cat: tuple(p4.decode_rgb((data_dir / rel).read_bytes()) for rel in rels)
        for cat, rels in crops_idx.items()
        if rels
    }
    comp_cats = tuple(sorted(crops_by_cat))
    comp_by_n: dict[int, tuple[str, ...]] = {
        n: comp_cats for n in countbench.COUNTBENCH_COUNTS
    }

    slot_schedule = plan_slots(
        arm,
        {
            "coco_grounded": grounded_by_n,
            "natural": nat_by_n,
            "composite": comp_by_n,
        },
        out_dir,
    )

    d_nat = p6_train._load_natural_items(
        data_dir / "d_nat.json", data_dir / "nat_images"
    )
    d_b = p6_train._load_clean_d_b(
        split_dir=split_dir,
        phase5_data_dir=phase5_data_dir,
        phase5_cache_dir=phase5_cache_dir,
        phase6_cache_dir=cache_dir,
    )
    d_ret_samples, _ = p6_train.load_d_ret(data_dir / "d_ret.parquet")
    d_ret_caps = [s.caption for s in d_ret_samples]

    unique_nat_shas = list(dict.fromkeys(it.image_sha256 for it in d_nat))
    first_nat_blob: dict[str, bytes] = {}
    for it in d_nat:
        if it.image_sha256 not in first_nat_blob:
            first_nat_blob[it.image_sha256] = it.image_bytes
    d_nat_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(first_nat_blob[s]))
            for s in unique_nat_shas
        ],
    )
    d_b_pre = cast(
        list[Image.Image],
        p5_b.preprocessed_images(
            handle_model.preprocess, d_b.read, d_b.image_ids
        ),
    )
    d_ret_pre = cast(
        list[Image.Image],
        [
            handle_model.preprocess(p4.decode_rgb(s.image))
            for s in d_ret_samples
        ],
    )

    locked_tok = p5_b.LockedTokenizer(handle_model.tokenizer)
    cached_dev_images: list[p6_train.DevImageEmbeddings | None] = [None]

    def _make_eval_towers(m: nn.Module) -> pipe.Encoder:
        eval_handle = dataclasses.replace(
            handle_model,
            model=cast(models.ClipTower, m),
            preprocess=p5_b._already_preprocessed,
            tokenizer=cast(models.ClipTokenizer, locked_tok),
        )
        return p6_train.AutocastEncoder(
            phase5_run.HandleEncoder(
                eval_handle, eval_batch_size, phase5_run.TEXT_BATCH
            ),
            torch_device,
        )

    def eval_dev(m: nn.Module) -> p6_train.DevSuiteMetrics:
        towers = _make_eval_towers(m)
        pre = p6_train.precompute_dev_image_embeddings(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
        )
        cached_dev_images[0] = pre
        return p6_train.evaluate_dev_suite(
            towers,
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    def eval_dev_reuse(m: nn.Module) -> p6_train.DevSuiteMetrics:
        pre = cached_dev_images[0]
        if pre is None:
            return eval_dev(m)
        return p6_train.evaluate_dev_suite(
            _make_eval_towers(m),
            d_nat=d_nat,
            d_b=d_b,
            d_ret_images=d_ret_pre,
            d_ret_captions=d_ret_caps,
            d_nat_images=d_nat_pre,
            d_b_images=d_b_pre,
            precomputed_images=pre,
        )

    def batch_for_step(step: int) -> casp.CaspBatch:
        slots = slot_schedule[step]
        step_rng = np.random.default_rng(arm.seed * 1_000_003 + step)
        nat_lookup = {
            sl.item_id: p6_train._materialized_natural(*nat_meta[sl.item_id])
            for sl in slots
            if sl.source == "natural"
        }
        r_samples, r_f0, r_g0 = replay.batch(step)
        return p6_train.build_casp_batch(
            slots=slots,
            grounded_by_key=grounded_by_key,
            natural_by_key=nat_lookup,
            crops_by_category=crops_by_cat,
            read_coco=read_coco,
            replay_samples=r_samples,
            teacher_f0=r_f0,
            teacher_g0=r_g0,
            preprocess=handle_model.preprocess,
            tokenize=locked_tok,
            grid=grid,
            canvas_size=canvas_size,
            density_sigma=arm.density_sigma,
            rng=step_rng,
        )

    result = casp7.train_phase7_loop(
        model=model,
        handle=casp_handle,
        density_head=density_head,
        batch_for_step=batch_for_step,
        eval_dev=eval_dev,
        eval_dev_reuse_images=eval_dev_reuse,
        arm=arm,
        out_dir=out_dir,
        base_d_ret=base_d_ret,
        device=torch_device,
    )
    del loaded, model, density_head
    _free_memory()
    return result


def _aggregates_only(record: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "predictions"}


def recorded_scores(
    arm: casp7.Phase7ArmSpec, scores: Mapping[str, Any]
) -> dict[str, Any]:
    """Returns the scores an arm's record keeps.

    Args:
        arm: The arm. Stage 7B records keep their per-item output on the
            sealed set T4, as published; no later record holds any.
        scores: The scores of `_score_endpoints_fast`.

    Returns:
        A copy of the scores, without the T4 predictions after Stage 7B.
    """
    kept = dict(scores)
    if arm not in casp7.STAGE7B_ARMS:
        kept["t4"] = _aggregates_only(scores["t4"])
    return kept


def run_eval_arm(
    arm_name: str,
    *,
    out_root: pathlib.Path = CASP7_DIR,
    p6_audit_dir: pathlib.Path = audit6.AUDIT_DIR,
    p7_audit_dir: pathlib.Path = AUDIT7_DIR,
    p5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    t4_images_dir: pathlib.Path = audit6.T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    cache_dir: pathlib.Path = CACHE7_DIR,
    device: str = "cuda",
    batch_size: int = 64,
    full_in50k: bool | None = None,
) -> dict[str, Any]:
    """Evaluates one trained arm with physically merged weights.

    Args:
        arm_name: Name of a Stage 7B, 7C or 7D arm.
        out_root: Root directory storing the arm checkpoints and JSONs.
        p6_audit_dir: Stage 6A audit directory for T4 manifest and base refs.
        p7_audit_dir: Phase 7A audit directory for SO400M 50k baseline.
        p5_step_a_dir: Phase 5 Step A directory for canonical T2 anchors.
        t4_images_dir: Directory containing sealed T4 image binaries.
        phase4_data_dir: Phase 4 image cache directory.
        phase5_imagenet_dir: Phase 5 ImageNet-1k 10k subset directory.
        manifests_dir: Phase 4 manifest directory.
        cache_dir: Phase 7 embedding cache directory.
        device: Torch device string.
        batch_size: Image batch size.
        full_in50k: Optional override forcing or skipping 50k ImageNet-1k.

    Returns:
        Evaluation summary dictionary written to `eval_merged.json`.
    """
    arm = casp7.ARMS_BY_NAME[arm_name]
    run_dir = out_root / arm.run_name
    eval_path = run_dir / "eval_merged.json"
    inf_path = run_dir / "selected_inference.pt"
    do_50k = arm.full_imagenet_50k if full_in50k is None else full_in50k
    require_p5a = has_phase5a_t2_anchor(arm.base_name, p5_step_a_dir)
    inf_sha = _file_sha256(inf_path)
    if eval_path.is_file():
        cached = _read_json(eval_path)
        if eval_arm_cache_valid(
            cached,
            inf_sha256=inf_sha,
            require_in50k=do_50k,
            require_phase5a_t2_mcnemar=require_p5a,
        ):
            _LOG.info("Keeping existing Stage 7B eval %s", eval_path)
            return cached
        _LOG.info("Recomputing stale Stage 7B eval %s", eval_path)

    loaded, meta, context_len = _load_merged_casp_encoder(
        inf_path, device=device, batch_size=batch_size
    )
    scores = _score_endpoints_fast(
        loaded,
        context_len=context_len,
        cache_dir=cache_dir / "eval_arm" / arm.run_name,
        p6_audit_dir=p6_audit_dir,
        t4_images_dir=t4_images_dir,
        phase4_data_dir=phase4_data_dir,
        phase5_imagenet_dir=phase5_imagenet_dir,
        manifests_dir=manifests_dir,
        run_full_in50k=do_50k,
        base_name=arm.base_name,
        p5_step_a_dir=p5_step_a_dir,
    )

    retention_guards: dict[str, Any] | None = None
    if do_50k and scores["imagenet_50k"] is not None:
        base_in50k: float | None = None
        base_flickr: float | None = None
        if arm.base_name == "siglip2-gopt-384":
            in50k_path = p6_audit_dir / "imagenet-50k.json"
            base_doc_path = p6_audit_dir / "siglip2-gopt-384.json"
            if in50k_path.is_file() and base_doc_path.is_file():
                base_in50k = float(
                    _read_json(in50k_path)["siglip2-gopt-384"]["top1"]
                )
                base_flickr = float(
                    _read_json(base_doc_path)["flickr_1k"]["r1"]
                )
        elif arm.base_name == "siglip2-so400m-384":
            so_ref_path = p7_audit_dir / "so400m-frozen-50k.json"
            if so_ref_path.is_file():
                so_ref = _read_json(so_ref_path)
                base_in50k = float(so_ref["imagenet_50k"]["top1"])
                base_flickr = float(so_ref["flickr_1k"]["r1"])
        if base_in50k is not None and base_flickr is not None:
            retention_guards = compute_retention_guard_verdicts(
                base_in50k_top1=base_in50k,
                base_flickr_r1=base_flickr,
                arm_in50k_top1=float(scores["imagenet_50k"]["top1"]),
                arm_flickr_r1=float(scores["flickr_1k"]["r1"]),
            )

    record = {
        "arm": arm.as_dict(),
        "meta": meta,
        "scores": recorded_scores(arm, scores),
        "retention_guards": retention_guards,
    }
    _write_json(eval_path, record)
    del loaded
    _free_memory()
    return record


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for `python -m clipfam.phase7_run`."""
    parser = argparse.ArgumentParser(
        description="Phase 7 compute-backed Q1 hardening runner."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "audit-2026",
            "audit-so400m-50k",
            "t4-backfill",
            "diag-merged",
            "diag-axis",
            "diag-tied-alpha",
            "diag-probes",
            "diag-overlap",
            "diag-params",
            "train-arm",
            "eval-arm",
        ),
    )
    parser.add_argument("--arm", default=None)
    parser.add_argument("--candidate", action="append", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--full-in50k", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 7 stages."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_parser().parse_args(argv)
    stage = str(args.stage)
    if stage == "audit-2026":
        run_audit_2026(
            candidates=args.candidate,
            device=args.device,
            batch_size=args.batch_size,
            run_full_in50k=bool(args.full_in50k),
        )
    elif stage == "audit-so400m-50k":
        run_audit_so400m_50k(device=args.device, batch_size=args.batch_size)
    elif stage == "t4-backfill":
        run_t4_backfill(device=args.device, batch_size=args.batch_size)
    elif stage == "diag-merged":
        run_diag_merged(device=args.device, batch_size=args.batch_size)
    elif stage == "diag-axis":
        run_diag_axis(device=args.device, batch_size=args.batch_size)
    elif stage == "diag-tied-alpha":
        run_diag_tied_alpha(device=args.device, batch_size=args.batch_size)
    elif stage == "diag-probes":
        run_diag_probes(device=args.device, batch_size=args.batch_size)
    elif stage == "diag-overlap":
        run_diag_overlap()
    elif stage == "diag-params":
        run_diag_params(device=args.device)
    elif stage == "train-arm":
        if not args.arm:
            raise ValueError("--arm is required for --stage train-arm")
        run_train_arm(
            args.arm, device=args.device, eval_batch_size=args.batch_size
        )
    elif stage == "eval-arm":
        if not args.arm:
            raise ValueError("--arm is required for --stage eval-arm")
        run_eval_arm(
            args.arm,
            device=args.device,
            batch_size=args.batch_size,
            full_in50k=True if args.full_in50k else None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
