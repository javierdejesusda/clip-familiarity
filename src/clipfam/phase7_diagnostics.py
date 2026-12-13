"""Phase 7 diagnostic utilities for CASP and frozen dual encoders.

Implements exact verification and diagnostic analyses for Phase 7:
  - Physical LoRA weight merging and zero-FLOP / latency parity verification.
  - Exact component-level trainable parameter accounting.
  - Cross-phase aggregate dhash overlap audit between sealed T4 hashes and
    Phase 3 reference inventories (never reading `t4-manifest.json`).
  - Phase 1-4 fixed caption-axis `w` and `A_12` diagnostic bridge.
  - Matched-data linear (`H_lin`) and nonlinear patch (`H_nl`) probe fitting.
"""

from collections import defaultdict
from collections.abc import Mapping
from collections.abc import Sequence
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch
from torch import nn
from torch.nn.utils import parametrize

from clipfam import near_index
from clipfam import phase4_pipeline as p4_pipe
from clipfam import phase4_registry as p4_reg
from clipfam import phase5_s2
from clipfam import phase6_casp as casp
from clipfam.analysis import phase4_decision as p4_dec
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import sensitivity


def merge_casp_weights(
    model: nn.Module,
    handle: casp.CaspHandle,
    state: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    alpha_vis: float,
    alpha_text: float,
) -> int:
    """Folds WiSE-FT-scaled CASP LoRA deltas physically into base weights.

    Applies `(alpha_vis, alpha_text)` interpolation and then removes every
    `CaspLoraDelta` parametrization with `leave_parametrized=True`, leaving a
    plain base dual encoder with zero extra inference modules or FLOPs.

    Args:
        model: CASP-parametrized model.
        handle: `CaspHandle` returned by `apply_casp_adapters`.
        state: Saved CASP inference dict with `lora` and `attn_pool` keys.
        alpha_vis: Vision tower interpolation weight.
        alpha_text: Text tower interpolation weight.

    Returns:
        Number of `CaspLoraDelta` parametrizations physically folded and
        removed.
    """
    casp.apply_wise_ft(
        model,
        handle,
        state,
        alpha_vis=alpha_vis,
        alpha_text=alpha_text,
    )
    removed = 0
    for module in list(model.modules()):
        if not parametrize.is_parametrized(module):
            continue
        p_dict: Any = getattr(module, "parametrizations", None)
        if p_dict is None:
            continue
        for attr in list(p_dict.keys()):
            p_list = p_dict[attr]
            if any(isinstance(p, casp.CaspLoraDelta) for p in p_list):
                parametrize.remove_parametrizations(
                    module, attr, leave_parametrized=True
                )
                removed += 1
    return removed


def count_casp_parameters(
    model: nn.Module,
    handle: casp.CaspHandle,
    density_head: casp.SpatialDensityHead | None = None,
) -> dict[str, int]:
    """Counts base, trainable, and discarded parameters by component.

    Args:
        model: CASP-parametrized model (before weight merging).
        handle: `CaspHandle` attached to `model`.
        density_head: Optional training-only `SpatialDensityHead`.

    Returns:
        Exact integer parameter counts per component.
    """
    vision_lora = 0
    text_lora = 0
    lora_param_ids: set[int] = set()
    for name, module in model.named_modules():
        if isinstance(module, casp.CaspLoraDelta):
            n_params = sum(p.numel() for p in module.parameters())
            for p in module.parameters():
                lora_param_ids.add(id(p))
            if handle.lora_towers.get(name) == "vision":
                vision_lora += n_params
            else:
                text_lora += n_params

    attn_pool = model.get_submodule("visual.trunk.attn_pool")
    attn_pool_count = sum(p.numel() for p in attn_pool.parameters())
    total_with_lora = sum(p.numel() for p in model.parameters())
    base_total = total_with_lora - (vision_lora + text_lora)

    vision_base = sum(
        p.numel()
        for p in model.get_submodule("visual").parameters()
        if id(p) not in lora_param_ids
    )
    text_base = sum(
        p.numel()
        for p in model.get_submodule("text").parameters()
        if id(p) not in lora_param_ids
    )
    head_count = (
        sum(p.numel() for p in density_head.parameters())
        if density_head is not None
        else 0
    )
    pool_trainable = any(p.requires_grad for p in attn_pool.parameters())
    trainable_backbone = (
        (attn_pool_count if pool_trainable else 0) + vision_lora + text_lora
    )
    return {
        "base_total": base_total,
        "vision_base": vision_base,
        "text_base": text_base,
        "attn_pool": attn_pool_count,
        "vision_lora": vision_lora,
        "text_lora": text_lora,
        "density_head": head_count,
        "trainable_inference_backbone": trainable_backbone,
        "trainable_total": trainable_backbone + head_count,
        "merged_inference_total": base_total,
    }


def compute_dhash_overlap(
    t4_hashes: Mapping[str, str],
    reference_entries: Sequence[Mapping[str, Any]],
    *,
    max_distance: int = 4,
) -> dict[str, Any]:
    """Computes aggregate Hamming overlap between T4 hashes and Phase 3 sets.

    Operates strictly on 64-bit hex difference hashes and emits aggregate
    counts only (never per-item identifiers or captions).

    Args:
        t4_hashes: Mapping from image SHA to 16-char hex dhash from
            `cache/phase6/dhash-t4.json`.
        reference_entries: Entries from
            `results/phase4-fetch/reference_inventory.json`.
        max_distance: Inclusive Hamming distance threshold for near duplicates.

    Returns:
        Aggregate overlap summary by Phase 3 benchmark and union across all
        benchmarks.
    """
    t4_vals = [int(str(h), 16) for h in t4_hashes.values()]
    by_bench_hashes: dict[str, list[int]] = defaultdict(list)
    for entry in reference_entries:
        bench = str(entry["benchmark"])
        by_bench_hashes[bench].append(int(str(entry["dhash"]), 16))

    by_benchmark: dict[str, dict[str, Any]] = {}
    any_exact = [False] * len(t4_vals)
    any_near = [False] * len(t4_vals)

    for bench in sorted(by_bench_hashes):
        ref_list = by_bench_hashes[bench]
        exact_set = set(ref_list)
        use_index = max_distance == p4_reg.DHASH_MAX_DISTANCE
        idx: near_index.NearIndex[int] = near_index.NearIndex()
        if use_index:
            for pos, val in enumerate(ref_list):
                idx.add(val, pos)
        exact_hits = 0
        near_hits = 0
        for i, h_val in enumerate(t4_vals):
            if h_val in exact_set:
                exact_hits += 1
                any_exact[i] = True
            if use_index:
                is_near = bool(idx.near(h_val))
            else:
                is_near = any(
                    (h_val ^ other).bit_count() <= max_distance
                    for other in ref_list
                )
            if is_near:
                near_hits += 1
                any_near[i] = True
        denom = max(1, len(t4_vals))
        by_benchmark[bench] = {
            "reference_count": len(ref_list),
            "exact_d0": exact_hits,
            "exact_fraction": exact_hits / denom,
            "near_le_max": near_hits,
            "near_fraction": near_hits / denom,
        }

    denom = max(1, len(t4_vals))
    union_exact = sum(any_exact)
    union_near = sum(any_near)
    return {
        "t4_count": len(t4_vals),
        "max_distance": max_distance,
        "by_benchmark": by_benchmark,
        "any_benchmark_exact_d0": union_exact,
        "any_benchmark_exact_fraction": union_exact / denom,
        "any_benchmark_near_le_max": union_near,
        "any_benchmark_near_fraction": union_near / denom,
    }


def _safe_float(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _boot_estimate(
    value: float | None, replicates: list[float | None]
) -> dict[str, Any]:
    interval = ps.percentile_interval(replicates)
    return {
        "value": _safe_float(value),
        "low": interval.low,
        "high": interval.high,
        "undefined": interval.undefined,
    }


def _eval_single_axis_set(
    *,
    set_name: str,
    manifest: p4_pipe.Manifest,
    set_imgs: p4_pipe.SetImages,
    w: npt.NDArray[np.float64],
    v_pl: npt.NDArray[np.float64],
    side: p4_pipe.TextSide,
    replicates: int,
    null_samples: int,
    seed: int,
) -> dict[str, Any]:
    id_to_row = {
        image_id: row for row, image_id in enumerate(set_imgs.ids.tolist())
    }
    items = manifest.items
    rows = np.array([id_to_row[it["image_id"]] for it in items], dtype=np.intp)
    x_rows = set_imgs.x[rows]
    counts = np.array([int(it["count"]) for it in items], dtype=np.int64)
    cats = np.array([str(it["category"]) for it in items], dtype=np.str_)
    img_arr = set_imgs.ids[rows]
    rank_mask = np.array([bool(it["ranking"]) for it in items])
    bound_mask = np.array([bool(it["boundary"]) for it in items])
    quotas = dict(manifest.quotas)

    p_w = x_rows @ w
    p_pl = x_rows @ v_pl

    ctrl_names = p4_pipe._CONTROLS.get(set_name, ())
    controls = (
        np.asarray(
            [[float(it[col]) for col in ctrl_names] for it in items],
            dtype=np.float64,
        )
        if ctrl_names
        else None
    )

    def _make_items(
        scores: npt.NDArray[np.float64],
        mask: npt.NDArray[np.bool_],
        *,
        with_controls: bool = False,
    ) -> ps.Items:
        return ps.Items(
            score=scores[mask],
            count=counts[mask],
            category=cats[mask],
            image=img_arr[mask],
            controls=(
                controls[mask]
                if (with_controls and controls is not None)
                else None
            ),
        )

    draws = ps.image_draws(set_imgs.ids, replicates)
    rank_w = _make_items(p_w, rank_mask)
    rho_val = ps.rho_wc(rank_w, quotas)
    rho_reps = ps.replicate_values(
        lambda it: ps.rho_wc(it, quotas), draws, rank_w
    )

    def _rank_rho_vec(values: npt.NDArray[Any]) -> float:
        val = ps.rho_wc(
            ps.Items(
                score=np.asarray(values, dtype=np.float64),
                count=counts[rank_mask],
                category=cats[rank_mask],
                image=img_arr[rank_mask],
            ),
            quotas,
        )
        return math.nan if val is None else val

    bands = sensitivity.null_bands(
        x_rows[rank_mask],
        _rank_rho_vec,
        side.captions["w"].x,
        side.captions["w"].n,
        side.captions["w"].groups,
        n_samples=null_samples,
        seed=seed,
    )
    q95 = dict(zip(p4_dec.NULL_BANDS, bands.as_tuple(), strict=True))
    t2_pass = rho_val is not None and all(
        b is not None and abs(rho_val) > b for b in q95.values()
    )

    a12_w_rec: dict[str, Any] | None = None
    a12_pl_rec: dict[str, Any] | None = None
    if bool(bound_mask.any()):
        bound_w = _make_items(p_w, bound_mask)
        bound_pl = _make_items(p_pl, bound_mask)
        a12_w_val = ps.a12(bound_w, quotas)
        a12_w_reps = ps.replicate_values(
            lambda it: ps.a12(it, quotas), draws, bound_w
        )
        a12_pl_val = ps.a12(bound_pl, quotas)
        a12_pl_reps = ps.replicate_values(
            lambda it: ps.a12(it, quotas), draws, bound_pl
        )
        a12_w_rec = _boot_estimate(a12_w_val, a12_w_reps)
        a12_pl_rec = _boot_estimate(a12_pl_val, a12_pl_reps)

    partial_rec: dict[str, Any] | None = None
    if controls is not None:
        part_items = _make_items(p_w, rank_mask, with_controls=True)
        part_val = ps.partial_wc(part_items, quotas)
        part_reps = ps.replicate_values(
            lambda it: ps.partial_wc(it, quotas), draws, part_items
        )
        partial_rec = _boot_estimate(part_val, part_reps)

    return {
        "rho_wc_w": _boot_estimate(rho_val, rho_reps),
        "null_q95": q95,
        "t1_pass": rho_val is not None and rho_val >= p4_dec.MIN_RHO,
        "t2_pass": t2_pass,
        "a12_w": a12_w_rec,
        "a12_plural": a12_pl_rec,
        "partial_wc_w": partial_rec,
    }


def evaluate_fixed_axis_bridge(
    encoder: p4_pipe.Encoder,
    *,
    manifests: Mapping[str, p4_pipe.Manifest],
    images: Mapping[str, p4_pipe.SetImages],
    replicates: int = 2000,
    null_samples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluates Phase 1-4 fixed caption-axis `w` and `A_12` on an encoder.

    Args:
        encoder: Frozen or adapted dual encoder.
        manifests: Phase 4 manifests (`coco-fresh`, `pixmo-points`).
        images: Matching `SetImages` unit embeddings for each manifest.
        replicates: Bootstrap replicates for `rho_wc`, `A_12`, `partial_wc`.
        null_samples: Null band draws for T2 significance check.
        seed: Random seed for null bands.

    Returns:
        Dict with `text_scalars` and per-set `rho_wc_w`, `null_q95`, `t1`,
        `t2`, `a12_w`, `a12_plural`, and `partial_wc_w`.
    """
    raw_caps = encoder.embed_texts(p4_pipe.caption_texts())
    side = p4_pipe.text_side(raw_caps)
    w = side.directions["w"]
    v_pl = side.directions["v_pl"]

    sets_out: dict[str, dict[str, Any]] = {}
    for set_name, manifest in manifests.items():
        if set_name not in images:
            continue
        sets_out[set_name] = _eval_single_axis_set(
            set_name=set_name,
            manifest=manifest,
            set_imgs=images[set_name],
            w=w,
            v_pl=v_pl,
            side=side,
            replicates=replicates,
            null_samples=null_samples,
            seed=seed,
        )

    return {
        "text_scalars": {k: _safe_float(v) for k, v in side.scalars.items()},
        "sets": sets_out,
    }


def benchmark_inference_latency(
    base_encoder: p4_pipe.Encoder,
    merged_encoder: p4_pipe.Encoder,
    *,
    sample_images: Sequence[Image.Image],
    sample_texts: Sequence[str],
    warmup: int = 5,
    iters: int = 50,
    device: str = "cuda",
) -> dict[str, Any]:
    """Benchmarks matched image and text inference latency for base vs merged.

    Args:
        base_encoder: Frozen base encoder.
        merged_encoder: Physically merged CASP encoder.
        sample_images: Batch of RGB PIL images.
        sample_texts: Batch of caption strings.
        warmup: Untimed warmup iterations.
        iters: Timed iterations.
        device: Torch device (`cuda` synchronizes around timing).

    Returns:
        Mean and median milliseconds per batch for image and text towers plus
        merged-to-base latency ratios.
    """
    use_cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()

    def _time_fn(fn: Any) -> dict[str, float]:
        for _ in range(warmup):
            fn()
        if use_cuda:
            torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            if use_cuda:
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "std_ms": float(arr.std()),
        }

    base_im = _time_fn(lambda: base_encoder.embed_images(sample_images))
    merged_im = _time_fn(lambda: merged_encoder.embed_images(sample_images))
    base_tx = _time_fn(lambda: base_encoder.embed_texts(sample_texts))
    merged_tx = _time_fn(lambda: merged_encoder.embed_texts(sample_texts))

    return {
        "batch_images": len(sample_images),
        "batch_texts": len(sample_texts),
        "warmup": warmup,
        "iters": iters,
        "image_base": base_im,
        "image_merged": merged_im,
        "image_ratio_median": (
            merged_im["median_ms"] / max(base_im["median_ms"], 1e-9)
        ),
        "text_base": base_tx,
        "text_merged": merged_tx,
        "text_ratio_median": (
            merged_tx["median_ms"] / max(base_tx["median_ms"], 1e-9)
        ),
    }


def fit_and_score_matched_probes(
    *,
    fit_set: phase5_s2.CellSet,
    d_a_set: phase5_s2.CellSet,
    d_a_quotas: Mapping[str, int],
    eval_sets: Mapping[str, tuple[phase5_s2.CellSet, Mapping[str, int]]],
    text_embeddings: Mapping[str, npt.ArrayLike],
    device: str = "cuda",
    hnl_epochs: int = phase5_s2.HNL_EPOCHS,
    hnl_learning_rates: Sequence[float] = phase5_s2.HNL_LEARNING_RATES,
) -> dict[str, Any]:
    """Fits `H_lin` and `H_nl` on `fit_set` (tuned on `d_a_set`) and scores.

    Args:
        fit_set: Fitting cells and cached features.
        d_a_set: Validation cells for alpha / LR / epoch selection.
        d_a_quotas: Quota map for `d_a_set`.
        eval_sets: Map from endpoint name (`T1`, `T3`, `T3_5cat`) to
            `(CellSet, quotas)`.
        text_embeddings: Frozen category text embeddings for `H_nl`.
        device: Torch device for `H_nl` training and scoring.
        hnl_epochs: Epochs per learning rate for `H_nl`.
        hnl_learning_rates: Learning-rate grid for `H_nl`.

    Returns:
        Dict with `n_fit_cells`, `h_lin`, and `h_nl` selection metadata and
        per-endpoint `rho_wc` / `a_adj` scores.
    """
    h_lin = phase5_s2.fit_ridge("lin", fit_set, d_a_set, d_a_quotas)
    lin_eval: dict[str, dict[str, float | None]] = {}
    for name, (ev_set, ev_quotas) in eval_sets.items():
        scores = h_lin.scores(ev_set)
        items = ev_set.items(scores)
        lin_eval[name] = {
            "rho_wc": _safe_float(ps.rho_wc(items, ev_quotas)),
            "a_adj": _safe_float(ps.a_adj(items, ev_quotas)),
        }

    h_mid = phase5_s2.fit_ridge("mid", fit_set, d_a_set, d_a_quotas)
    mid_eval: dict[str, dict[str, float | None]] = {}
    for name, (ev_set, ev_quotas) in eval_sets.items():
        scores = h_mid.scores(ev_set)
        items = ev_set.items(scores)
        mid_eval[name] = {
            "rho_wc": _safe_float(ps.rho_wc(items, ev_quotas)),
            "a_adj": _safe_float(ps.a_adj(items, ev_quotas)),
        }

    h_nl = phase5_s2.fit_hnl(
        fit_set,
        d_a_set,
        text_embeddings,
        d_a_quotas,
        device=device,
        learning_rates=hnl_learning_rates,
        epochs=hnl_epochs,
    )
    nl_eval: dict[str, dict[str, float | None]] = {}
    for name, (ev_set, ev_quotas) in eval_sets.items():
        scores = phase5_s2.hnl_scores(
            h_nl.head, ev_set, text_embeddings, device
        )
        items = ev_set.items(scores)
        nl_eval[name] = {
            "rho_wc": _safe_float(ps.rho_wc(items, ev_quotas)),
            "a_adj": _safe_float(ps.a_adj(items, ev_quotas)),
        }

    return {
        "n_fit_cells": len(fit_set.rows),
        "n_fit_images": len(np.unique(fit_set.cells.image_id)),
        "h_lin": {
            "alpha": float(h_lin.alpha),
            "d_a_rho_wc": float(h_lin.d_a),
            "eval": lin_eval,
        },
        "h_mid": {
            "alpha": float(h_mid.alpha),
            "d_a_rho_wc": float(h_mid.d_a),
            "eval": mid_eval,
        },
        "h_nl": {
            "learning_rate": float(h_nl.learning_rate),
            "epoch": int(h_nl.epoch),
            "d_a_rho_wc": float(h_nl.d_a),
            "eval": nl_eval,
        },
    }
