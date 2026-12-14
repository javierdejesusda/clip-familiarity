"""Tests for Phase 7 diagnostics: merge, params, dhash, axis, and probes."""

from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any
from typing import cast

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

from clipfam import phase4_pipeline as p4_pipe
from clipfam import phase5_s2
from clipfam import phase6_casp as casp
from clipfam import phase7_diagnostics as diag7


class _TinyAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)


class _TinyMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, 2 * width, bias=False)
        self.fc2 = nn.Linear(2 * width, width, bias=False)


class _TinyVisionBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyAttention(width)
        self.mlp = _TinyMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.attn.qkv(x)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.attn.proj(q)
        out: torch.Tensor = x + self.mlp.fc2(torch.relu(self.mlp.fc1(x)))
        return out


class _TinyTextAttn(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.in_proj_weight = nn.Parameter(torch.randn(3 * width, width) * 0.05)
        self.out_proj = nn.Linear(width, width, bias=False)


class _TinyTextMlp(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 2 * width, bias=False)
        self.c_proj = nn.Linear(2 * width, width, bias=False)


class _TinyTextBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.attn = _TinyTextAttn(width)
        self.mlp = _TinyTextMlp(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = torch.nn.functional.linear(x, self.attn.in_proj_weight)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.attn.out_proj(q)
        out: torch.Tensor = x + self.mlp.c_proj(torch.relu(self.mlp.c_fc(x)))
        return out


class _TinySiglip(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.width = width
        self.visual = nn.Module()
        trunk = nn.Module()
        trunk.blocks = nn.ModuleList([_TinyVisionBlock(width)])
        trunk.attn_pool = nn.Linear(width, width, bias=False)
        self.visual.trunk = trunk
        self.text = nn.Module()
        transformer = nn.Module()
        transformer.resblocks = nn.ModuleList([_TinyTextBlock(width)])
        self.text.transformer = transformer

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        trunk: Any = self.visual.trunk
        h = x
        for block in trunk.blocks:
            h = block(h)
        return cast(torch.Tensor, trunk.attn_pool(h))

    def encode_text(self, x: torch.Tensor) -> torch.Tensor:
        transformer: Any = self.text.transformer
        h = x
        for block in transformer.resblocks:
            h = block(h)
        return h


def test_merge_casp_weights_removes_parametrizations_and_matches_outputs() -> (
    None
):
    torch.manual_seed(7)
    model = _TinySiglip(width=8)
    base_param_count = sum(p.numel() for p in model.parameters())
    handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)

    with torch.no_grad():
        for _name, mod in model.named_modules():
            if isinstance(mod, casp.CaspLoraDelta):
                mod.lora_b.fill_(0.15)
        for p in model.get_submodule("visual.trunk.attn_pool").parameters():
            p.add_(0.1)

    state = casp.casp_state_dict(model, handle)
    casp.apply_wise_ft(model, handle, state, alpha_vis=0.9, alpha_text=1.0)

    x_im = torch.randn(4, 8)
    x_tx = torch.randn(4, 8)
    with torch.no_grad():
        unmerged_im = model.encode_image(x_im).clone()
        unmerged_tx = model.encode_text(x_tx).clone()

    removed = diag7.merge_casp_weights(
        model, handle, state, alpha_vis=0.9, alpha_text=1.0
    )

    assert removed == 8
    assert not any(
        isinstance(mod, casp.CaspLoraDelta) for mod in model.modules()
    )
    assert not any(parametrize.is_parametrized(m) for m in model.modules())
    assert sum(p.numel() for p in model.parameters()) == base_param_count
    with torch.no_grad():
        merged_im = model.encode_image(x_im)
        merged_tx = model.encode_text(x_tx)
    assert torch.allclose(merged_im, unmerged_im, atol=1e-6)
    assert torch.allclose(merged_tx, unmerged_tx, atol=1e-6)


def test_count_casp_parameters_reports_exact_component_breakdown() -> None:
    model = _TinySiglip(width=8)
    base_total = sum(p.numel() for p in model.parameters())
    handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0, seed=0)
    head = casp.SpatialDensityHead(width=8, hidden=16)

    counts = diag7.count_casp_parameters(model, handle, head)

    assert counts["base_total"] == base_total
    assert counts["attn_pool"] == 64
    assert counts["vision_lora"] > 0
    assert counts["text_lora"] > 0
    assert counts["density_head"] == sum(p.numel() for p in head.parameters())
    assert counts["trainable_inference_backbone"] == (
        counts["attn_pool"] + counts["vision_lora"] + counts["text_lora"]
    )
    assert counts["trainable_total"] == (
        counts["trainable_inference_backbone"] + counts["density_head"]
    )
    assert counts["merged_inference_total"] == base_total


def test_compute_dhash_overlap_counts_exact_and_near_matches() -> None:
    t4_hashes = {
        "img_a": "0000000000000000",
        "img_b": "000000000000000f",  # hamming 4 from 0
        "img_c": "ffffffffffffffff",
    }
    ref_entries = [
        {"benchmark": "tallyqa-simple", "dhash": "0000000000000000"},
        {"benchmark": "tallyqa-simple", "dhash": "0000000000000007"},
        {"benchmark": "countbench", "dhash": "aaaaaaaaaaaaaaaa"},
    ]

    report = diag7.compute_dhash_overlap(t4_hashes, ref_entries, max_distance=4)

    assert report["t4_count"] == 3
    assert report["max_distance"] == 4
    tq = report["by_benchmark"]["tallyqa-simple"]
    assert tq["reference_count"] == 2
    assert tq["exact_d0"] == 1
    assert tq["near_le_max"] == 2
    assert tq["near_fraction"] == pytest.approx(2.0 / 3.0)
    cb = report["by_benchmark"]["countbench"]
    assert cb["exact_d0"] == 0
    assert cb["near_le_max"] == 0
    assert report["any_benchmark_exact_d0"] == 1
    assert report["any_benchmark_near_le_max"] == 2


def test_evaluate_fixed_axis_bridge_scores_w_and_a12() -> None:
    rng = np.random.default_rng(11)
    dim = 12
    true_axis = np.zeros(dim, dtype=np.float64)
    true_axis[0] = 1.0
    caption_list = p4_pipe.caption_texts()

    class _SyntheticEncoder:
        def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
            rows = []
            for idx, text in enumerate(texts):
                vec = rng.normal(scale=0.05, size=dim)
                low = text.lower()
                for n_val, word in enumerate(
                    (
                        "one",
                        "two",
                        "three",
                        "four",
                        "five",
                        "six",
                        "seven",
                        "eight",
                        "nine",
                        "ten",
                    ),
                    start=1,
                ):
                    if (
                        f" {word} " in f" {low} "
                        or low.startswith(f"{word} ")
                        or f" {n_val} " in f" {low} "
                        or low.startswith(f"{n_val} ")
                    ):
                        vec[0] += float(n_val)
                        vec[1] += float(11 - n_val)
                vec[2] += 0.01 * (idx % 5)
                rows.append(vec)
            return np.asarray(rows, dtype=np.float32)

        def embed_images(self, images: Iterable[Image.Image]) -> np.ndarray:
            del images
            return np.zeros((0, dim), dtype=np.float32)

        def logit_scale(self) -> float:
            return 100.0

    # Build minimal synthetic ranking + boundary manifest and embeddings.
    items = []
    img_rows = []
    img_ids = []
    img_idx = 0
    for cat in ("cat", "dog"):
        for n_val in (1, 2, 3, 4, 5):
            for rep in range(3):
                iid = f"{cat}_{n_val}_{rep}"
                img_ids.append(iid)
                vec = rng.normal(scale=0.05, size=dim)
                vec[0] = float(n_val)
                vec[1] = float(11 - n_val)
                vec = vec / np.linalg.norm(vec)
                img_rows.append(vec)
                items.append(
                    {
                        "image_id": iid,
                        "category": cat,
                        "count": n_val,
                        "ranking": n_val >= 2,
                        "boundary": n_val in (1, 2),
                        "item_area": 0.1,
                        "n_other": 1.0,
                        "mean_gradient": 0.2,
                        "jpeg_bpp": 1.0,
                        "cover": 0.2,
                        "has_crowd": 0,
                    }
                )
                img_idx += 1

    manifest = p4_pipe.Manifest(
        set_name="coco-fresh",
        status="available",
        quotas={"cat": 12, "dog": 12},
        items=tuple(items),
        sha256="a" * 64,
    )
    set_images = p4_pipe.SetImages(
        ids=np.array(img_ids),
        x=np.asarray(img_rows, dtype=np.float64),
        key="k",
    )

    res = diag7.evaluate_fixed_axis_bridge(
        _SyntheticEncoder(),
        manifests={"coco-fresh": manifest},
        images={"coco-fresh": set_images},
        replicates=50,
        null_samples=20,
        seed=0,
    )

    assert len(caption_list) == 7512
    assert res["text_scalars"]["cos_aa_bb"] > 0.9
    cf = res["sets"]["coco-fresh"]
    assert cf["rho_wc_w"]["value"] > 0.8
    assert cf["a12_w"]["value"] > 0.8
    assert "null_q95" in cf


def test_fit_matched_data_probes_fits_hlin_and_hnl_on_synthetic_cells() -> None:
    rng = np.random.default_rng(42)
    width = 8
    dim = 6
    n_imgs = 40
    img_ids = np.arange(n_imgs)
    counts = rng.integers(2, 11, size=n_imgs)

    # Encode log2(count) linearly on the unit sphere and in patch tokens.
    final = rng.normal(scale=0.05, size=(n_imgs, dim))
    final[:, 0] += np.log2(counts)
    final[:, 1] += 4.0 - np.log2(counts)
    tokens = rng.normal(scale=0.05, size=(n_imgs, 3, 4, width)).astype(
        np.float16
    )
    for idx in range(n_imgs):
        tokens[idx, :, :, 0] += np.float16(np.log2(counts[idx]))
        tokens[idx, :, :, 1] += np.float16(4.0 - np.log2(counts[idx]))
    block_means = tokens.astype(np.float32).mean(axis=2)

    feats = phase5_s2.Features(
        tokens=tokens,
        block_means=block_means,
        final=final.astype(np.float32),
        image_ids=img_ids,
    )
    cats = np.array(["cat" if i % 2 == 0 else "dog" for i in range(n_imgs)])
    fit_cells = phase5_s2.CellTable(cats[:24], counts[:24], img_ids[:24])
    da_cells = phase5_s2.CellTable(cats[24:32], counts[24:32], img_ids[24:32])
    eval_cells = phase5_s2.CellTable(cats[32:], counts[32:], img_ids[32:])
    quotas = {"cat": 4, "dog": 4}
    text_emb = {
        "cat": np.eye(dim, dtype=np.float32)[0],
        "dog": np.eye(dim, dtype=np.float32)[1],
    }

    out = diag7.fit_and_score_matched_probes(
        fit_set=phase5_s2.CellSet(feats, fit_cells),
        d_a_set=phase5_s2.CellSet(feats, da_cells),
        d_a_quotas=quotas,
        eval_sets={"T1": (phase5_s2.CellSet(feats, eval_cells), quotas)},
        text_embeddings=text_emb,
        device="cpu",
        hnl_epochs=3,
        hnl_learning_rates=(1e-2,),
    )

    assert out["n_fit_cells"] == 24
    assert out["h_lin"]["eval"]["T1"]["rho_wc"] > 0.5
    assert out["h_mid"]["eval"]["T1"]["rho_wc"] > 0.5
    assert out["h_nl"]["eval"]["T1"]["rho_wc"] > 0.3
    assert out["h_mid"]["exploratory"] is True
    assert out["h_lin"]["elapsed_s"] >= 0.0
    assert out["h_nl"]["elapsed_s"] >= 0.0


def test_fit_matched_data_probes_emits_incremental_progress() -> None:
    rng = np.random.default_rng(7)
    n_imgs = 30
    img_ids = np.arange(n_imgs)
    counts = rng.integers(2, 11, size=n_imgs)
    final = rng.normal(scale=0.05, size=(n_imgs, 6))
    final[:, 0] += np.log2(counts)
    tokens = rng.normal(scale=0.05, size=(n_imgs, 3, 4, 8)).astype(np.float16)
    block_means = tokens.astype(np.float32).mean(axis=2)
    feats = phase5_s2.Features(
        tokens=tokens,
        block_means=block_means,
        final=final.astype(np.float32),
        image_ids=img_ids,
    )
    cats = np.array(["cat" if i % 2 == 0 else "dog" for i in range(n_imgs)])
    fit_cells = phase5_s2.CellTable(cats[:18], counts[:18], img_ids[:18])
    da_cells = phase5_s2.CellTable(cats[18:24], counts[18:24], img_ids[18:24])
    ev_cells = phase5_s2.CellTable(cats[24:], counts[24:], img_ids[24:])
    quotas = {"cat": 3, "dog": 3}
    text_emb = {
        "cat": np.eye(6, dtype=np.float32)[0],
        "dog": np.eye(6, dtype=np.float32)[1],
    }
    snapshots: list[tuple[bool, bool, bool]] = []

    def _on_progress(partial: dict[str, Any]) -> None:
        snapshots.append(
            (
                partial.get("h_lin") is not None,
                partial.get("h_mid") is not None,
                partial.get("h_nl") is not None,
            )
        )

    diag7.fit_and_score_matched_probes(
        fit_set=phase5_s2.CellSet(feats, fit_cells),
        d_a_set=phase5_s2.CellSet(feats, da_cells),
        d_a_quotas=quotas,
        eval_sets={"T1": (phase5_s2.CellSet(feats, ev_cells), quotas)},
        text_embeddings=text_emb,
        device="cpu",
        hnl_epochs=1,
        hnl_learning_rates=(1e-2,),
        on_progress=_on_progress,
    )

    assert snapshots == [
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ]


def test_summarize_ranking_endpoint_computes_cis_and_mrr() -> None:
    from clipfam.analysis import phase4_stats as ps

    rng = np.random.default_rng(13)
    cats = []
    counts = []
    imgs = []
    scores = []
    sims = []
    ctrls = []
    for cat in ("cat", "dog"):
        for n_val in range(2, 11):
            for rep in range(2):
                cats.append(cat)
                counts.append(n_val)
                imgs.append(f"{cat}_{n_val}_{rep}")
                scores.append(float(n_val) + float(rng.normal(scale=0.1)))
                row = np.full(9, -1.0, dtype=np.float64)
                row[n_val - 2] = 1.0
                sims.append(row)
                ctrls.append([0.1, 1.0, 0.2, 1.0])
    items = ps.Items(
        score=np.asarray(scores, dtype=np.float64),
        count=np.asarray(counts, dtype=np.int64),
        category=np.asarray(cats, dtype=np.str_),
        image=np.asarray(imgs),
        controls=np.asarray(ctrls, dtype=np.float64),
    )
    sim_arr = np.asarray(sims, dtype=np.float64)
    quotas = {"cat": 18, "dog": 18}

    summary = diag7.summarize_ranking_endpoint(
        items,
        sim_arr,
        quotas,
        replicates=50,
        include_partial=True,
        include_mrr=True,
    )

    assert summary["rho_wc"]["value"] > 0.9
    assert summary["rho_wc"]["low"] <= summary["rho_wc"]["value"]
    assert summary["a_adj"]["value"] > 0.9
    assert summary["partial_wc"]["value"] > 0.8
    assert summary["exact_acc"] == pytest.approx(1.0)
    assert summary["count_aware_mrr"] == pytest.approx(1.0)


def test_fixed_axis_bridge_partial_wc_full_ranking_and_optional_boundary() -> (
    None
):
    rng = np.random.default_rng(19)
    dim = 12

    class _SyntheticEncoder:
        def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
            rows = []
            for idx, text in enumerate(texts):
                vec = rng.normal(scale=0.05, size=dim)
                low = text.lower()
                for n_val, word in enumerate(
                    (
                        "one",
                        "two",
                        "three",
                        "four",
                        "five",
                        "six",
                        "seven",
                        "eight",
                        "nine",
                        "ten",
                    ),
                    start=1,
                ):
                    if (
                        f" {word} " in f" {low} "
                        or low.startswith(f"{word} ")
                        or f" {n_val} " in f" {low} "
                        or low.startswith(f"{n_val} ")
                    ):
                        vec[0] += float(n_val)
                        vec[1] += float(11 - n_val)
                vec[2] += 0.01 * (idx % 5)
                rows.append(vec)
            return np.asarray(rows, dtype=np.float32)

        def embed_images(self, images: Iterable[Image.Image]) -> np.ndarray:
            del images
            return np.zeros((0, dim), dtype=np.float32)

        def logit_scale(self) -> float:
            return 100.0

    # All coco-fresh items have cover=0.8 (above PROMINENCE_LOW=0.15) so an
    # erroneous prominence filter would drop every item and return None.
    coco_items = []
    pixmo_items = []
    img_rows = []
    img_ids = []
    for cat in ("cat", "dog"):
        for n_val in (2, 3, 4, 5):
            for rep in range(3):
                iid = f"{cat}_{n_val}_{rep}"
                img_ids.append(iid)
                vec = rng.normal(scale=0.05, size=dim)
                vec[0] = float(n_val)
                vec[1] = float(11 - n_val)
                vec = vec / np.linalg.norm(vec)
                img_rows.append(vec)
                coco_items.append(
                    {
                        "image_id": iid,
                        "category": cat,
                        "count": n_val,
                        "ranking": True,
                        "boundary": False,
                        "item_area": float(rng.uniform(0.05, 0.3)),
                        "n_other": float(rng.integers(0, 5)),
                        "mean_gradient": float(rng.uniform(0.1, 0.9)),
                        "jpeg_bpp": float(rng.uniform(0.5, 2.0)),
                        "cover": 0.8,
                        "has_crowd": 1,
                    }
                )
                pixmo_items.append(
                    {
                        "image_id": iid,
                        "category": cat,
                        "count": n_val,
                        "ranking": True,
                        "boundary": False,
                        "n_labels_other": float(rng.integers(0, 5)),
                        "mean_gradient": float(rng.uniform(0.1, 0.9)),
                        "jpeg_bpp": float(rng.uniform(0.5, 2.0)),
                    }
                )

    coco_manifest = p4_pipe.Manifest(
        set_name="coco-fresh",
        status="available",
        quotas={"cat": 12, "dog": 12},
        items=tuple(coco_items),
        sha256="a" * 64,
    )
    pixmo_manifest = p4_pipe.Manifest(
        set_name="pixmo-points",
        status="available",
        quotas={"cat": 12, "dog": 12},
        items=tuple(pixmo_items),
        sha256="b" * 64,
    )
    set_images = p4_pipe.SetImages(
        ids=np.array(img_ids),
        x=np.asarray(img_rows, dtype=np.float64),
        key="k",
    )

    res = diag7.evaluate_fixed_axis_bridge(
        _SyntheticEncoder(),
        manifests={
            "coco-fresh": coco_manifest,
            "pixmo-points": pixmo_manifest,
        },
        images={"coco-fresh": set_images, "pixmo-points": set_images},
        replicates=20,
        null_samples=10,
        seed=0,
    )

    cf = res["sets"]["coco-fresh"]
    assert cf["partial_wc_w"]["value"] is not None
    assert cf["partial_wc_w"]["value"] > 0.5
    assert cf["a12_w"] is None
    assert cf["a12_plural"] is None
    pm = res["sets"]["pixmo-points"]
    assert pm["rho_wc_w"]["value"] > 0.5
    assert pm["a12_w"] is None
