"""Unit tests for Phase 6B CASP runner and Stage 6C confirmatory evaluator."""

from collections.abc import Iterable
from collections.abc import Sequence
import io
import json
import pathlib
import tarfile
from typing import Any
import zipfile

import numpy as np
import numpy.typing as npt
from PIL import Image
import pytest
import torch
from torch import nn

from clipfam import countbench
from clipfam import near_index
from clipfam import phase4_registry as p4
from clipfam import phase5_guards as guards
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_replay as p5_replay
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_casp as casp
from clipfam import phase6_data as data6
from clipfam import phase6_train_run as run6
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_step_b_decision as dec_b


def _make_pattern_bytes(seed: int, size: tuple[int, int] = (64, 64)) -> bytes:
    """Generates a deterministic textured RGB JPEG with a unique dhash."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    # Add coarse low-frequency structure so dhash separates seeds cleanly.
    yy, xx = np.meshgrid(
        np.linspace(0, 1, size[1]), np.linspace(0, 1, size[0]), indexing="ij"
    )
    freq_x = 1.0 + (seed % 5)
    freq_y = 1.0 + ((seed // 5) % 5)
    phase = (seed * 0.73) % (2.0 * np.pi)
    wave = 127.5 + 110.0 * np.sin(
        2.0 * np.pi * (freq_x * xx + freq_y * yy) + phase
    )
    arr = np.clip(0.8 * wave[:, :, None] + 0.2 * arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_wds_tar(entries: Sequence[tuple[str, bytes, str]]) -> bytes:
    """Packs `(key, jpg_bytes, caption)` tuples into a WebDataset tar."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for key, jpg, cap in entries:
            for suffix, payload in (("jpg", jpg), ("txt", cap.encode("utf-8"))):
                info = tarfile.TarInfo(name=f"{key}.{suffix}")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_extract_coco_grounded_and_crops_enforces_allowed_and_crowd() -> None:
    instances: dict[str, dict[str, Any]] = {
        "train2017": {
            "categories": [
                {"id": 1, "name": "dog"},
                {"id": 2, "name": "cat"},
            ],
            "images": [
                {"id": 10, "width": 200, "height": 100, "file_name": "10.jpg"},
                {"id": 11, "width": 200, "height": 100, "file_name": "11.jpg"},
                {"id": 12, "width": 200, "height": 100, "file_name": "12.jpg"},
                {"id": 13, "width": 200, "height": 100, "file_name": "13.jpg"},
                {"id": 14, "width": 200, "height": 100, "file_name": "14.jpg"},
            ],
            "annotations": [
                # Image 10 (allowed): 2 clean dogs -> GroundedCell
                {
                    "image_id": 10,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [20.0, 10.0, 40.0, 20.0],
                },
                {
                    "image_id": 10,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [100.0, 50.0, 40.0, 20.0],
                },
                # Image 11 (allowed): 2 dogs + 1 iscrowd dog -> excluded!
                {
                    "image_id": 11,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [10.0, 10.0, 40.0, 40.0],
                },
                {
                    "image_id": 11,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [60.0, 10.0, 40.0, 40.0],
                },
                {
                    "image_id": 11,
                    "category_id": 1,
                    "iscrowd": 1,
                    "bbox": [0.0, 0.0, 50.0, 50.0],
                },
                # Image 12 (NOT allowed): 3 clean dogs -> excluded!
                {
                    "image_id": 12,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [10.0, 10.0, 30.0, 30.0],
                },
                {
                    "image_id": 12,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [50.0, 10.0, 30.0, 30.0],
                },
                {
                    "image_id": 12,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [90.0, 10.0, 30.0, 30.0],
                },
                # Image 13 (allowed): 1 clean dog crop -> CropBox
                {
                    "image_id": 13,
                    "category_id": 1,
                    "iscrowd": 0,
                    "bbox": [40.0, 20.0, 60.0, 50.0],
                },
                # Image 14 (allowed): 1 tiny cat (10x10) -> rejected from crops
                {
                    "image_id": 14,
                    "category_id": 2,
                    "iscrowd": 0,
                    "bbox": [10.0, 10.0, 10.0, 10.0],
                },
            ],
        },
        "val2017": {"categories": [], "images": [], "annotations": []},
    }
    cells, crops = run6.extract_coco_grounded_and_crops(
        instances,
        allowed_image_ids={10, 11, 13, 14},
        categories={"dog", "cat"},
        max_crops_per_category=10,
    )
    assert len(cells) == 1
    assert cells[0].image_id == 10
    assert cells[0].category == "dog"
    assert cells[0].count == 2
    assert cells[0].centers[0] == pytest.approx((40.0 / 200.0, 20.0 / 100.0))
    assert cells[0].centers[1] == pytest.approx((120.0 / 200.0, 60.0 / 100.0))
    assert "dog" in crops
    assert any(c.image_id == 13 for c in crops["dog"])
    assert "cat" not in crops or len(crops["cat"]) == 0


def test_iter_coco_natural_captions_filters_allowed_and_valid(
    tmp_path: pathlib.Path,
) -> None:
    zip_path = tmp_path / "annotations_trainval2017.zip"
    train_caps = {
        "annotations": [
            {"image_id": 100, "id": 1, "caption": "Four dogs sit on grass."},
            {"image_id": 100, "id": 2, "caption": "Four dogs sit on grass."},
            {"image_id": 100, "id": 3, "caption": "Two cats and three dogs."},
            {"image_id": 100, "id": 4, "caption": "A sunny park."},
            {"image_id": 200, "id": 5, "caption": "Five birds in a tree."},
        ]
    }
    val_caps = {
        "annotations": [
            {"image_id": 101, "id": 6, "caption": "There are seven apples."},
        ]
    }
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "annotations/captions_train2017.json", json.dumps(train_caps)
        )
        archive.writestr(
            "annotations/captions_val2017.json", json.dumps(val_caps)
        )
    blobs = {100: _make_pattern_bytes(100), 101: _make_pattern_bytes(101)}
    records = list(
        run6.iter_coco_natural_captions(
            zip_path,
            allowed_image_ids={100, 101},
            read_coco=lambda image_id: blobs[image_id],
        )
    )
    assert len(records) == 2
    counts = sorted(r.count for r in records)
    assert counts == [4, 7]
    assert all(r.source == "coco_caption" for r in records)


def test_build_phase6_replay_and_d_ret_enforces_all_closures(
    tmp_path: pathlib.Path,
) -> None:
    e6_img = _make_pattern_bytes(1)
    dev_img = _make_pattern_bytes(2)
    clean_imgs = [_make_pattern_bytes(10 + i) for i in range(12)]

    e6_idx: near_index.NearIndex[str] = near_index.NearIndex()
    e6_idx.add(p4.difference_hash(p4.decode_rgb(e6_img)), "T4:e6")
    dev_idx: near_index.NearIndex[str] = near_index.NearIndex()
    dev_idx.add(p4.difference_hash(p4.decode_rgb(dev_img)), "D:dev")

    shard_entries = [
        ("000000", e6_img, "excluded by e6"),
        ("000001", dev_img, "excluded by dev"),
        ("000002", b"not-a-jpeg", "corrupt image"),
        ("000003", clean_imgs[0], "d_ret 0"),
        ("000004", clean_imgs[0], "dup of d_ret 0"),
        ("000005", clean_imgs[1], "d_ret 1"),
        ("000006", clean_imgs[2], "d_ret 2"),
        ("000007", clean_imgs[1], "replay dup of d_ret 1"),
        ("000008", clean_imgs[3], "replay 0"),
        ("000009", clean_imgs[4], "replay 1"),
        ("000010", clean_imgs[5], "replay 2"),
        ("000011", clean_imgs[6], "replay 3"),
    ]
    shard_bytes = _make_wds_tar(shard_entries)
    opens = 0

    def opener(_name: str) -> io.BytesIO:
        nonlocal opens
        opens += 1
        return io.BytesIO(shard_bytes)

    summary = run6.build_phase6_replay_and_d_ret(
        shard_names=["cc3m-train-0000.tar"],
        open_shard=opener,
        e6_index=e6_idx,
        dev_index=dev_idx,
        out_dir=tmp_path,
        d_ret_size=3,
        replay_size=4,
    )
    assert summary.d_ret_count == 3
    assert summary.replay_count == 4
    assert opens == 1

    d_ret_samples, d_ret_hashes = run6.load_d_ret(tmp_path / "d_ret.parquet")
    assert [s.caption for s in d_ret_samples] == [
        "d_ret 0",
        "d_ret 1",
        "d_ret 2",
    ]
    assert len(d_ret_hashes) == 3

    pool = p5_b.ReplayPool(tmp_path / "replay")
    assert len(pool) == 4
    replay_caps = [s.caption for s in pool.pairs(0, 4)]
    assert replay_caps == ["replay 0", "replay 1", "replay 2", "replay 3"]

    # Second call must reuse existing artifacts without opening shards.
    summary_again = run6.build_phase6_replay_and_d_ret(
        shard_names=["cc3m-train-0000.tar"],
        open_shard=opener,
        e6_index=e6_idx,
        dev_index=dev_idx,
        out_dir=tmp_path,
        d_ret_size=3,
        replay_size=4,
    )
    assert opens == 1
    assert summary_again.d_ret_count == 3
    assert summary_again.replay_count == 4


class _DeterministicEncoder:
    """Fake dual encoder mapping count words and colors to unit vectors."""

    def __init__(self, *, dim: int = 16, perfect: bool = True) -> None:
        self.dim = dim
        self.perfect = perfect
        self.image_calls = 0
        self.text_calls = 0

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        self.image_calls += 1
        rows = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32)
            # Encode red channel mean bucket into slot 0..8
            idx = round(float(arr[:, :, 0].mean()) / 25.0) % 9
            vec = np.zeros(self.dim, dtype=np.float32)
            vec[idx] = 1.0
            vec[9] = float(arr[:, :, 1].mean()) / 255.0
            vec[10] = float(arr[:, :, 2].mean()) / 255.0
            vec /= np.linalg.norm(vec) + 1e-8
            rows.append(vec)
        return np.stack(rows) if rows else np.empty((0, self.dim), np.float32)

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        self.text_calls += 1
        words = [countbench.COUNTBENCH_COUNTS[i] for i in range(9)]
        word_map = {
            name: idx
            for idx, n in enumerate(words)
            for name in (
                {
                    2: "two",
                    3: "three",
                    4: "four",
                    5: "five",
                    6: "six",
                    7: "seven",
                    8: "eight",
                    9: "nine",
                    10: "ten",
                }[n],
            )
        }
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            low = text.lower()
            matched = False
            for w, idx in word_map.items():
                if f" {w} " in f" {low} " or low.startswith(f"{w} "):
                    vec[idx if self.perfect else (idx + 1) % 9] = 1.0
                    matched = True
                    break
            if not matched:
                # Match D_ret captions of form "color <r> <g> <b>"
                parts = low.split()
                if len(parts) == 4 and parts[0] == "color":
                    r, g, b = int(parts[1]), int(parts[2]), int(parts[3])
                    vec[round(r / 25.0) % 9] = 1.0
                    vec[9] = g / 255.0
                    vec[10] = b / 255.0
                else:
                    vec[0] = 1.0
            vec /= np.linalg.norm(vec) + 1e-8
            rows.append(vec)
        return np.stack(rows) if rows else np.empty((0, self.dim), np.float32)

    def logit_scale(self) -> float:
        return 10.0


def _solid_bytes(rgb: tuple[int, int, int]) -> bytes:
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_build_teacher_replay_cache_saves_and_reloads_unit_fp16(
    tmp_path: pathlib.Path,
) -> None:
    samples = [
        p5_replay.Sample(
            f"k{i:02d}",
            _solid_bytes((i * 25, 10 * i, 20)),
            f"color {i * 25} {10 * i} 20",
        )
        for i in range(6)
    ]
    enc = _DeterministicEncoder()
    cache_path = tmp_path / "teacher.pt"
    f0, g0 = run6.build_teacher_replay_cache(
        enc, samples, cache_path, checkpoint_pin="pin-v1", batch_size=3
    )
    assert f0.shape == (6, 16)
    assert g0.shape == (6, 16)
    assert f0.dtype == torch.float16
    assert g0.dtype == torch.float16
    assert torch.allclose(f0.float().norm(dim=-1), torch.ones(6), atol=1e-2)
    assert enc.image_calls == 1
    assert enc.text_calls == 1

    # Reload from disk without re-encoding.
    f1, g1 = run6.build_teacher_replay_cache(
        enc, samples, cache_path, checkpoint_pin="pin-v1", batch_size=3
    )
    assert enc.image_calls == 1
    assert torch.equal(f0, f1)
    assert torch.equal(g0, g1)

    # Different pin forces recomputation.
    run6.build_teacher_replay_cache(
        enc, samples, cache_path, checkpoint_pin="pin-v2", batch_size=3
    )
    assert enc.image_calls == 2


def test_cosine_lr_multiplier_warmup_and_decay() -> None:
    assert run6.cosine_lr_multiplier(0, 100, 10) == pytest.approx(0.1)
    assert run6.cosine_lr_multiplier(9, 100, 10) == pytest.approx(1.0)
    mid = run6.cosine_lr_multiplier(54, 100, 10, min_ratio=0.05)
    assert 0.45 < mid < 0.60
    end = run6.cosine_lr_multiplier(99, 100, 10, min_ratio=0.05)
    assert end == pytest.approx(0.05, abs=1e-3)


def test_evaluate_dev_suite_computes_d_nat_d_b_and_d_ret() -> None:
    enc = _DeterministicEncoder(perfect=True)
    d_nat = []
    for n in countbench.COUNTBENCH_COUNTS:
        idx = n - 2
        blob = _solid_bytes((idx * 25, 0, 0))
        word = {
            2: "two",
            3: "three",
            4: "four",
            5: "five",
            6: "six",
            7: "seven",
            8: "eight",
            9: "nine",
            10: "ten",
        }[n]
        cap = f"there are {word} dogs here"
        cands = countbench.candidate_captions(cap, n)
        d_nat.append(
            data6.NaturalItem(
                key=f"nat:{n}",
                image_sha256=f"{n:064x}",
                dhash=n,
                count=n,
                caption=cap,
                candidates=cands,
                source="tallyqa",
                image_bytes=blob,
            )
        )

    coco_blobs = {n: _solid_bytes(((n - 2) * 25, 0, 0)) for n in range(2, 11)}
    d_b = p5_b.ScoringSet(
        name="D_b",
        category=("dog",) * 9,
        count=tuple(range(2, 11)),
        image=tuple(range(2, 11)),
        image_ids=tuple(range(2, 11)),
        image_sha256=tuple(f"{n:064x}" for n in range(2, 11)),
        read=lambda image_id: coco_blobs[int(image_id)],
        plurals=p5_reg.PLURALS,
        quotas={"dog": 1},
    )
    d_ret_imgs = [
        p4.decode_rgb(_solid_bytes((i * 25, 10 * i, 15 * i))) for i in range(5)
    ]
    d_ret_caps = [f"color {i * 25} {10 * i} {15 * i}" for i in range(5)]

    metrics = run6.evaluate_dev_suite(
        enc,
        d_nat=d_nat,
        d_b=d_b,
        d_ret_images=d_ret_imgs,
        d_ret_captions=d_ret_caps,
    )
    assert metrics.d_nat_top1 == pytest.approx(1.0)
    assert metrics.d_nat_correct == 9
    assert metrics.d_b_top1 == pytest.approx(1.0)
    assert metrics.d_b_rho == pytest.approx(1.0)
    assert metrics.d_ret_r1 == pytest.approx(100.0)
    assert len(metrics.d_nat_per_count) == 9


def test_build_casp_batch_combines_sources_and_density_masks() -> None:
    rng = np.random.default_rng(0)
    coco_blob = _make_pattern_bytes(42, size=(32, 32))
    nat_blob = _make_pattern_bytes(43, size=(32, 32))
    crop_img = p4.decode_rgb(_make_pattern_bytes(44, size=(24, 24)))

    grounded = {
        "g0": run6.GroundedCell(
            image_id=500,
            category="dog",
            count=3,
            centers=((0.2, 0.3), (0.5, 0.5), (0.8, 0.7)),
        )
    }
    nat_cap = "there are five cats sitting"
    natural = {
        "n0": data6.NaturalItem(
            key="n0",
            image_sha256="a" * 64,
            dhash=123,
            count=5,
            caption=nat_cap,
            candidates=countbench.candidate_captions(nat_cap, 5),
            source="tallyqa",
            image_bytes=nat_blob,
        )
    }
    crops = {"cat": (crop_img,)}
    slots = (
        data6.SampledSlot("coco_grounded", 3, "g0"),
        data6.SampledSlot("natural", 5, "n0"),
        data6.SampledSlot("composite", 4, "cat"),
    )
    replay_samples = [
        p5_replay.Sample(f"r{i}", coco_blob, f"replay caption {i}")
        for i in range(4)
    ]

    def preprocess(img: Image.Image) -> torch.Tensor:
        resized = img.resize((4, 4))
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(arr)

    def tokenize(texts: list[str]) -> torch.Tensor:
        out = torch.zeros((len(texts), 6), dtype=torch.long)
        for i, txt in enumerate(texts):
            out[i, 0] = len(txt) % 31
        return out

    batch = run6.build_casp_batch(
        slots=slots,
        grounded_by_key=grounded,
        natural_by_key=natural,
        crops_by_category=crops,
        read_coco=lambda _id: coco_blob,
        replay_samples=replay_samples,
        teacher_f0=torch.ones((4, 16), dtype=torch.float16),
        teacher_g0=torch.ones((4, 16), dtype=torch.float16),
        preprocess=preprocess,
        tokenize=tokenize,
        grid=(4, 4),
        canvas_size=32,
        density_sigma=1.0,
        rng=rng,
    )
    assert batch.count_images.shape == (3, 3, 4, 4)
    assert batch.count_tokens.shape == (3, 9, 6)
    assert batch.count_target.tolist() == [1, 3, 2]
    assert batch.has_density.tolist() == [True, False, True]
    assert batch.density_targets.shape == (3, 16)
    assert float(batch.density_targets[0].sum()) == pytest.approx(3.0, abs=1e-4)
    assert float(batch.density_targets[1].sum()) == pytest.approx(0.0, abs=1e-6)
    assert float(batch.density_targets[2].sum()) == pytest.approx(4.0, abs=1e-4)
    assert batch.replay_images.shape == (4, 3, 4, 4)


class _TinySiglip2WithGrid(nn.Module):
    """Minimal SigLIP 2 structural twin matching open_clip TimmModel."""

    def __init__(self, width: int = 16, vocab: int = 32) -> None:
        super().__init__()
        from tests.test_phase6_casp import _TinySiglip2

        inner = _TinySiglip2(width=width, vocab=vocab)
        self.logit_scale = inner.logit_scale
        self.logit_bias = inner.logit_bias
        self.visual = inner.visual
        self.text = inner.text

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.visual.trunk.forward_head(
            self.visual.trunk.forward_features(images)
        )

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.text.embed(tokens)
        for block in self.text.transformer.resblocks:
            h = block(h)
        out: torch.Tensor = self.text.proj(h.mean(dim=1))
        return out


def test_train_casp_loop_runs_resumes_and_sweeps_wise_ft(
    tmp_path: pathlib.Path,
) -> None:
    torch.manual_seed(0)
    model = _TinySiglip2WithGrid(width=16, vocab=32)
    handle = casp.apply_casp_adapters(model, rank=4, alpha=8.0)
    head = casp.SpatialDensityHead(width=16, hidden=8)

    def make_batch(step: int) -> casp.CaspBatch:
        g = torch.Generator().manual_seed(100 + step)
        return casp.CaspBatch(
            count_images=torch.randn(4, 3, 4, 4, generator=g),
            count_tokens=torch.randint(0, 32, (4, 9, 5), generator=g),
            count_target=torch.tensor([0, 2, 5, 8]),
            query_tokens=torch.randint(0, 32, (4, 5), generator=g),
            density_targets=torch.rand(4, 16, generator=g),
            has_density=torch.tensor([True, False, True, True]),
            replay_images=torch.randn(4, 3, 4, 4, generator=g),
            replay_tokens=torch.randint(0, 32, (4, 5), generator=g),
            teacher_replay_images=torch.randn(4, 16, generator=g),
            teacher_replay_texts=torch.randn(4, 16, generator=g),
        )

    eval_calls = 0

    def eval_dev(m: nn.Module) -> run6.DevSuiteMetrics:
        nonlocal eval_calls
        eval_calls += 1
        # Deterministic metric varying slightly with vision adapter norm.
        norm = sum(
            float(p.detach().abs().mean())
            for p in m.get_submodule("visual.trunk.attn_pool").parameters()
        )
        d_nat_acc = min(0.95, 0.70 + 0.05 * (eval_calls % 4) + 0.01 * norm)
        return run6.DevSuiteMetrics(
            d_nat_top1=d_nat_acc,
            d_nat_correct=round(d_nat_acc * 90),
            d_nat_items=90,
            d_nat_per_count={str(n): d_nat_acc for n in range(2, 11)},
            d_b_top1=d_nat_acc - 0.05,
            d_b_rho=0.45,
            d_b_items=90,
            d_ret_r1=84.5,
            d_ret_hits=845,
            d_ret_items=1000,
        )

    cfg1 = run6.CaspRunConfig(
        base_name="tiny-siglip2",
        run_name="casp-test",
        steps=2,
        eval_every=2,
        save_every=2,
        micro_count=2,
        micro_replay=2,
        warmup_steps=1,
        alpha_vis_grid=(0.0, 0.5, 1.0),
        alpha_text_grid=(0.0, 1.0),
    )
    out_dir = tmp_path / "run"
    result1 = run6.train_casp_loop(
        model=model,
        handle=handle,
        density_head=head,
        batch_for_step=make_batch,
        eval_dev=eval_dev,
        config=cfg1,
        out_dir=out_dir,
        base_d_ret=85.0,
        device=torch.device("cpu"),
    )
    assert result1["final_step"] == 2
    assert (out_dir / "checkpoint-step-000002.pt").is_file()
    assert (out_dir / "selected_inference.pt").is_file()
    assert (out_dir / "wise_ft.json").is_file()

    # Inference artifact must NOT contain any training-only density_head keys.
    inf = torch.load(
        out_dir / "selected_inference.pt", map_location="cpu", weights_only=True
    )
    assert "lora" in inf
    assert "attn_pool" in inf
    assert "density_head" not in inf
    assert all("density" not in k for k in inf["lora"])

    # Resume same run to step 4.
    cfg2 = run6.CaspRunConfig(
        base_name="tiny-siglip2",
        run_name="casp-test",
        steps=4,
        eval_every=2,
        save_every=2,
        micro_count=2,
        micro_replay=2,
        warmup_steps=1,
        alpha_vis_grid=(0.0, 0.5, 1.0),
        alpha_text_grid=(0.0, 1.0),
    )
    result2 = run6.train_casp_loop(
        model=model,
        handle=handle,
        density_head=head,
        batch_for_step=make_batch,
        eval_dev=eval_dev,
        config=cfg2,
        out_dir=out_dir,
        base_d_ret=85.0,
        device=torch.device("cpu"),
    )
    assert result2["final_step"] == 4
    assert result2["resumed_from_step"] == 2
    assert (out_dir / "checkpoint-step-000004.pt").is_file()


def _synthetic_items(
    categories: Sequence[str],
    *,
    per_count: int,
    quality: float,
    seed: int,
) -> tuple[ps.Items, dict[str, int]]:
    rng = np.random.default_rng(seed)
    cats, counts, imgs, scores = [], [], [], []
    img_idx = 0
    for cat in categories:
        for n in ps.RANKING_COUNTS:
            for _ in range(per_count):
                cats.append(cat)
                counts.append(n)
                imgs.append(f"img-{img_idx}")
                scores.append(quality * np.log2(n) + float(rng.normal(0, 0.25)))
                img_idx += 1
    items = ps.Items(
        score=np.array(scores, dtype=np.float64),
        count=np.array(counts, dtype=np.int64),
        category=np.array(cats, dtype=np.str_),
        image=np.array(imgs, dtype=np.str_),
    )
    return items, {cat: per_count for cat in categories}


def test_compute_confirmatory_verdict_checks_all_sota_criteria() -> None:
    t2_truth = np.array([(i % 9) + 2 for i in range(491)], dtype=np.int64)
    t4_truth = np.array([(i % 9) + 2 for i in range(450)], dtype=np.int64)

    base_t2 = np.zeros(491, dtype=np.bool_)
    base_t2[:378] = True
    cstar_t2 = np.zeros(491, dtype=np.bool_)
    cstar_t2[:385] = True
    arm_t2_dom = np.zeros(491, dtype=np.bool_)
    arm_t2_dom[:415] = True  # >= 411 dominance and > cstar_t2 (385)
    arm_t2_stat = np.zeros(491, dtype=np.bool_)
    arm_t2_stat[:404] = True  # >= 394 statistical, < 411 dominance

    base_t4 = np.zeros(450, dtype=np.bool_)
    base_t4[:310] = True
    cstar_t4 = np.zeros(450, dtype=np.bool_)
    cstar_t4[:320] = True
    arm_t4 = np.zeros(450, dtype=np.bool_)
    arm_t4[:375] = True

    t1_cats = ("dog", "cat", "car")
    t1_base, t1_quotas = _synthetic_items(
        t1_cats, per_count=5, quality=0.3, seed=1
    )
    t1_probe, _ = _synthetic_items(t1_cats, per_count=5, quality=0.35, seed=2)
    t1_arm, _ = _synthetic_items(t1_cats, per_count=5, quality=2.5, seed=3)

    t3_cats = (
        *dec_b.TRANSFER_CATEGORIES,
        "person",
        "car",
        "chair",
        "book",
        "boat",
    )
    t3_base, t3_quotas = _synthetic_items(
        t3_cats, per_count=4, quality=0.25, seed=4
    )
    t3_probe, _ = _synthetic_items(t3_cats, per_count=4, quality=0.3, seed=5)
    t3_arm, _ = _synthetic_items(t3_cats, per_count=4, quality=2.5, seed=6)

    base_guards = guards.GuardScores(
        imagenet=guards.ImageNetScore(n_correct=42000, n_images=50000),
        flickr=guards.FlickrScore(n_hits=4300, n_captions=5000, n_images=1000),
    )
    good_guards = guards.GuardScores(
        imagenet=guards.ImageNetScore(n_correct=41800, n_images=50000),
        flickr=guards.FlickrScore(n_hits=4260, n_captions=5000, n_images=1000),
    )
    bad_guards = guards.GuardScores(
        imagenet=guards.ImageNetScore(n_correct=41200, n_images=50000),
        flickr=guards.FlickrScore(n_hits=4260, n_captions=5000, n_images=1000),
    )

    res_dom = run6.compute_confirmatory_verdict(
        arm_name="casp-r1",
        base_name="siglip2-so400m-512",
        c_star_name="fg-clip2-so400m",
        t2_truth=t2_truth,
        arm_t2_correct=arm_t2_dom,
        base_t2_correct=base_t2,
        c_star_t2_correct=cstar_t2,
        t4_truth=t4_truth,
        arm_t4_correct=arm_t4,
        base_t4_correct=base_t4,
        c_star_t4_correct=cstar_t4,
        t1_arm=t1_arm,
        t1_base=t1_base,
        t1_base_probe=t1_probe,
        t1_quotas=t1_quotas,
        t3_arm=t3_arm,
        t3_base=t3_base,
        t3_base_probe=t3_probe,
        t3_quotas=t3_quotas,
        base_guards=base_guards,
        arm_guards=good_guards,
        replicates=100,
    )
    assert res_dom["verdict"]["t2_beats_paiss_statistical"] is True
    assert res_dom["verdict"]["t2_beats_paiss_dominance"] is True
    assert res_dom["verdict"]["t2_beats_c_star"] is True
    assert res_dom["verdict"]["t4_beats_c_star"] is True
    assert res_dom["verdict"]["t1_beats_base_and_probe"] is True
    assert res_dom["verdict"]["t3_beats_base_and_probe"] is True
    assert res_dom["verdict"]["guards_hold"] is True
    assert res_dom["verdict"]["all_sota_criteria_passed"] is True
    assert res_dom["verdict"]["all_including_dominance"] is True

    # Failing ImageNet guard must fail overall verdict.
    res_bad_guard = run6.compute_confirmatory_verdict(
        arm_name="casp-r1",
        base_name="siglip2-so400m-512",
        c_star_name="fg-clip2-so400m",
        t2_truth=t2_truth,
        arm_t2_correct=arm_t2_dom,
        base_t2_correct=base_t2,
        c_star_t2_correct=cstar_t2,
        t4_truth=t4_truth,
        arm_t4_correct=arm_t4,
        base_t4_correct=base_t4,
        c_star_t4_correct=cstar_t4,
        t1_arm=t1_arm,
        t1_base=t1_base,
        t1_base_probe=t1_probe,
        t1_quotas=t1_quotas,
        t3_arm=t3_arm,
        t3_base=t3_base,
        t3_base_probe=t3_probe,
        t3_quotas=t3_quotas,
        base_guards=base_guards,
        arm_guards=bad_guards,
        replicates=100,
    )
    assert res_bad_guard["verdict"]["guards_hold"] is False
    assert res_bad_guard["verdict"]["all_sota_criteria_passed"] is False

    # Statistical beat without dominance distinguishes the two flags.
    res_stat = run6.compute_confirmatory_verdict(
        arm_name="casp-r1",
        base_name="siglip2-so400m-512",
        c_star_name="fg-clip2-so400m",
        t2_truth=t2_truth,
        arm_t2_correct=arm_t2_stat,
        base_t2_correct=base_t2,
        c_star_t2_correct=cstar_t2,
        t4_truth=t4_truth,
        arm_t4_correct=arm_t4,
        base_t4_correct=base_t4,
        c_star_t4_correct=cstar_t4,
        t1_arm=t1_arm,
        t1_base=t1_base,
        t1_base_probe=t1_probe,
        t1_quotas=t1_quotas,
        t3_arm=t3_arm,
        t3_base=t3_base,
        t3_base_probe=t3_probe,
        t3_quotas=t3_quotas,
        base_guards=base_guards,
        arm_guards=good_guards,
        replicates=100,
    )
    assert res_stat["verdict"]["t2_beats_paiss_statistical"] is True
    assert res_stat["verdict"]["t2_beats_paiss_dominance"] is False
    assert res_stat["verdict"]["all_sota_criteria_passed"] is True
    assert res_stat["verdict"]["all_including_dominance"] is False


def test_extract_needed_coco_images_skips_existing_and_extracts_missing(
    tmp_path: pathlib.Path,
) -> None:
    blob_a = _make_pattern_bytes(71)
    blob_b = _make_pattern_bytes(72)
    train_zip = tmp_path / "train2017.zip"
    val_zip = tmp_path / "val2017.zip"
    with zipfile.ZipFile(train_zip, "w") as archive:
        archive.writestr("train2017/000000000010.jpg", blob_a)
    with zipfile.ZipFile(val_zip, "w") as archive:
        archive.writestr("val2017/000000000020.jpg", blob_b)
    instances: dict[str, dict[str, Any]] = {
        "train2017": {"images": [{"id": 10, "file_name": "000000000010.jpg"}]},
        "val2017": {"images": [{"id": 20, "file_name": "000000000020.jpg"}]},
    }
    out_dir = tmp_path / "coco"
    out_dir.mkdir()
    (out_dir / "10.jpg").write_bytes(blob_a)

    extracted = run6.extract_needed_coco_images(
        {10, 20},
        instances,
        out_dir,
        zips_by_split={"train2017": train_zip, "val2017": val_zip},
    )
    assert extracted == 1
    assert (out_dir / "10.jpg").read_bytes() == blob_a
    assert (out_dir / "20.jpg").read_bytes() == blob_b


def test_cli_parser_accepts_all_stages() -> None:
    parser = run6.build_parser()
    for stage in ("prepare", "teacher-cache", "train", "eval-confirmatory"):
        args = parser.parse_args(["--stage", stage, "--run-name", "casp-r1"])
        assert args.stage == stage
        assert args.run_name == "casp-r1"


def test_default_replay_size_matches_protocol() -> None:
    assert run6.DEFAULT_REPLAY_SIZE == 200_000


def test_transfer_caption_filter_and_index_closure() -> None:
    is_transfer = run6.transfer_caption_matcher()
    for phrase in (
        "three tall buildings downtown",
        "two flowers in a vase",
        "four shoes by the door",
        "five trees on a hill",
        "six windows on the wall",
        "a single building at dusk",
    ):
        assert is_transfer(phrase), f"expected transfer match for {phrase!r}"
    assert not is_transfer("four dogs playing on the grass")
    assert not is_transfer("seven apples on a wooden table")

    d_ret_img = _make_pattern_bytes(201)
    clean_img = _make_pattern_bytes(202)
    d_ret_idx: near_index.NearIndex[str] = near_index.NearIndex()
    d_ret_idx.add(p4.difference_hash(p4.decode_rgb(d_ret_img)), "D_ret:0")

    def _item(key: str, blob: bytes, cap: str, count: int) -> data6.NaturalItem:
        return data6.NaturalItem(
            key=key,
            image_sha256=key,
            dhash=p4.difference_hash(p4.decode_rgb(blob)),
            count=count,
            caption=cap,
            candidates=countbench.candidate_captions(cap, count),
            source="tallyqa",
            image_bytes=blob,
        )

    items = (
        _item("near-dret", d_ret_img, "there are three dogs here", 3),
        _item("clean", clean_img, "there are four dogs here", 4),
    )
    kept = run6.filter_items_by_index(items, d_ret_idx)
    assert [it.key for it in kept] == ["clean"]


def test_build_phase6_replay_and_d_ret_excludes_transfer_captions(
    tmp_path: pathlib.Path,
) -> None:
    clean_imgs = [_make_pattern_bytes(300 + i) for i in range(6)]
    shard_entries = [
        ("000000", clean_imgs[0], "two flowers in a garden"),
        ("000001", clean_imgs[1], "a red sailboat at sunset"),
        ("000002", clean_imgs[2], "five tall trees by a lake"),
        ("000003", clean_imgs[3], "a chef slicing fresh bread"),
        ("000004", clean_imgs[4], "three bright windows in a room"),
        ("000005", clean_imgs[5], "a guitar resting on a sofa"),
    ]
    shard_bytes = _make_wds_tar(shard_entries)
    summary = run6.build_phase6_replay_and_d_ret(
        shard_names=["cc3m-train-0000.tar"],
        open_shard=lambda _name: io.BytesIO(shard_bytes),
        e6_index=near_index.NearIndex(),
        dev_index=near_index.NearIndex(),
        out_dir=tmp_path,
        d_ret_size=2,
        replay_size=2,
        exclude_replay_caption=run6.transfer_caption_matcher(),
    )
    assert summary.d_ret_count == 2
    assert summary.replay_count == 2
    assert summary.caption_removed == 2
    d_ret_samples, _ = run6.load_d_ret(tmp_path / "d_ret.parquet")
    assert [s.key for s in d_ret_samples] == ["000000", "000001"]
    pool = p5_b.ReplayPool(tmp_path / "replay")
    assert [s.key for s in pool.pairs(0, len(pool))] == ["000003", "000005"]


def test_load_teacher_replay_cache_validates_pin_and_keys(
    tmp_path: pathlib.Path,
) -> None:
    samples = [
        p5_replay.Sample(
            f"k{i:02d}",
            _solid_bytes((i * 25, 10 * i, 20)),
            f"color {i * 25} {10 * i} 20",
        )
        for i in range(4)
    ]
    enc = _DeterministicEncoder()
    cache_path = tmp_path / "teacher.pt"
    run6.build_teacher_replay_cache(
        enc, samples, cache_path, checkpoint_pin="pin-a"
    )
    f0, g0 = run6.load_teacher_replay_cache(
        cache_path, samples, checkpoint_pin="pin-a"
    )
    assert f0.shape == (4, 16)
    assert g0.shape == (4, 16)

    with pytest.raises(p4.IntegrityError, match="checkpoint_pin"):
        run6.load_teacher_replay_cache(
            cache_path, samples, checkpoint_pin="pin-b"
        )
    with pytest.raises(p4.IntegrityError, match="keys"):
        run6.load_teacher_replay_cache(
            cache_path, list(reversed(samples)), checkpoint_pin="pin-a"
        )


def test_inference_checkpoint_pin_reflects_artifact_bytes(
    tmp_path: pathlib.Path,
) -> None:
    meta = {
        "run_name": "casp-r1",
        "checkpoint_step": 400,
        "alpha_vis": 0.6,
        "alpha_text": 0.5,
    }
    p1 = tmp_path / "inf1.pt"
    p2 = tmp_path / "inf2.pt"
    torch.save({**meta, "lora": {"w": torch.zeros(2, 2)}}, p1)
    torch.save({**meta, "lora": {"w": torch.ones(2, 2)}}, p2)
    pin1 = run6.inference_checkpoint_pin(p1, meta)
    pin2 = run6.inference_checkpoint_pin(p2, meta)
    assert pin1 != pin2
    assert pin1 == run6.inference_checkpoint_pin(p1, meta)


def test_evaluate_dev_suite_with_precomputed_images_matches_full_eval() -> None:
    enc = _DeterministicEncoder(perfect=True)
    d_nat = []
    for n in countbench.COUNTBENCH_COUNTS:
        idx = n - 2
        blob = _solid_bytes((idx * 25, 0, 0))
        word = {
            2: "two",
            3: "three",
            4: "four",
            5: "five",
            6: "six",
            7: "seven",
            8: "eight",
            9: "nine",
            10: "ten",
        }[n]
        cap = f"there are {word} dogs here"
        cands = countbench.candidate_captions(cap, n)
        d_nat.append(
            data6.NaturalItem(
                key=f"nat:{n}",
                image_sha256=f"{n:064x}",
                dhash=n,
                count=n,
                caption=cap,
                candidates=cands,
                source="tallyqa",
                image_bytes=blob,
            )
        )
    coco_blobs = {n: _solid_bytes(((n - 2) * 25, 0, 0)) for n in range(2, 11)}
    d_b = p5_b.ScoringSet(
        name="D_b",
        category=("dog",) * 9,
        count=tuple(range(2, 11)),
        image=tuple(range(2, 11)),
        image_ids=tuple(range(2, 11)),
        image_sha256=tuple(f"{n:064x}" for n in range(2, 11)),
        read=lambda image_id: coco_blobs[int(image_id)],
        plurals=p5_reg.PLURALS,
        quotas={"dog": 1},
    )
    d_ret_imgs = [
        p4.decode_rgb(_solid_bytes((i * 25, 10 * i, 15 * i))) for i in range(5)
    ]
    d_ret_caps = [f"color {i * 25} {10 * i} {15 * i}" for i in range(5)]

    full = run6.evaluate_dev_suite(
        enc,
        d_nat=d_nat,
        d_b=d_b,
        d_ret_images=d_ret_imgs,
        d_ret_captions=d_ret_caps,
    )
    pre = run6.precompute_dev_image_embeddings(
        enc,
        d_nat=d_nat,
        d_b=d_b,
        d_ret_images=d_ret_imgs,
    )
    calls_before = enc.image_calls
    reused = run6.evaluate_dev_suite(
        enc,
        d_nat=d_nat,
        d_b=d_b,
        d_ret_images=d_ret_imgs,
        d_ret_captions=d_ret_caps,
        precomputed_images=pre,
    )
    assert enc.image_calls == calls_before
    assert reused == full


def test_run_wise_ft_sweep_reuses_vision_across_alpha_text() -> None:
    torch.manual_seed(0)
    model = _TinySiglip2WithGrid(width=16, vocab=32)
    handle = casp.apply_casp_adapters(model, rank=2, alpha=4.0)
    state = casp.casp_state_dict(model, handle)

    full_calls = 0
    reuse_calls = 0

    def _metrics(score: float) -> run6.DevSuiteMetrics:
        return run6.DevSuiteMetrics(
            d_nat_top1=score,
            d_nat_correct=round(score * 90),
            d_nat_items=90,
            d_nat_per_count={str(n): score for n in range(2, 11)},
            d_b_top1=score,
            d_b_rho=0.5,
            d_b_items=90,
            d_ret_r1=85.0,
            d_ret_hits=850,
            d_ret_items=1000,
        )

    def eval_full(_m: nn.Module) -> run6.DevSuiteMetrics:
        nonlocal full_calls
        full_calls += 1
        return _metrics(0.75)

    def eval_reuse(_m: nn.Module) -> run6.DevSuiteMetrics:
        nonlocal reuse_calls
        reuse_calls += 1
        return _metrics(0.80)

    best, records = run6.run_wise_ft_sweep(
        model=model,
        handle=handle,
        state=state,
        eval_dev=eval_full,
        eval_dev_reuse_images=eval_reuse,
        base_d_ret=85.0,
        max_ret_drop=1.0,
        alpha_vis_grid=(0.0, 0.5, 1.0),
        alpha_text_grid=(0.0, 0.5, 1.0),
    )
    assert full_calls == 3
    assert reuse_calls == 6
    assert len(records) == 9
    assert best.d_nat_top1 == pytest.approx(0.80)


def test_autocast_encoder_delegates_cleanly() -> None:
    enc = _DeterministicEncoder(perfect=True)
    wrapped = run6.AutocastEncoder(enc, torch.device("cpu"))
    imgs = [p4.decode_rgb(_solid_bytes((50, 10, 20)))]
    assert np.allclose(wrapped.embed_images(imgs), enc.embed_images(imgs))
    assert np.allclose(
        wrapped.embed_texts(["two dogs"]), enc.embed_texts(["two dogs"])
    )
    assert wrapped.logit_scale() == enc.logit_scale()


def test_teacher_cache_multi_chunk_matches_single_chunk(
    tmp_path: pathlib.Path,
) -> None:
    enc = _DeterministicEncoder(perfect=True)
    samples = [
        p5_replay.Sample(
            f"k{i}",
            _solid_bytes((20 + i * 25, 30, 40)),
            f"a photo of {i + 2} cats.",
        )
        for i in range(5)
    ]
    f_one, g_one = run6.build_teacher_replay_cache(
        enc,
        samples,
        tmp_path / "one.pt",
        checkpoint_pin="pin-v1",
        chunk_size=100,
    )
    f_many, g_many = run6.build_teacher_replay_cache(
        enc,
        samples,
        tmp_path / "many.pt",
        checkpoint_pin="pin-v1",
        chunk_size=2,
    )
    assert f_many.dtype == torch.float16
    assert g_many.dtype == torch.float16
    assert torch.equal(f_many, f_one)
    assert torch.equal(g_many, g_one)
