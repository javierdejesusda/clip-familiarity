"""Tests for the Phase 5 step-B runner (stages, batches, budget, caches)."""

import argparse
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import functools
import hashlib
import io
import itertools
import json
import pathlib
import subprocess
import tarfile
import threading
from typing import Any
from typing import BinaryIO
from typing import cast
import weakref

import numpy as np
from open_clip.model import CustomTextCLIP
from PIL import Image
import pytest
import torch

from clipfam import captions
from clipfam import embed
from clipfam import models
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_guards as guards
from clipfam import phase5_lora as lora
from clipfam import phase5_registry as reg
from clipfam import phase5_replay as replay
from clipfam import phase5_run
from clipfam import phase5_sampler as sampler
from clipfam import phase5_step_b_run as sb
from clipfam import phase5_train as pt
from clipfam.analysis import _arrays
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_metrics as pm

PIN = phase3_registry.RepoPin("test/cc3m", "1" * 40)
_SIZE = 32
_CONTEXT = 8


def _jpeg(seed: int, size: int = 24) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _shard(samples: list[tuple[str, bytes, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for key, image, caption in samples:
            for suffix, content in (("jpg", image), ("txt", caption.encode())):
                info = tarfile.TarInfo(f"{key}.{suffix}")
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class Shards:
    """Synthetic replay shards served by name, recording every open."""

    def __init__(self, shards: dict[str, bytes]) -> None:
        self.shards = shards
        self.opened: list[str] = []
        self.lock = threading.Lock()

    def open(self, name: str) -> BinaryIO:
        with self.lock:
            self.opened.append(name)
        return io.BytesIO(self.shards[name])


_CAPTIONS = ("a cat on a mat", "two dogs", "a red car", "the sky")


def _world(per_shard: int = 4, n_shards: int = 3) -> Shards:
    samples = [
        (f"{i:09d}", _jpeg(i), f"{_CAPTIONS[i % 4]} {i}")
        for i in range(per_shard * n_shards)
    ]
    return Shards(
        {
            f"cc3m-train-{s:04d}.tar": _shard(
                samples[s * per_shard : (s + 1) * per_shard]
            )
            for s in range(n_shards)
        }
    )


def _references() -> replay.References:
    return replay.References({name: () for name in replay.E_SETS}, dev=())


def _replay_dir(tmp_path: pathlib.Path, size: int = 10) -> pathlib.Path:
    shards = _world()
    out = tmp_path / "replay"
    replay.build_replay(
        out,
        _references(),
        sorted(shards.shards),
        shards.open,
        size=size,
        pin=PIN,
    )
    return out


class Clock:
    """A clock that advances by `tick` seconds on every read."""

    def __init__(self, tick: float = 1.0) -> None:
        self.now = 0.0
        self.tick = tick

    def __call__(self) -> float:
        self.now += self.tick
        return self.now


def test_budget_refuses_a_stage_projected_past_the_cap(
    tmp_path: pathlib.Path,
) -> None:
    budget = sb.Budget(tmp_path / "budget.json", cap_hours=22.0)
    budget.record("replay", 1.0, projected=1.0)
    budget.record("smoke", 0.5, projected=0.25)

    budget.check("train:B4a", 20.5)
    with pytest.raises(
        sb.BudgetExceededError, match=r"train:B4a projects 20\.60"
    ):
        budget.check("train:B4a", 20.6)
    assert budget.spent == pytest.approx(1.5)
    assert budget.remaining == pytest.approx(20.5)


def test_budget_records_wall_hours_of_a_failed_stage(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "budget.json"
    budget = sb.Budget(path, cap_hours=22.0, clock=Clock(1800.0))

    with pytest.raises(RuntimeError, match="stopped"), budget.stage("b0", 0.5):
        raise RuntimeError("stopped")
    with budget.stage("b0", 0.5):
        pass

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["runs"] == [
        {
            "stage": "b0",
            "hours": 0.5,
            "projected_hours": 0.5,
            "cap_hours": 22.0,
        },
        {
            "stage": "b0",
            "hours": 0.5,
            "projected_hours": 0.5,
            "cap_hours": 22.0,
        },
    ]
    assert record["stages"] == {"b0": 1.0}
    assert record["spent_hours"] == 1.0
    reread = sb.Budget(path, cap_hours=3.0)
    assert reread.spent == 1.0
    with pytest.raises(sb.BudgetExceededError):
        reread.check("eval", 2.5)


def test_prefetch_opener_fetches_the_next_shard_in_the_background() -> None:
    shards = _world()
    names = sorted(shards.shards)

    with sb.PrefetchOpener(shards.open, names) as opener:
        with opener(names[0]) as first:
            assert first.read() == shards.shards[names[0]]
        opener.wait()
        assert shards.opened == names[:2]
        with opener(names[1]) as second:
            assert second.read() == shards.shards[names[1]]
        opener.wait()
        assert shards.opened == names
        with opener(names[2]) as third:
            assert third.read() == shards.shards[names[2]]

    assert shards.opened == names


def test_run_replay_equals_a_serial_build_and_writes_its_summary(
    tmp_path: pathlib.Path,
) -> None:
    shards = _world()
    names = sorted(shards.shards)
    serial = replay.build_replay(
        tmp_path / "serial", _references(), names, shards.open, size=10, pin=PIN
    )
    saved = []

    summary = sb.run_replay(
        references=_references(),
        replay_dir=tmp_path / "threaded",
        out_dir=tmp_path / "results",
        shards=lambda: names,
        open_shard=_world().open,
        workers=2,
        save_training_images=lambda: saved.append(1) or 7,
        size=10,
        pin=PIN,
    )

    threaded = json.loads((tmp_path / "threaded" / "audit.json").read_bytes())
    assert threaded == serial
    written = json.loads((tmp_path / "results" / sb.REPLAY_FILE).read_bytes())
    assert written == summary
    assert summary["kept"] == 10
    assert summary["kept_keys_sha256"] == serial["kept_keys_sha256"]
    assert summary["training_images"] == 7
    assert "removals" not in summary
    assert saved == [1]


def test_replay_pool_walks_key_order_and_wraps(tmp_path: pathlib.Path) -> None:
    pool = sb.ReplayPool(_replay_dir(tmp_path))

    assert len(pool) == 10
    keys = [s.key for s in pool.pairs(8, 4)]
    assert keys == [f"{i:09d}" for i in (8, 9, 0, 1)]


def test_replay_pool_removes_captions_naming_excluded_categories(
    tmp_path: pathlib.Path,
) -> None:
    pool = sb.ReplayPool(_replay_dir(tmp_path), exclude=("cat", "dog"))

    assert len(pool) == 4
    assert pool.removed == 6
    captions = [s.caption for s in pool.pairs(0, 4)]
    assert captions == ["a red car 2", "the sky 3", "a red car 6", "the sky 7"]
    assert not any("cat" in c or "dog" in c for c in captions)
    assert (
        pool.fingerprint
        != sb.ReplayPool(_replay_dir(tmp_path / "b")).fingerprint
    )


def test_replay_pool_refuses_an_incomplete_store(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(p4.IntegrityError, match="No complete replay pool"):
        sb.ReplayPool(tmp_path)


_CATEGORIES = ("bird", "cat", "cow", "dog", "horse", "sheep", "elephant")


def _training() -> dict[tuple[str, int], tuple[int, ...]]:
    cells = {}
    image = 1000
    for category in _CATEGORIES:
        for count in (2, 3):
            cells[(category, count)] = tuple(range(image, image + 6))
            image += 6
    return cells


def _coco(ids: Any) -> dict[int, bytes]:
    return {int(i): _jpeg(int(i), 20) for i in ids}


def _preprocess(image: Image.Image) -> torch.Tensor:
    resized = image.convert("RGB").resize((_SIZE, _SIZE))
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()


def _tokenize(texts: list[str]) -> torch.Tensor:
    import zlib

    rows = []
    for text in texts:
        words = text.lower().split()[:_CONTEXT]
        ids = [1 + zlib.crc32(w.encode()) % 49 for w in words]
        rows.append(ids + [0] * (_CONTEXT - len(ids)))
    return torch.tensor(rows, dtype=torch.long)


def _source(tmp_path: pathlib.Path, pairs: int = 6) -> sb.BatchSource:
    training = _training()
    images = _coco(i for ids in training.values() for i in ids)
    return sb.BatchSource(
        training=training,
        replay=sb.ReplayPool(_replay_dir(tmp_path)),
        read_coco=images.__getitem__,
        preprocess=_preprocess,
        tokenize=_tokenize,
        replay_pairs=pairs,
    )


def test_train_batch_holds_four_blocks_of_sixteen_cells_and_the_replay(
    tmp_path: pathlib.Path,
) -> None:
    source = _source(tmp_path)
    counts = next(sb.count_batches(source.training, 1))

    batch = sb.train_batch(source, counts)

    cells = sampler.BLOCKS * sampler.BLOCK_SIZE
    assert sb.COUNT_CELLS == cells == 64
    assert sb.REPLAY_PAIRS == 192
    assert counts.step == 1
    assert batch.count_images.shape == (cells, 3, _SIZE, _SIZE)
    assert batch.count_tokens.shape == (cells, 9, _CONTEXT)
    assert batch.readout_tokens.shape == (cells, 9, _CONTEXT)
    assert batch.blocks.tolist() == [b for b in range(4) for _ in range(16)]
    assert batch.counts.tolist() == [c.count for c in counts.cells]
    assert batch.count_target.tolist() == [c.count - 2 for c in counts.cells]
    assert torch.equal(
        batch.count_tokens[5], _tokenize(list(counts.cells[5].captions))
    )
    assert torch.equal(
        batch.readout_tokens[5], _tokenize(list(counts.cells[5].readout))
    )
    replayed = source.replay.pairs(6, 6)
    assert torch.equal(
        batch.replay_tokens, _tokenize([s.caption for s in replayed])
    )
    assert torch.equal(
        batch.replay_images[0],
        _preprocess(p4.decode_rgb(replayed[0].image)),
    )
    assert torch.equal(
        batch.count_images[0],
        _preprocess(p4.decode_rgb(source.read_coco(counts.cells[0].image_id))),
    )


class _Reads:
    """Wraps a reader, recording the thread of every read."""

    def __init__(self, read: Callable[[Any], bytes]) -> None:
        self.read = read
        self.threads: set[int] = set()
        self.keys: list[Any] = []

    def __call__(self, key: Any) -> bytes:
        self.threads.add(threading.get_ident())
        self.keys.append(key)
        threading.Event().wait(0.005)
        return self.read(key)


def test_images_are_decoded_ahead_in_workers_in_the_sequential_order(
    tmp_path: pathlib.Path,
) -> None:
    source = _source(tmp_path)
    reads = _Reads(source.read_coco)
    source = dataclasses.replace(source, read_coco=reads)
    counts = next(sb.count_batches(source.training, 2))
    data = _data(tmp_path)
    t1 = sb.manifest_set("T1", data.t1, data.read_phase4)
    phase4 = _Reads(t1.read)
    before = threading.active_count()

    batch = sb.train_batch(source, counts)
    decoded = [
        np.asarray(image)
        for image in dataclasses.replace(t1, read=phase4).images()
    ]

    me = threading.get_ident()
    for recorded in (reads, phase4):
        assert me not in recorded.threads
        assert 1 < len(recorded.threads) <= sb.DECODE_WORKERS
    cells = [source.read_coco.read(c.image_id) for c in counts.cells]
    assert torch.equal(
        batch.count_images,
        torch.stack([_preprocess(p4.decode_rgb(c)) for c in cells]),
    )
    replayed = source.replay.pairs(2 * 6, 6)
    assert torch.equal(
        batch.replay_images,
        torch.stack([_preprocess(p4.decode_rgb(s.image)) for s in replayed]),
    )
    assert len(decoded) == len(t1.image_ids)
    for image, image_id in zip(decoded, t1.image_ids, strict=True):
        assert np.array_equal(
            image, np.asarray(p4.decode_rgb(t1.read(image_id)))
        )
    assert threading.active_count() == before


class _Towers:
    """An encoder whose image embedding records its thread and can fail."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.fail_after = fail_after

    def embed_texts(self, texts: Sequence[str]) -> Any:
        return np.ones((len(texts), 2))

    def embed_images(self, images: Iterable[Image.Image]) -> Any:
        rows = []
        for i, image in enumerate(images):
            if i == self.fail_after:
                raise RuntimeError("encoder failed")
            rows.append(np.asarray(image, dtype=np.float64).mean(axis=(0, 1)))
        return np.stack(rows)

    def logit_scale(self) -> float:
        return 10.0


def test_the_guard_encoder_decodes_ahead_and_leaves_no_thread() -> None:
    threads: set[int] = set()

    def images() -> Iterator[Image.Image]:
        for seed in range(5):
            threads.add(threading.get_ident())
            yield p4.decode_rgb(_jpeg(seed))

    expected = _Towers().embed_images(p4.decode_rgb(_jpeg(s)) for s in range(5))
    before = threading.active_count()

    ahead = sb.DecodeAhead(_Towers())
    assert np.array_equal(ahead.embed_images(images()), expected)
    assert threading.get_ident() not in threads
    assert ahead.logit_scale() == 10.0
    assert ahead.embed_texts(["a", "b"]).shape == (2, 2)
    with pytest.raises(RuntimeError, match="encoder failed"):
        sb.DecodeAhead(_Towers(fail_after=2)).embed_images(images())
    assert threading.active_count() == before


def test_an_encoder_scope_loads_once_on_demand_and_frees_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emptied: list[int] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    loads: list[weakref.ref[Any]] = []

    def load() -> Any:
        encoder = Loader()()
        loads.append(weakref.ref(encoder))
        return encoder

    with sb.encoder_scope(load) as unused:
        assert unused is not None
    assert (loads, emptied) == ([], [1])

    with sb.encoder_scope(load) as encoder:
        assert encoder() is encoder()
    assert len(loads) == 1
    assert loads[0]() is None
    assert emptied == [1, 1]


def _equal(a: pt.TrainBatch, b: pt.TrainBatch) -> bool:
    return all(
        torch.equal(getattr(a, name), getattr(b, name)) for name in vars(a)
    )


def test_batch_stream_is_deterministic_from_its_start_step(
    tmp_path: pathlib.Path,
) -> None:
    source = _source(tmp_path)

    from_zero = list(itertools.islice(sb.batch_stream(source, 0), 3))
    from_two = next(sb.batch_stream(source, 2))

    assert _equal(from_zero[2], from_two)
    assert not _equal(from_zero[0], from_zero[1])


def test_threaded_stream_equals_the_serial_stream(
    tmp_path: pathlib.Path,
) -> None:
    source = _source(tmp_path)

    serial = list(
        itertools.islice(sb.batch_stream(source, 3, threaded=False), 3)
    )
    threaded = list(itertools.islice(sb.batch_stream(source, 3), 3))

    assert all(_equal(a, b) for a, b in zip(serial, threaded, strict=True))


def test_prefetched_keeps_order_forwards_errors_and_stops_its_thread() -> None:
    def numbers() -> Any:
        yield from range(5)
        raise OSError("disk gone")

    stream = sb.prefetched(numbers, depth=2)
    assert [next(stream) for _ in range(5)] == list(range(5))
    with pytest.raises(OSError, match="disk gone"):
        next(stream)

    before = threading.active_count()
    endless = sb.prefetched(itertools.count, depth=2)
    assert next(endless) == 0
    endless.close()
    assert threading.active_count() <= before


def test_prefetched_holds_at_most_depth_items_ahead() -> None:
    made: list[int] = []
    ready = concurrent.futures.Future[None]()

    def produce() -> Any:
        for i in range(10):
            made.append(i)
            if i == 3:
                ready.set_result(None)
            yield i

    stream = sb.prefetched(produce, depth=2)
    assert next(stream) == 0
    ready.result(timeout=5)
    assert len(made) <= 4
    stream.close()


_DIM = 16
_BASE = "siglip2-b16-webli"
_C_STAR = "siglip2-so400m-384"
_T1_CATEGORIES = ("cat", "dog")
_T3_CATEGORIES = tuple(sorted(reg.T3_PLURALS))
_T3_IMAGES = 40
_T2_ITEMS = 491


def _tiny_model() -> CustomTextCLIP:
    torch.manual_seed(0)
    model = CustomTextCLIP(
        embed_dim=_DIM,
        vision_cfg={
            "image_size": _SIZE,
            "timm_model_name": "vit_base_patch16_siglip_224",
            "timm_model_pretrained": False,
            "timm_pool": "map",
            "timm_proj": "none",
            "timm_model_kwargs": {
                "depth": 2,
                "embed_dim": _DIM,
                "num_heads": 2,
                "img_size": _SIZE,
                "patch_size": 16,
            },
        },
        text_cfg={
            "context_length": _CONTEXT,
            "vocab_size": 50,
            "width": _DIM,
            "heads": 2,
            "layers": 2,
            "no_causal_mask": True,
            "proj_bias": True,
            "pool_type": "last",
        },
        init_logit_bias=-2.0,
    )
    return model.eval()


class Loader:
    """Loads a fresh tiny base on every call, counting the loads."""

    def __init__(self, tokenizer: Any = None) -> None:
        self.loads = 0
        self.tokenizer = tokenizer or _tokenize

    def __call__(self) -> phase5_run.LoadedEncoder:
        self.loads += 1
        model = _tiny_model()
        handle = models.ModelHandle(
            model=cast(models.ClipTower, model),
            preprocess=_preprocess,
            tokenizer=cast(models.ClipTokenizer, self.tokenizer),
            logit_scale=float(model.logit_scale.detach().exp()),
            device="cpu",
        )
        return phase5_run.LoadedEncoder(
            towers=phase5_run.HandleEncoder(handle, 16, 64),
            token_counts=lambda texts: np.array(
                [len(t.split()) for t in texts], dtype=np.int64
            ),
            params=(0, 0, 0),
            checkpoint_pin="tiny",
            preprocess="tiny-pre",
            handle=handle,
        )


def _dev(start: int) -> devsplit.DevSplit:
    items = []
    image = start
    for category in _T1_CATEGORIES:
        for count in devsplit.COUNTS:
            for half in devsplit.HALVES:
                items.append(devsplit.DevItem(category, count, image, half))
                image += 1
    return devsplit.DevSplit(dict.fromkeys(_T1_CATEGORIES, 2), tuple(items))


def _fitting(start: int) -> tuple[devsplit.CellItem, ...]:
    return tuple(
        devsplit.CellItem(category, count, start + i * 9 + j)
        for i, category in enumerate(_T1_CATEGORIES)
        for j, count in enumerate(devsplit.COUNTS)
    )


def _manifest_item(
    image_id: Any, category: str, count: int, data: bytes, index: int
) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "category": category,
        "count": count,
        "ranking": True,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "item_area": float(index % 7),
        "n_other": float(index % 3),
        "mean_gradient": float(index % 5),
        "jpeg_bpp": float(index % 4),
    }


def _t1(images: dict[str, bytes]) -> pipe.Manifest:
    items = []
    for index, (category, count) in enumerate(
        itertools.product(_T1_CATEGORIES, devsplit.COUNTS)
    ):
        image_id = 5000 + index
        data = _jpeg(image_id, 20)
        images[f"{p4.COCO_FRESH}/{image_id}"] = data
        items.append(_manifest_item(image_id, category, count, data, index))
    return pipe.Manifest(
        p4.COCO_FRESH,
        "available",
        dict.fromkeys(_T1_CATEGORIES, 1),
        tuple(items),
        "t1-sha",
    )


def _t3(images: dict[str, bytes]) -> pipe.Manifest:
    data = [_jpeg(7000 + i, 20) for i in range(_T3_IMAGES)]
    names = [hashlib.sha256(d).hexdigest() for d in data]
    for name, content in zip(names, data, strict=True):
        images[f"{p4.PIXMO_POINTS}/{name}"] = content
    items = [
        _manifest_item(
            names[i % _T3_IMAGES],
            _T3_CATEGORIES[i % len(_T3_CATEGORIES)],
            2 + (i // len(_T3_CATEGORIES)) % 9,
            data[i % _T3_IMAGES],
            i,
        )
        for i in range(sb.T3_ITEMS)
    ]
    return pipe.Manifest(
        p4.PIXMO_POINTS,
        "available",
        dict.fromkeys(_T3_CATEGORIES, 1),
        tuple(items),
        "t3-sha",
    )


def _countbench() -> phase5_run.CountBenchData:
    counts = tuple(2 + i % 9 for i in range(_T2_ITEMS))
    texts = tuple(
        f"a photo of {captions.number_word(n)} {_CAPTIONS[i % 4]}"
        for i, n in enumerate(counts)
    )

    def images() -> Iterator[Image.Image]:
        for i in range(_T2_ITEMS):
            yield p4.decode_rgb(_jpeg(9000 + i % 30, 20))

    return phase5_run.CountBenchData(texts, counts, ("cb-sha",), images)


def _step_a(c_star_correct: int) -> tuple[dict[str, Any], dict[str, Any]]:
    decision = {
        "base": {"choice": _BASE},
        "kill_rule": {"firing": []},
        "parity_labels": {
            "c_star": _C_STAR,
            "c_star_t2": c_star_correct,
            "failed": [],
            "at_or_above_c_star": [],
        },
    }
    counts = [2 + i % 9 for i in range(_T2_ITEMS)]
    predictions = [
        n if i < c_star_correct else (3 if n == 2 else 2)
        for i, n in enumerate(counts)
    ]
    records = {
        _C_STAR: {"t2": {"predictions": predictions}},
        _BASE: {"t2": {"correct": 100}, "loader_fixes": 0},
    }
    return decision, records


def _data(tmp_path: pathlib.Path) -> sb.StepBData:
    images: dict[str, bytes] = {}
    t1, t3 = _t1(images), _t3(images)
    dev, fitting, training = _dev(100), _fitting(300), _training()
    coco = _coco(
        [i.image_id for i in dev.items]
        + [c.image_id for c in fitting]
        + [i for ids in training.values() for i in ids]
    )
    decision, records = _step_a(300)
    return sb.StepBData(
        base=reg.ENCODERS[_BASE],
        dev=dev,
        fitting=fitting,
        training=lambda: training,
        t1=t1,
        t3=t3,
        read_phase4=lambda name, image: images[f"{name}/{image}"],
        read_coco=coco.__getitem__,
        countbench=_countbench,
        step_a=decision,
        step_a_record=records.__getitem__,
    )


_SETTINGS = pt.TrainSettings(form=reg.SIGMOID, micro_blocks=2, micro_replay=6)


def _make_source(
    tmp_path: pathlib.Path, data: sb.StepBData, size: int = 10
) -> sb.SourceMaker:
    pool = sb.ReplayPool(_replay_dir(tmp_path, size))

    def make(
        handle: models.ModelHandle, replay: sb.ReplayPool | None = None
    ) -> sb.BatchSource:
        return sb.BatchSource(
            training=data.training(),
            replay=pool if replay is None else replay,
            read_coco=data.read_coco,
            preprocess=handle.preprocess,
            tokenize=handle.tokenizer,
            replay_pairs=6,
        )

    return make


def test_scoring_sets_follow_the_dev_halves_and_manifests(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)

    d_a = sb.dev_set(data.dev, "D_a", data.read_coco)
    t1 = sb.manifest_set("T1", data.t1, data.read_phase4, controls=True)
    t3 = sb.manifest_set("T3", data.t3, data.read_phase4)

    assert d_a.quotas == {"cat": 1, "dog": 1}
    assert len(d_a.category) == 18
    assert d_a.image_ids == tuple(sorted(set(d_a.image)))
    assert d_a.plurals["cat"] == reg.PLURALS["cat"]
    assert t1.quotas == {"cat": 1, "dog": 1}
    assert t1.controls is not None
    assert len(t1.controls[0]) == 4
    assert t3.plurals is reg.T3_PLURALS
    assert len(t3.image_ids) == _T3_IMAGES
    assert t3.image_sha256 == tuple(sorted(t3.image_ids))
    broken = sb.manifest_set("T1", data.t1, lambda name, image: b"tampered")
    with pytest.raises(p4.IntegrityError, match="differs from its manifest"):
        list(broken.images())


def test_d_a_evaluator_scores_readout_s_of_the_model_it_is_given(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loaded = Loader()()
    assert loaded.handle is not None
    d_a = sb.dev_set(data.dev, "D_a", data.read_coco)
    evaluate = sb.d_a_evaluator(loaded.handle, d_a, batch_size=8)
    model = cast(torch.nn.Module, loaded.handle.model)

    image_x = embed.embed_images(
        loaded.handle, (p4.decode_rgb(data.read_coco(i)) for i in d_a.image)
    )
    text = {
        c: embed.embed_texts(
            loaded.handle, pm.readout_captions(reg.PLURALS[c]), "raw"
        )
        for c in _T1_CATEGORIES
    }
    unit = _arrays.unit_rows
    score = pm.readout_s(
        unit(image_x.astype(np.float64)),
        np.stack([unit(text[c].astype(np.float64)) for c in d_a.category]),
        loaded.handle.logit_scale,
    )
    items = ps.Items(score, d_a.count, d_a.category, d_a.image)
    assert evaluate(model) == pytest.approx(ps.rho_wc(items, d_a.quotas))

    lora.apply_lora(model, lora.B4B)
    with torch.no_grad():
        for parameter in lora.trainable_parameters(model):
            parameter.normal_(0.0, 0.5)
    assert evaluate(model) != pytest.approx(ps.rho_wc(items, d_a.quotas))


def test_d_a_evaluator_reads_and_preprocesses_d_a_once(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loaded = Loader()()
    assert loaded.handle is not None
    reads = _Reads(data.read_coco)
    d_a = sb.dev_set(data.dev, "D_a", data.read_coco)
    evaluate = sb.d_a_evaluator(
        loaded.handle, dataclasses.replace(d_a, read=reads), batch_size=8
    )
    model = cast(torch.nn.Module, loaded.handle.model)

    first = evaluate(model)

    assert evaluate(model) == first
    assert sorted(reads.keys) == sorted(d_a.image_ids)


def test_smoke_measures_r_per_arm_and_the_steps_per_configuration(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loader = Loader()
    out = tmp_path / "results"

    def smoke(inputs: dict[str, Any]) -> dict[str, Any]:
        return sb.run_smoke(
            load=loader,
            make_source=_make_source(tmp_path / "pool", data),
            d_a=sb.dev_set(data.dev, "D_a", data.read_coco),
            settings=_SETTINGS,
            batch_size=8,
            out_dir=out,
            inputs=inputs,
            seconds=6.0,
            clock=Clock(1.0),
        )

    record = smoke({"base": "tiny"})

    assert record == json.loads((out / sb.SMOKE_FILE).read_bytes())
    assert record["seconds_per_arm"] == 3.0
    for arm in lora.ARMS:
        measured = record["arms"][arm]
        assert measured["steps"] == 3
        assert measured["seconds"] == 3.0
        assert measured["steps_per_hour"] == 3600.0
        assert measured["d_a_seconds"] == 1.0
        assert measured["evaluation_hours"] == pytest.approx(10 / 3600)
        assert measured["arm_budget_hours"] == sb.ARM_BUDGET_HOURS
        assert measured[
            "steps_per_configuration"
        ] == pt.steps_per_configuration(8.0, 10 / 3600, 3600.0)
    assert record["arms"]["B4b"]["adapters"]["text_blocks"] == 2
    assert record["arms"]["B4a"]["adapters"]["text_blocks"] == 0
    assert record["images_per_second"] == 18.0
    assert record["cuda_test"]["ran"] is False
    assert record["settings"]["micro_replay"] == 6
    assert loader.loads == 2

    assert smoke({"base": "tiny"}) == record
    assert loader.loads == 2
    with pytest.raises(p4.IntegrityError, match="other inputs"):
        smoke({"base": "other"})


def test_smoke_times_a_d_a_evaluation_without_its_one_time_decode(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    clock = Clock(1.0)

    def slow_read(image_id: int) -> bytes:
        clock.now += 100.0
        return data.read_coco(image_id)

    d_a = sb.dev_set(data.dev, "D_a", data.read_coco)
    record = sb.run_smoke(
        load=Loader(),
        make_source=_make_source(tmp_path / "pool", data),
        d_a=dataclasses.replace(d_a, read=slow_read),
        settings=_SETTINGS,
        batch_size=8,
        out_dir=tmp_path / "results",
        inputs={"base": "tiny"},
        seconds=6.0,
        clock=clock,
    )

    for arm in lora.ARMS:
        assert record["arms"][arm]["d_a_seconds"] == 1.0
        assert record["arms"][arm]["evaluation_hours"] == pytest.approx(
            10 / 3600
        )


def test_the_cuda_trainer_test_must_report_one_pass() -> None:
    assert "-m" in sb.CUDA_TEST_COMMAND
    assert "slow" in sb.CUDA_TEST_COMMAND
    assert sb.CUDA_TEST_COMMAND[-1].endswith(
        "test_gradient_caching_runs_under_bf16_on_cuda"
    )

    def runner(stdout: str, code: int) -> Callable[..., Any]:
        def run(command: Sequence[str], **_: Any) -> Any:
            assert tuple(command) == sb.CUDA_TEST_COMMAND
            return subprocess.CompletedProcess(command, code, stdout, "")

        return run

    passed = sb.run_cuda_test(runner("1 passed in 3.2s\n", 0))
    assert passed["passed"] is True
    assert passed["ran"] is True
    skipped = sb.run_cuda_test(runner("1 skipped in 0.1s\n", 0))
    assert skipped["passed"] is False
    failed = sb.run_cuda_test(runner("1 failed\n", 1))
    assert failed["passed"] is False
    assert failed["returncode"] == 1


def test_b0_scores_readout_s_t2_and_the_probe(tmp_path: pathlib.Path) -> None:
    data = _data(tmp_path)
    loader = Loader()
    out = tmp_path / "results"

    record = sb.run_b0(
        load=loader,
        data=data,
        work_dir=tmp_path / "work",
        out_dir=out,
        inputs={"base": "tiny"},
    )

    assert record == json.loads((out / sb.B0_FILE).read_bytes())
    assert set(record["readout"]) == {"D_a", "D_b", "T1", "T3"}
    assert len(record["readout"]["T1"]["scores"]) == len(data.t1.items)
    assert len(record["readout"]["T3"]["scores"]) == sb.T3_ITEMS
    probe = record["probe"]
    assert probe["alpha"] in ps.PROBE_ALPHAS
    assert set(probe["scores"]) == {"D_a", "D_b", "T1", "T3"}
    assert probe["rho_wc"]["D_a"] == pytest.approx(probe["d_a"])
    assert record["comparator"] == pt.d_a_comparator(
        record["readout"]["D_a"]["rho_wc"], probe["d_a"]
    )
    t2 = record["t2"]
    assert len(t2["correct_items"]) == _T2_ITEMS
    assert sum(t2["correct_items"]) == t2["correct"]
    assert record["step_a_t2_correct"] == 100
    assert record["secondary"]["transfer_categories"] == list(
        sb.decision.TRANSFER_CATEGORIES
    )
    assert (tmp_path / "work" / "embeddings" / "B0" / "T1.npz").is_file()

    again = sb.run_b0(
        load=loader,
        data=data,
        work_dir=tmp_path / "work",
        out_dir=out,
        inputs={"base": "tiny"},
    )
    assert again == record
    assert loader.loads == 1


def _smoke_record(steps: int) -> dict[str, Any]:
    return {
        "arms": {
            arm: {"steps_per_configuration": steps, "steps_per_hour": 3600.0}
            for arm in lora.ARMS
        }
    }


def _train(
    tmp_path: pathlib.Path,
    data: sb.StepBData,
    loader: Loader,
    comparator: float,
    arm: str = lora.B4A,
) -> dict[str, Any]:
    return sb.run_train(
        arm=arm,
        load=loader,
        make_source=_make_source(tmp_path / "pool", data),
        d_a=sb.dev_set(data.dev, "D_a", data.read_coco),
        settings=_SETTINGS,
        batch_size=8,
        smoke=_smoke_record(2),
        comparator=comparator,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "results",
        inputs={"base": "tiny", "comparator": comparator},
    )


def test_train_runs_the_grid_keeps_the_chosen_lora_and_resumes(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loader = Loader()
    root = tmp_path / "work" / "checkpoints" / lora.B4A
    assert sb.train_projection(root, 2) == sb.ARM_BUDGET_HOURS

    record = _train(tmp_path, data, loader, comparator=-2.0)

    assert record == json.loads(
        (tmp_path / "results" / f"{lora.B4A}.json").read_bytes()
    )
    assert record["futile"] is False
    assert len(record["configurations"]) == len(pt.GRID)
    assert [c["learning_rate"] for c in record["configurations"]] == [
        lr for lr, _ in pt.GRID
    ]
    assert all(c["steps"] == 2 for c in record["configurations"])
    assert all(len(c["curve"]) == 2 for c in record["configurations"])
    chosen = record["configurations"][record["chosen"]]
    assert chosen["best_d_a"] == max(
        c["best_d_a"] for c in record["configurations"]
    )
    state = sb.load_lora(tmp_path / "work", record)
    fresh = _tiny_model()
    lora.apply_lora(fresh, lora.B4A)
    lora.load_lora_state_dict(fresh, state)
    assert sb.train_projection(root, 2) == 0.0

    assert _train(tmp_path, data, loader, comparator=-2.0) == record
    assert loader.loads == 1


def test_train_stops_a_futile_arm_and_keeps_no_lora(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)

    record = _train(tmp_path, data, Loader(), comparator=2.0)

    assert record["futile"] is True
    assert record["chosen"] is None
    assert record["lora"] is None
    assert len(record["configurations"]) == pt.CONFIGURATIONS_BEFORE_FUTILITY


def test_load_lora_refuses_a_file_that_changed(tmp_path: pathlib.Path) -> None:
    data = _data(tmp_path)
    record = _train(tmp_path, data, Loader(), comparator=-2.0)
    path = tmp_path / "work" / record["lora"]["path"]
    path.write_bytes(path.read_bytes() + b"x")

    with pytest.raises(p4.IntegrityError, match="sha256"):
        sb.load_lora(tmp_path / "work", record)


def _guard_scores(imagenet: int, flickr: int) -> guards.GuardScores:
    return guards.GuardScores(
        guards.ImageNetScore(n_correct=imagenet, n_images=1000),
        guards.FlickrScore(n_hits=flickr, n_captions=500, n_images=100),
    )


class GuardScorer:
    """Scores the guards from a script, one entry per call, in call order."""

    def __init__(self, scores: list[guards.GuardScores]) -> None:
        self.scores = scores
        self.calls = 0

    def __call__(self, towers: Any) -> guards.GuardScores:
        self.calls += 1
        return self.scores[self.calls - 1]


def _eval(
    tmp_path: pathlib.Path,
    data: sb.StepBData,
    scorer: GuardScorer,
    loader: Loader | None = None,
) -> dict[str, Any]:
    return sb.run_eval(
        data=data,
        load=loader or Loader(),
        score_guards=scorer,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "results",
        replicates=40,
    )


def _b0(tmp_path: pathlib.Path, data: sb.StepBData) -> dict[str, Any]:
    return sb.run_b0(
        load=Loader(),
        data=data,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "results",
        inputs={"base": "tiny"},
    )


def test_eval_records_family_f_before_any_test_and_writes_the_decision(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    _b0(tmp_path, data)
    _train(tmp_path, data, Loader(), comparator=-2.0, arm=lora.B4A)
    _train(tmp_path, data, Loader(), comparator=2.0, arm=lora.B4B)
    scorer = GuardScorer([_guard_scores(600, 300), _guard_scores(595, 291)])
    out = tmp_path / "results"

    record = _eval(tmp_path, data, scorer)

    family = json.loads((out / sb.FAMILY_FILE).read_bytes())
    assert family["members"] == [lora.B4A]
    assert family["stopped_by_futility"] == [lora.B4B]
    assert family["m"] == 1
    assert record == json.loads((out / sb.DECISION_FILE).read_bytes())
    assert record["family"]["members"] == [lora.B4A]
    assert [a["name"] for a in record["arms"]] == [lora.B4A]
    arm = record["arms"][0]
    assert arm["level"] == pytest.approx(0.05)
    assert arm["h1"] is not None
    assert arm["replicates"] == {"T1": 40, "T3": 40}
    verdict = record["guards"][lora.B4A]
    assert verdict["imagenet_drop"] == pytest.approx(0.5)
    assert verdict["flickr_drop"] == pytest.approx(1.8)
    assert verdict["holds"] is True
    assert arm["guards_passed"] is True
    assert set(record["secondary"]) == {sb.B0, lora.B4A}
    assert record["t3_excluded"] == list(phase5_run.T3_UNAVAILABLE_IMAGES)
    endpoints = json.loads((out / f"{lora.B4A}-endpoints.json").read_bytes())
    assert len(endpoints["readout"]["T3"]["scores"]) == sb.T3_ITEMS
    assert set(endpoints["readout"]) == {"D_b", "T1", "T3"}
    assert len(endpoints["t2"]["correct_items"]) == _T2_ITEMS
    b0_guards = json.loads((out / f"{sb.B0}-guards.json").read_bytes())
    assert b0_guards["imagenet"]["n_correct"] == 600
    assert scorer.calls == 2

    loader = Loader()
    assert _eval(tmp_path, data, scorer, loader) == record
    assert loader.loads == 0
    assert scorer.calls == 2


def test_eval_refuses_a_family_that_changed_after_it_was_recorded(
    tmp_path: pathlib.Path,
) -> None:
    out = tmp_path / "results"
    arms = {
        lora.B4A: {"futile": False, "chosen": 0},
        lora.B4B: {"futile": True, "chosen": None},
    }
    family = sb.record_family(arms, out)
    assert family.members == (lora.B4A,)
    assert sb.record_family(arms, out) == family

    with pytest.raises(p4.IntegrityError, match="family F"):
        sb.record_family(
            {**arms, lora.B4B: {"futile": False, "chosen": 1}}, out
        )


def test_eval_with_an_empty_family_reads_no_test(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    _b0(tmp_path, data)
    for arm in lora.ARMS:
        _train(tmp_path, data, Loader(), comparator=2.0, arm=arm)
    scorer = GuardScorer([_guard_scores(600, 300)])

    record = _eval(tmp_path, data, scorer)

    assert record["family"]["m"] == 0
    assert record["arms"] == []
    assert record["tier"] == "C"
    assert record["tier_reasons"] == ["m = 0: no test is read"]
    assert not list((tmp_path / "results").glob("*-endpoints.json"))


def test_imagenet_shards_are_streamed_once_then_read_locally(
    tmp_path: pathlib.Path,
) -> None:
    content = {"data/a.parquet": b"first", "data/b.parquet": b"second"}
    opened: list[str] = []

    def download(name: str) -> BinaryIO:
        opened.append(name)
        return io.BytesIO(content[name])

    open_shard = sb.imagenet_opener(tmp_path, download)
    for _ in range(2):
        for name, data in content.items():
            with open_shard(name) as handle:
                assert handle.read() == data

    assert opened == list(content)
    folder = tmp_path / "imagenet" / sb.parity.IMAGENET_REVISION
    assert (folder / "data" / "a.parquet").read_bytes() == b"first"
    assert not list(folder.rglob("*.partial"))


def test_train_to_step_stops_at_the_best_step_on_the_original_schedule(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    source = _make_source(tmp_path / "pool", data)
    configuration = pt.Configuration(3e-4, 0.5, 3)

    def trained(stop: int | None) -> dict[str, torch.Tensor]:
        loaded = Loader()()
        assert loaded.handle is not None
        model = cast(torch.nn.Module, loaded.handle.model)
        lora.apply_lora(model, lora.B4B)
        built = source(loaded.handle)
        stream = functools.partial(sb.batch_stream, built)
        if stop is None:
            scores = iter([0.1, 0.3, 0.2])
            result = pt.train_configuration(
                model,
                configuration,
                batch_stream=stream,
                evaluate=lambda m: next(scores),
                checkpoint_dir=tmp_path / "grid",
                settings=_SETTINGS,
            )
            assert result.best_step == 2
            return result.best_state
        sb.train_to_step(
            model,
            configuration,
            stop,
            batch_stream=stream,
            checkpoint_dir=tmp_path / f"stop{stop}",
            settings=_SETTINGS,
            identity={"run": "test"},
        )
        return lora.lora_state_dict(model)

    best = trained(None)
    stopped = trained(2)

    assert stopped.keys() == best.keys()
    assert all(torch.equal(stopped[k], best[k]) for k in best)
    resumed = trained(2)
    assert all(torch.equal(resumed[k], best[k]) for k in best)


def test_cd_dm_is_skipped_and_recorded_when_no_arm_passes(
    tmp_path: pathlib.Path,
) -> None:
    out = tmp_path / "results"
    decided = {"selected": None, "tier": "C", "inputs": {"replicates": 40}}
    sb._write_json(out / sb.DECISION_FILE, decided)
    loader = Loader()

    record = sb.run_cd_dm(
        data=_data(tmp_path),
        load=loader,
        make_source=lambda handle: pytest.fail("no source is built"),
        replay=lambda exclude: pytest.fail("no replay is read"),
        settings=_SETTINGS,
        batch_size=8,
        work_dir=tmp_path / "work",
        out_dir=out,
    )

    assert record["ran"] is False
    assert record["inputs"] == {"decision": {"replicates": 40}}
    assert "no arm passes" in record["reason"]
    assert record == json.loads((out / sb.CD_DM_FILE).read_bytes())
    assert loader.loads == 0


def test_cd_dm_trains_both_runs_to_the_best_step_and_adds_cd_to_the_decision(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    out = tmp_path / "results"
    _b0(tmp_path, data)
    _train(tmp_path, data, Loader(), comparator=-2.0, arm=lora.B4A)
    _train(tmp_path, data, Loader(), comparator=2.0, arm=lora.B4B)
    _eval(
        tmp_path,
        data,
        GuardScorer([_guard_scores(600, 300), _guard_scores(600, 300)]),
    )
    decided = json.loads((out / sb.DECISION_FILE).read_bytes())
    sb._write_json(out / sb.DECISION_FILE, {**decided, "selected": lora.B4A})
    replay_dir = _replay_dir(tmp_path / "pool")
    pools: list[tuple[str, ...]] = []

    def pool(exclude: Iterable[str]) -> sb.ReplayPool:
        pools.append(tuple(sorted(exclude)))
        return sb.ReplayPool(replay_dir, exclude)

    base = _make_source(tmp_path / "pool", data)

    def filtered(
        handle: models.ModelHandle, replay: sb.ReplayPool | None = None
    ) -> sb.BatchSource:
        assert replay is not None, "CD and DM read only the filtered pool"
        return base(handle, replay)

    record = sb.run_cd_dm(
        data=data,
        load=Loader(),
        make_source=filtered,
        replay=pool,
        settings=_SETTINGS,
        batch_size=8,
        work_dir=tmp_path / "work",
        out_dir=out,
    )

    arm = json.loads((out / f"{lora.B4A}.json").read_bytes())
    chosen = arm["configurations"][arm["chosen"]]
    assert record["ran"] is True
    assert record["arm"] == lora.B4A
    assert pools == [_T1_CATEGORIES]
    for name in ("CD", "DM"):
        run = json.loads((out / f"{name}.json").read_bytes())
        assert run["stop_step"] == chosen["best_step"]
        assert run["configuration"]["steps"] == chosen["steps"]
        assert set(run["cells"]["categories"]).isdisjoint(_T1_CATEGORIES) == (
            name == "CD"
        )
        assert len(run["t1"]["scores"]) == len(data.t1.items)
    cd = json.loads((out / "CD.json").read_bytes())
    assert set(cd["cells"]["sampled"]) == set(_CATEGORIES) - {"cat", "dog"}
    rewritten = json.loads((out / sb.DECISION_FILE).read_bytes())
    assert rewritten["cd"]["h2"]["level"] == pytest.approx(0.05)
    assert rewritten["cd"]["cd_minus_dm"] == pytest.approx(
        record["cd_minus_dm"]
    )


def _args(
    tmp_path: pathlib.Path, stage: str, *extra: str
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sb.configure_parser(parser)
    return parser.parse_args(
        [
            "--stage",
            stage,
            "--device",
            "cpu",
            "--results-dir",
            str(tmp_path / "results"),
            "--cache-dir",
            str(tmp_path / "cache"),
            *extra,
        ]
    )


def test_parser_defaults_to_the_owner_cap_and_the_l4_settings(
    tmp_path: pathlib.Path,
) -> None:
    args = _args(tmp_path, "smoke")

    assert args.cap_hours == sb.CAP_HOURS == 22.0
    assert args.batch_size == 64
    assert (args.micro_blocks, args.micro_replay) == (1, 64)
    assert args.grad_checkpointing is False
    with pytest.raises(SystemExit):
        _args(tmp_path, "b3")


def test_run_refuses_a_stage_projected_past_the_cap_before_loading(
    tmp_path: pathlib.Path,
) -> None:
    loader = Loader()

    with pytest.raises(sb.BudgetExceededError, match="smoke projects"):
        sb.run(
            _args(tmp_path, "smoke", "--cap-hours", "0.1"),
            data=_data(tmp_path),
            load=loader,
        )

    assert loader.loads == 0
    assert not (tmp_path / "results" / sb.STEP_B_RUN / sb.BUDGET_FILE).exists()


def test_run_needs_the_smoke_record_before_b0(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="--stage smoke"):
        sb.run(_args(tmp_path, "b0"), data=_data(tmp_path), load=Loader())


def test_run_records_the_skipped_cd_dm_stage_and_its_hours(
    tmp_path: pathlib.Path,
) -> None:
    out = tmp_path / "results" / sb.STEP_B_RUN
    sb._write_json(out / sb.DECISION_FILE, {"selected": None, "tier": "C"})
    args = _args(tmp_path, "cd-dm")

    assert sb.run(args, data=_data(tmp_path), load=Loader()) == 0
    assert sb.run(args, data=_data(tmp_path), load=Loader()) == 0

    assert json.loads((out / sb.CD_DM_FILE).read_bytes())["ran"] is False
    budget = json.loads((out / sb.BUDGET_FILE).read_bytes())
    assert [r["stage"] for r in budget["runs"]] == ["cd-dm", "cd-dm"]
    assert all(r["projected_hours"] == 0.0 for r in budget["runs"])
    assert budget["cap_hours"] == 22.0


def test_run_smoke_binds_the_base_pins_and_train_checks_the_smoke_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _data(tmp_path)
    _replay_dir(tmp_path / "cache" / sb.WORK_DIR)
    monkeypatch.setattr(sb, "SMOKE_SECONDS", 1e-6)
    out = tmp_path / "results" / sb.STEP_B_RUN
    loader = Loader()

    assert sb.run(_args(tmp_path, "smoke"), data=data, load=loader) == 0

    assert loader.loads == len(sb.ARMS)
    smoke = json.loads((out / sb.SMOKE_FILE).read_bytes())
    pins = sb.base_pins(reg.ENCODERS[_BASE], 0)
    assert pins["checkpoint_pin"] == phase5_run.loader_pin(
        reg.ENCODERS[_BASE].spec, 0
    )
    assert smoke["inputs"]["checkpoint_pin"] == pins["checkpoint_pin"]
    assert smoke["inputs"]["preprocess"] == pins["preprocess"]
    with pytest.raises(
        p4.IntegrityError, match=r"smoke\.json was written from other inputs"
    ):
        sb.run(
            _args(tmp_path, "train", "--micro-replay", "32"),
            data=data,
            load=Loader(),
        )


def test_train_refuses_a_missing_or_foreign_b0_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _data(tmp_path)
    _replay_dir(tmp_path / "cache" / sb.WORK_DIR)
    monkeypatch.setattr(sb, "SMOKE_SECONDS", 1e-6)
    out = tmp_path / "results" / sb.STEP_B_RUN
    assert sb.run(_args(tmp_path, "smoke"), data=data, load=Loader()) == 0

    def never(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("no arm is trained")

    monkeypatch.setattr(pt, "train_arm", never)

    with pytest.raises(ValueError, match="--stage b0 first"):
        sb.run(_args(tmp_path, "train"), data=data, load=Loader())
    sb._write_json(
        out / sb.B0_FILE, {"inputs": {"base": "other"}, "comparator": 0.0}
    )
    with pytest.raises(
        p4.IntegrityError, match=r"b0\.json was written from other inputs"
    ):
        sb.run(_args(tmp_path, "train"), data=data, load=Loader())


def test_eval_before_train_names_the_stage_to_run_first(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="--stage train first"):
        sb.run(_args(tmp_path, "eval"), data=_data(tmp_path), load=Loader())


def test_cd_dm_before_eval_names_the_stage_to_run_first(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="--stage eval first"):
        sb.run(_args(tmp_path, "cd-dm"), data=_data(tmp_path), load=Loader())


def test_projection_and_resume_loads_map_to_their_device(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "checkpoints"
    configuration = pt.GRID[0]
    state = pt.configuration_dir(root, *configuration) / pt.STATE_FILE
    state.parent.mkdir(parents=True)
    torch.save({"step": 1}, state)
    seen: list[Any] = []
    load = torch.load

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("map_location"))
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)

    sb.train_projection(root, 2)
    assert seen == ["cpu"]
    data = _data(tmp_path)
    record = _train(tmp_path, data, Loader(), comparator=-2.0)
    seen.clear()
    sb.load_lora(tmp_path / "work", record)
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)
    source = _make_source(tmp_path / "pool", data)
    loaded = Loader()()
    assert loaded.handle is not None
    run = functools.partial(
        sb.train_to_step,
        model,
        pt.Configuration(3e-4, 0.5, 3),
        1,
        batch_stream=functools.partial(sb.batch_stream, source(loaded.handle)),
        checkpoint_dir=tmp_path / "stop",
        settings=_SETTINGS,
        identity={"run": "test"},
    )
    run()
    run()

    assert seen == ["cpu", "cpu"]


def test_train_to_step_resumes_cpu_rng_states_whatever_the_device(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _data(tmp_path)
    loaded = Loader()()
    assert loaded.handle is not None
    source = _make_source(tmp_path / "pool", data)(loaded.handle)
    model = _tiny_model()
    lora.apply_lora(model, lora.B4B)

    def run(settings: pt.TrainSettings) -> None:
        sb.train_to_step(
            model,
            pt.Configuration(3e-4, 0.5, 3),
            1,
            batch_stream=functools.partial(sb.batch_stream, source),
            checkpoint_dir=tmp_path / "stop",
            settings=settings,
            identity={"run": "test"},
        )

    run(_SETTINGS)
    states: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    restore = pt.set_rng_state

    def record(
        device: torch.device, state: tuple[torch.Tensor, torch.Tensor | None]
    ) -> None:
        states.append(state)
        restore(_SETTINGS.device, state)

    monkeypatch.setattr(pt, "set_rng_state", record)
    run(dataclasses.replace(_SETTINGS, device=torch.device("cuda")))

    ((rng, cuda_rng),) = states
    for tensor in (rng, cuda_rng):
        assert tensor is None or (
            tensor.device.type == "cpu" and tensor.dtype == torch.uint8
        )


def test_the_cuda_test_runs_from_the_repository_root() -> None:
    calls: list[Any] = []

    def run(command: Sequence[str], **kwargs: Any) -> Any:
        calls.append(kwargs.get("cwd"))
        return subprocess.CompletedProcess(command, 0, "1 passed\n", "")

    sb.run_cuda_test(run)

    (cwd,) = calls
    test_file = sb.CUDA_TEST.split("::")[0]
    assert (pathlib.Path(cwd) / test_file).is_file()
    assert (pathlib.Path(cwd) / "pyproject.toml").is_file()


def _stale_skip(tmp_path: pathlib.Path) -> tuple[pathlib.Path, sb.StepBData]:
    out = tmp_path / "results"
    data = _data(tmp_path)
    sb._write_json(
        out / sb.DECISION_FILE,
        {"selected": None, "tier": "C", "inputs": {"replicates": 1}},
    )
    sb.run_cd_dm(
        data=data,
        load=Loader(),
        make_source=_make_source(tmp_path / "pool", data),
        replay=lambda exclude: pytest.fail("no replay is read"),
        settings=_SETTINGS,
        batch_size=8,
        work_dir=tmp_path / "work",
        out_dir=out,
    )
    sb._write_json(
        out / sb.DECISION_FILE,
        {"selected": lora.B4A, "tier": "B", "inputs": {"replicates": 2}},
    )
    sb._write_json(
        out / f"{lora.B4A}.json",
        {
            "chosen": 0,
            "lora": None,
            "configurations": [
                {
                    "learning_rate": 1e-4,
                    "lambda_ord": 0.0,
                    "steps": 3,
                    "best_step": 2,
                }
            ],
        },
    )
    sb._write_json(
        out / sb.SMOKE_FILE,
        {"arms": {lora.B4A: {"steps_per_hour": 3600.0}}},
    )
    return out, data


def test_a_stale_cd_dm_skip_record_does_not_shadow_a_new_selection(
    tmp_path: pathlib.Path,
) -> None:
    out, data = _stale_skip(tmp_path)

    assert sb.stage_projection(
        "cd-dm", data, out, tmp_path / "work"
    ) == pytest.approx(2 * 2 / 3600)
    with pytest.raises(
        p4.IntegrityError, match=r"cd-dm\.json was written from other inputs"
    ):
        sb.run_cd_dm(
            data=data,
            load=Loader(),
            make_source=_make_source(tmp_path / "pool", data),
            replay=lambda exclude: pytest.fail("no replay is read"),
            settings=_SETTINGS,
            batch_size=8,
            work_dir=tmp_path / "work",
            out_dir=out,
        )


def test_cd_dm_projection_skips_finished_runs_and_saved_steps(
    tmp_path: pathlib.Path,
) -> None:
    out, data = _stale_skip(tmp_path)
    (out / sb.CD_DM_FILE).unlink()
    sb._write_json(out / f"{sb.CD}.json", {"run": sb.CD})
    state = tmp_path / "work" / sb.CHECKPOINTS_DIR / sb.DM / pt.STATE_FILE
    state.parent.mkdir(parents=True)
    torch.save({"step": 1}, state)

    assert sb.stage_projection(
        "cd-dm", data, out, tmp_path / "work"
    ) == pytest.approx(1 / 3600)


def _unreadable(data: sb.StepBData) -> sb.StepBData:
    def fail(*args: Any) -> bytes:
        raise AssertionError("a projection reads no image bytes")

    return dataclasses.replace(data, read_coco=fail, read_phase4=fail)


def test_b0_and_eval_projections_count_ids_without_reading_images(
    tmp_path: pathlib.Path,
) -> None:
    data = _unreadable(_data(tmp_path))
    out = tmp_path / "results"
    work = tmp_path / "work"
    sb._write_json(out / sb.SMOKE_FILE, {"images_per_second": 10.0})
    dev = {h: {i.image_id for i in data.dev.half(h)} for h in (sb.D_A, sb.D_B)}
    t1 = len({i["image_id"] for i in data.t1.items})
    t3 = len({i["image_id"] for i in data.t3.items})
    fit = len({c.image_id for c in data.fitting})
    b0_images = len(dev[sb.D_A]) + len(dev[sb.D_B]) + fit + t1 + t3 + 491
    eval_images = len(dev[sb.D_B]) + t1 + t3 + 491

    assert sb.stage_projection("b0", data, out, work) == pytest.approx(
        b0_images / 10.0 / 3600
    )
    for arm, futile in ((lora.B4A, True), (lora.B4B, True)):
        sb._write_json(out / f"{arm}.json", {"futile": futile, "chosen": None})
    assert sb.stage_projection("eval", data, out, work) == 0.0

    sb._write_json(out / f"{lora.B4A}.json", {"futile": False, "chosen": 0})
    share = sb.GUARDS_HOURS / (1 + len(sb.ARMS))
    endpoints = eval_images / 10.0 / 3600
    assert sb.stage_projection("eval", data, out, work) == pytest.approx(
        2 * share + endpoints
    )
    sb._write_json(out / f"{sb.B0}{sb.GUARDS_SUFFIX}", {})
    sb._write_json(out / f"{lora.B4A}{sb.ENDPOINTS_SUFFIX}", {})
    assert sb.stage_projection("eval", data, out, work) == pytest.approx(share)


def test_a_failing_evaluation_leaves_no_producer_thread(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loaded = Loader()()
    assert loaded.handle is not None
    model = cast(torch.nn.Module, loaded.handle.model)
    lora.apply_lora(model, lora.B4B)
    source = _make_source(tmp_path / "pool", data)(loaded.handle)
    before = threading.active_count()

    def fail(model: torch.nn.Module) -> float:
        raise RuntimeError("evaluation failed")

    with pytest.raises(RuntimeError, match="evaluation failed"):
        pt.train_configuration(
            model,
            pt.Configuration(3e-4, 0.5, 3),
            batch_stream=functools.partial(sb.batch_stream, source),
            evaluate=fail,
            checkpoint_dir=tmp_path / "grid",
            settings=_SETTINGS,
        )

    assert threading.active_count() == before


def test_train_to_step_refuses_a_checkpoint_of_another_run(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    loaded = Loader()()
    assert loaded.handle is not None
    source = _make_source(tmp_path / "pool", data)(loaded.handle)

    def run(identity: dict[str, Any]) -> None:
        model = _tiny_model()
        lora.apply_lora(model, lora.B4B)
        sb.train_to_step(
            model,
            pt.Configuration(3e-4, 0.5, 3),
            1,
            batch_stream=functools.partial(sb.batch_stream, source),
            checkpoint_dir=tmp_path / "stop",
            settings=_SETTINGS,
            identity=identity,
        )

    run({"arm": lora.B4B, "replay": "a"})
    for other in ({"arm": lora.B4A, "replay": "a"}, {"arm": "B4b", "x": 1}):
        with pytest.raises(p4.IntegrityError, match="another run"):
            run(other)


def test_train_refuses_checkpoints_of_other_replay_or_settings(
    tmp_path: pathlib.Path,
) -> None:
    data = _data(tmp_path)
    _train(tmp_path, data, Loader(), comparator=-2.0)
    (tmp_path / "results" / f"{lora.B4A}.json").unlink()
    inputs = tmp_path / "work" / sb.CHECKPOINTS_DIR / lora.B4A / sb.INPUTS_FILE
    assert json.loads(inputs.read_bytes())["arm"] == lora.B4A

    def train(make_source: Any, settings: pt.TrainSettings) -> None:
        sb.run_train(
            arm=lora.B4A,
            load=Loader(),
            make_source=make_source,
            d_a=sb.dev_set(data.dev, "D_a", data.read_coco),
            settings=settings,
            batch_size=8,
            smoke=_smoke_record(2),
            comparator=-2.0,
            work_dir=tmp_path / "work",
            out_dir=tmp_path / "results",
            inputs={"base": "tiny"},
        )

    with pytest.raises(p4.IntegrityError, match="checkpoints"):
        train(_make_source(tmp_path / "other", data, size=8), _SETTINGS)
    with pytest.raises(p4.IntegrityError, match="checkpoints"):
        train(
            _make_source(tmp_path / "pool", data),
            dataclasses.replace(_SETTINGS, micro_replay=3),
        )


class _Slow:
    """A tokenizer that records how many calls overlap."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, texts: list[str]) -> torch.Tensor:
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        threading.Event().wait(0.02)
        with self.lock:
            self.active -= 1
        return _tokenize(texts)


def test_the_trained_handle_serializes_its_tokenizer() -> None:
    slow = _Slow()
    loaded, _, _ = sb._adapted(Loader(slow), lora.B4A, torch.device("cpu"))
    tokenizer = sb._handle(loaded).tokenizer
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(tokenizer, [["a cat"]] * 4))

    assert slow.peak == 1
    assert all(torch.equal(o, _tokenize(["a cat"])) for o in outputs)


def test_the_replay_stage_saves_the_training_images_during_the_stream(
    tmp_path: pathlib.Path,
) -> None:
    saving = threading.Event()
    world = _world()

    def open_shard(name: str) -> BinaryIO:
        assert saving.wait(5), "the training images wait for the stream"
        return world.open(name)

    def save() -> int:
        saving.set()
        return 7

    before = threading.active_count()

    summary = sb.run_replay(
        references=_references(),
        replay_dir=tmp_path / "pool",
        out_dir=tmp_path / "results",
        shards=lambda: sorted(world.shards),
        open_shard=open_shard,
        workers=2,
        save_training_images=save,
        size=10,
        pin=PIN,
    )

    assert summary["training_images"] == 7
    assert threading.active_count() == before


def test_imagenet_shards_download_in_parallel_up_to_the_bound(
    tmp_path: pathlib.Path,
) -> None:
    content = {f"data/{n}.parquet": n.encode() * 3 for n in "abcde"}
    lock = threading.Lock()
    active = [0, 0]
    pair = threading.Barrier(2, timeout=5)

    def download(name: str) -> BinaryIO:
        with lock:
            active[0] += 1
            active[1] = max(active)
        if name != "data/e.parquet":
            pair.wait()
        with lock:
            active[0] -= 1
        return io.BytesIO(content[name])

    folder = tmp_path / "imagenet" / sb.parity.IMAGENET_REVISION
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "e.parquet").write_bytes(content["data/e.parquet"])
    before = threading.active_count()

    sb.cache_imagenet_shards(tmp_path, download, list(content), workers=2)

    assert active[1] == 2
    for name, data in content.items():
        assert (folder / name).read_bytes() == data
    assert not list(folder.rglob("*.partial"))
    assert threading.active_count() == before


def test_a_failed_imagenet_download_starts_no_further_shard(
    tmp_path: pathlib.Path,
) -> None:
    names = [f"data/s{i}.parquet" for i in range(6)]
    started: list[str] = []
    lock = threading.Lock()

    def download(name: str) -> BinaryIO:
        with lock:
            started.append(name)
        if name == names[0]:
            threading.Event().wait(0.25)
        elif name == names[1]:
            raise OSError("shard s1 failed")
        else:
            threading.Event().wait(0.1)
        return io.BytesIO(b"shard")

    before = threading.active_count()

    with pytest.raises(OSError, match="shard s1 failed"):
        sb.cache_imagenet_shards(tmp_path, download, names, workers=2)

    assert set(started) <= set(names[:3])
    assert threading.active_count() == before


class _Broken(io.BytesIO):
    """A download stream that fails after its first read."""

    def read(self, size: int | None = -1) -> bytes:
        if self.tell():
            raise OSError("connection reset")
        return super().read(4)


def test_a_failed_imagenet_download_leaves_no_partial_file(
    tmp_path: pathlib.Path,
) -> None:
    name = "data/a.parquet"
    open_shard = sb.imagenet_opener(tmp_path, lambda n: _Broken(b"abcdefgh"))

    with pytest.raises(OSError, match="connection reset"):
        open_shard(name)

    folder = tmp_path / "imagenet" / sb.parity.IMAGENET_REVISION / "data"
    assert list(folder.iterdir()) == []


def test_a_finished_replay_build_does_not_list_the_shards(
    tmp_path: pathlib.Path,
) -> None:
    names = sorted(_world().shards)

    def build(shards: Callable[[], Sequence[str]]) -> dict[str, Any]:
        return sb.run_replay(
            references=_references(),
            replay_dir=tmp_path / "pool",
            out_dir=tmp_path / "results",
            shards=shards,
            open_shard=_world().open,
            workers=2,
            save_training_images=lambda: 7,
            size=10,
            pin=PIN,
        )

    first = build(lambda: names)

    assert build(lambda: pytest.fail("the shards are listed again")) == first
