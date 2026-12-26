"""Tests for the Stage 7F inference runner."""

import dataclasses
import io
import pathlib
import tarfile
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import phase5_run
from clipfam import phase7c_run as run7c
from clipfam import phase7f_inference as inf
from clipfam import phase7f_run as run7f
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7f_decision as rules
from tests.test_phase7f_run import N_IMAGES
from tests.test_phase7f_run import _Clip
from tests.test_phase7f_run import _images
from tests.test_phase7f_run import _loaded
from tests.test_phase7f_run import _merged_correct
from tests.test_phase7f_run import _task
from tests.test_phase7f_run import saved

__all__ = ["saved"]


def _png(shade: int) -> bytes:
    data = io.BytesIO()
    Image.new("RGB", (2, 2), (shade, 0, 0)).save(data, format="PNG")
    return data.getvalue()


def _shard(path: pathlib.Path, rows: list[tuple[str, int, int]]) -> None:
    with tarfile.open(path, "w") as archive:
        for key, label, shade in rows:
            for name, data in (
                (f"{key}.cls", str(label).encode()),
                (f"{key}.png", _png(shade)),
            ):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def test_samples_keep_every_label_with_its_image(
    tmp_path: pathlib.Path,
) -> None:
    rows = [(f"s{i:03d}", i % 7, i) for i in range(60)]
    _shard(tmp_path / "0.tar", rows[:35])
    _shard(tmp_path / "1.tar", rows[35:])
    shards = [tmp_path / "0.tar", tmp_path / "1.tar"]

    def shades(limit: int) -> tuple[list[int], list[int]]:
        labels, read = inf.read_samples(shards, limit)
        pixels = [
            int(np.asarray(Image.open(io.BytesIO(d)))[0, 0, 0]) for d in read()
        ]
        return labels, pixels

    labels, pixels = shades(100)
    assert pixels == list(range(60))
    assert labels == [i % 7 for i in range(60)]
    labels, pixels = shades(20)
    assert len(set(pixels)) == 20
    assert max(pixels) >= 35 > min(pixels)
    assert labels == [p % 7 for p in pixels]
    assert shades(20) == (labels, pixels)


def test_samples_reject_an_image_without_a_label(
    tmp_path: pathlib.Path,
) -> None:
    with tarfile.open(tmp_path / "0.tar", "w") as archive:
        info = tarfile.TarInfo("a.png")
        archive.addfile(info, io.BytesIO(b""))
    with pytest.raises(ValueError, match="do not match"):
        inf.read_samples([tmp_path / "0.tar"])


def test_retention_task_fills_the_templates_of_the_set(
    tmp_path: pathlib.Path,
) -> None:
    _shard(tmp_path / "0.tar", [("a", 1, 5), ("b", 0, 6)])
    (tmp_path / "names").write_text("tabby_cat\ndog\n", encoding="utf-8")
    (tmp_path / "templates").write_text("a {c}.\nthe {c}.\n", encoding="utf-8")
    entry = dataclasses.replace(
        inf.RETENTION_SETS[0], shards=inf.RETENTION_SETS[0].shards[:1]
    )
    paths = {
        entry.classnames: tmp_path / "names",
        entry.templates: tmp_path / "templates",
        entry.shards[0]: tmp_path / "0.tar",
    }
    task = inf.retention_task(entry, paths.__getitem__)
    seen: list[str] = []

    class Encoder:
        def embed_texts(self, texts: Any) -> Any:
            seen.extend(texts)
            return np.array([[1.0, 0.0]] * 2 + [[0.0, 1.0]] * 2)

    weights = task.embed_texts(Encoder())  # type: ignore[arg-type]
    assert seen == ["a tabby cat.", "the tabby cat.", "a dog.", "the dog."]
    assert task.n_images == 2
    assert task.correct(np.eye(2)[[1, 1]], weights).tolist() == [True, False]


def test_recorded_scores_are_those_of_the_paper() -> None:
    assert [
        inf.recorded_model(f"p7c-std-lora-seed{s}")[rules.COUNTBENCH]
        for s in (1, 2, 3)
    ] == [434, 434, 441]
    assert inf.recorded_model(inf.GOPT) == {
        rules.IMAGENET_TEST: 8_546,
        rules.FLICKR_TEST: 4_204,
        rules.PIXMO: 432,
        rules.COUNTBENCH: 407,
    }
    seed = inf.recorded_model("p7c-std-lora-seed3")
    assert seed[rules.IMAGENET_TEST] == 8_510
    assert seed[rules.FLICKR_TEST] == 4_214
    assert inf.recorded_model("l14-openai")[rules.PIXMO] == 274
    assert inf.recorded_countbench("PE-Core-G14-448") == 206
    for name in inf.FROZEN_ENCODERS:
        assert inf.recorded_countbench(name) > 0


def test_every_tuned_model_has_a_record_of_its_weights() -> None:
    for name in inf.MODELS:
        if name.startswith("p7"):
            folder = "phase7-casp" if "7c" in name else "phase7-stage7e/arms"
            assert pathlib.Path(
                "results", folder, name, "wise_ft.json"
            ).exists()


def _coco() -> run7c.ControlSet:
    swap = ctl.swap_set(
        [[str(n) for n in range(2, 11)]] * N_IMAGES,
        counts=[2] * N_IMAGES,
        image_row=list(range(N_IMAGES)),
    )
    names = tuple(f"h{i}" for i in range(N_IMAGES))
    return run7c.ControlSet("T1", names, N_IMAGES, _images, {ctl.READOUT: swap})


def test_run_model_scores_the_merged_adapter_and_saves_vectors(
    saved: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "p7e-dfn-core-seed1"
    (saved / name).mkdir()
    (saved / "adapter-step-00400.pt").rename(
        saved / name / "adapter-step-00400.pt"
    )
    want = _merged_correct(saved / name, 0.9, 1.0)
    monkeypatch.setattr(inf.run7e, "STAGE7E_DIR", saved)
    monkeypatch.setattr(inf, "recorded_model", lambda _n: {rules.PIXMO: want})

    def embed(handle: Any, images: Any, batch: int) -> Any:
        del batch
        with torch.inference_mode():
            return handle.model.encode_image(
                torch.stack([handle.preprocess(i) for i in images])
            ).numpy()

    monkeypatch.setattr(phase5_run.embed, "embed_images", embed)
    out = saved / "out"
    record = inf.run_model(
        name,
        [_task(rules.PIXMO)],
        _coco(),
        adapters=saved,
        out_dir=out,
        device="cpu",
        batch_size=4,
    )
    assert record["correct"] == {rules.PIXMO: want}
    stored = np.load(out / "models" / "scores" / f"{name}.npz")
    assert int(stored[rules.PIXMO].sum()) == want
    vectors = np.load(out / "vectors" / f"{name}.npz")
    assert vectors["images"].shape == (N_IMAGES, 8)
    assert vectors["texts"].shape == (9, 8)
    assert np.allclose(np.linalg.norm(vectors["images"], axis=1), 1.0)

    monkeypatch.setattr(
        inf, "recorded_model", lambda _n: {rules.PIXMO: want + 3}
    )
    with pytest.raises(ValueError, match="recorded"):
        inf.run_model(
            name,
            [_task(rules.PIXMO)],
            _coco(),
            adapters=saved,
            out_dir=saved / "other",
            device="cpu",
        )
    assert not (saved / "other").exists()


def test_run_frozen_needs_the_recorded_countbench_score(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = dataclasses.replace(_loaded(_Clip()), handle=None)
    monkeypatch.setattr(inf, "load_frozen", lambda *_a, **_k: loaded)
    monkeypatch.setattr(
        type(loaded.towers),
        "embed_images",
        lambda self, images: np.ones((len(list(images)), 8)),
        raising=False,
    )
    tasks = [_task(rules.COUNTBENCH), _task(rules.PIXMO)]
    got = int(inf.score(loaded, tasks, 4)[rules.COUNTBENCH].sum())
    monkeypatch.setattr(inf, "recorded_countbench", lambda _n: got)
    record = inf.run_frozen("x", tasks, out_dir=tmp_path, device="cpu")
    assert record["items"] == {rules.COUNTBENCH: 40, rules.PIXMO: 40}
    monkeypatch.setattr(inf, "recorded_countbench", lambda _n: got + 9)
    with pytest.raises(ValueError, match="recorded"):
        inf.run_frozen("y", tasks, out_dir=tmp_path, device="cpu")
    assert not (tmp_path / "frozen" / "y.json").exists()


def test_retention_verdict_counts_sets_below_the_limit() -> None:
    items = {"a": 1_000, "b": 1_000}
    frozen = {"a": 900, "b": 500}

    def verdict(*seeds: tuple[int, int]) -> dict[str, object]:
        return rules.retention_verdict(
            [{"a": a, "b": b} for a, b in seeds], frozen, items
        )

    # A mean drop of exactly one point holds, one more image does not.
    assert verdict((880, 500), (890, 510), (900, 520))["verdict"] == "holds"
    out = verdict((880, 500), (889, 510), (900, 520))
    assert out["verdict"] == "partial"
    assert out["sets_below_limit"] == ["a"]
    assert out["worst_seed"] == {"a": -2.0, "b": 0.0}
    assert verdict((850, 495), (850, 495))["verdict"] == "fails"
    # The mean over sets is exactly -1 here; floats give a little less.
    exact = rules.retention_verdict(
        [{"a": 489, "b": 478, "c": 503}],
        dict.fromkeys("abc", 500),
        dict.fromkeys("abc", 1_000),
    )
    assert exact["verdict"] == "partial"


def test_retention_reads_every_recipe(tmp_path: pathlib.Path) -> None:
    names = [entry.name for entry in inf.RETENTION_SETS]
    assert len(set(names)) == 7
    for model in inf.MODELS:
        run7c._write_json(
            tmp_path / "models" / f"{model}.json",
            {
                "correct": dict.fromkeys(
                    names, 70 if "dfn-core" in model else 80
                ),
                "items": dict.fromkeys(names, 100),
            },
        )
    out = inf.run_retention(tmp_path)
    assert out["p7e-dfn-core"]["verdict"] == "fails"
    assert out["p7c-std-lora"]["verdict"] == "holds"
    assert run7f.STAGE7F_DIR.name == "phase7-stage7f"
