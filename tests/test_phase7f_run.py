"""Tests for the Stage 7F weight sweep."""

import csv
import io
import json
import pathlib
from typing import Any
from typing import cast
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import models
from clipfam import phase5_run
from clipfam import phase7c_run as run7c
from clipfam import phase7e_lora as lora7e
from clipfam import phase7e_run as run7e
from clipfam import phase7f_run as run7f
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7f_decision as rules
from tests.test_phase7e_lora import _TinyNativeClip

ARM = "p7e-dfn-core-seed1"
N_IMAGES = 40


class _Clip(_TinyNativeClip):
    def encode_image(
        self, images: torch.Tensor, normalize: bool = False
    ) -> torch.Tensor:
        del normalize
        return super().encode_image(images)


class _Towers:
    def __init__(self, model: _Clip) -> None:
        self._model = model

    def embed_texts(self, texts: Any) -> Any:
        tokens = torch.tensor([[int(t), 3, 7, 1] for t in texts])
        with torch.inference_mode():
            return self._model.encode_text(tokens).numpy()


def _loaded(model: _Clip) -> phase5_run.LoadedEncoder:
    handle = models.ModelHandle(
        model=cast(models.ClipTower, model),
        preprocess=_pixels,
        tokenizer=cast(models.ClipTokenizer, None),
        logit_scale=12.0,
    )
    return phase5_run.LoadedEncoder(
        towers=cast(Any, _Towers(model)),
        token_counts=lambda ts: np.full(len(ts), 4),
        checkpoint_pin="pin",
        preprocess="prep",
        params=(1, 1, 2),
        handle=handle,
    )


def _pixels(image: Image.Image) -> torch.Tensor:
    seed = int(np.asarray(image)[0, 0, 0])
    return torch.randn(3, 2, 2, generator=torch.Generator().manual_seed(seed))


def _images() -> list[Image.Image]:
    return [Image.new("RGB", (2, 2), (i, 0, 0)) for i in range(N_IMAGES)]


def _task(name: str) -> run7f.Task:
    truth = np.arange(N_IMAGES) % 9
    return run7f.Task(
        name=name,
        images=_images,
        n_images=N_IMAGES,
        embed_texts=lambda encoder: run7f._unit(
            encoder.embed_texts([str(i) for i in range(9)])
        ),
        correct=lambda x, t: np.asarray(
            np.argmax(x @ t.T, axis=1) == truth, dtype=np.bool_
        ),
    )


def _write_json(path: pathlib.Path, content: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


@pytest.fixture
def saved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Saves an adapter and its Stage 7E records, scored by a real merge."""
    torch.manual_seed(3)
    weights = _Clip().state_dict()

    def load(
        base_name: str, *, device: str, batch_size: int
    ) -> tuple[phase5_run.LoadedEncoder, int]:
        del base_name, device, batch_size
        model = _Clip()
        model.load_state_dict(weights)
        return _loaded(model), 77

    monkeypatch.setattr(run7e, "load_stage7e_base", load)
    model = _Clip()
    model.load_state_dict(weights)
    handle = lora7e.apply_native_clip_lora(
        model, rank=2, alpha=4.0, adapt_text=True, seed=0
    )
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "lora_b"):
                cast(torch.Tensor, module.lora_b).normal_(std=0.6)
    state = lora7e.native_clip_state_dict(model, handle)
    torch.save(
        {
            "base_name": "dfn-l14-dfn2b",
            "run_name": ARM,
            "checkpoint_step": 400,
            "alpha_vis": 0.9,
            "alpha_text": 1.0,
            "lora": state["lora"],
            "meta": state["meta"],
        },
        tmp_path / "adapter-step-00400.pt",
    )
    pairs = [(v, t) for v in (0.0, 0.5, 0.9) for t in (0.0, 1.0)]
    _write_json(
        tmp_path / "arms" / ARM / "wise_ft.json",
        {
            "selected_checkpoint_step": 400,
            "selected": {"alpha_vis": 0.9, "alpha_text": 1.0},
            "sweeps": [
                {
                    "checkpoint_step": 400,
                    "grid": [
                        {
                            "alpha_vis": v,
                            "alpha_text": t,
                            "metrics": {
                                "d_nat_top1": v,
                                "d_b_top1": t,
                                "d_b_rho": 0.1,
                            },
                        }
                        for v, t in pairs
                    ],
                }
            ],
        },
    )
    return tmp_path


def _merged_correct(folder: pathlib.Path, vis: float, text: float) -> int:
    loaded, _, _ = run7e.load_merged_stage7e_encoder(
        folder / "adapter-step-00400.pt",
        device="cpu",
        batch_size=4,
        override_alpha_vis=vis,
        override_alpha_text=text,
    )
    assert loaded.handle is not None
    task = _task(rules.PIXMO)
    pixels = torch.stack([_pixels(image) for image in _images()])
    with torch.inference_mode():
        x = loaded.handle.model.encode_image(pixels).numpy()
    return int(
        task.correct(run7f._unit(x), task.embed_texts(loaded.towers)).sum()
    )


def _record_scores(
    monkeypatch: pytest.MonkeyPatch, frozen: int, tuned: int
) -> None:
    table = {"dfn-l14-dfn2b": frozen, ARM: tuned}
    monkeypatch.setattr(
        run7f,
        "recorded_counts",
        lambda model, _dir: {
            rules.PIXMO: table[model],
            rules.IMAGENET_TEST: 9_999,
        },
    )


def test_sweep_matches_a_separate_merge_for_every_pair(
    saved: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record_scores(
        monkeypatch,
        _merged_correct(saved, 0.0, 0.0),
        _merged_correct(saved, 0.9, 1.0),
    )
    record = run7f.run_sweep(
        ARM,
        saved / "adapter-step-00400.pt",
        tasks=[_task(rules.PIXMO)],
        out_dir=saved / "out",
        stage7e_dir=saved,
        device="cpu",
        batch_size=7,
    )
    got = {
        (p["alpha_vis"], p["alpha_text"]): p["correct"][rules.PIXMO]
        for p in record["points"]
    }
    want = {pair: _merged_correct(saved, *pair) for pair in got}
    assert got == want
    assert len(set(got.values())) >= 4
    assert record["points"][1]["d_b_top1"] == 1.0
    stored = np.load(saved / "out" / "scores" / f"{ARM}.npz")
    assert stored[rules.PIXMO].shape == (6, N_IMAGES)
    assert stored[rules.PIXMO].sum(axis=1).tolist() == [
        got[pair] for pair in map(tuple, stored["pairs"].tolist())
    ]


def test_sweep_writes_nothing_when_a_recorded_score_differs(
    saved: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tuned = _merged_correct(saved, 0.9, 1.0)
    _record_scores(monkeypatch, _merged_correct(saved, 0.0, 0.0), tuned + 3)
    with pytest.raises(ValueError, match=f"{ARM}: pixmo_count"):
        run7f.run_sweep(
            ARM,
            saved / "adapter-step-00400.pt",
            tasks=[_task(rules.PIXMO)],
            out_dir=saved / "out",
            stage7e_dir=saved,
            device="cpu",
        )
    assert not (saved / "out").exists()


def test_sweep_refuses_an_adapter_of_another_step(saved: pathlib.Path) -> None:
    other = saved / "adapter-step-00200.pt"
    other.write_bytes((saved / "adapter-step-00400.pt").read_bytes())
    with pytest.raises(ValueError, match="is not step 400"):
        run7f.run_sweep(ARM, other, tasks=[], stage7e_dir=saved, device="cpu")


@pytest.mark.parametrize(
    "change", [{"run_name": "p7f-dfn-norep-seed1"}, {"checkpoint_step": 200}]
)
def test_sweep_refuses_an_adapter_with_other_contents(
    saved: pathlib.Path, change: dict[str, Any]
) -> None:
    path = saved / "adapter-step-00400.pt"
    torch.save({**torch.load(path, weights_only=True), **change}, path)
    with pytest.raises(ValueError, match="is not step 400"):
        run7f.run_sweep(ARM, path, tasks=[], stage7e_dir=saved, device="cpu")


def test_sweep_of_a_new_arm_checks_only_the_frozen_model(
    saved: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = "p7f-dfn-reponly-seed1"
    folder = saved / "arms" / new
    wise = json.loads(
        (saved / "arms" / ARM / "wise_ft.json").read_text(encoding="utf-8")
    )
    wise["selected_checkpoint_step"] = 200
    _write_json(folder / "wise_ft.json", wise)
    adapter = folder / "adapter-step-00400.pt"
    state = torch.load(saved / "adapter-step-00400.pt", weights_only=True)
    torch.save({**state, "run_name": new}, adapter)
    asked: list[str] = []

    def recorded(model: str, _dir: Any) -> dict[str, int]:
        asked.append(model)
        return {rules.PIXMO: _merged_correct(saved, 0.0, 0.0)}

    monkeypatch.setattr(run7f, "recorded_counts", recorded)
    record = run7f.run_sweep(
        new,
        adapter,
        tasks=[_task(rules.PIXMO)],
        out_dir=saved / "out",
        stage7e_dir=saved,
        step=400,
        device="cpu",
    )
    assert asked == ["dfn-l14-dfn2b"]
    assert (record["checkpoint_step"], record["selected_step"]) == (400, 200)
    stem = f"{new}-step00400"
    assert (saved / "out" / "sweeps" / f"{stem}.json").is_file()
    assert (saved / "out" / "scores" / f"{stem}.npz").is_file()


def test_cause_and_arm_read_the_right_pairs(tmp_path: pathlib.Path) -> None:
    def sweep(stem: str, step: int, full: int, chosen: int) -> None:
        points = [
            {
                "alpha_vis": vis,
                "alpha_text": 1.0,
                "correct": {
                    rules.IMAGENET_TEST: correct,
                    rules.COUNTBENCH: correct,
                },
            }
            for vis, correct in ((0.5, chosen), (1.0, full))
        ]
        _write_json(
            tmp_path / "sweeps" / f"{stem}.json",
            {
                "checkpoint_step": step,
                "stage7e_selected": [0.5, 1.0],
                "frozen": {rules.IMAGENET_TEST: 800},
                "items": {rules.IMAGENET_TEST: 1_000},
                "points": points,
            },
        )

    sweep("p7f-dfn-reponly-seed1", 400, 700, 790)
    sweep("p7f-dfn-norep-seed1", 200, 795, 795)
    sweep("p7f-dfn-norep-seed1-step00400", 400, 780, 795)
    sweep("p7f-l14-long-seed1", 1200, 100, 223)
    verdict = run7f.run_cause(out_dir=tmp_path)
    assert verdict["imagenet_loss"] == {
        "replay_only": 10.0,
        "counting_only": 2.0,
    }
    assert run7f.run_arm("p7f-l14-long-seed1", tmp_path)["advice"] == "go"
    assert (tmp_path / "cause-seed1.json").is_file()
    assert (tmp_path / "arm-p7f-l14-long-seed1.json").is_file()


def test_recorded_counts_agree_with_the_tables_of_the_paper() -> None:
    assert run7f.recorded_counts("dfn-l14-dfn2b") == {
        rules.IMAGENET_TEST: 8_212,
        rules.FLICKR_TEST: 3_767,
        rules.COUNTBENCH: 309,
        rules.PIXMO: 317,
    }
    assert run7f.recorded_counts(ARM) == {
        rules.IMAGENET_TEST: 7_458,
        rules.FLICKR_TEST: 3_380,
        rules.COUNTBENCH: 306,
        rules.PIXMO: 390,
    }


def test_counting_task_scores_only_the_kept_items() -> None:
    swap = ctl.swap_set(
        [[f"{n} cats" for n in range(2, 11)]] * 3,
        counts=[2, 3, 10],
        image_row=[0, 1, 2],
    )
    control = run7c.ControlSet("x", ("a", "b", "c"), 3, list, {"w": swap})
    task = run7f.counting_task("x", control, "w", np.array([True, False, True]))
    order = [swap.texts.index(f"{n} cats") for n in (2, 3, 9)]
    eye = np.eye(9)
    assert task.correct(eye[order], eye).tolist() == [True, False]


def test_imagenet_dev_rows_never_touch_the_test_subset() -> None:
    labels = np.tile(np.arange(4), 6)
    rows = run7f.imagenet_dev_rows(labels, per_class=2)
    assert rows == list(range(8, 16))


def test_flickr_split_and_task_rank_the_own_image(
    tmp_path: pathlib.Path,
) -> None:
    listing = tmp_path / "all.csv"
    with listing.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["raw", "split", "filename"])
        writer.writeheader()
        for name, split in (("a", "val"), ("b", "test"), ("c", "val")):
            writer.writerow(
                {
                    "raw": json.dumps([f"{name}1", f"{name}2"]),
                    "split": split,
                    "filename": f"{name}.jpg",
                }
            )
    entries = run7f.read_flickr_split(listing, "val")
    assert [e.filename for e in entries] == ["a.jpg", "c.jpg"]
    with pytest.raises(ValueError, match="no train images"):
        run7f.read_flickr_split(listing, "train")
    images_zip = tmp_path / "images.zip"
    with zipfile.ZipFile(images_zip, "w") as archive:
        for i, entry in enumerate(entries):
            data = io.BytesIO()
            Image.new("RGB", (2, 2), (i, 0, 0)).save(data, format="PNG")
            archive.writestr(f"f/{entry.filename}", data.getvalue())
    task = run7f.flickr_task("flickr_dev", entries, images_zip, "f/")
    assert [np.asarray(im)[0, 0, 0] for im in task.images()] == [0, 1]
    captions = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.1, 0.9]])
    assert task.correct(np.eye(2), captions).tolist() == [
        True,
        False,
        True,
        True,
    ]


def test_select_reads_the_dev_checks_and_writes_the_verdict(
    tmp_path: pathlib.Path,
) -> None:
    names = [*rules.TEST_LIMITS, *rules.DEV_LIMITS, rules.PIXMO]
    items = dict.fromkeys(names, 1_000)
    frozen = dict.fromkeys(names, 500)

    def point(vis: float, d_nat: float, **change: int) -> dict[str, Any]:
        return {
            "alpha_vis": vis,
            "alpha_text": 0.0,
            "correct": {n: 500 + change.get(n, 0) for n in names},
            "d_nat_top1": d_nat,
            "d_b_top1": 0.0,
            "d_b_rho": 0.0,
        }

    for seed in (1, 2, 3):
        _write_json(
            tmp_path / "sweeps" / f"p7e-dfn-core-seed{seed}.json",
            {
                "items": items,
                "frozen": frozen,
                "points": [
                    point(0.0, 0.1),
                    point(0.4, 0.2, pixmo_count=30 + seed),
                    point(1.0, 0.3, pixmo_count=80, imagenet_dev=-60),
                ],
            },
        )
    out = run7f.run_select("p7e-dfn-core", out_dir=tmp_path)
    assert [p["alpha_vis"] for p in out["selected"]] == [0.4] * 3
    assert out["pixmo_gains"] == [31, 32, 33]
    assert out["verdict"] == "safe_gain"
    assert run7f.run_reach(ARM, tmp_path)["best_safe_pixmo_gain"] == 80


def test_vismin_loads_both_activations(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def load(entry: Any, *_a: Any, **_k: Any) -> Any:
        seen.append(entry.spec.architecture)
        return _loaded(_Clip())

    monkeypatch.setattr(phase5_run, "load_encoder", load)
    monkeypatch.setattr(
        _Towers,
        "embed_images",
        lambda self, images: np.ones((len(list(images)), 8)),
        raising=False,
    )
    record = run7f.run_vismin(
        tasks=[_task(rules.IMAGENET_TEST)], out_dir=tmp_path, device="cpu"
    )
    assert seen == ["ViT-L-14-quickgelu", "ViT-L-14"]
    assert record["activation"] is None
    assert (tmp_path / "vismin.json").is_file()
