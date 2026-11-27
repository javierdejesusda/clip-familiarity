import dataclasses
import zipfile

import numpy as np
import pytest
import torch

from clipfam import embed
from clipfam import fetch
from clipfam import letitwag
from clipfam import models
from clipfam.analysis import known


def test_model_registry_matches_pinned_weights():
    assert set(models.MODEL_SPECS) == {
        "b32-laion400m-e32",
        "b32-400m-3b",
        "b32-400m-13b",
        "b32-400m-34b",
    }
    main = models.MODEL_SPECS["b32-laion400m-e32"]
    assert (main.architecture, main.pretrained_tag) == (
        "ViT-B-32",
        "laion400m_e32",
    )
    assert main.filename == "open_clip_model.safetensors"
    for samples, tail in [
        ("3B", "1e-3_bs-88k"),
        ("13B", "1e-3_bs-86k"),
        ("34B", "5e-4_bs-32k"),
    ]:
        spec = models.MODEL_SPECS[f"b32-400m-{samples.lower()}"]
        assert spec.samples_seen == int(samples[:-1]) * 10**9
        assert (
            spec.filename
            == f"Model-B-32_Data-400M_Samples-{samples}_lr-{tail}.pt"
        )


def test_load_model_uses_eval_mode_and_exponentiated_scale(monkeypatch):
    calls = []
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(2.0))
    monkeypatch.setattr(
        models.fetch, "fetch_model_weights", lambda *_: "weights"
    )
    monkeypatch.setattr(
        models.open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            calls.append((args, kwargs)) or (tower, None, "pre")
        ),
    )
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda _: "tok")
    spec = models.MODEL_SPECS["b32-laion400m-e32"]
    handle = models.load_model(spec, "cpu")
    assert not handle.model.training
    assert handle.logit_scale == pytest.approx(
        torch.exp(torch.tensor(2.0)).item()
    )
    assert (handle.preprocess, handle.tokenizer) == ("pre", "tok")
    assert calls[0][1]["force_quick_gelu"]
    assert calls[0][1]["pretrained"] == "weights"


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize(
    "name", ["b32-400m-3b", "b32-400m-13b", "b32-400m-34b"]
)
def test_ladder_checkpoint_loads_with_open_clip(name):
    spec = models.MODEL_SPECS[name]
    path = models.fetch_model(spec)
    handle = models.load_model(spec, "cpu")
    assert handle.model.text_projection.shape == (512, 512)
    assert handle.logit_scale > 0
    print(
        f"{name}: {path.stat().st_size} bytes, scale={handle.logit_scale:.6f}"
    )


def test_pinned_ladder_loads_numpy_metrics_without_unsafe_unpickling(
    tmp_path, monkeypatch
):
    modern = tmp_path / "modern.pt"
    legacy = tmp_path / "legacy.pt"
    torch.save({"metric": np.float64(0.2)}, modern)
    with (
        zipfile.ZipFile(modern) as source,
        zipfile.ZipFile(legacy, "w") as target,
    ):
        for name in source.namelist():
            data = source.read(name)
            if name.endswith("/data.pkl"):
                data = data.replace(
                    b"cnumpy._core.multiarray\nscalar\n",
                    b"cnumpy.core.multiarray\nscalar\n",
                )
            target.writestr(name, data)

    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(2.0))

    def create(*args, pretrained, weights_only, **kwargs):
        assert weights_only
        state = torch.load(pretrained, weights_only=weights_only)
        assert state["metric"] == pytest.approx(0.2)
        return tower, None, None

    monkeypatch.setattr(models, "fetch_model", lambda _: legacy)
    monkeypatch.setattr(models.open_clip, "create_model_and_transforms", create)
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda _: None)
    safe_before = torch.serialization.get_safe_globals()
    models.load_model(models.MODEL_SPECS["b32-400m-3b"], "cpu")
    assert torch.serialization.get_safe_globals() == safe_before


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.slow
def test_ladder_configured_activation_beats_alternative_on_cifar100():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for two ladder inference passes")
    path, *_ = fetch.fetch_image_shards("cifar100")
    names = letitwag.shard_class_names(path)
    rows = list(letitwag.iter_image_rows([path], per_class_cap=4))
    labels = np.asarray([row.label for row in rows])
    spec = models.MODEL_SPECS["b32-400m-3b"]
    alternative = dataclasses.replace(spec, architecture="ViT-B-32-quickgelu")

    def accuracy(checkpoint):
        handle = models.load_model(checkpoint, "cuda")
        images = embed.embed_images(handle, (row.image for row in rows), 32)
        texts = embed.embed_texts(handle, names, "ensemble")
        result = known.zero_shot(images, texts, handle.logit_scale, labels)
        return float(np.mean(result.correct))

    configured = accuracy(spec)
    with models._checkpoint_globals(spec):
        other = accuracy(alternative)
    print(f"Ladder activation: configured={configured:.3f}, other={other:.3f}")
    assert len(labels) == 400
    assert configured > 0.30
    assert configured > other
