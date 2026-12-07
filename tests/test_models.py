import dataclasses
import types
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
import transformers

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
    # The context rebuilds the registry set on exit, so only its contents,
    # not its iteration order, are restored.
    assert set(torch.serialization.get_safe_globals()) == set(safe_before)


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


def test_gate_registry_pins_rn50_checkpoints_outside_the_ladder():
    assert set(models.GATE_MODEL_SPECS) == {"rn50-cc12m", "rn50-yfcc15m"}
    assert set(models.GATE_MODEL_SPECS).isdisjoint(models.MODEL_SPECS)
    for name, repo, revision in [
        (
            "rn50-cc12m",
            "timm/resnet50_clip.cc12m",
            "d72a2fdb0278498f216ca970010d730b95249beb",
        ),
        (
            "rn50-yfcc15m",
            "timm/resnet50_clip.yfcc15m",
            "c94a9e3bde942b58c1cd13bb0a03d3c1ff4cb056",
        ),
    ]:
        spec = models.GATE_MODEL_SPECS[name]
        assert (spec.repo_id, spec.revision) == (repo, revision)
        assert spec.filename == "open_clip_model.safetensors"
        assert spec.architecture == "RN50-quickgelu"
        assert spec.pretrained_tag == name.removeprefix("rn50-")


def test_gate_model_loads_with_its_tag_preprocessing(monkeypatch):
    calls = []
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(1.0))
    monkeypatch.setattr(
        models.fetch, "fetch_model_weights", lambda *args: ("weights", args)
    )
    monkeypatch.setattr(
        models.open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            calls.append((args, kwargs)) or (tower, None, "pre")
        ),
    )
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda name: name)
    spec = models.GATE_MODEL_SPECS["rn50-yfcc15m"]
    handle = models.load_model(spec, "cpu")
    (architecture,), options = calls[0]
    assert architecture == "RN50-quickgelu"
    assert options["force_quick_gelu"] is True
    assert options["image_interpolation"] == "bicubic"
    assert options["image_resize_mode"] == "shortest"
    assert "timm/resnet50_clip.yfcc15m" in options["pretrained"]
    assert handle.tokenizer == "RN50-quickgelu"


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize("name", ["rn50-cc12m", "rn50-yfcc15m"])
def test_gate_checkpoint_embeds_related_prompts_closer(name):
    spec = models.GATE_MODEL_SPECS[name]
    path = models.fetch_model(spec)
    handle = models.load_model(spec, "cpu")
    assert handle.model.text_projection.shape == (512, 1024)
    assert handle.model.embed_dim == 1024
    raw = embed.embed_texts(handle, ("dog", "puppy", "truck"), "photo", 3)
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[2]
    print(
        f"{name}: {path.stat().st_size} bytes, scale={handle.logit_scale:.3f}"
    )


def test_number_registry_pins_openai_b32_outside_the_ladder_and_gates():
    assert set(models.NUMBER_MODEL_SPECS) == {"b32-openai"}
    assert set(models.NUMBER_MODEL_SPECS).isdisjoint(models.MODEL_SPECS)
    assert set(models.NUMBER_MODEL_SPECS).isdisjoint(models.GATE_MODEL_SPECS)
    spec = models.NUMBER_MODEL_SPECS["b32-openai"]
    assert (spec.repo_id, spec.revision) == (
        "timm/vit_base_patch32_clip_224.openai",
        "a6f597a30f7b82c51704746581f9a4e41421e878",
    )
    assert spec.filename == "open_clip_model.safetensors"
    assert (spec.architecture, spec.pretrained_tag) == ("ViT-B-32", "openai")


def test_number_model_loads_with_its_tag_preprocessing(monkeypatch):
    calls = []
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(1.0))
    monkeypatch.setattr(
        models.fetch, "fetch_model_weights", lambda *args: ("weights", args)
    )
    monkeypatch.setattr(
        models.open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            calls.append((args, kwargs)) or (tower, None, "pre")
        ),
    )
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda name: name)
    handle = models.load_model(models.NUMBER_MODEL_SPECS["b32-openai"], "cpu")
    (architecture,), options = calls[0]
    assert architecture == "ViT-B-32"
    assert options["force_quick_gelu"] is True
    assert options["image_mean"] == pytest.approx(
        (0.48145466, 0.4578275, 0.40821073)
    )
    assert options["image_interpolation"] == "bicubic"
    assert options["image_resize_mode"] == "shortest"
    assert "timm/vit_base_patch32_clip_224.openai" in options["pretrained"]
    assert handle.tokenizer == "ViT-B-32"


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.slow
def test_number_openai_checkpoint_embeds_related_prompts_closer():
    spec = models.NUMBER_MODEL_SPECS["b32-openai"]
    path = models.fetch_model(spec)
    handle = models.load_model(spec, "cpu")
    assert handle.model.text_projection.shape == (512, 512)
    assert handle.model.embed_dim == 512
    raw = embed.embed_texts(handle, ("dog", "puppy", "truck"), "photo", 3)
    assert raw.shape == (3, 512)
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[2]
    print(
        f"b32-openai: {path.stat().st_size} bytes, "
        f"scale={handle.logit_scale:.3f}"
    )


def test_replication_registry_pins_five_unseen_checkpoints():
    expected = {
        "b16-laion400m-e32": (
            "timm/vit_base_patch16_clip_224.laion400m_e32",
            "f07dd91aded299f886ab2e484b7fb84de65fc46d",
            "ViT-B-16",
            "laion400m_e32",
            400_000_000 * 32,
        ),
        "b16-openai": (
            "timm/vit_base_patch16_clip_224.openai",
            "977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d",
            "ViT-B-16",
            "openai",
            0,
        ),
        "l14-laion400m-e32": (
            "timm/vit_large_patch14_clip_224.laion400m_e32",
            "2fa800248fb235f0c0f7b55efe4ddcf6a397e5ab",
            "ViT-L-14",
            "laion400m_e32",
            400_000_000 * 32,
        ),
        "l14-openai": (
            "timm/vit_large_patch14_clip_224.openai",
            "18d0535469bb561bf468d76c1d73aa35156c922b",
            "ViT-L-14",
            "openai",
            0,
        ),
        "siglip-b16-webli": (
            "timm/ViT-B-16-SigLIP",
            "41f575766f40e752fdd1383e9565b7f02388c1c4",
            "ViT-B-16-SigLIP",
            "webli",
            0,
        ),
    }
    assert set(models.REPLICATION_MODEL_SPECS) == set(expected)
    for prior in (
        models.MODEL_SPECS,
        models.GATE_MODEL_SPECS,
        models.NUMBER_MODEL_SPECS,
    ):
        assert set(models.REPLICATION_MODEL_SPECS).isdisjoint(prior)
    for name, (repo, revision, arch, tag, samples) in expected.items():
        spec = models.REPLICATION_MODEL_SPECS[name]
        assert (spec.repo_id, spec.revision) == (repo, revision)
        assert spec.filename == "open_clip_model.safetensors"
        assert (spec.architecture, spec.pretrained_tag) == (arch, tag)
        assert spec.samples_seen == samples


@pytest.mark.parametrize(
    ("name", "quick_gelu", "mean", "resize_mode", "has_hf_tok"),
    [
        (
            "b16-laion400m-e32",
            False,
            (0.48145466, 0.4578275, 0.40821073),
            "shortest",
            False,
        ),
        (
            "b16-openai",
            True,
            (0.48145466, 0.4578275, 0.40821073),
            "shortest",
            False,
        ),
        (
            "l14-laion400m-e32",
            False,
            (0.48145466, 0.4578275, 0.40821073),
            "shortest",
            False,
        ),
        (
            "l14-openai",
            True,
            (0.48145466, 0.4578275, 0.40821073),
            "shortest",
            False,
        ),
        ("siglip-b16-webli", False, (0.5, 0.5, 0.5), "squash", True),
    ],
)
def test_replication_models_load_with_tag_preprocessing_and_quick_gelu_default(
    monkeypatch, name, quick_gelu, mean, resize_mode, has_hf_tok
):
    calls = []
    tok_calls = []
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(1.0))
    monkeypatch.setattr(
        models.fetch, "fetch_model_weights", lambda *args: ("weights", args)
    )
    monkeypatch.setattr(
        models.open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            calls.append((args, kwargs)) or (tower, None, "pre")
        ),
    )

    def get_tok(arch, **kwargs):
        tok_calls.append((arch, kwargs))
        return ("tok", arch, kwargs)

    monkeypatch.setattr(models.open_clip, "get_tokenizer", get_tok)
    spec = models.REPLICATION_MODEL_SPECS[name]
    handle = models.load_model(spec, "cpu")
    (architecture,), options = calls[0]
    assert architecture == spec.architecture
    assert options["force_quick_gelu"] is quick_gelu
    assert options["image_mean"] == pytest.approx(mean)
    if has_hf_tok:
        assert options["image_std"] == pytest.approx((0.5, 0.5, 0.5))
    assert options["image_interpolation"] == "bicubic"
    assert options["image_resize_mode"] == resize_mode
    assert spec.repo_id in options["pretrained"]
    assert len(tok_calls) == 1
    tok_arch, tok_kwargs = tok_calls[0]
    assert tok_arch == spec.architecture
    if has_hf_tok:
        assert tok_kwargs["revision"] == spec.revision
        assert tok_kwargs["token"] is False
        assert isinstance(tok_kwargs["config"], transformers.PreTrainedConfig)
    else:
        assert tok_kwargs == {}
    assert handle.tokenizer == ("tok", spec.architecture, tok_kwargs)


def test_fetch_model_assets_includes_tokenizer_files_for_hf_models(
    monkeypatch,
):
    fetched = []
    monkeypatch.setattr(
        models.fetch,
        "fetch_model_weights",
        lambda repo, filename, revision: (
            fetched.append((repo, filename, revision)) or filename
        ),
    )
    b16 = models.REPLICATION_MODEL_SPECS["b16-laion400m-e32"]
    assert models.fetch_model_assets(b16) == ("open_clip_model.safetensors",)
    assert fetched == [(b16.repo_id, b16.filename, b16.revision)]

    fetched.clear()
    siglip = models.REPLICATION_MODEL_SPECS["siglip-b16-webli"]
    assert models.fetch_model_assets(siglip) == (
        "open_clip_model.safetensors",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    )
    assert fetched == [
        (siglip.repo_id, filename, siglip.revision)
        for filename in (
            "open_clip_model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
        )
    ]


def test_replication_families_maps_all_five_models_to_three_families():
    assert isinstance(models.REPLICATION_FAMILIES, types.MappingProxyType)
    assert dict(models.REPLICATION_FAMILIES) == {
        "b16-laion400m-e32": "b16",
        "b16-openai": "b16",
        "l14-laion400m-e32": "l14",
        "l14-openai": "l14",
        "siglip-b16-webli": "siglip",
    }
    assert set(models.REPLICATION_FAMILIES) == set(
        models.REPLICATION_MODEL_SPECS
    )


def test_fetch_model_assets_rejects_mismatched_hf_tokenizer_repo():
    mismatched = models.ModelSpec(
        name="bad-siglip",
        repo_id="other/repo",
        revision="deadbeef",
        filename="open_clip_model.safetensors",
        samples_seen=0,
        architecture="ViT-B-16-SigLIP",
        pretrained_tag="webli",
    )
    with pytest.raises(ValueError, match="HF tokenizer repo"):
        models.fetch_model_assets(mismatched)
    with pytest.raises(ValueError, match="HF tokenizer repo"):
        models.load_model(mismatched, "cpu")


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "expected_dim"),
    [
        ("b16-laion400m-e32", 512),
        ("b16-openai", 512),
        ("l14-laion400m-e32", 768),
        ("l14-openai", 768),
        ("siglip-b16-webli", 768),
    ],
)
def test_replication_checkpoint_embeds_related_prompts_closer(
    name, expected_dim
):
    spec = models.REPLICATION_MODEL_SPECS[name]
    assets = models.fetch_model_assets(spec)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    handle = models.load_model(spec, device)
    assert handle.model.embed_dim == expected_dim
    assert handle.logit_scale > 0
    raw = embed.embed_texts(handle, ("dog", "puppy", "truck"), "photo", 3)
    assert raw.shape == (3, expected_dim)
    assert np.isfinite(raw).all()
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[2]
    img = embed.embed_images(
        handle, [Image.new("RGB", (64, 64), (128, 128, 128))], 1
    )
    assert img.shape == (1, expected_dim)
    assert np.isfinite(img).all()
    counts = embed.token_counts(handle, ("a photo of 3 dogs", "three dogs"))
    assert counts.dtype == np.int64
    assert (counts > 0).all()
    print(
        f"{name}: {assets[0].stat().st_size} bytes, "
        f"dim={expected_dim}, scale={handle.logit_scale:.3f}"
    )
