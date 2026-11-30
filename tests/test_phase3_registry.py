import dataclasses
import hashlib
import re
import types

import huggingface_hub
import numpy as np
import open_clip
from PIL import Image
import pytest
import torch
import transformers

from clipfam import embed
from clipfam import fetch
from clipfam import models
from clipfam import phase3_registry as p3

_HEX40 = re.compile("[0-9a-f]{40}")
_HEX64 = re.compile("[0-9a-f]{64}")
_EXISTING = {
    **models.MODEL_SPECS,
    **models.NUMBER_MODEL_SPECS,
    **models.REPLICATION_MODEL_SPECS,
}
_SIGLIP2_TOKENIZER = (
    ("tokenizer_config.json", 46_382),
    ("tokenizer.json", 34_362_885),
    ("special_tokens_map.json", 327),
)
_NEW_MODELS = {
    "siglip2-b16-webli": (
        "timm/ViT-B-16-SigLIP2",
        "eee10eff6dd8cabae2d7f379d4e8cfcd352030aa",
        "open_clip_model.safetensors",
        1_500_786_832,
        "ViT-B-16-SigLIP2",
        "webli",
        768,
    ),
    "siglip2-l16-256-webli": (
        "timm/ViT-L-16-SigLIP2-256",
        "da9426945c7c5acbd3afd0c158c8bb9cfd4d8cc0",
        "open_clip_model.safetensors",
        3_526_175_648,
        "ViT-L-16-SigLIP2-256",
        "webli",
        1024,
    ),
    "metaclip-b16-fullcc": (
        "timm/vit_base_patch16_clip_224.metaclip_2pt5b",
        "a984c098af95302ebc96bee023f7b8f69536f37b",
        "open_clip_model.safetensors",
        598_516_980,
        "ViT-B-16",
        "metaclip_fullcc",
        512,
    ),
    "metaclip-l14-fullcc": (
        "timm/vit_large_patch14_clip_224.metaclip_2pt5b",
        "1c09b97e09fb19bba2bf4548c9c7cca4b87f7888",
        "open_clip_model.safetensors",
        1_710_517_724,
        "ViT-L-14",
        "metaclip_fullcc",
        768,
    ),
    "dfn-b16-dfn2b": (
        "apple/DFN2B-CLIP-ViT-B-16",
        "8b023e8bb8b0a27c17859af548c9fc3105d6c29c",
        "open_clip_pytorch_model.bin",
        598_597_605,
        "ViT-B-16",
        "dfn2b",
        512,
    ),
    "dfn-l14-dfn2b": (
        "apple/DFN2B-CLIP-ViT-L-14",
        "13d68e40771108ec1812f566404e8c6f7de85f67",
        "open_clip_pytorch_model.bin",
        1_710_610_565,
        "ViT-L-14",
        "dfn2b",
        768,
    ),
    "eva02-b16-merged2b": (
        "timm/eva02_base_patch16_clip_224.merged2b_s8b_b131k",
        "1db484c6a022ce66497420e0f60800aeffae5fe3",
        "open_clip_model.safetensors",
        299_427_290,
        "EVA02-B-16",
        "merged2b_s8b_b131k",
        512,
    ),
    "eva02-l14-merged2b": (
        "timm/eva02_large_patch14_clip_224.merged2b_s4b_b131k",
        "bf4190eb65dd5204ffb03e980108beb1200e0873",
        "open_clip_model.safetensors",
        855_584_096,
        "EVA02-L-14",
        "merged2b_s4b_b131k",
        768,
    ),
}
_CONTEXT_MODELS = {
    "b32-laion2b-countercurate": (
        "CounterCurate/best-counting-clip-countercurate",
        "9f7232a32ae9b439d2b0f9703d10b24b903dddaa",
        "checkpoints/epoch_15.pt",
        1_815_699_342,
        "ViT-B-32",
        None,
        512,
    ),
    "b32-laion2b-s34b": (
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "1a25a446712ba5ee05982a381eed697ef9b435cf",
        "open_clip_model.safetensors",
        605_143_316,
        "ViT-B-32",
        "laion2b_s34b_b79k",
        512,
    ),
}
_PIXMO_MIRROR = (
    "Jiwon-Kang/pixmo-count-filtered-imgContained",
    "c598ca57e5d73154ad4daae57b6f9bb0456f82ac",
)
_DATASETS = {
    "pixmo-test": (
        *_PIXMO_MIRROR,
        (
            (
                "data/test-00000-of-00002.parquet",
                456_821_232,
                "e4a618b05d89c7d11978343077e16b20ad10989ec2a64501187f456391988788",
            ),
            (
                "data/test-00001-of-00002.parquet",
                437_748_774,
                "d27d12dbb450364ec4f8d65da87787fdcfd80e7f7bcd972a915b000e8c067a6c",
            ),
        ),
    ),
    "pixmo-val": (
        *_PIXMO_MIRROR,
        (
            (
                "data/validation-00000-of-00002.parquet",
                469_019_651,
                "460de0d6efe8d9a3ee511472540ee9257b9c79303726a3790f2d4fb42d45c87b",
            ),
            (
                "data/validation-00001-of-00002.parquet",
                468_477_868,
                "53acac125ab0a017baa6692e4e1d3a28bb370216fea84c518207332d9c2bae3c",
            ),
        ),
    ),
    "tallyqa-simple": (
        "mm-eval/TallyQA",
        "3e820ea1b6a6e859c028da4ecbeea65d37f50f3a",
        tuple(
            (f"data/test-0000{index}-of-00006.parquet", size, None)
            for index, size in enumerate(
                (
                    468_740_545,
                    461_112_517,
                    462_715_693,
                    464_683_853,
                    511_130_335,
                )
            )
        ),
    ),
    "pixmo-official": (
        "allenai/pixmo-count",
        "ebf51cf70e45d12374e64d475862e4f8d21d31d0",
        (
            ("data/test-00000-of-00001.parquet", 59_010, None),
            ("data/validation-00000-of-00001.parquet", 59_161, None),
        ),
    ),
}
_DETECTOR = (
    "google/owlv2-base-patch16-ensemble",
    "cfd3195ba4ea9592eec887ded089f4c08eff231d",
    (
        ("model.safetensors", 619_918_824),
        ("config.json", 414),
        ("preprocessor_config.json", 425),
        ("vocab.json", 1_059_962),
        ("merges.txt", 524_619),
        ("tokenizer_config.json", 1_100),
        ("special_tokens_map.json", 121),
        ("added_tokens.json", 67),
    ),
)


def _all_files():
    for files in p3.PHASE3_MODEL_FILES.values():
        yield from files
    for files in p3.PHASE3_DATASET_FILES.values():
        yield from files
    yield from p3.DETECTOR_FILES


def _check_specs(registry, expected):
    assert isinstance(registry, types.MappingProxyType)
    assert set(registry) == set(expected)
    for name, values in expected.items():
        repo, revision, filename, size, arch, tag, dim = values
        spec = registry[name]
        assert isinstance(spec, models.ModelSpec)
        assert spec.name == name
        assert (spec.repo_id, spec.revision, spec.filename) == (
            repo,
            revision,
            filename,
        )
        assert (spec.architecture, spec.pretrained_tag) == (arch, tag)
        assert spec.samples_seen == 0
        checkpoint = p3.PHASE3_MODEL_FILES[name][0]
        assert (
            checkpoint.repo_id,
            checkpoint.revision,
            checkpoint.filename,
            checkpoint.size,
            checkpoint.sha256,
            checkpoint.repo_type,
        ) == (repo, revision, filename, size, None, "model")
        assert open_clip.get_model_config(arch)["embed_dim"] == dim
        if tag is not None:
            cfg = open_clip.get_pretrained_cfg(arch, tag)
            assert cfg["hf_hub"].rstrip("/") == repo


def test_phase3_models_pin_the_eight_new_checkpoints_of_the_memo():
    _check_specs(p3.PHASE3_MODEL_SPECS, _NEW_MODELS)


def test_context_specs_pin_the_countercurate_pair():
    _check_specs(p3.PHASE3_CONTEXT_SPECS, _CONTEXT_MODELS)


def test_model_files_cover_exactly_what_load_model_fetches(monkeypatch):
    requested = []
    monkeypatch.setattr(
        models.fetch,
        "fetch_model_weights",
        lambda repo, filename, revision: (
            requested.append((repo, filename, revision)) or filename
        ),
    )
    specs = {**p3.PHASE3_MODEL_SPECS, **p3.PHASE3_CONTEXT_SPECS}
    assert set(p3.PHASE3_MODEL_FILES) == set(specs)
    for name, spec in specs.items():
        requested.clear()
        models.fetch_model_assets(spec)
        files = p3.PHASE3_MODEL_FILES[name]
        assert requested == [
            (pin.repo_id, pin.filename, pin.revision) for pin in files
        ]
    for name in ("siglip2-b16-webli", "siglip2-l16-256-webli"):
        assert [
            (pin.filename, pin.size) for pin in p3.PHASE3_MODEL_FILES[name][1:]
        ] == list(_SIGLIP2_TOKENIZER)


def test_lineages_map_the_ten_existing_and_eight_new_names_to_seven():
    assert isinstance(p3.PHASE3_LINEAGES, types.MappingProxyType)
    assert set(p3.PHASE3_LINEAGES) == set(_EXISTING) | set(_NEW_MODELS)
    assert len(_EXISTING) == 10
    assert dict(p3.PHASE3_LINEAGES) == {
        "b32-openai": "openai",
        "b16-openai": "openai",
        "l14-openai": "openai",
        "b32-laion400m-e32": "laion400m",
        "b32-400m-3b": "laion400m",
        "b32-400m-13b": "laion400m",
        "b32-400m-34b": "laion400m",
        "b16-laion400m-e32": "laion400m",
        "l14-laion400m-e32": "laion400m",
        "siglip-b16-webli": "siglip",
        "siglip2-b16-webli": "siglip2",
        "siglip2-l16-256-webli": "siglip2",
        "metaclip-b16-fullcc": "metaclip",
        "metaclip-l14-fullcc": "metaclip",
        "dfn-b16-dfn2b": "dfn",
        "dfn-l14-dfn2b": "dfn",
        "eva02-b16-merged2b": "eva02",
        "eva02-l14-merged2b": "eva02",
    }
    assert len(set(p3.PHASE3_LINEAGES.values())) == 7
    assert set(p3.PHASE3_LINEAGES).isdisjoint(models.GATE_MODEL_SPECS)
    assert set(p3.PHASE3_LINEAGES).isdisjoint(p3.PHASE3_CONTEXT_SPECS)


def test_dataset_files_pin_the_memo_shards():
    assert isinstance(p3.PHASE3_DATASET_FILES, types.MappingProxyType)
    assert set(p3.PHASE3_DATASET_FILES) == set(_DATASETS)
    for key, (repo, revision, files) in _DATASETS.items():
        pins = p3.PHASE3_DATASET_FILES[key]
        assert all(
            (pin.repo_id, pin.revision, pin.repo_type)
            == (repo, revision, "dataset")
            for pin in pins
        )
        assert [(pin.filename, pin.size, pin.sha256) for pin in pins] == list(
            files
        )
    fallback = p3.TALLYQA_FALLBACK
    assert (fallback.repo_id, fallback.revision, fallback.repo_type) == (
        "vikhyatk/tallyqa-test",
        "2636200d9845bf54d545ed9e66b2957532c5bf13",
        "dataset",
    )


def test_detector_files_pin_owlv2_base():
    repo, revision, files = _DETECTOR
    assert all(
        (pin.repo_id, pin.revision, pin.repo_type, pin.sha256)
        == (repo, revision, "model", None)
        for pin in p3.DETECTOR_FILES
    )
    assert [(pin.filename, pin.size) for pin in p3.DETECTOR_FILES] == list(
        files
    )


def test_every_pin_has_a_full_revision_a_positive_size_and_a_valid_hash():
    pins = list(_all_files())
    assert len(pins) == 10 + 2 * 3 + 2 + 2 + 5 + 2 + 8
    revisions = [pin.revision for pin in pins]
    revisions += [
        spec.revision
        for registry in (p3.PHASE3_MODEL_SPECS, p3.PHASE3_CONTEXT_SPECS)
        for spec in registry.values()
    ]
    revisions.append(p3.TALLYQA_FALLBACK.revision)
    assert all(_HEX40.fullmatch(revision) for revision in revisions)
    assert all(pin.size > 0 for pin in pins)
    hashes = [pin.sha256 for pin in pins if pin.sha256 is not None]
    assert len(hashes) == 4
    assert all(_HEX64.fullmatch(value) for value in hashes)


def test_no_new_name_or_pin_collides_with_an_existing_registry():
    existing = {
        **_EXISTING,
        **models.GATE_MODEL_SPECS,
    }
    new_names = set(p3.PHASE3_MODEL_SPECS) | set(p3.PHASE3_CONTEXT_SPECS)
    assert len(new_names) == 10
    assert new_names.isdisjoint(existing)
    old_files = {(spec.repo_id, spec.filename) for spec in existing.values()}
    new_files = {(pin.repo_id, pin.filename) for pin in _all_files()}
    assert old_files.isdisjoint(new_files)
    old_repos = {source[0] for source in fetch._IMAGE_SOURCES.values()}
    new_repos = {pin.repo_id for pin in _all_files()}
    new_repos.add(p3.TALLYQA_FALLBACK.repo_id)
    assert old_repos.isdisjoint(new_repos)
    assert {spec.repo_id for spec in existing.values()}.isdisjoint(new_repos)


def _item(**changes):
    fields = {
        "image_sha256": hashlib.sha256(b"image").hexdigest(),
        "noun_phrase": "wild birds",
        "count": 3,
        "category": "wild birds",
        "benchmark": "pixmo-test",
    }
    fields.update(changes)
    return p3.CountItem(**fields)


def test_image_sha256_is_the_hex_digest_of_the_embedded_bytes():
    assert p3.image_sha256(b"abc") == hashlib.sha256(b"abc").hexdigest()


def test_candidate_counts_follow_the_memo():
    assert dict(p3.CANDIDATE_COUNTS) == {
        "countbench": tuple(range(2, 11)),
        "pixmo-test": tuple(range(2, 11)),
        "pixmo-val": tuple(range(2, 11)),
        "tallyqa-simple": tuple(range(1, 11)),
    }


def test_count_item_is_frozen_hashable_and_compared_by_value():
    item = _item()
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.count = 4
    assert item == _item()
    assert len({item, _item(), _item(count=4)}) == 2
    assert [field.name for field in dataclasses.fields(p3.CountItem)] == [
        "image_sha256",
        "noun_phrase",
        "count",
        "category",
        "benchmark",
    ]
    assert _item(benchmark="tallyqa-simple", count=1).count == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"image_sha256": "ab" * 31}, "SHA-256"),
        ({"image_sha256": "AB" * 32}, "SHA-256"),
        ({"noun_phrase": ""}, "noun phrase"),
        ({"category": ""}, "category"),
        ({"benchmark": "cv-bench"}, "benchmark"),
        ({"count": 1}, "count"),
        ({"count": 11, "benchmark": "tallyqa-simple"}, "count"),
        ({"count": 0, "benchmark": "tallyqa-simple"}, "count"),
    ],
)
def test_count_item_rejects_invalid_fields(changes, message):
    with pytest.raises(ValueError, match=message):
        _item(**changes)


def _fake_hub(monkeypatch, tmp_path, payload, cached=None):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = tmp_path / "downloaded.bin"
        path.write_bytes(payload)
        return str(path)

    monkeypatch.setattr(fetch.huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        fetch.huggingface_hub,
        "try_to_load_from_cache",
        lambda **_: None if cached is None else str(cached),
    )
    return calls


def _pin(payload, **changes):
    fields = {
        "repo_id": "org/repo",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "filename": "data/shard.parquet",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "repo_type": "dataset",
    }
    fields.update(changes)
    return p3.HubFile(**fields)


def test_fetch_pinned_downloads_the_full_revision_without_a_token(
    monkeypatch, tmp_path
):
    payload = b"parquet bytes"
    calls = _fake_hub(monkeypatch, tmp_path, payload)
    pin = _pin(payload)
    path = p3.fetch_pinned(pin)
    assert path.read_bytes() == payload
    assert calls == [
        {
            "repo_id": "org/repo",
            "filename": "data/shard.parquet",
            "revision": "0123456789abcdef0123456789abcdef01234567",
            "repo_type": "dataset",
            "token": False,
        }
    ]


def test_fetch_pinned_reuses_the_cache_without_downloading(
    monkeypatch, tmp_path
):
    payload = b"cached bytes"
    cached = tmp_path / "cached.bin"
    cached.write_bytes(payload)
    calls = _fake_hub(monkeypatch, tmp_path, b"other", cached=cached)
    assert p3.fetch_pinned(_pin(payload)) == cached
    assert calls == []


@pytest.mark.parametrize("use_cache", [False, True])
def test_fetch_pinned_rejects_a_size_mismatch(monkeypatch, tmp_path, use_cache):
    payload = b"short"
    cached = tmp_path / "cached.bin"
    cached.write_bytes(payload)
    _fake_hub(monkeypatch, tmp_path, payload, cached if use_cache else None)
    with pytest.raises(ValueError, match="size"):
        p3.fetch_pinned(_pin(payload, size=len(payload) + 1))


@pytest.mark.parametrize("use_cache", [False, True])
def test_fetch_pinned_rejects_a_sha256_mismatch(
    monkeypatch, tmp_path, use_cache
):
    payload = b"tampered"
    cached = tmp_path / "cached.bin"
    cached.write_bytes(payload)
    _fake_hub(monkeypatch, tmp_path, payload, cached if use_cache else None)
    with pytest.raises(ValueError, match="SHA-256"):
        p3.fetch_pinned(_pin(payload, sha256="0" * 64))


def test_fetch_pinned_skips_the_hash_when_none_is_pinned(monkeypatch, tmp_path):
    payload = b"model bytes"
    _fake_hub(monkeypatch, tmp_path, payload)
    pin = _pin(payload, sha256=None, repo_type="model")
    assert p3.fetch_pinned(pin).read_bytes() == payload


def _record_pins(monkeypatch, tmp_path):
    fetched = []

    def fetch_pinned(pin):
        fetched.append(pin)
        return tmp_path / "snapshot" / pin.filename

    monkeypatch.setattr(p3, "fetch_pinned", fetch_pinned)
    return fetched


def test_fetch_model_files_fetches_every_pinned_model_file(
    monkeypatch, tmp_path
):
    fetched = _record_pins(monkeypatch, tmp_path)
    spec = p3.PHASE3_MODEL_SPECS["siglip2-b16-webli"]
    paths = p3.fetch_model_files(spec)
    assert fetched == list(p3.PHASE3_MODEL_FILES[spec.name])
    assert paths[0].name == "open_clip_model.safetensors"
    assert len(paths) == 4
    with pytest.raises(ValueError, match="b32-openai"):
        p3.fetch_model_files(models.NUMBER_MODEL_SPECS["b32-openai"])


def test_fetch_dataset_files_fetches_the_shards_of_one_benchmark(
    monkeypatch, tmp_path
):
    fetched = _record_pins(monkeypatch, tmp_path)
    paths = p3.fetch_dataset_files("tallyqa-simple")
    assert fetched == list(p3.PHASE3_DATASET_FILES["tallyqa-simple"])
    assert [path.name for path in paths] == [
        f"test-0000{index}-of-00006.parquet" for index in range(5)
    ]
    with pytest.raises(ValueError, match="countbench"):
        p3.fetch_dataset_files("countbench")


def test_fetch_detector_returns_the_snapshot_directory(monkeypatch, tmp_path):
    fetched = _record_pins(monkeypatch, tmp_path)
    assert p3.fetch_detector() == tmp_path / "snapshot"
    assert fetched == list(p3.DETECTOR_FILES)


def _hub_groups():
    groups = {}
    for pin in _all_files():
        key = (pin.repo_id, pin.revision, pin.repo_type)
        groups.setdefault(key, []).append(pin)
    return groups


@pytest.mark.network
@pytest.mark.parametrize(
    "key", sorted(_hub_groups()), ids=lambda key: key[0].replace("/", "--")
)
def test_hub_metadata_matches_the_pinned_revision_sizes_and_hashes(key):
    repo_id, revision, repo_type = key
    pins = _hub_groups()[key]
    api = huggingface_hub.HfApi(token=False)
    info = api.repo_info(repo_id, revision=revision, repo_type=repo_type)
    assert info.sha == revision
    entries = {
        entry.path: entry
        for entry in api.get_paths_info(
            repo_id,
            [pin.filename for pin in pins],
            revision=revision,
            repo_type=repo_type,
        )
    }
    for pin in pins:
        entry = entries[pin.filename]
        assert entry.size == pin.size, pin.filename
        if pin.sha256 is not None:
            assert entry.lfs is not None
            assert entry.lfs.sha256 == pin.sha256, pin.filename


@pytest.mark.network
def test_tallyqa_fallback_revision_exists():
    pin = p3.TALLYQA_FALLBACK
    info = huggingface_hub.HfApi(token=False).repo_info(
        pin.repo_id, revision=pin.revision, repo_type=pin.repo_type
    )
    assert info.sha == pin.revision


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return "cuda"


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "expected_dim"),
    [
        (name, values[-1])
        for name, values in {**_NEW_MODELS, **_CONTEXT_MODELS}.items()
    ],
)
def test_phase3_checkpoint_loads_on_cuda_and_embeds(name, expected_dim):
    device = _cuda()
    spec = {**p3.PHASE3_MODEL_SPECS, **p3.PHASE3_CONTEXT_SPECS}[name]
    paths = p3.fetch_model_files(spec)
    handle = models.load_model(spec, device)
    assert handle.model.embed_dim == expected_dim
    assert handle.logit_scale > 0
    raw = embed.embed_texts(handle, ("dog", "puppy", "truck"), "photo", 3)
    assert raw.shape == (3, expected_dim)
    assert np.isfinite(raw).all()
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[2]
    image = embed.embed_images(
        handle, [Image.new("RGB", (64, 64), (128, 128, 128))], 1
    )
    assert image.shape == (1, expected_dim)
    assert np.isfinite(image).all()
    print(
        f"{name}: {paths[0].stat().st_size} bytes, dim={image.shape[1]}, "
        f"scale={handle.logit_scale:.3f}"
    )


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.slow
def test_countercurate_checkpoint_unpickles_with_weights_only():
    spec = p3.PHASE3_CONTEXT_SPECS["b32-laion2b-countercurate"]
    checkpoint = torch.load(
        p3.fetch_model_files(spec)[0], map_location="cpu", weights_only=True
    )
    state = checkpoint["state_dict"]
    assert state
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    print(f"checkpoint keys: {sorted(checkpoint)}, first: {next(iter(state))}")


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.slow
def test_detector_loads_on_cuda_and_scores_one_query():
    device = _cuda()
    folder = p3.fetch_detector()
    processor = transformers.Owlv2Processor.from_pretrained(folder)
    detector = transformers.Owlv2ForObjectDetection.from_pretrained(folder)
    detector = detector.to(device).eval()
    inputs = processor(
        text=[["a photo of a dog"]],
        images=Image.new("RGB", (64, 64), (128, 128, 128)),
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        outputs = detector(**inputs)
    assert outputs.logits.shape[-1] == 1
    assert outputs.pred_boxes.shape[:2] == outputs.logits.shape[:2]
    assert outputs.objectness_logits.shape == outputs.logits.shape[:2]
