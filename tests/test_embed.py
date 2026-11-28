import json

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import embed
from clipfam import models


class _StubTower:
    embed_dim = 2

    def encode_text(self, text, normalize=False):
        assert not normalize
        return text.to(torch.float64)

    def encode_image(self, image, normalize=False):
        assert not normalize
        return image.to(torch.float64)


class _StubTokenizer:
    def __init__(self):
        self.batches = []

    def __call__(self, texts):
        self.batches.append(texts)
        return torch.tensor([[len(prompt), 2] for prompt in texts])

    def encode(self, text, add_special_tokens=True):
        assert not add_special_tokens
        return [0 for _ in text.split()]


@pytest.fixture
def handle():
    return models.ModelHandle(
        _StubTower(),
        lambda image: torch.tensor(image.getpixel((0, 0))),
        _StubTokenizer(),
        100.0,
    )


def test_text_embeddings_use_raw_projections_in_order_and_batches(handle):
    names = ["cat", "blue jay", "dog"]
    raw = embed.embed_texts(handle, names, templates="raw", batch_size=2)
    assert raw.dtype == np.float32
    np.testing.assert_array_equal(raw, [[3, 2], [8, 2], [3, 2]])
    assert handle.tokenizer.batches == [names[:2], names[2:]]
    primary = embed.embed_texts(handle, ["cat"])
    np.testing.assert_array_equal(primary, [[len("a photo of a cat."), 2]])


def test_ensemble_averages_unit_projections_and_uses_all_80_prompts(handle):
    combined = embed.embed_texts(handle, ["cat"], templates=("{}", "a {}"))
    vectors = np.array([[3, 2], [5, 2]], dtype=float)
    expected = (vectors / np.linalg.norm(vectors, axis=1)[:, None]).mean(0)
    np.testing.assert_allclose(combined[0], expected / np.linalg.norm(expected))
    handle.tokenizer.batches.clear()
    ensemble = embed.embed_texts(
        handle, ["cat"], templates="ensemble", batch_size=13
    )
    prompts = [text for batch in handle.tokenizer.batches for text in batch]
    assert len(prompts) == 80
    assert all("cat" in prompt for prompt in prompts)
    assert all(len(batch) <= 13 for batch in handle.tokenizer.batches)
    vectors = np.array([[len(prompt), 2] for prompt in prompts], dtype=float)
    expected = (vectors / np.linalg.norm(vectors, axis=1)[:, None]).mean(0)
    np.testing.assert_allclose(
        ensemble[0], expected / np.linalg.norm(expected), atol=1e-7
    )


def test_image_embeddings_stream_images_and_keep_raw_projections(handle):
    images = (Image.new("LA", (1, 1), (pixel, 10)) for pixel in (4, 2, 1))
    raw = embed.embed_images(handle, images, batch_size=2)
    assert raw.dtype == np.float32
    np.testing.assert_array_equal(raw, [[4, 10], [2, 10], [1, 10]])


def test_empty_inputs_keep_the_model_projection_width(handle):
    assert embed.embed_texts(handle, ()).shape == (0, 2)
    assert embed.embed_images(handle, ()).shape == (0, 2)


def test_token_counts_count_body_id_zero_without_special_tokens(handle):
    np.testing.assert_array_equal(
        embed.token_counts(handle, ["two words", ""]), [2, 0]
    )


def test_embedding_cache_round_trip_keeps_arrays_and_provenance(tmp_path):
    spec = models.MODEL_SPECS["b32-laion400m-e32"]
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    path = embed.save_embedding_cache(
        spec,
        "seen",
        {"raw_x": values, "names": np.array(["cat"])},
        "photo",
        tmp_path,
    )
    assert path == tmp_path / spec.name / "seen.npz"
    arrays, metadata = embed.load_embedding_cache(spec, "seen", tmp_path)
    np.testing.assert_array_equal(arrays["raw_x"], values)
    np.testing.assert_array_equal(arrays["names"], ["cat"])
    assert metadata == json.loads(
        path.with_suffix(".json").read_text(encoding="utf-8")
    )
    assert metadata["model_spec"]["revision"] == spec.revision
    assert metadata["template"] == "photo"
    assert metadata["open_clip_version"]
    assert metadata["created"].endswith("+00:00")


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
def test_real_main_model_embeds_three_names_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    spec = models.MODEL_SPECS["b32-laion400m-e32"]
    path = models.fetch_model(spec)
    handle = models.load_model(spec, "cuda")
    raw = embed.embed_texts(handle, ["acorn woodpecker", "cat", "airplane"])
    norms = np.linalg.norm(raw, axis=1)
    print(
        f"{spec.name}: {path.stat().st_size} bytes, {raw.shape}, "
        f"norms={norms.tolist()}"
    )
    assert raw.shape == (3, 512)
    assert raw.dtype == np.float32
    assert np.all(np.isfinite(raw))
    assert not np.allclose(norms, 1)
