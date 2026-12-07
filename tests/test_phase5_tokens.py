import json
import math

import numpy as np
import open_clip
from PIL import Image
import pytest
import timm
import torch

from clipfam import models
from clipfam import phase4_registry as p4
from clipfam import phase5_registry
from clipfam import phase5_tokens as tokens

_TEXT_CFG = {
    "context_length": 8,
    "vocab_size": 50,
    "width": 16,
    "heads": 2,
    "layers": 1,
}

_TOWERS = {
    "open_clip_vit": (
        16,
        {
            "image_size": 28,
            "patch_size": 4,
            "layers": 4,
            "width": 32,
            "head_width": 16,
        },
    ),
    "timm_siglip": (
        32,
        {
            "image_size": 32,
            "timm_model_name": "vit_base_patch16_siglip_224",
            "timm_model_kwargs": {
                "depth": 4,
                "embed_dim": 32,
                "num_heads": 2,
                "patch_size": 4,
                "img_size": 32,
            },
            "timm_pool": "map",
            "timm_proj": "none",
        },
    ),
    "timm_pe_core": (
        16,
        {
            "image_size": 24,
            "timm_model_name": "vit_pe_core_large_patch14_336",
            "timm_model_kwargs": {
                "depth": 4,
                "embed_dim": 32,
                "num_heads": 2,
                "patch_size": 4,
                "img_size": 24,
                "ref_feat_shape": (6, 6),
                "num_reg_tokens": 2,
            },
            "timm_pool": "map",
            "timm_proj": None,
        },
    ),
}

_LAYOUTS = {
    "open_clip_vit": (4, 1, (7, 7)),
    "timm_siglip": (4, 0, (8, 8)),
    "timm_pe_core": (4, 3, (6, 6)),
}

_BASE_BLOCKS = {
    "siglip-b16-webli": (12, (6, 9, 12)),
    "siglip2-b16-webli": (12, (6, 9, 12)),
    "siglip2-l16-256-webli": (24, (12, 18, 24)),
    "siglip2-so400m-224": (27, (14, 20, 27)),
    "siglip2-so400m-384": (27, (14, 20, 27)),
    "PE-Core-L14-336": (24, (12, 18, 24)),
    "b16-openai": (12, (6, 9, 12)),
    "b32-openai": (12, (6, 9, 12)),
    "l14-openai": (24, (12, 18, 24)),
}


def _tiny_model(kind):
    embed_dim, vision_cfg = _TOWERS[kind]
    torch.manual_seed(0)
    return open_clip.CLIP(
        embed_dim=embed_dim, vision_cfg=vision_cfg, text_cfg=_TEXT_CFG
    ).eval()


def _to_tensor(image):
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()


def _handle(model):
    return models.ModelHandle(
        model=model,
        preprocess=_to_tensor,
        tokenizer=None,
        logit_scale=1.0,
        device="cpu",
    )


def _images(count, size, seed=0):
    rng = np.random.default_rng(seed)
    return [
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
        for _ in range(count)
    ]


def _hand_pool(grid_tokens):
    """2x2 windows over (rows, cols, width), partial windows at the edges."""
    rows, cols, _ = grid_tokens.shape
    pooled = []
    for top in range(0, rows, 2):
        for left in range(0, cols, 2):
            window = grid_tokens[top : top + 2, left : left + 2]
            pooled.append(window.reshape(-1, window.shape[-1]).mean(axis=0))
    return np.stack(pooled)


def _sha(count, salt="a"):
    return [f"{salt}{i:063d}" for i in range(count)]


def _extract(tmp_path, kind="open_clip_vit", count=5, **overrides):
    model = _tiny_model(kind)
    size = _TOWERS[kind][1]["image_size"]
    kwargs = {
        "path": tmp_path / "tokens",
        "set_name": "fitting",
        "image_ids": [f"img{i}" for i in range(count)],
        "image_sha256": _sha(count),
        "checkpoint_pin": "pin-1",
        "preprocess": "pre-1",
        "batch_size": 2,
    }
    kwargs.update(overrides)
    return model, tokens.extract(
        _handle(model), iter(_images(count, size)), **kwargs
    )


def _vision_blocks(architecture):
    vision = open_clip.get_model_config(architecture)["vision_cfg"]
    if "timm_model_name" not in vision:
        return vision["layers"]
    with torch.device("meta"):
        trunk = timm.create_model(vision["timm_model_name"], pretrained=False)
    return len(trunk.blocks)


def test_block_indices_round_half_up():
    assert tokens.block_indices(6) == (3, 5, 6)
    assert tokens.block_indices(12) == (6, 9, 12)
    assert tokens.block_indices(27) == (14, 20, 27)
    assert tokens.block_indices(2) == (1, 2, 2)


def test_block_indices_reject_nonpositive_depth():
    with pytest.raises(ValueError, match="at least one"):
        tokens.block_indices(0)


@pytest.mark.parametrize("name", phase5_registry.BASE_CANDIDATES)
def test_block_indices_of_base_candidates_match_python_round(name):
    depth = _vision_blocks(phase5_registry.ENCODERS[name].spec.architecture)
    expected_depth, expected_blocks = _BASE_BLOCKS[name]
    assert depth == expected_depth
    assert tokens.block_indices(depth) == expected_blocks
    assert expected_blocks == (
        round(depth / 2),
        round(3 * depth / 4),
        depth,
    )


@pytest.mark.parametrize("side", [7, 14])
def test_pool_2x2_averages_valid_tokens_of_partial_windows(side):
    rng = np.random.default_rng(side)
    grid = rng.standard_normal((2, side, side, 3)).astype(np.float32)
    flat = torch.from_numpy(grid.reshape(2, side * side, 3))
    pooled = tokens.pool_2x2(flat, (side, side))
    expected = np.stack([_hand_pool(g) for g in grid])
    pooled_side = math.ceil(side / 2)
    assert pooled.shape == (2, pooled_side * pooled_side, 3)
    np.testing.assert_allclose(pooled.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_pool_2x2_rejects_a_token_count_off_the_grid():
    with pytest.raises(ValueError, match="grid"):
        tokens.pool_2x2(torch.zeros(1, 48, 3), (7, 7))


def test_pooled_tokens_counts_partial_windows():
    assert tokens.pooled_tokens((7, 7)) == 16
    assert tokens.pooled_tokens((14, 14)) == 49
    assert tokens.pooled_tokens((24, 24)) == 144


@pytest.mark.parametrize("kind", sorted(_TOWERS))
def test_tower_layout_reads_blocks_prefix_and_grid(kind):
    model = _tiny_model(kind)
    layout = tokens.tower_layout(model)
    depth, prefix, grid = _LAYOUTS[kind]
    assert len(layout.blocks) == depth
    assert layout.prefix_tokens == prefix
    assert layout.grid == grid


def test_tower_layout_rejects_an_unknown_tower():
    model = torch.nn.Module()
    model.visual = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="vision tower"):
        tokens.tower_layout(model)


def _reference(model, images, blocks):
    pixels = torch.stack([_to_tensor(image) for image in images])
    visual = model.visual
    with torch.inference_mode():
        if hasattr(visual, "trunk"):
            raw = visual.trunk.forward_intermediates(
                pixels,
                indices=[b - 1 for b in blocks],
                output_fmt="NLC",
                intermediates_only=True,
            )
        else:
            raw = visual.forward_intermediates(
                pixels,
                indices=[b - 1 for b in blocks],
                output_fmt="NLC",
                intermediates_only=True,
            )["image_intermediates"]
        final = model.encode_image(pixels, normalize=True).numpy()
    patch = np.stack([r.numpy() for r in raw], axis=1)
    return patch, final


@pytest.mark.parametrize("kind", sorted(_TOWERS))
def test_extract_matches_a_manual_forward(tmp_path, kind):
    model, cache = _extract(tmp_path, kind)
    depth, _, grid = _LAYOUTS[kind]
    size = _TOWERS[kind][1]["image_size"]
    blocks = tokens.block_indices(depth)
    patch, final = _reference(model, _images(5, size), blocks)
    width = patch.shape[-1]
    pooled = np.stack(
        [
            np.stack([_hand_pool(p.reshape(*grid, width)) for p in image])
            for image in patch
        ]
    )
    assert cache.blocks == blocks
    assert cache.grid == grid
    assert cache.tokens.dtype == np.float16
    assert cache.tokens.shape == (5, 3, tokens.pooled_tokens(grid), width)
    np.testing.assert_allclose(cache.tokens, pooled, rtol=2e-3, atol=2e-3)
    assert cache.block_means.dtype == np.float32
    np.testing.assert_allclose(
        cache.block_means, patch.mean(axis=2), rtol=1e-5, atol=1e-5
    )
    assert cache.final.dtype == np.float32
    np.testing.assert_allclose(cache.final, final, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(cache.final, axis=1), 1.0)
    assert cache.image_ids.tolist() == [f"img{i}" for i in range(5)]


class _StubVisual(torch.nn.Module):
    def __init__(self, tokens_out, fill=0.0):
        super().__init__()
        self.image_size = (8, 8)
        self.patch_size = (4, 4)
        self.class_embedding = torch.nn.Parameter(torch.zeros(4))
        self.transformer = torch.nn.Module()
        self.transformer.resblocks = torch.nn.ModuleList(
            torch.nn.Identity() for _ in range(2)
        )
        self.tokens_out = tokens_out
        self.fill = fill

    def forward(self, pixels):
        x = torch.full((len(pixels), 1 + self.tokens_out, 4), self.fill)
        for block in self.transformer.resblocks:
            x = block(x)
        return x[:, 0]


class _StubModel(torch.nn.Module):
    def __init__(self, tokens_out, fill=0.0):
        super().__init__()
        self.visual = _StubVisual(tokens_out, fill)
        self.embed_dim = 4

    def encode_image(self, pixels, normalize=False):
        return self.visual(pixels)


def test_extract_raises_when_captured_tokens_differ_from_the_grid(tmp_path):
    with pytest.raises(ValueError, match="grid"):
        tokens.extract(
            _handle(_StubModel(tokens_out=5)),
            iter(_images(2, 8)),
            path=tmp_path / "tokens",
            set_name="s",
            image_ids=[0, 1],
            image_sha256=_sha(2),
            checkpoint_pin="p",
            preprocess="q",
        )
    assert not (tmp_path / "tokens").exists()


def test_extract_refuses_tokens_that_overflow_float16(tmp_path):
    with pytest.raises(ValueError, match="float16"):
        tokens.extract(
            _handle(_StubModel(tokens_out=4, fill=1e6)),
            iter(_images(2, 8)),
            path=tmp_path / "tokens",
            set_name="s",
            image_ids=[0, 1],
            image_sha256=_sha(2),
            checkpoint_pin="p",
            preprocess="q",
        )
    assert not (tmp_path / "tokens").exists()


def test_extract_accepts_a_stub_tower_within_float16(tmp_path):
    cache = tokens.extract(
        _handle(_StubModel(tokens_out=4, fill=3.0)),
        iter(_images(2, 8)),
        path=tmp_path / "tokens",
        set_name="s",
        image_ids=[0, 1],
        image_sha256=_sha(2),
        checkpoint_pin="p",
        preprocess="q",
    )
    np.testing.assert_array_equal(cache.tokens, np.full((2, 3, 1, 4), 3.0))


def test_extract_writes_a_complete_cache_with_its_sidecar(tmp_path):
    _, cache = _extract(tmp_path)
    path = tmp_path / "tokens"
    sidecar = json.loads((path / tokens.SIDECAR).read_text(encoding="utf-8"))
    key = tokens.token_cache_key(
        "fitting", _sha(5), "pin-1", "pre-1", (2, 3, 4)
    )
    assert cache.key == key
    assert sidecar["key"] == key
    assert sidecar["blocks"] == [2, 3, 4]
    assert sidecar["grid"] == [7, 7]
    assert sidecar["pooling"] == tokens.POOLING
    assert sidecar["images"] == 5
    assert not path.with_name("tokens.partial").exists()


def test_open_token_cache_round_trips_read_only_memmaps(tmp_path):
    _, written = _extract(tmp_path)
    cache = tokens.open_token_cache(
        tmp_path / "tokens", expected_key=written.key
    )
    for name in ("tokens", "block_means", "final", "image_ids"):
        array = getattr(cache, name)
        assert isinstance(array, np.memmap)
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, getattr(written, name))
    assert cache.key == written.key
    assert cache.blocks == (2, 3, 4)
    assert cache.grid == (7, 7)


def test_open_token_cache_refuses_another_key(tmp_path):
    _extract(tmp_path)
    with pytest.raises(p4.IntegrityError, match="key"):
        tokens.open_token_cache(tmp_path / "tokens", expected_key="other")


def test_extract_reuses_a_complete_cache_without_reading_images(tmp_path):
    model, first = _extract(tmp_path)

    def untouched():
        raise AssertionError("images were read")
        yield

    again = tokens.extract(
        _handle(model),
        untouched(),
        path=tmp_path / "tokens",
        set_name="fitting",
        image_ids=[f"img{i}" for i in range(5)],
        image_sha256=_sha(5),
        checkpoint_pin="pin-1",
        preprocess="pre-1",
    )
    assert again.key == first.key
    np.testing.assert_array_equal(again.tokens, first.tokens)


def test_extract_refuses_a_cache_built_for_another_key(tmp_path):
    model, _ = _extract(tmp_path)
    with pytest.raises(p4.IntegrityError, match="key"):
        tokens.extract(
            _handle(model),
            iter(()),
            path=tmp_path / "tokens",
            set_name="fitting",
            image_ids=[f"img{i}" for i in range(5)],
            image_sha256=_sha(5),
            checkpoint_pin="pin-2",
            preprocess="pre-1",
        )


def test_an_interrupted_extraction_is_never_read_as_complete(tmp_path):
    model = _tiny_model("open_clip_vit")
    arguments = {
        "path": tmp_path / "tokens",
        "set_name": "fitting",
        "image_ids": [f"img{i}" for i in range(5)],
        "image_sha256": _sha(5),
        "checkpoint_pin": "pin-1",
        "preprocess": "pre-1",
        "batch_size": 2,
    }
    with pytest.raises(ValueError, match="5"):
        tokens.extract(_handle(model), iter(_images(3, 28)), **arguments)
    assert not (tmp_path / "tokens").exists()
    assert (tmp_path / "tokens.partial").is_dir()
    with pytest.raises(p4.IntegrityError, match="incomplete"):
        tokens.open_token_cache(tmp_path / "tokens")
    cache = tokens.extract(_handle(model), iter(_images(5, 28)), **arguments)
    assert cache.tokens.shape[0] == 5
    assert not (tmp_path / "tokens.partial").exists()


def test_extract_refuses_more_images_than_ids(tmp_path):
    model = _tiny_model("open_clip_vit")
    with pytest.raises(ValueError, match="2"):
        tokens.extract(
            _handle(model),
            iter(_images(3, 28)),
            path=tmp_path / "tokens",
            set_name="s",
            image_ids=[0, 1],
            image_sha256=_sha(2),
            checkpoint_pin="p",
            preprocess="q",
        )
    assert not (tmp_path / "tokens").exists()


def test_open_token_cache_refuses_a_directory_without_its_sidecar(tmp_path):
    _extract(tmp_path)
    (tmp_path / "tokens" / tokens.SIDECAR).unlink()
    with pytest.raises(p4.IntegrityError, match="incomplete"):
        tokens.open_token_cache(tmp_path / "tokens")


def test_open_token_cache_refuses_arrays_that_disagree_with_the_sidecar(
    tmp_path,
):
    _extract(tmp_path)
    np.save(tmp_path / "tokens" / "final.npy", np.zeros((4, 16), np.float32))
    with pytest.raises(p4.IntegrityError, match="final"):
        tokens.open_token_cache(tmp_path / "tokens")


def test_token_cache_key_binds_every_component():
    base = ("set", _sha(3), "pin", "pre", (6, 9, 12))
    key = tokens.token_cache_key(*base)
    assert key == tokens.token_cache_key(*base)
    assert len(key) == 64
    changed = [
        ("other", *base[1:]),
        (base[0], list(reversed(base[1])), *base[2:]),
        (*base[:2], "pin2", *base[3:]),
        (*base[:3], "pre2", base[4]),
        (*base[:4], (6, 9, 11)),
    ]
    assert len({tokens.token_cache_key(*parts) for parts in changed}) == 5
    assert key not in {tokens.token_cache_key(*parts) for parts in changed}


def test_extract_validates_its_arguments(tmp_path):
    model = _tiny_model("open_clip_vit")
    common = {
        "path": tmp_path / "tokens",
        "set_name": "s",
        "checkpoint_pin": "p",
        "preprocess": "q",
    }
    with pytest.raises(ValueError, match="batch_size"):
        tokens.extract(
            _handle(model),
            iter(()),
            image_ids=[0],
            image_sha256=_sha(1),
            batch_size=0,
            **common,
        )
    with pytest.raises(ValueError, match="sha256"):
        tokens.extract(
            _handle(model),
            iter(()),
            image_ids=[0, 1],
            image_sha256=_sha(1),
            **common,
        )
    with pytest.raises(ValueError, match="object"):
        tokens.extract(
            _handle(model),
            iter(()),
            image_ids=[object()],
            image_sha256=_sha(1),
            **common,
        )


@pytest.mark.slow
@pytest.mark.network
def test_extract_on_siglip_b16_webli_has_the_contract_shapes(tmp_path):
    encoder = phase5_registry.ENCODERS["siglip-b16-webli"]
    handle = phase5_registry.load_encoder(encoder, "cpu")
    layout = tokens.tower_layout(handle.model)
    assert len(layout.blocks) == 12
    assert layout.prefix_tokens == 0
    assert layout.grid == (14, 14)
    cache = tokens.extract(
        handle,
        iter(_images(3, 224)),
        path=tmp_path / "tokens",
        set_name="smoke",
        image_ids=[0, 1, 2],
        image_sha256=_sha(3),
        checkpoint_pin=encoder.spec.revision,
        preprocess="smoke",
    )
    assert cache.blocks == (6, 9, 12)
    assert cache.tokens.shape == (3, 3, 49, 768)
    assert cache.block_means.shape == (3, 3, 768)
    assert cache.final.shape == (3, handle.model.embed_dim)
