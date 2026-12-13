"""Tests for the Phase 6A frozen SOTA candidate registry and HF wrappers."""

from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch

from clipfam import phase5_registry as p5_reg
from clipfam import phase6_registry as reg6


def test_candidates_are_five_pinned_apache_dual_encoders() -> None:
    names = [entry.name for entry in reg6.CANDIDATES]
    assert names == [
        "siglip2-so400m-512",
        "siglip2-so400m-14-378",
        "siglip2-gopt-384",
        "siglip2-so400m-naflex",
        "fg-clip2-so400m",
    ]
    assert reg6.BY_NAME["siglip2-so400m-naflex"].revision == (
        "cc24074f717b612951c2dead130904ab9b65a81e"
    )
    for entry in reg6.CANDIDATES:
        assert entry.license_id == "apache-2.0"
        assert len(entry.revision) == 40
        assert entry.loader in reg6.LOADERS
        assert entry.name in reg6.BY_NAME


def test_open_clip_entries_expose_model_specs() -> None:
    for name in (
        "siglip2-so400m-512",
        "siglip2-so400m-14-378",
        "siglip2-gopt-384",
    ):
        entry = reg6.BY_NAME[name]
        assert entry.loader == reg6.OPEN_CLIP
        spec = reg6.to_phase5_encoder(entry)
        assert isinstance(spec, p5_reg.Phase5Encoder)
        assert spec.spec.revision == entry.revision
        assert spec.loss_form == p5_reg.SIGMOID
        assert spec.text.context_length == 64


def test_hf_entries_reject_to_phase5_encoder() -> None:
    with pytest.raises(ValueError, match="open_clip"):
        reg6.to_phase5_encoder(reg6.BY_NAME["fg-clip2-so400m"])


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int]] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = text.split()
        extra = 2 if add_special_tokens else 0
        return list(range(len(tokens) + extra))

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str,
        max_length: int,
        truncation: bool,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        assert padding == "max_length"
        assert truncation is True
        assert return_tensors == "pt"
        self.calls.append((list(texts), max_length))
        ids = torch.zeros((len(texts), max_length), dtype=torch.long)
        for row, text in enumerate(texts):
            ids[row, 0] = len(text)
        return {"input_ids": ids}


class _FakeProcessor:
    def __init__(self) -> None:
        self.max_patches: list[int] = []

    def __call__(
        self,
        *,
        images: list[Image.Image],
        max_num_patches: int,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        self.max_patches.append(max_num_patches)
        values = torch.zeros((len(images), 4, 3), dtype=torch.float32)
        for idx, image in enumerate(images):
            values[idx, 0, 0] = float(image.size[0])
        return {"pixel_values": values}


class _FakeHfModel(torch.nn.Module):
    def __init__(self, *, fgclip: bool) -> None:
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(np.log(10.0)))
        self.fgclip = fgclip
        self.walk_types: list[str] = []

    def get_image_features(self, **inputs: torch.Tensor) -> torch.Tensor:
        pv = inputs["pixel_values"]
        batch = pv.shape[0]
        out = torch.zeros((batch, 4), dtype=torch.float32)
        out[:, 0] = pv[:, 0, 0]
        out[:, 1] = 1.0
        return out

    def get_text_features(self, **inputs: Any) -> torch.Tensor:
        wt = "short"
        if self.fgclip:
            wt = str(inputs.pop("walk_type"))
            self.walk_types.append(wt)
        ids = inputs["input_ids"]
        batch = ids.shape[0]
        out = torch.zeros((batch, 4), dtype=torch.float32)
        out[:, 0] = ids[:, 0].to(torch.float32)
        out[:, 2] = 1.0
        out[:, 3] = 1.0 if wt == "long" else 0.0
        return out


def test_hf_naflex_encoder_lowercases_and_embeds_images_and_texts() -> None:
    model = _FakeHfModel(fgclip=False)
    tok = _FakeTokenizer()
    proc = _FakeProcessor()
    enc = reg6.HfDualEncoder(
        model=model,
        tokenizer=tok,
        image_processor=proc,
        device=torch.device("cpu"),
        context_length=64,
        max_num_patches=1024,
        image_batch=2,
        text_batch=2,
        fgclip_long_threshold=None,
    )
    imgs = [Image.new("RGB", (w, 16)) for w in (10, 20, 30)]
    im_emb = enc.embed_images(imgs)
    assert im_emb.shape == (3, 4)
    assert np.allclose(im_emb[:, 0], [10.0, 20.0, 30.0])
    assert proc.max_patches == [1024, 1024]

    tx_emb = enc.embed_texts(["Two Dogs", "THREE CATS", "Four Birds"])
    assert tx_emb.shape == (3, 4)
    assert tok.calls == [
        (["two dogs", "three cats"], 64),
        (["four birds"], 64),
    ]
    assert enc.logit_scale() == pytest.approx(10.0)


def test_fgclip2_encoder_selects_short_or_long_walk_type() -> None:
    model = _FakeHfModel(fgclip=True)
    tok = _FakeTokenizer()
    proc = _FakeProcessor()
    enc = reg6.HfDualEncoder(
        model=model,
        tokenizer=tok,
        image_processor=proc,
        device=torch.device("cpu"),
        context_length=196,
        max_num_patches=1024,
        image_batch=2,
        text_batch=4,
        fgclip_long_threshold=64,
    )
    short_texts = ["two dogs", "three cats"]
    _ = enc.embed_texts(short_texts)
    assert model.walk_types == ["short"]
    assert tok.calls[-1][1] == 64

    long_caption = " ".join(["word"] * 70)
    solo_short = enc.embed_texts(["short one"])
    mixed = enc.embed_texts([long_caption, "short one"])
    assert mixed.shape == (2, 4)
    # Mixed batch routes each item to its own walk_type and keeps order.
    assert np.allclose(mixed[1], solo_short[0])
    assert mixed[0, 0] == pytest.approx(float(len(long_caption)))
    assert model.walk_types[-2:] in (["short", "long"], ["long", "short"])
    assert {call[1] for call in tok.calls[-2:]} == {64, 196}


def test_hf_token_counts_includes_special_tokens() -> None:
    tok = _FakeTokenizer()
    counts = reg6.hf_token_counts(tok, ["Two Dogs", "a b c d"], lowercase=True)
    assert counts.tolist() == [4, 6]


def test_repair_fgclip2_text_buffers_replaces_meta_and_uninitialized() -> None:
    class _FakeCfg:
        longtext_len = 196
        keep_len = 20

    class _FakeTextEmb(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Simulate transformers v5 meta-init leaving non-persistent
            # position_ids with garbage ints and mask1/mask2 on meta device.
            self.register_buffer(
                "position_ids",
                torch.full((1, 196), 999_999, dtype=torch.long),
                persistent=False,
            )
            self.mask1 = torch.empty((196, 1), device="meta")
            self.mask2 = torch.empty((196, 1), device="meta")

    class _FakeTextModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _FakeCfg()
            self.embeddings = _FakeTextEmb()

    class _FakeFgClip(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_model = _FakeTextModel()

    model = _FakeFgClip()
    reg6._repair_fgclip2_text_buffers(model, torch.device("cpu"))
    emb = model.text_model.embeddings
    expected_pos = torch.arange(196, dtype=torch.long).unsqueeze(0)
    assert isinstance(emb.position_ids, torch.Tensor)
    assert torch.equal(emb.position_ids, expected_pos)
    assert emb.position_ids.device.type == "cpu"
    assert emb.mask1.device.type == "cpu"
    assert emb.mask2.device.type == "cpu"
    assert emb.mask1.shape == (196, 1)
    assert emb.mask2.shape == (196, 1)
    assert float(emb.mask1[:20].sum()) == 20.0
    assert float(emb.mask1[20:].sum()) == 0.0
    assert float(emb.mask2[:20].sum()) == 0.0
    assert float(emb.mask2[20:].sum()) == 176.0


def test_repair_fgclip2_text_buffers_requires_config_lengths() -> None:
    class _MissingCfg:
        pass

    class _FakeTextModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _MissingCfg()
            self.embeddings = torch.nn.Module()

    class _FakeFgClip(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_model = _FakeTextModel()

    with pytest.raises(ValueError, match="longtext_len"):
        reg6._repair_fgclip2_text_buffers(_FakeFgClip(), torch.device("cpu"))


def test_hf_checkpoint_pin_bumps_fgclip2_loader_fix() -> None:
    fg = reg6.BY_NAME["fg-clip2-so400m"]
    nf = reg6.BY_NAME["siglip2-so400m-naflex"]
    assert reg6.hf_checkpoint_pin(fg) == f"{fg.name}:{fg.revision}:loader-fix-1"
    assert reg6.hf_checkpoint_pin(nf) == f"{nf.name}:{nf.revision}"
