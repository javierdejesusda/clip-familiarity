"""Tests for Phase 7 registry and 2025-2026 dual-encoder wrappers."""

import dataclasses
import hashlib
import io
from types import SimpleNamespace
from typing import Any
from typing import cast

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from clipfam import phase7_registry as reg7


class _FakeTipsTokenizer:
    def tokenize(
        self, texts: list[str], *, max_len: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((len(texts), max_len), dtype=np.int64)
        paddings = np.ones((len(texts), max_len), dtype=np.int64)
        for row, text in enumerate(texts):
            words = text.lower().split()
            n_tok = min(len(words), max_len)
            ids[row, :n_tok] = np.arange(1, n_tok + 1)
            paddings[row, :n_tok] = 0
        return ids, paddings


class _FakeTipsModel(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(3, width, bias=False)
        self.config = SimpleNamespace(
            max_len=64,
            img_size=32,
            temperature=0.01,
            vision_config=SimpleNamespace(image_size=32),
        )
        self._tokenizer = _FakeTipsTokenizer()
        self.seen_ranges: list[tuple[float, float]] = []
        self.seen_texts: list[str] = []

    def encode_image(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        self.seen_ranges.append(
            (float(pixel_values.min().item()), float(pixel_values.max().item()))
        )
        pooled = pixel_values.mean(dim=(2, 3))
        cls = self.proj(pooled).unsqueeze(1)
        return SimpleNamespace(cls_token=cls)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        self.seen_texts.extend(texts)
        rows = []
        for idx, text in enumerate(texts):
            vec = torch.zeros(self.proj.out_features, dtype=torch.float32)
            vec[idx % self.proj.out_features] = float(len(text) + 1)
            rows.append(vec)
        return torch.stack(rows, dim=0)


class _FakeRadioAdaptor(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.width = width
        self.seen_texts: list[str] = []

    def tokenizer(self, texts: list[str]) -> dict[str, torch.Tensor]:
        self.seen_texts.extend(texts)
        lengths = [len(t.split()) + 1 for t in texts]
        max_len = 64
        ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        for row, length in enumerate(lengths):
            n_tok = min(length, max_len)
            ids[row, :n_tok] = torch.arange(1, n_tok + 1)
        return {"input_ids": ids}

    def encode_text(
        self, inputs: dict[str, torch.Tensor], *, normalize: bool = False
    ) -> torch.Tensor:
        del normalize
        ids = inputs["input_ids"]
        out = torch.zeros((ids.shape[0], self.width), dtype=torch.float32)
        out[:, 0] = (ids != 0).sum(dim=1).float()
        out[:, 1] = 1.0
        return out


class _FakeRadioModel(nn.Module):
    def __init__(self, adaptor_name: str = "siglip2-g", width: int = 8) -> None:
        super().__init__()
        self.adaptor_name = adaptor_name
        self.proj = nn.Linear(3, width, bias=False)
        self.adaptors = nn.ModuleDict({adaptor_name: _FakeRadioAdaptor(width)})
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_ranges: list[tuple[float, float]] = []

    def forward(self, pixel_values: torch.Tensor) -> dict[str, SimpleNamespace]:
        self.seen_shapes.append(tuple(pixel_values.shape))
        self.seen_ranges.append(
            (float(pixel_values.min().item()), float(pixel_values.max().item()))
        )
        summary = self.proj(pixel_values.mean(dim=(2, 3)))
        return {
            "backbone": SimpleNamespace(summary=summary),
            self.adaptor_name: SimpleNamespace(summary=summary),
        }


def test_candidates_cover_all_six_2025_2026_models() -> None:
    names = [entry.name for entry in reg7.CANDIDATES]

    assert names == [
        "tipsv2-g14",
        "tipsv2-so400m14",
        "tulip-g16-384",
        "tulip-so400m-14-384",
        "c-radiov4-h-siglip2g",
        "mobileclip2-s4",
    ]
    assert set(reg7.BY_NAME) == {*names, "qwen3-vl-embedding-2b"}
    for entry in reg7.BY_NAME.values():
        assert entry.loader in reg7.LOADERS
        assert entry.context_length > 0
        assert entry.image_size > 0
        if entry.loader != reg7.TULIP_OPEN_CLIP:
            assert len(entry.revision) == 40
            int(entry.revision, 16)


def test_mobileclip2_converts_to_phase5_encoder() -> None:
    entry = reg7.BY_NAME["mobileclip2-s4"]
    p5_enc = reg7.to_phase5_encoder(entry)

    assert p5_enc.name == "mobileclip2-s4"
    assert p5_enc.spec.repo_id == "timm/MobileCLIP2-S4-OpenCLIP"
    assert p5_enc.spec.architecture == "MobileCLIP2-S4"
    assert p5_enc.spec.pretrained_tag == "dfndr2b"
    assert p5_enc.text.context_length == 77
    assert p5_enc.text.lowercase

    with pytest.raises(ValueError, match="OPEN_CLIP"):
        reg7.to_phase5_encoder(reg7.BY_NAME["tipsv2-g14"])


def test_tulip_model_configs_are_valid_open_clip_specs() -> None:
    for name in ("tulip-g16-384", "tulip-so400m-14-384"):
        cfg = reg7.tulip_model_config(name)
        assert cfg["custom_text"] is True
        assert cfg["vision_cfg"]["image_size"] == 384
        assert cfg["text_cfg"]["context_length"] == 64
        assert cfg["text_cfg"]["hf_tokenizer_name"] == (
            "ZinengTang/tulip-tokenizer"
        )

    with pytest.raises(KeyError):
        reg7.tulip_model_config("unknown-tulip")


def test_normalize_checkpoint_state_dict_unwraps_and_strips_prefix() -> None:
    raw = {
        "state_dict": {
            "module.visual.weight": torch.ones(2, 2),
            "module.text.bias": torch.zeros(2),
        }
    }
    cleaned = reg7.normalize_state_dict(raw)

    assert set(cleaned) == {"visual.weight", "text.bias"}
    assert torch.equal(cleaned["visual.weight"], torch.ones(2, 2))


def test_tipsv2_encoder_feeds_unit_range_images_and_counts_tokens() -> None:
    model = _FakeTipsModel(width=6)
    enc = reg7.TipsV2Encoder(
        model=model,
        device=torch.device("cpu"),
        image_size=32,
        context_length=64,
        image_batch=2,
        text_batch=2,
    )
    imgs = [Image.new("RGB", (64, 48), color=(255, 0, 128)) for _ in range(3)]
    im_emb = enc.embed_images(imgs)
    tx_emb = enc.embed_texts(["Three Dogs", "five cats in a park"])
    counts = enc.token_counts(["Three Dogs", "five cats in a park"])

    assert im_emb.shape == (3, 6)
    assert im_emb.dtype == np.float32
    assert tx_emb.shape == (2, 6)
    assert tx_emb.dtype == np.float32
    assert model.seen_ranges[0][0] >= 0.0
    assert model.seen_ranges[0][1] <= 1.0
    assert model.seen_texts == ["three dogs", "five cats in a park"]
    assert counts.tolist() == [2, 5]
    assert enc.logit_scale() == pytest.approx(100.0)


def test_radio_siglip2_encoder_uses_adaptor_and_resizes_to_multiple() -> None:
    model = _FakeRadioModel(adaptor_name="siglip2-g", width=6)
    enc = reg7.RadioSiglip2Encoder(
        model=model,
        adaptor_name="siglip2-g",
        device=torch.device("cpu"),
        image_size=384,
        context_length=64,
        image_batch=2,
        text_batch=2,
    )
    imgs = [Image.new("RGB", (100, 75), color=(128, 64, 32)) for _ in range(3)]
    im_emb = enc.embed_images(imgs)
    tx_emb = enc.embed_texts(["two birds", "four cars on a street"])
    counts = enc.token_counts(["two birds", "four cars on a street"])

    assert im_emb.shape == (3, 6)
    assert tx_emb.shape == (2, 6)
    assert model.seen_shapes[0] == (2, 3, 384, 384)
    assert model.seen_shapes[1] == (1, 3, 384, 384)
    assert model.seen_ranges[0][0] >= 0.0
    assert model.seen_ranges[0][1] <= 1.0
    assert counts.tolist() == [3, 6]
    assert enc.logit_scale() == pytest.approx(100.0)


def test_candidate_dataclass_is_frozen() -> None:
    entry = reg7.BY_NAME["tipsv2-g14"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.name = "mutated"  # type: ignore[misc]


def test_tulip_token_counts_does_not_truncate_at_context_length() -> None:
    class _FakeHfTokenizer:
        def encode(
            self, text: str, *, add_special_tokens: bool = True
        ) -> list[int]:
            n = len(text.split()) + (1 if add_special_tokens else 0)
            return list(range(1, n + 1))

        def __call__(self, texts: list[str]) -> torch.Tensor:
            # Simulates truncated context_length=64 behavior.
            return torch.ones((len(texts), 64), dtype=torch.long)

    long_caption = " ".join(["dog"] * 75)
    counts = reg7.tulip_token_counts(
        _FakeHfTokenizer(), ["two dogs", long_caption]
    )

    assert counts.tolist() == [3, 76]


def test_load_tulip_state_dict_rejects_missing_and_allows_extra_keys() -> None:
    model = nn.Linear(4, 2, bias=True)
    good_ckpt = {
        "state_dict": {
            "module.weight": torch.full((2, 4), 0.25),
            "module.bias": torch.full((2,), 0.5),
            "module.recon_decoder.weight": torch.ones(4, 2),
        }
    }
    unexpected = reg7.load_tulip_state_dict(model, good_ckpt)

    assert unexpected == ["recon_decoder.weight"]
    assert torch.allclose(model.weight, torch.full((2, 4), 0.25))
    assert torch.allclose(model.bias, torch.full((2,), 0.5))

    bad_ckpt = {"state_dict": {"module.weight": torch.zeros(2, 4)}}
    with pytest.raises(ValueError, match="missing"):
        reg7.load_tulip_state_dict(model, bad_ckpt)


def test_tulip_preprocess_and_tokenizer_files_match_siglip_and_hf_repo() -> (
    None
):
    assert reg7.TULIP_PREPROCESS_KWARGS["image_mean"] == (0.5, 0.5, 0.5)
    assert reg7.TULIP_PREPROCESS_KWARGS["image_std"] == (0.5, 0.5, 0.5)
    assert reg7.TULIP_PREPROCESS_KWARGS["image_interpolation"] == "bicubic"
    assert reg7.TULIP_PREPROCESS_KWARGS["image_resize_mode"] == "squash"
    assert "tokenizer.model" in reg7.TULIP_TOKENIZER_FILES
    assert "spiece.model" not in reg7.TULIP_TOKENIZER_FILES


def test_prepare_radio_model_casts_fp16_weights_and_conditioner_to_fp32() -> (
    None
):
    class _FakeConditioner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dtype: torch.dtype | None = torch.float16

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(self.dtype) if self.dtype is not None else x

    model = _FakeRadioModel(adaptor_name="siglip2-g", width=6).half()
    model.input_conditioner = _FakeConditioner()
    prepared = reg7.prepare_radio_model(model, torch.device("cpu"))

    assert not prepared.training
    assert all(p.dtype == torch.float32 for p in prepared.parameters())
    cond = cast(Any, prepared.input_conditioner)
    assert cond.dtype == torch.float32
    conditioned = cond(torch.ones(1, 3, 4, 4))
    assert conditioned.dtype == torch.float32


def _tulip_candidates() -> list[reg7.Phase7Candidate]:
    return [c for c in reg7.CANDIDATES if c.loader == reg7.TULIP_OPEN_CLIP]


def test_tulip_candidates_pin_the_audited_checkpoint_sha256() -> None:
    audited = {
        "tulip-g16-384": (
            "57f4c54452ad157c149e498ea9d9fc65ca70fa8ea48c60df419aec88e3302ee0"
        ),
        "tulip-so400m-14-384": (
            "03bc2d2807f99522be722105c22bf3081400fb8a647b0d4baff80b43349ebb14"
        ),
    }
    pinned = {c.name: c.checkpoint_sha256 for c in _tulip_candidates()}
    assert pinned == audited


def _tulip_entry(sha256: str) -> reg7.Phase7Candidate:
    base = _tulip_candidates()[0]
    return dataclasses.replace(
        base,
        checkpoint_url="https://example.invalid/tulip.ckpt",
        checkpoint_sha256=sha256,
    )


def test_download_tulip_checkpoint_returns_cached_file_with_matching_digest(
    tmp_path: Any,
) -> None:
    payload = b"tulip checkpoint bytes"
    sha = hashlib.sha256(payload).hexdigest()
    entry = _tulip_entry(sha)
    (tmp_path / f"{entry.name}.ckpt").write_bytes(payload)

    path, digest = reg7._download_tulip_checkpoint(entry, tmp_path)

    assert digest == sha
    assert path.read_bytes() == payload


def test_download_tulip_checkpoint_rejects_and_deletes_a_mismatched_file(
    tmp_path: Any,
) -> None:
    entry = _tulip_entry("0" * 64)
    target = tmp_path / f"{entry.name}.ckpt"
    target.write_bytes(b"tampered bytes")

    with pytest.raises(ValueError, match="sha256 mismatch"):
        reg7._download_tulip_checkpoint(entry, tmp_path)

    assert not target.exists()


def test_download_tulip_checkpoint_verifies_freshly_downloaded_bytes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _tulip_entry("0" * 64)

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        del req, timeout
        return io.BytesIO(b"served by a compromised bucket")

    monkeypatch.setattr(reg7.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(ValueError, match="sha256 mismatch"):
        reg7._download_tulip_checkpoint(entry, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_download_tulip_checkpoint_requires_a_pinned_digest(
    tmp_path: Any,
) -> None:
    entry = _tulip_entry("0" * 64)
    unpinned = dataclasses.replace(entry, checkpoint_sha256=None)

    with pytest.raises(ValueError, match="no checkpoint_sha256"):
        reg7._download_tulip_checkpoint(unpinned, tmp_path)


def test_download_tulip_checkpoint_refuses_an_empty_pin_before_downloading(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = dataclasses.replace(_tulip_entry("0" * 64), checkpoint_sha256="")

    def forbidden_urlopen(req: Any, timeout: float) -> io.BytesIO:
        raise AssertionError("downloaded despite an empty pin")

    monkeypatch.setattr(reg7.urllib.request, "urlopen", forbidden_urlopen)

    with pytest.raises(ValueError, match="no checkpoint_sha256"):
        reg7._download_tulip_checkpoint(entry, tmp_path)


def test_download_tulip_checkpoint_caches_a_verified_fresh_download(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"genuine tulip checkpoint"
    entry = _tulip_entry(hashlib.sha256(payload).hexdigest())

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        del req, timeout
        return io.BytesIO(payload)

    monkeypatch.setattr(reg7.urllib.request, "urlopen", fake_urlopen)

    path, digest = reg7._download_tulip_checkpoint(entry, tmp_path)

    assert digest == entry.checkpoint_sha256
    assert path == tmp_path / f"{entry.name}.ckpt"
    assert path.read_bytes() == payload
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


class _Batch(dict[str, torch.Tensor]):
    def to(self, device: torch.device) -> "_Batch":
        del device
        return self


class _QwenProcessor:
    """Renders prompts as text and pads one id per word on the right."""

    def apply_chat_template(
        self, conversations: Any, *, add_generation_prompt: bool, tokenize: bool
    ) -> list[str]:
        assert add_generation_prompt
        assert not tokenize
        prompts = []
        for system, user in conversations:
            (content,) = user["content"]
            body = "<image>" if content["type"] == "image" else content["text"]
            prompts.append(f"{system['content'][0]['text']} {body} <assistant>")
        return prompts

    def tokenizer(self, prompts: list[str]) -> dict[str, list[list[int]]]:
        return {"input_ids": [[1] * len(p.split()) for p in prompts]}

    def __call__(
        self, *, text: list[str], images: Any, **kwargs: Any
    ) -> _Batch:
        assert kwargs["padding"]
        self.text, self.images = text, images
        lengths = [len(prompt.split()) for prompt in text]
        mask = torch.zeros((len(text), max(lengths)), dtype=torch.long)
        for row, length in enumerate(lengths):
            mask[row, :length] = 1
        return _Batch(input_ids=mask, attention_mask=mask)


class _QwenModel(nn.Module):
    """Returns the token position as the hidden state."""

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any
    ) -> SimpleNamespace:
        del attention_mask
        positions = torch.arange(input_ids.shape[1], dtype=torch.bfloat16)
        hidden = positions[None, :, None].expand(len(input_ids), -1, 2)
        return SimpleNamespace(last_hidden_state=hidden)


def test_qwen_encoder_pools_the_last_token_of_the_default_prompt() -> None:
    processor = _QwenProcessor()
    encoder = reg7.QwenEmbeddingEncoder(
        model=_QwenModel(),
        processor=processor,
        device=torch.device("cpu"),
        context_length=64,
        text_batch=2,
    )
    texts = ["two Dogs", "three black cats here", "four"]

    text_x = encoder.embed_texts(texts)

    prompt = "Represent the user's input."
    words = len(prompt.split()) + 1
    assert text_x[:, 0].tolist() == [words + 1.0, words + 3.0, words + 0.0]
    assert processor.text == [f"{prompt} four <assistant>"]
    assert processor.images is None
    assert encoder.token_counts(texts).tolist() == [
        words + 2,
        words + 4,
        words + 1,
    ]


def test_qwen_encoder_sends_each_image_as_its_own_rgb_turn() -> None:
    processor = _QwenProcessor()
    encoder = reg7.QwenEmbeddingEncoder(
        model=_QwenModel(),
        processor=processor,
        device=torch.device("cpu"),
        context_length=64,
        image_batch=2,
    )

    image_x = encoder.embed_images(Image.new("L", (8, 8 + i)) for i in range(3))

    assert image_x.shape == (3, 2)
    assert image_x.dtype == np.float32
    assert [image.mode for image in processor.images] == ["RGB"]
    assert processor.images[0].size == (8, 10)
    assert "<image>" in processor.text[0]


def test_stage7c_candidate_leaves_the_stage7a_audit_set_unchanged() -> None:
    (entry,) = reg7.STAGE7C_CANDIDATES

    assert entry.loader == reg7.QWEN3_VL_EMBEDDING
    assert entry not in reg7.CANDIDATES
    assert reg7.BY_NAME[entry.name] is entry
