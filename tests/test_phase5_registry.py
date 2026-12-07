import dataclasses
import json
import pickle
import re
import zipfile

import numpy as np
import pytest
import torch
import transformers

from clipfam import fetch
from clipfam import models
from clipfam import phase3_registry
from clipfam import phase4_registry
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as p5

_PHASE4_NAMES = (
    "b16-laion400m-e32",
    "b32-laion400m-e32",
    "l14-laion400m-e32",
    "b32-400m-3b",
    "b32-400m-13b",
    "b32-400m-34b",
    "eva02-b16-merged2b",
    "eva02-l14-merged2b",
    "b16-openai",
    "b32-openai",
    "l14-openai",
    "dfn-b16-dfn2b",
    "dfn-l14-dfn2b",
    "metaclip-b16-fullcc",
    "metaclip-l14-fullcc",
    "siglip-b16-webli",
    "siglip2-b16-webli",
    "siglip2-l16-256-webli",
)
_NEW_IDS = {
    "siglip2-so400m-224": "google/siglip2-so400m-patch14-224",
    "siglip2-so400m-384": "google/siglip2-so400m-patch16-384",
    "PE-Core-L14-336": "facebook/PE-Core-L14-336",
    "PE-Core-G14-448": "facebook/PE-Core-G14-448",
    "metaclip2-h14-worldwide": "facebook/metaclip-2-worldwide-huge-quickgelu",
    "dfn5b-h14-378": "apple/DFN5B-CLIP-ViT-H-14-378",
}
_SHA = re.compile("[0-9a-f]{40}")


def _by_name(name):
    return p5.ENCODERS[name]


def test_g_frozen_holds_24_encoders_in_protocol_order():
    names = tuple(encoder.name for encoder in p5.G_FROZEN)
    assert len(p5.G_FROZEN) == 24
    assert names == _PHASE4_NAMES + tuple(_NEW_IDS)
    assert {encoder.group for encoder in p5.G_FROZEN} == {"g_frozen"}


def test_phase4_checkpoints_keep_their_names_as_protocol_ids():
    for name in _PHASE4_NAMES:
        assert _by_name(name).protocol_id == name


def test_new_g_frozen_ids_are_written_as_the_protocol_writes_them():
    for name, protocol_id in _NEW_IDS.items():
        assert _by_name(name).protocol_id == protocol_id


def test_g_tuned_holds_vismin_and_countercurate():
    assert len(p5.G_TUNED) == 2
    assert [encoder.protocol_id for encoder in p5.G_TUNED] == [
        "mair-lab/vismin-clip-vit-large",
        "CounterCurate/best-counting-clip-countercurate",
    ]
    assert {encoder.group for encoder in p5.G_TUNED} == {"g_tuned"}


def test_encoders_are_addressed_by_unique_file_name_safe_short_names():
    names = [encoder.name for encoder in (*p5.G_FROZEN, *p5.G_TUNED)]
    assert len(set(names)) == 26
    assert list(p5.ENCODERS) == names
    for name in names:
        assert re.fullmatch("[A-Za-z0-9][A-Za-z0-9.-]*", name)


def test_phase4_checkpoints_reuse_their_existing_pins():
    existing = {
        **models.MODEL_SPECS,
        **models.NUMBER_MODEL_SPECS,
        **models.REPLICATION_MODEL_SPECS,
        **phase3_registry.PHASE3_MODEL_SPECS,
    }
    for name in _PHASE4_NAMES:
        assert _by_name(name).spec == existing[name]


def test_countercurate_reuses_its_phase3_pin():
    encoder = p5.G_TUNED[1]
    assert (
        encoder.spec
        == phase3_registry.PHASE3_CONTEXT_SPECS["b32-laion2b-countercurate"]
    )
    assert encoder.name == "b32-laion2b-countercurate"


@pytest.mark.parametrize(
    ("name", "repo_id", "revision", "filename", "architecture", "tag"),
    [
        (
            "siglip2-so400m-224",
            "timm/ViT-SO400M-14-SigLIP2",
            "f9e2bfdc4807cd0fbadf67301e45193d6f330c20",
            "open_clip_model.safetensors",
            "ViT-SO400M-14-SigLIP2",
            "webli",
        ),
        (
            "siglip2-so400m-384",
            "timm/ViT-SO400M-16-SigLIP2-384",
            "fec784dabb3081a5f101fc74eefaf9d1ed08237b",
            "open_clip_model.safetensors",
            "ViT-SO400M-16-SigLIP2-384",
            "webli",
        ),
        (
            "PE-Core-L14-336",
            "timm/PE-Core-L-14-336",
            "8eff41b3f687e50a323662c2dda5eb3588c6dd35",
            "open_clip_model.safetensors",
            "PE-Core-L-14-336",
            "meta",
        ),
        (
            "PE-Core-G14-448",
            "timm/PE-Core-bigG-14-448",
            "17aa0c25addfa14198fa2ff73d845a22d433432e",
            "open_clip_model.safetensors",
            "PE-Core-bigG-14-448",
            "meta",
        ),
        (
            "metaclip2-h14-worldwide",
            "timm/vit_huge_patch14_clip_224.metaclip2_worldwide",
            "dda0415d5da9b312d21d9c244b7c5de375c17ea0",
            "open_clip_model.safetensors",
            "ViT-H-14-worldwide-quickgelu",
            "metaclip2_worldwide",
        ),
        (
            "dfn5b-h14-378",
            "apple/DFN5B-CLIP-ViT-H-14-378",
            "01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
            "open_clip_pytorch_model.bin",
            "ViT-H-14-378-quickgelu",
            "dfn5b",
        ),
        (
            "vismin-l14",
            "mair-lab/vismin-clip-vit-large",
            "e7c9abfc72da8301e9fb4602490fa9c1ccbaf882",
            "model.pt",
            "ViT-L-14-quickgelu",
            None,
        ),
    ],
)
def test_new_encoders_pin_an_open_clip_loader_to_a_hub_commit(
    name, repo_id, revision, filename, architecture, tag
):
    spec = _by_name(name).spec
    assert (spec.name, spec.repo_id, spec.revision, spec.filename) == (
        name,
        repo_id,
        revision,
        filename,
    )
    assert (spec.architecture, spec.pretrained_tag) == (architecture, tag)
    assert spec.samples_seen == 0


def test_every_encoder_pins_a_full_commit_sha():
    for encoder in p5.ENCODERS.values():
        assert _SHA.fullmatch(encoder.spec.revision), encoder.name


def test_only_metaclip2_uses_its_checkpoint_repo_tokenizer():
    assert [e.name for e in p5.ENCODERS.values() if e.checkpoint_tokenizer] == [
        "metaclip2-h14-worldwide"
    ]


def test_only_vismin_allows_legacy_numpy_checkpoint_globals():
    assert [
        e.name for e in p5.ENCODERS.values() if e.legacy_numpy_checkpoint
    ] == ["vismin-l14"]


def test_pretraining_corpus_labels_follow_the_protocol():
    assert p5.OPENAI_WIT == "OpenAI WIT"  # codespell:ignore
    expected = {
        "LAION": _PHASE4_NAMES[:6],
        "LAION-2B plus COYO": _PHASE4_NAMES[6:8],
        p5.OPENAI_WIT: _PHASE4_NAMES[8:11],
        "DFN": (*_PHASE4_NAMES[11:13], "dfn5b-h14-378"),
        "MetaCLIP": _PHASE4_NAMES[13:15],
        "WebLI": (*_PHASE4_NAMES[15:18], *tuple(_NEW_IDS)[:2]),
        "PE": ("PE-Core-L14-336", "PE-Core-G14-448"),
        "MetaCLIP 2": ("metaclip2-h14-worldwide",),
    }
    for corpus, names in expected.items():
        assert tuple(
            e.name for e in p5.G_FROZEN if e.corpus == corpus
        ) == tuple(names)
    assert [e.corpus for e in p5.G_TUNED] == [p5.OPENAI_WIT, "LAION"]


def test_loss_form_is_sigmoid_for_the_siglip_family_only():
    sigmoid = {
        "siglip-b16-webli",
        "siglip2-b16-webli",
        "siglip2-l16-256-webli",
        "siglip2-so400m-224",
        "siglip2-so400m-384",
    }
    for encoder in p5.ENCODERS.values():
        expected = "sigmoid" if encoder.name in sigmoid else "infonce"
        assert encoder.loss_form == expected, encoder.name


def test_base_candidates_are_the_nine_of_the_protocol():
    assert p5.BASE_CANDIDATES == (
        "siglip-b16-webli",
        "siglip2-b16-webli",
        "siglip2-l16-256-webli",
        "siglip2-so400m-224",
        "siglip2-so400m-384",
        "PE-Core-L14-336",
        "b16-openai",
        "b32-openai",
        "l14-openai",
    )
    frozen = {e.name for e in p5.G_FROZEN}
    assert set(p5.BASE_CANDIDATES) <= frozen


def test_text_preprocessing_holds_the_protocol_settings():
    for name in (
        "siglip2-b16-webli",
        "siglip2-l16-256-webli",
        "siglip2-so400m-224",
        "siglip2-so400m-384",
    ):
        assert _by_name(name).text == p5.TextPreprocessing(
            lowercase=True, context_length=64, padding="max_length"
        )
    assert _by_name("PE-Core-L14-336").text.context_length == 32
    assert _by_name("PE-Core-G14-448").text.context_length == 72
    assert _by_name("metaclip2-h14-worldwide").text == p5.TextPreprocessing(
        lowercase=False, context_length=77, padding="max_length"
    )
    for encoder in p5.ENCODERS.values():
        assert encoder.text.padding == "max_length"


def test_only_vismin_carries_the_t1_contamination_note():
    noted = {e.name: e.contamination for e in p5.ENCODERS.values()}
    assert noted.pop("vismin-l14") == (
        "T1 contaminated: trained on COCO 2017 train"
    )
    assert set(noted.values()) == {None}


def test_openai_records_show_mit_does_not_cover_the_weights():
    for name in ("b16-openai", "b32-openai", "l14-openai"):
        license_ = _by_name(name).license
        assert license_.openai_mit_covers_weights is False
        assert license_.evidence is None
    others = [
        e.license.openai_mit_covers_weights
        for e in p5.ENCODERS.values()
        if e.corpus != p5.OPENAI_WIT or e.group == "g_tuned"
    ]
    assert set(others) == {None}


@pytest.mark.parametrize(
    ("name", "license_id"),
    [
        ("siglip-b16-webli", "apache-2.0"),
        ("siglip2-b16-webli", "apache-2.0"),
        ("siglip2-l16-256-webli", "apache-2.0"),
        ("siglip2-so400m-224", "apache-2.0"),
        ("siglip2-so400m-384", "apache-2.0"),
        ("PE-Core-L14-336", "apache-2.0"),
        ("PE-Core-G14-448", "apache-2.0"),
        ("metaclip2-h14-worldwide", "cc-by-nc-4.0"),
        ("dfn5b-h14-378", "apple-amlr"),
    ],
)
def test_weights_licenses_cite_their_evidence(name, license_id):
    license_ = _by_name(name).license
    assert license_.license_id == license_id
    assert license_.evidence is not None
    assert license_.evidence.url.startswith("https://")
    assert license_.evidence.note


def test_scaling_law_checkpoints_have_no_license_evidence():
    for name in ("b32-400m-3b", "b32-400m-13b", "b32-400m-34b"):
        assert _by_name(name).license.evidence is None


@pytest.mark.parametrize(
    ("name", "top1", "template_set"),
    [
        ("b32-laion400m-e32", 62.93, None),
        ("b32-400m-3b", 57.12, p5.OPENAI_TEMPLATES),
        ("b32-400m-34b", 64.062, p5.OPENAI_TEMPLATES),
        ("l14-openai", 75.54, None),
        ("siglip2-so400m-224", 83.2, None),
        ("siglip2-so400m-384", 84.1, None),
        ("PE-Core-L14-336", 83.5, p5.OPENAI_TEMPLATES),
        ("PE-Core-G14-448", 85.4, p5.OPENAI_TEMPLATES),
        ("metaclip2-h14-worldwide", 81.3, None),
        ("dfn5b-h14-378", 84.37, None),
        ("vismin-l14", 68.2, None),
    ],
)
def test_published_imagenet_references_cite_value_source_and_templates(
    name, top1, template_set
):
    reference = _by_name(name).imagenet
    assert reference is not None
    assert reference.top1 == pytest.approx(top1)
    assert reference.template_set == template_set
    assert reference.source_url.startswith("https://")


def test_every_g_frozen_encoder_has_a_published_imagenet_reference():
    for encoder in p5.G_FROZEN:
        assert encoder.imagenet is not None, encoder.name
        assert 50 < encoder.imagenet.top1 < 90


def test_countercurate_has_no_published_imagenet_reference():
    assert p5.G_TUNED[1].imagenet is None


def test_coco_category_list_holds_the_80_names():
    assert len(p5.COCO_CATEGORIES) == 80
    assert len(set(p5.COCO_CATEGORIES)) == 80
    assert p5.COCO_CATEGORIES[0] == "person"
    assert p5.COCO_CATEGORIES[-1] == "toothbrush"


def test_plural_table_spells_the_protocol_irregulars():
    assert list(p5.PLURALS) == list(p5.COCO_CATEGORIES)
    irregular = {
        "person": "people",
        "sheep": "sheep",
        "broccoli": "broccoli",
        "knife": "knives",
        "wine glass": "wine glasses",
        "bus": "buses",
        "bench": "benches",
        "couch": "couches",
        "sandwich": "sandwiches",
        "scissors": "scissors",
        "toothbrush": "toothbrushes",
        "mouse": "mice",
        "skis": "skis",
        "hair drier": "hair driers",
    }
    for category, plural in p5.PLURALS.items():
        assert plural == irregular.get(category, f"{category}s")
    assert p5.PLURALS["traffic light"] == "traffic lights"
    assert p5.PLURALS["tv"] == "tvs"


def test_t3_plurals_spell_the_ten_protocol_names():
    assert sorted(p5.T3_PLURALS.values()) == [
        "buildings",
        "cars",
        "chairs",
        "flowers",
        "people",
        "plants",
        "shoes",
        "signs",
        "trees",
        "windows",
    ]
    assert set(p5.T3_PLURALS) <= set(phase4_registry.PIXMO_ALLOWLIST)


def test_plural_table_differs_from_phase4_prompts_on_eight_names():
    differ = {
        category
        for category, plural in p5.PLURALS.items()
        if plural != phase4_registry.prompt_plural(category)
    }
    assert differ == {
        "bus",
        "bench",
        "couch",
        "sandwich",
        "scissors",
        "toothbrush",
        "mouse",
        "skis",
    }
    for category, plural in p5.T3_PLURALS.items():
        assert plural == phase4_registry.prompt_plural(category)


class _StubTokenizer:
    def __init__(self, context_length, *, lowercase=True, pad=True):
        self.context_length = context_length
        self.lowercase = lowercase
        self.pad = pad

    def __call__(self, texts):
        rows = []
        for text in texts:
            text = text.lower() if self.lowercase else text
            rows.append([ord(c) for c in text][: self.context_length])
        width = self.context_length if self.pad else max(map(len, rows))
        return torch.tensor([row + [0] * (width - len(row)) for row in rows])

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


_SIGLIP2_TEXT = p5.TextPreprocessing(
    lowercase=True, context_length=64, padding="max_length"
)


def test_text_check_accepts_a_matching_tokenizer():
    p5.check_text_preprocessing(_StubTokenizer(64), _SIGLIP2_TEXT, "x")


def test_text_check_rejects_another_context_length():
    with pytest.raises(ValueError, match="x: context length 77, expected 64"):
        p5.check_text_preprocessing(_StubTokenizer(77), _SIGLIP2_TEXT, "x")


def test_text_check_rejects_a_tokenizer_that_does_not_pad():
    with pytest.raises(ValueError, match="x: does not pad to 64"):
        p5.check_text_preprocessing(
            _StubTokenizer(64, pad=False), _SIGLIP2_TEXT, "x"
        )


def test_text_check_rejects_a_case_sensitive_tokenizer_when_lowercasing():
    with pytest.raises(ValueError, match="x: lowercase is False, expected"):
        p5.check_text_preprocessing(
            _StubTokenizer(64, lowercase=False), _SIGLIP2_TEXT, "x"
        )


def test_text_check_rejects_lowercasing_when_case_must_be_kept():
    expected = dataclasses.replace(_SIGLIP2_TEXT, lowercase=False)
    with pytest.raises(ValueError, match="x: lowercase is True, expected"):
        p5.check_text_preprocessing(_StubTokenizer(64), expected, "x")


def _fake_load(calls, tokenizer):
    def load(spec, device, **options):
        calls.append((spec, device, options))
        return models.ModelHandle(
            model=None,
            preprocess=None,
            tokenizer=tokenizer,
            logit_scale=1.0,
            device=device,
        )

    return load


def test_load_encoder_passes_its_loader_options_and_checks_text(
    monkeypatch,
):
    calls = []
    encoder = _by_name("metaclip2-h14-worldwide")
    stub = _StubTokenizer(77, lowercase=False)
    monkeypatch.setattr(p5.models, "load_model", _fake_load(calls, stub))
    handle = p5.load_encoder(encoder, "cpu")
    assert handle.tokenizer is stub
    assert calls == [
        (
            encoder.spec,
            "cpu",
            {"checkpoint_tokenizer": True, "legacy_numpy_checkpoint": False},
        )
    ]


def test_load_encoder_rejects_a_tokenizer_off_the_record(monkeypatch):
    monkeypatch.setattr(
        p5.models, "load_model", _fake_load([], _StubTokenizer(77))
    )
    with pytest.raises(ValueError, match="PE-Core-L14-336: context length"):
        p5.load_encoder(_by_name("PE-Core-L14-336"), "cpu")


def test_load_encoder_fetches_verified_phase3_files_first(monkeypatch):
    fetched = []
    monkeypatch.setattr(
        p5.phase3_registry,
        "fetch_model_files",
        lambda spec: fetched.append(spec.name) or (),
    )
    monkeypatch.setattr(
        p5.models, "load_model", _fake_load([], _StubTokenizer(64))
    )
    p5.load_encoder(_by_name("siglip2-b16-webli"), "cpu")
    p5.load_encoder(_by_name("siglip2-so400m-224"), "cpu")
    assert fetched == ["siglip2-b16-webli"]


def _metaclip2_fakes(monkeypatch, fetched, tokenizer_calls):
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(0.0))
    monkeypatch.setattr(
        models.fetch,
        "fetch_model_weights",
        lambda repo, filename, revision: (
            fetched.append((repo, filename, revision)) or filename
        ),
    )
    monkeypatch.setattr(
        models.open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (tower, None, "pre"),
    )

    def hf_tokenizer(name, **kwargs):
        tokenizer_calls.append((name, kwargs))
        return "hf-tok"

    def get_tokenizer(*args, **kwargs):
        raise AssertionError("the builtin tokenizer repo must not be used")

    monkeypatch.setattr(models.open_clip.tokenizer, "HFTokenizer", hf_tokenizer)
    monkeypatch.setattr(models.open_clip, "get_tokenizer", get_tokenizer)


def test_load_model_builds_the_checkpoint_repo_tokenizer(monkeypatch):
    fetched = []
    tokenizer_calls = []
    _metaclip2_fakes(monkeypatch, fetched, tokenizer_calls)
    spec = _by_name("metaclip2-h14-worldwide").spec
    handle = models.load_model(spec, "cpu", checkpoint_tokenizer=True)
    assert handle.tokenizer == "hf-tok"
    assert fetched == [
        (spec.repo_id, filename, spec.revision)
        for filename in (
            "open_clip_model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
        )
    ]
    ((name, kwargs),) = tokenizer_calls
    assert name == spec.repo_id
    assert kwargs.pop("context_length") == 77
    assert kwargs.pop("revision") == spec.revision
    assert kwargs.pop("token") is False
    assert isinstance(kwargs.pop("config"), transformers.PreTrainedConfig)
    assert kwargs == {}


def test_checkpoint_tokenizer_keeps_the_architecture_clean_setting(
    monkeypatch,
):
    tokenizer_calls = []
    _metaclip2_fakes(monkeypatch, [], tokenizer_calls)
    spec = _by_name("siglip2-so400m-224").spec
    models.load_model(spec, "cpu", checkpoint_tokenizer=True)
    ((name, kwargs),) = tokenizer_calls
    assert (name, kwargs["context_length"]) == (spec.repo_id, 64)
    assert kwargs["clean"] == "canonicalize"


def test_load_model_default_still_rejects_another_tokenizer_repo():
    spec = _by_name("metaclip2-h14-worldwide").spec
    with pytest.raises(ValueError, match="HF tokenizer repo"):
        models.fetch_model_assets(spec)
    with pytest.raises(ValueError, match="HF tokenizer repo"):
        models.load_model(spec, "cpu")


def test_checkpoint_tokenizer_needs_an_hf_tokenizer_architecture():
    spec = _by_name("PE-Core-L14-336").spec
    with pytest.raises(ValueError, match="no Hugging Face tokenizer"):
        models.fetch_model_assets(spec, checkpoint_tokenizer=True)


def _legacy_numpy_checkpoint(tmp_path):
    modern = tmp_path / "modern.pt"
    legacy = tmp_path / "legacy.pt"
    torch.save({"lr": np.float64(0.2)}, modern)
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
    return legacy


def _torch_loading_fakes(monkeypatch, legacy, loaded):
    tower = torch.nn.Module()
    tower.logit_scale = torch.nn.Parameter(torch.tensor(0.0))

    def create(*args, pretrained, weights_only, **kwargs):
        assert weights_only
        loaded.append(torch.load(pretrained, weights_only=weights_only))
        return tower, None, None

    monkeypatch.setattr(models, "fetch_model", lambda _: legacy)
    monkeypatch.setattr(models.open_clip, "create_model_and_transforms", create)
    monkeypatch.setattr(models.open_clip, "get_tokenizer", lambda _: None)


def test_legacy_numpy_option_loads_numpy_optimizer_state(tmp_path, monkeypatch):
    loaded = []
    legacy = _legacy_numpy_checkpoint(tmp_path)
    _torch_loading_fakes(monkeypatch, legacy, loaded)
    safe_before = torch.serialization.get_safe_globals()
    spec = _by_name("vismin-l14").spec
    models.load_model(spec, "cpu", legacy_numpy_checkpoint=True)
    assert loaded[0]["lr"] == pytest.approx(0.2)
    # The context rebuilds the registry set on exit, so only its contents,
    # not its iteration order, are restored.
    assert set(torch.serialization.get_safe_globals()) == set(safe_before)


def test_without_the_legacy_option_numpy_state_stays_refused(
    tmp_path, monkeypatch
):
    legacy = _legacy_numpy_checkpoint(tmp_path)
    _torch_loading_fakes(monkeypatch, legacy, [])
    with pytest.raises(pickle.UnpicklingError):
        models.load_model(_by_name("vismin-l14").spec, "cpu")


class _Towers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(3, 4)
        self.text = torch.nn.Linear(2, 5)
        self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))


def test_tower_parameter_counts_split_vision_from_the_rest():
    assert p5.tower_parameter_counts(_Towers()) == (16, 16, 32)


def test_tower_parameter_counts_count_a_shared_tensor_once():
    towers = _Towers()
    towers.tied = towers.visual.weight
    assert p5.tower_parameter_counts(towers) == (16, 16, 32)


_VERSIONS = {"open_clip_torch": "4.2.2", "transformers": "5", "torch": "2"}


def test_build_lock_records_the_protocol_contents():
    lock = p5.build_lock(package_versions=_VERSIONS, imagenet_revision="abc")
    assert lock["package_versions"] == {
        **_VERSIONS,
        "perception_models": "not used: PE loads through open_clip",
    }
    assert [entry["protocol_id"] for entry in lock["encoders"]] == [
        e.protocol_id for e in (*p5.G_FROZEN, *p5.G_TUNED)
    ]
    pe_g = lock["encoders"][21]
    assert pe_g["name"] == "PE-Core-G14-448"
    assert pe_g["loader"] == {
        "kind": "open_clip",
        "architecture": "PE-Core-bigG-14-448",
        "pretrained_tag": "meta",
        "repo_id": "timm/PE-Core-bigG-14-448",
        "revision": "17aa0c25addfa14198fa2ff73d845a22d433432e",
        "filename": "open_clip_model.safetensors",
        "checkpoint_tokenizer": False,
        "legacy_numpy_checkpoint": False,
    }
    assert pe_g["text_preprocessing"] == {
        "lowercase": True,
        "context_length": 72,
        "padding": "max_length",
    }
    assert pe_g["imagenet_reference"]["top1"] == pytest.approx(85.4)
    assert pe_g["license"]["license_id"] == "apache-2.0"
    assert lock["encoders"][-1]["imagenet_reference"] == "none published"
    assert lock["encoders"][8]["license"]["openai_mit_covers_weights"] is False
    assert lock["plurals"] == dict(p5.PLURALS)
    assert lock["t3_plurals"] == dict(p5.T3_PLURALS)
    assert lock["base_loss_forms"] == {
        name: p5.ENCODERS[name].loss_form for name in p5.BASE_CANDIDATES
    }
    assert set(lock["seeds"].values()) == {0}
    assert lock["parity"] == []
    assert list(lock)[-1] == "parity"
    json.dumps(lock)


def test_build_lock_records_the_parity_order_rule():
    datasets = p5.build_lock(package_versions=_VERSIONS)["datasets"]
    imagenet = datasets["imagenet_1k"]
    assert imagenet == {
        "repo_id": "ILSVRC/imagenet-1k",
        "revision": parity.IMAGENET_REVISION,
        "repo_type": "dataset",
        "validation_files": list(parity.VALIDATION_FILES),
        "parity_order": p5.PARITY_ORDER,
    }
    assert imagenet["revision"] == "49e2ee26f3810fb5a7536bbf732a7b07389a47b5"
    assert imagenet["validation_files"][0].startswith("data/validation-")
    assert "first images of each class" in p5.PARITY_ORDER
    assert "shard order, then row order" in p5.PARITY_ORDER
    assert "ILSVRC2012_val" in p5.PARITY_ORDER
    assert "never uses ImageNet-V2" in p5.PARITY_ORDER


def test_build_lock_records_an_explicit_imagenet_revision():
    lock = p5.build_lock(package_versions=_VERSIONS, imagenet_revision="abc")
    assert lock["datasets"]["imagenet_1k"]["revision"] == "abc"


def test_build_lock_is_byte_stable(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    p5.write_lock_file(first, p5.build_lock(package_versions=_VERSIONS))
    p5.write_lock_file(second, p5.build_lock(package_versions=_VERSIONS))
    assert first.read_bytes() == second.read_bytes()


def test_build_lock_pins_the_dataset_revisions():
    datasets = p5.build_lock(package_versions=_VERSIONS)["datasets"]
    assert datasets["coco"][0]["revision"] == phase4_registry.COCO_REVISION
    assert (
        datasets["countbench"]["revision"]
        == (fetch._IMAGE_SOURCES["countbench"][1])
    )
    assert datasets["cc3m"] == {
        "repo_id": "pixparse/cc3m-wds",
        "revision": "46f3d69f840e59d77d52e8decfe5baec97e94c7f",
        "repo_type": "dataset",
    }
    assert datasets["flickr30k"]["revision"] == (
        "c4a4cdc67b77fce148b45484a067957bf75ec4c3"
    )
    assert datasets["owlv2"][0]["repo_id"] == (
        "google/owlv2-base-patch16-ensemble"
    )
    assert datasets["pixmo_points"][0]["revision"] == (
        phase4_registry.PIXMO_POINTS_REVISION
    )
    assert datasets["pixmo_count"]["revision"] == (
        phase4_registry.PIXMO_COUNT.revision
    )


def test_build_lock_reads_installed_package_versions_by_default():
    versions = p5.build_lock()["package_versions"]
    assert versions["open_clip_torch"] == "4.2.2"
    assert versions["torch"] == torch.__version__
    assert versions["transformers"] == transformers.__version__


def test_default_lock_path_is_under_private_notes():
    assert p5.DEFAULT_LOCK_PATH.as_posix() == (
        "research_notes/phase5/lock-file.json"
    )


def test_write_lock_file_writes_json_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "notes" / "lock-file.json"
    lock = p5.build_lock(package_versions=_VERSIONS)
    p5.write_lock_file(path, lock)
    assert json.loads(path.read_text(encoding="utf-8")) == lock
    assert [p.name for p in path.parent.iterdir()] == ["lock-file.json"]


def test_write_lock_file_refuses_to_overwrite_unless_forced(tmp_path):
    path = tmp_path / "lock-file.json"
    path.write_text("{}", encoding="utf-8")
    lock = p5.build_lock(package_versions=_VERSIONS)
    with pytest.raises(FileExistsError, match=r"lock-file\.json"):
        p5.write_lock_file(path, lock)
    assert path.read_text(encoding="utf-8") == "{}"
    p5.write_lock_file(path, lock, force=True)
    assert json.loads(path.read_text(encoding="utf-8")) == lock


def test_append_parity_result_keeps_the_rest_byte_stable(tmp_path):
    path = tmp_path / "lock-file.json"
    p5.write_lock_file(path, p5.build_lock(package_versions=_VERSIONS))
    before = path.read_bytes()
    first = {"name": "b16-openai", "top1": 68.1, "passed": True}
    second = {"name": "b32-openai", "top1": 61.0, "passed": False}
    p5.append_parity_result(path, first)
    p5.append_parity_result(path, second)
    after = path.read_bytes()
    prefix = before[: before.index(b'"parity"')]
    assert after.startswith(prefix)
    lock = json.loads(after)
    assert lock["parity"] == [first, second]
    del lock["parity"]
    reference = json.loads(before)
    del reference["parity"]
    assert lock == reference
    assert [p.name for p in tmp_path.iterdir()] == ["lock-file.json"]


def test_append_parity_result_needs_an_existing_lock_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        p5.append_parity_result(tmp_path / "lock-file.json", {"a": 1})


_NEW_SPECS = [
    pytest.param(name, id=name)
    for name in (*_NEW_IDS, "vismin-l14", "b32-laion2b-countercurate")
]


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.parametrize("name", _NEW_SPECS)
def test_pinned_revisions_hold_their_weights_files(name):
    import huggingface_hub

    spec = _by_name(name).spec
    info = huggingface_hub.HfApi().model_info(
        spec.repo_id, revision=spec.revision
    )
    assert info.sha == spec.revision
    assert spec.filename in {s.rfilename for s in info.siblings}


@pytest.mark.filterwarnings("ignore:.*cache-system uses symlinks.*:UserWarning")
@pytest.mark.network
@pytest.mark.parametrize(
    "name", [pytest.param(name, id=name) for name in p5.ENCODERS]
)
def test_real_open_clip_tokenizers_match_the_text_records(name):
    encoder = _by_name(name)
    hf = (
        models._hf_tokenizer_repo(
            encoder.spec, checkpoint_tokenizer=encoder.checkpoint_tokenizer
        )
        is not None
    )
    tokenizer = models._tokenizer(
        encoder.spec, hf=hf, checkpoint_tokenizer=encoder.checkpoint_tokenizer
    )
    p5.check_text_preprocessing(tokenizer, encoder.text, name)
