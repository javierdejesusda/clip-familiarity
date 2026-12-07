"""Pins the Phase 5 encoders, their text preprocessing and the lock file.

Section 2 of the adopted protocol fixes two encoder groups: G-frozen (the 18
Phase 4 checkpoints plus six new ids) and G-tuned (two counting or
compositional fine-tunes reported apart). Every encoder loads through
`models.load_model`; the Phase 4 checkpoints reuse their existing pins. The
license evidence and published ImageNet-1k numbers below were read from the
cited primary sources on 2026-12-07.
"""

from collections.abc import Mapping
import dataclasses
import importlib.metadata
import json
import os
import pathlib
from types import MappingProxyType
from typing import Any

import torch

from clipfam import fetch
from clipfam import models
from clipfam import phase3_registry
from clipfam import phase4_registry
from clipfam import phase5_parity

OPENAI_TEMPLATES = "openai-imagenet-80"
"""The 80 OpenAI ImageNet prompt templates (`OPENAI_IMAGENET_TEMPLATES`)."""
OPENAI_WIT = "OpenAI WIT"  # codespell:ignore
"""Corpus label of the OpenAI CLIP checkpoints and their fine-tunes."""
G_FROZEN_GROUP = "g_frozen"
G_TUNED_GROUP = "g_tuned"
SIGMOID = "sigmoid"
INFONCE = "infonce"


@dataclasses.dataclass(frozen=True)
class TextPreprocessing:
    """How an encoder's tokenizer prepares prompts.

    Attributes:
        lowercase: Whether the tokenizer lowercases its input.
        context_length: Token sequence length of the text tower.
        padding: Padding scheme; 'max_length' pads every prompt to the
            context length.
    """

    lowercase: bool
    context_length: int
    padding: str = "max_length"


@dataclasses.dataclass(frozen=True)
class LicenseEvidence:
    """A source showing that a license covers the released weights.

    Attributes:
        url: Revision-pinned page with the license statement.
        note: Why the statement covers the weights.
    """

    url: str
    note: str


@dataclasses.dataclass(frozen=True)
class License:
    """The license of one encoder's weights.

    Attributes:
        license_id: License identifier as its source writes it.
        evidence: Source covering the weights, or None when there is none
            (a code-only license does not count).
        openai_mit_covers_weights: For the OpenAI ids, whether the MIT
            license of github.com/openai/CLIP applies to the weights; None
            for every other id.
    """

    license_id: str
    evidence: LicenseEvidence | None
    openai_mit_covers_weights: bool | None = None


@dataclasses.dataclass(frozen=True)
class ImageNetReference:
    """A published ImageNet-1k zero-shot top-1 number.

    Attributes:
        top1: Top-1 accuracy in percent.
        source_url: Revision-pinned table, model card or paper.
        template_set: Prompt template set the source states, or None when it
            states none.
        note: Where in the source the number sits.
    """

    top1: float
    source_url: str
    template_set: str | None
    note: str


@dataclasses.dataclass(frozen=True)
class Phase5Encoder:
    """One Phase 5 encoder and everything the lock file records about it.

    Attributes:
        protocol_id: The id exactly as the protocol writes it.
        name: Stable short name, usable in file names.
        group: 'g_frozen' or 'g_tuned'.
        corpus: Pretraining corpus label of the protocol (for G-tuned, the
            corpus of the parent checkpoint).
        spec: Pinned open_clip loader.
        text: Text preprocessing, asserted at load time.
        license: Weights license and its evidence.
        imagenet: Published ImageNet-1k zero-shot reference, or None for
            "none published".
        loss_form: 'sigmoid' for the SigLIP family, else 'infonce'.
        checkpoint_tokenizer: Use the tokenizer files of the pinned weights
            repository instead of the architecture's tokenizer repository.
        legacy_numpy_checkpoint: The checkpoint pickles NumPy scalars that
            weights-only loading must allow.
        contamination: Test contamination note, when there is one.
    """

    protocol_id: str
    name: str
    group: str
    corpus: str
    spec: models.ModelSpec
    text: TextPreprocessing
    license: License
    imagenet: ImageNetReference | None
    loss_form: str
    checkpoint_tokenizer: bool = False
    legacy_numpy_checkpoint: bool = False
    contamination: str | None = None


_OPEN_CLIP_TABLE = (
    "https://github.com/mlfoundations/open_clip/blob/"
    "29b90b8dde9125c479c0ddbab477310f665a0435/docs/openclip_results.csv"
)
_SCALING_LAWS_TABLE = (
    "https://github.com/LAION-AI/scaling-laws-openclip/blob/"
    "70e66ab4dd4872dfe7d20fa1c35c42355879690f/zeroshot_results.csv"
)
_SIGLIP2_PAPER = "https://arxiv.org/abs/2502.14786v1"
_PE_PAPER = "https://arxiv.org/abs/2504.13181v2"
_METACLIP2_PAPER = "https://arxiv.org/abs/2507.22062"
_VISMIN_PAPER = "https://arxiv.org/abs/2407.16772v2"


def _open_clip_row(top1: float, row: str) -> ImageNetReference:
    return ImageNetReference(
        top1,
        _OPEN_CLIP_TABLE,
        None,
        f"'ImageNet 1k' column, row '{row}'; the table states no templates "
        "(its 38-dataset suite is CLIP_benchmark's, whose imagenet1k "
        "templates are the 80 OpenAI templates)",
    )


def _scaling_laws_row(top1: float, filename: str) -> ImageNetReference:
    return ImageNetReference(
        top1,
        _SCALING_LAWS_TABLE,
        OPENAI_TEMPLATES,
        f"imagenet1k acc1 of {filename}; the repository README names "
        "CLIP_benchmark as the evaluation, whose imagenet1k templates are "
        "the 80 OpenAI templates",
    )


def _siglip2_row(top1: float, row: str) -> ImageNetReference:
    return ImageNetReference(
        top1,
        _SIGLIP2_PAPER,
        None,
        f"Table 1, ImageNet-1k val, row {row}; the paper states no templates",
    )


def _card(repo_id: str, revision: str, note: str) -> LicenseEvidence:
    return LicenseEvidence(
        f"https://huggingface.co/{repo_id}/blob/{revision}/README.md", note
    )


def _rehost_card(spec: models.ModelSpec, license_id: str) -> License:
    return License(
        license_id,
        _card(
            spec.repo_id,
            spec.revision,
            f"the model card of the pinned weights repository declares "
            f"license: {license_id}",
        ),
    )


def _google_card(repo_id: str, revision: str) -> License:
    return License(
        "apache-2.0",
        _card(
            repo_id,
            revision,
            "Google's model card for the same weights declares license: "
            "apache-2.0; the pinned open_clip re-host card declares the same",
        ),
    )


def _meta_pe_card(repo_id: str, revision: str) -> License:
    return License(
        "apache-2.0",
        _card(
            repo_id,
            revision,
            "Meta's model card for the released PE checkpoint declares "
            "license: apache-2.0; the pinned open_clip re-host card declares "
            "the same",
        ),
    )


def _apple_dfn(spec: models.ModelSpec) -> License:
    return License(
        "apple-amlr",
        LicenseEvidence(
            f"https://huggingface.co/{spec.repo_id}/blob/{spec.revision}/"
            "LICENSE",
            "the weights repository ships this LICENSE and its card declares "
            "license: apple-amlr",
        ),
    )


_OPENAI_LICENSE = License("mit (repository code)", None, False)
"""github.com/openai/CLIP is MIT for "this software and associated
documentation files"; the weights are served from openaipublic.azureedge.net,
outside the repository, and neither the README nor model-card.md states a
license for them, so the MIT text is not shown to cover the weights."""
_SCALING_LAWS_LICENSE = License("none stated", None)
"""laion/scaling-laws-openclip and its GitHub repository state no license."""

_EXISTING_SPECS = MappingProxyType(
    {
        **models.MODEL_SPECS,
        **models.NUMBER_MODEL_SPECS,
        **models.REPLICATION_MODEL_SPECS,
        **phase3_registry.PHASE3_MODEL_SPECS,
        **phase3_registry.PHASE3_CONTEXT_SPECS,
    }
)
_CLIP_TEXT = TextPreprocessing(lowercase=True, context_length=77)
_SIGLIP_TEXT = TextPreprocessing(lowercase=True, context_length=64)


def _phase4(
    name: str,
    corpus: str,
    text: TextPreprocessing,
    license_: License,
    imagenet: ImageNetReference,
    loss_form: str = INFONCE,
) -> Phase5Encoder:
    return Phase5Encoder(
        protocol_id=name,
        name=name,
        group=G_FROZEN_GROUP,
        corpus=corpus,
        spec=_EXISTING_SPECS[name],
        text=text,
        license=license_,
        imagenet=imagenet,
        loss_form=loss_form,
    )


def _new_spec(
    name: str,
    repo_id: str,
    revision: str,
    architecture: str,
    tag: str | None,
    filename: str = "open_clip_model.safetensors",
) -> models.ModelSpec:
    return models.ModelSpec(
        name=name,
        repo_id=repo_id,
        revision=revision,
        filename=filename,
        samples_seen=0,
        architecture=architecture,
        pretrained_tag=tag,
    )


def _phase4_encoders() -> tuple[Phase5Encoder, ...]:
    def rehost(name: str, license_id: str) -> License:
        return _rehost_card(_EXISTING_SPECS[name], license_id)

    laion = "LAION"
    return (
        _phase4(
            "b16-laion400m-e32",
            laion,
            _CLIP_TEXT,
            rehost("b16-laion400m-e32", "mit"),
            _open_clip_row(67.05, "ViT-B-16,laion400m_e32"),
        ),
        _phase4(
            "b32-laion400m-e32",
            laion,
            _CLIP_TEXT,
            rehost("b32-laion400m-e32", "mit"),
            _open_clip_row(62.93, "ViT-B-32-quickgelu,laion400m_e32"),
        ),
        _phase4(
            "l14-laion400m-e32",
            laion,
            _CLIP_TEXT,
            rehost("l14-laion400m-e32", "mit"),
            _open_clip_row(72.77, "ViT-L-14,laion400m_e32"),
        ),
        _phase4(
            "b32-400m-3b",
            laion,
            _CLIP_TEXT,
            _SCALING_LAWS_LICENSE,
            _scaling_laws_row(
                57.12, "Model-B-32_Data-400M_Samples-3B_lr-1e-3_bs-88k.pt"
            ),
        ),
        _phase4(
            "b32-400m-13b",
            laion,
            _CLIP_TEXT,
            _SCALING_LAWS_LICENSE,
            _scaling_laws_row(
                63.228, "Model-B-32_Data-400M_Samples-13B_lr-1e-3_bs-86k.pt"
            ),
        ),
        _phase4(
            "b32-400m-34b",
            laion,
            _CLIP_TEXT,
            _SCALING_LAWS_LICENSE,
            _scaling_laws_row(
                64.062, "Model-B-32_Data-400M_Samples-34B_lr-5e-4_bs-32k.pt"
            ),
        ),
        _phase4(
            "eva02-b16-merged2b",
            "LAION-2B plus COYO",
            _CLIP_TEXT,
            rehost("eva02-b16-merged2b", "mit"),
            _open_clip_row(74.72, "EVA02-B-16,merged2b_s8b_b131k"),
        ),
        _phase4(
            "eva02-l14-merged2b",
            "LAION-2B plus COYO",
            _CLIP_TEXT,
            rehost("eva02-l14-merged2b", "mit"),
            _open_clip_row(79.77, "EVA02-L-14,merged2b_s4b_b131k"),
        ),
        _phase4(
            "b16-openai",
            OPENAI_WIT,
            _CLIP_TEXT,
            _OPENAI_LICENSE,
            _open_clip_row(68.34, "ViT-B-16,openai"),
        ),
        _phase4(
            "b32-openai",
            OPENAI_WIT,
            _CLIP_TEXT,
            _OPENAI_LICENSE,
            _open_clip_row(63.32, "ViT-B-32,openai"),
        ),
        _phase4(
            "l14-openai",
            OPENAI_WIT,
            _CLIP_TEXT,
            _OPENAI_LICENSE,
            _open_clip_row(75.54, "ViT-L-14,openai"),
        ),
        _phase4(
            "dfn-b16-dfn2b",
            "DFN",
            _CLIP_TEXT,
            _apple_dfn(_EXISTING_SPECS["dfn-b16-dfn2b"]),
            _open_clip_row(76.24, "ViT-B-16,dfn2b"),
        ),
        _phase4(
            "dfn-l14-dfn2b",
            "DFN",
            _CLIP_TEXT,
            _apple_dfn(_EXISTING_SPECS["dfn-l14-dfn2b"]),
            _open_clip_row(81.41, "ViT-L-14-quickgelu,dfn2b"),
        ),
        _phase4(
            "metaclip-b16-fullcc",
            "MetaCLIP",
            _CLIP_TEXT,
            rehost("metaclip-b16-fullcc", "cc-by-nc-4.0"),
            _open_clip_row(72.12, "ViT-B-16-quickgelu,metaclip_fullcc"),
        ),
        _phase4(
            "metaclip-l14-fullcc",
            "MetaCLIP",
            _CLIP_TEXT,
            rehost("metaclip-l14-fullcc", "cc-by-nc-4.0"),
            _open_clip_row(79.17, "ViT-L-14-quickgelu,metaclip_fullcc"),
        ),
        _phase4(
            "siglip-b16-webli",
            "WebLI",
            _SIGLIP_TEXT,
            _google_card(
                "google/siglip-base-patch16-224",
                "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
            ),
            _open_clip_row(76.04, "ViT-B-16-SigLIP,webli"),
            SIGMOID,
        ),
        _phase4(
            "siglip2-b16-webli",
            "WebLI",
            _SIGLIP_TEXT,
            _google_card(
                "google/siglip2-base-patch16-224",
                "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
            ),
            _siglip2_row(78.2, "B/16 224 SigLIP 2"),
            SIGMOID,
        ),
        _phase4(
            "siglip2-l16-256-webli",
            "WebLI",
            _SIGLIP_TEXT,
            _google_card(
                "google/siglip2-large-patch16-256",
                "787800c8990e6f058423089178e718139608408c",
            ),
            _siglip2_row(82.5, "L/16 256 SigLIP 2"),
            SIGMOID,
        ),
    )


def _new_encoders() -> tuple[Phase5Encoder, ...]:
    def frozen(
        protocol_id: str,
        spec: models.ModelSpec,
        corpus: str,
        text: TextPreprocessing,
        license_: License,
        imagenet: ImageNetReference,
        loss_form: str = INFONCE,
        checkpoint_tokenizer: bool = False,
    ) -> Phase5Encoder:
        return Phase5Encoder(
            protocol_id=protocol_id,
            name=spec.name,
            group=G_FROZEN_GROUP,
            corpus=corpus,
            spec=spec,
            text=text,
            license=license_,
            imagenet=imagenet,
            loss_form=loss_form,
            checkpoint_tokenizer=checkpoint_tokenizer,
        )

    dfn5b = _new_spec(
        "dfn5b-h14-378",
        "apple/DFN5B-CLIP-ViT-H-14-378",
        "01b771ed0d1395ca5ffdd279897d665ebe00dfd2",
        "ViT-H-14-378-quickgelu",
        "dfn5b",
        "open_clip_pytorch_model.bin",
    )
    pe_note = (
        "Table 5, IN-1k; Appendix B.1.2 lists the ImageNet prompts, which "
        "are the 80 OpenAI templates; the model card shows the same number"
    )
    return (
        frozen(
            "google/siglip2-so400m-patch14-224",
            _new_spec(
                "siglip2-so400m-224",
                "timm/ViT-SO400M-14-SigLIP2",
                "f9e2bfdc4807cd0fbadf67301e45193d6f330c20",
                "ViT-SO400M-14-SigLIP2",
                "webli",
            ),
            "WebLI",
            _SIGLIP_TEXT,
            _google_card(
                "google/siglip2-so400m-patch14-224",
                "78e403963a4f6a3640d07803284752326fdf4edf",
            ),
            _siglip2_row(83.2, "So/14 224 SigLIP 2"),
            SIGMOID,
        ),
        frozen(
            "google/siglip2-so400m-patch16-384",
            _new_spec(
                "siglip2-so400m-384",
                "timm/ViT-SO400M-16-SigLIP2-384",
                "fec784dabb3081a5f101fc74eefaf9d1ed08237b",
                "ViT-SO400M-16-SigLIP2-384",
                "webli",
            ),
            "WebLI",
            _SIGLIP_TEXT,
            _google_card(
                "google/siglip2-so400m-patch16-384",
                "dd658faac399427308559e2c3ac1e99cbe43845d",
            ),
            _siglip2_row(84.1, "So/16 384 SigLIP 2"),
            SIGMOID,
        ),
        frozen(
            "facebook/PE-Core-L14-336",
            _new_spec(
                "PE-Core-L14-336",
                "timm/PE-Core-L-14-336",
                "8eff41b3f687e50a323662c2dda5eb3588c6dd35",
                "PE-Core-L-14-336",
                "meta",
            ),
            "PE",
            TextPreprocessing(lowercase=True, context_length=32),
            _meta_pe_card(
                "facebook/PE-Core-L14-336",
                "bafb0f76541d399057e980a25947f67acec76575",
            ),
            ImageNetReference(83.5, _PE_PAPER, OPENAI_TEMPLATES, pe_note),
        ),
        frozen(
            "facebook/PE-Core-G14-448",
            _new_spec(
                "PE-Core-G14-448",
                "timm/PE-Core-bigG-14-448",
                "17aa0c25addfa14198fa2ff73d845a22d433432e",
                "PE-Core-bigG-14-448",
                "meta",
            ),
            "PE",
            TextPreprocessing(lowercase=True, context_length=72),
            _meta_pe_card(
                "facebook/PE-Core-G14-448",
                "a6046680086f67d1f24d4b465a240de0578dfc0b",
            ),
            ImageNetReference(85.4, _PE_PAPER, OPENAI_TEMPLATES, pe_note),
        ),
        frozen(
            "facebook/metaclip-2-worldwide-huge-quickgelu",
            _new_spec(
                "metaclip2-h14-worldwide",
                "timm/vit_huge_patch14_clip_224.metaclip2_worldwide",
                "dda0415d5da9b312d21d9c244b7c5de375c17ea0",
                "ViT-H-14-worldwide-quickgelu",
                "metaclip2_worldwide",
            ),
            "MetaCLIP 2",
            TextPreprocessing(lowercase=False, context_length=77),
            License(
                "cc-by-nc-4.0",
                _card(
                    "facebook/metaclip-2-worldwide-huge-quickgelu",
                    "c139061af7b10fdb2e754b60d2b1182a3d5526c2",
                    "Meta's model card for the same weights declares "
                    "license: cc-by-nc-4.0; the pinned re-host card declares "
                    "the same",
                ),
            ),
            ImageNetReference(
                81.3,
                _METACLIP2_PAPER,
                None,
                "Table 1, IN, row 'Worldwide 29B' (ViT-H/14, the released "
                "checkpoint); the paper states no ImageNet templates",
            ),
            checkpoint_tokenizer=True,
        ),
        frozen(
            "apple/DFN5B-CLIP-ViT-H-14-378",
            dfn5b,
            "DFN",
            _CLIP_TEXT,
            _apple_dfn(dfn5b),
            _open_clip_row(84.37, "ViT-H-14-378-quickgelu,dfn5b"),
        ),
    )


def _tuned_encoders() -> tuple[Phase5Encoder, ...]:
    countercurate = phase3_registry.PHASE3_CONTEXT_SPECS[
        "b32-laion2b-countercurate"
    ]
    return (
        Phase5Encoder(
            protocol_id="mair-lab/vismin-clip-vit-large",
            name="vismin-l14",
            group=G_TUNED_GROUP,
            corpus=OPENAI_WIT,
            spec=_new_spec(
                "vismin-l14",
                "mair-lab/vismin-clip-vit-large",
                "e7c9abfc72da8301e9fb4602490fa9c1ccbaf882",
                "ViT-L-14-quickgelu",
                None,
                "model.pt",
            ),
            text=_CLIP_TEXT,
            license=License(
                "cc-by-4.0",
                _card(
                    "mair-lab/vismin-clip-vit-large",
                    "e7c9abfc72da8301e9fb4602490fa9c1ccbaf882",
                    "the model card of the weights repository declares "
                    "license: cc-by-4.0",
                ),
            ),
            imagenet=ImageNetReference(
                68.2,
                _VISMIN_PAPER,
                None,
                "Table 6, ImageNet top1, row VisMin-CLIP; the paper states "
                "no templates",
            ),
            loss_form=INFONCE,
            legacy_numpy_checkpoint=True,
            contamination="T1 contaminated: trained on COCO 2017 train",
        ),
        Phase5Encoder(
            protocol_id="CounterCurate/best-counting-clip-countercurate",
            name=countercurate.name,
            group=G_TUNED_GROUP,
            corpus="LAION",
            spec=countercurate,
            text=_CLIP_TEXT,
            license=License("cc", None),
            imagenet=None,
            loss_form=INFONCE,
        ),
    )


G_FROZEN = (*_phase4_encoders(), *_new_encoders())
"""The 24 G-frozen encoders in protocol order."""
G_TUNED = _tuned_encoders()
"""The two G-tuned encoders, reported apart and outside every selection."""
ENCODERS = MappingProxyType({e.name: e for e in (*G_FROZEN, *G_TUNED)})
"""Every Phase 5 encoder by short name."""
BASE_CANDIDATES = (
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
"""The nine base candidates of protocol section 3."""

COCO_CATEGORIES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
"""The 80 COCO 2017 category names in category id order."""
_IRREGULAR_PLURALS = MappingProxyType(
    {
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
)
PLURALS = MappingProxyType(
    {c: _IRREGULAR_PLURALS.get(c, f"{c}s") for c in COCO_CATEGORIES}
)
"""Plural of every COCO category in the protocol's plural table."""
T3_PLURALS = MappingProxyType(
    {
        "building": "buildings",
        "car": "cars",
        "chair": "chairs",
        "flower": "flowers",
        "person": "people",
        "plant": "plants",
        "shoe": "shoes",
        "sign": "signs",
        "tree": "trees",
        "window": "windows",
    }
)
"""Plurals of the ten T3 (`pixmo-points`) categories."""

DEFAULT_LOCK_PATH = pathlib.Path("research_notes/phase5/lock-file.json")
"""Lock file location relative to the repository root (private notes)."""
CC3M = phase3_registry.RepoPin(
    "pixparse/cc3m-wds", "46f3d69f840e59d77d52e8decfe5baec97e94c7f"
)
"""Replay source of protocol section 1."""
FLICKR30K = phase3_registry.RepoPin(
    "nlphuji/flickr_1k_test_image_text_retrieval",
    "c4a4cdc67b77fce148b45484a067957bf75ec4c3",
)
"""Flickr30k 1k test guard images of protocol section 1."""
IMAGENET_1K_REPO = "ILSVRC/imagenet-1k"
PARITY_ORDER = (
    "Parity subsets take the first images of each class in the dataset "
    "order of ILSVRC/imagenet-1k at the pinned revision: shard order, then "
    "row order, over validation_files in the listed order. This order is "
    "shuffled relative to the ILSVRC2012_val numbering. Parity never uses "
    "ImageNet-V2."
)
"""The loader parity order rule (ruling L5(b) on protocol line 48)."""
LOCK_PACKAGES = ("open_clip_torch", "transformers", "torch")
PERCEPTION_MODELS_COMMIT = "not used: PE loads through open_clip"
"""The Perception Encoder repository is not a loader of any encoder."""
NONE_PUBLISHED = "none published"
SEEDS = MappingProxyType({"python": 0, "numpy": 0, "torch": 0})
_LOADER_KIND = "open_clip"
_TEXT_PROBE = ("A PHOTO OF TWO DOGS.", "a photo of two dogs.")


def check_text_preprocessing(
    tokenizer: models.ClipTokenizer, expected: TextPreprocessing, name: str
) -> None:
    """Asserts that a loaded tokenizer prepares text as the lock file says.

    Args:
        tokenizer: Tokenizer of a loaded encoder; it exposes its context
            length as `context_length`.
        expected: The encoder's text preprocessing record.
        name: Encoder name used in error messages.

    Raises:
        ValueError: The context length, the padding to that length or the
            lowercasing differs from the record.
    """
    length = getattr(tokenizer, "context_length", None)
    if length != expected.context_length:
        raise ValueError(
            f"{name}: context length {length}, expected "
            f"{expected.context_length}"
        )
    upper, lower = tokenizer(list(_TEXT_PROBE))
    if expected.padding == "max_length" and len(upper) != length:
        raise ValueError(f"{name}: does not pad to {length} tokens")
    lowercase = bool(torch.equal(upper, lower))
    if lowercase != expected.lowercase:
        raise ValueError(
            f"{name}: lowercase is {lowercase}, expected {expected.lowercase}"
        )


def load_encoder(
    encoder: Phase5Encoder, device: str | torch.device
) -> models.ModelHandle:
    """Loads an encoder and asserts its text preprocessing.

    Phase 3 checkpoints are first fetched with their size checks, as Phase 4
    did.

    Args:
        encoder: Registry entry.
        device: Torch device for inference.

    Returns:
        The evaluation model, transforms, tokenizer and logit scale.

    Raises:
        ValueError: The tokenizer differs from the text preprocessing record,
            or a pinned file fails its check.
    """
    if encoder.spec.name in phase3_registry.PHASE3_MODEL_FILES:
        phase3_registry.fetch_model_files(encoder.spec)
    handle = models.load_model(
        encoder.spec,
        device,
        checkpoint_tokenizer=encoder.checkpoint_tokenizer,
        legacy_numpy_checkpoint=encoder.legacy_numpy_checkpoint,
    )
    check_text_preprocessing(handle.tokenizer, encoder.text, encoder.name)
    return handle


def tower_parameter_counts(model: torch.nn.Module) -> tuple[int, int, int]:
    """Counts the parameters of a loaded dual encoder.

    Args:
        model: open_clip model whose image tower is `model.visual`.

    Returns:
        Vision tower, text side (every parameter outside the vision tower,
        logit scale and bias included) and total, each tensor counted once.
    """
    vision = sum(p.numel() for p in model.get_submodule("visual").parameters())
    total = sum(p.numel() for p in model.parameters())
    return vision, total - vision, total


def _encoder_record(encoder: Phase5Encoder) -> dict[str, Any]:
    spec = encoder.spec
    return {
        "protocol_id": encoder.protocol_id,
        "name": encoder.name,
        "group": encoder.group,
        "corpus": encoder.corpus,
        "loader": {
            "kind": _LOADER_KIND,
            "architecture": spec.architecture,
            "pretrained_tag": spec.pretrained_tag,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "filename": spec.filename,
            "checkpoint_tokenizer": encoder.checkpoint_tokenizer,
            "legacy_numpy_checkpoint": encoder.legacy_numpy_checkpoint,
        },
        "license": dataclasses.asdict(encoder.license),
        "text_preprocessing": dataclasses.asdict(encoder.text),
        "imagenet_reference": (
            NONE_PUBLISHED
            if encoder.imagenet is None
            else dataclasses.asdict(encoder.imagenet)
        ),
        "loss_form": encoder.loss_form,
        "contamination": encoder.contamination,
    }


def _datasets(imagenet_revision: str) -> dict[str, Any]:
    repo_id, revision, files = fetch._IMAGE_SOURCES["countbench"]
    return {
        "coco": [dataclasses.asdict(f) for f in phase4_registry.COCO_FILES],
        "countbench": {
            "repo_id": repo_id,
            "revision": revision,
            "files": list(files),
            "repo_type": "dataset",
        },
        "pixmo_points": [
            dataclasses.asdict(f) for f in phase4_registry.PIXMO_POINTS_FILES
        ],
        "pixmo_count": dataclasses.asdict(phase4_registry.PIXMO_COUNT),
        "owlv2": [
            dataclasses.asdict(f) for f in phase3_registry.DETECTOR_FILES
        ],
        "cc3m": dataclasses.asdict(CC3M),
        "flickr30k": dataclasses.asdict(FLICKR30K),
        "imagenet_1k": {
            "repo_id": IMAGENET_1K_REPO,
            "revision": imagenet_revision,
            "repo_type": "dataset",
            "validation_files": list(phase5_parity.VALIDATION_FILES),
            "parity_order": PARITY_ORDER,
        },
    }


def build_lock(
    *,
    package_versions: Mapping[str, str] | None = None,
    imagenet_revision: str = phase5_parity.IMAGENET_REVISION,
) -> dict[str, Any]:
    """Builds the lock file contents of protocol section 2.

    Args:
        package_versions: Versions of `LOCK_PACKAGES`; the installed versions
            when None.
        imagenet_revision: Pinned `ILSVRC/imagenet-1k` revision used by
            loader parity.

    Returns:
        A JSON-ready mapping whose last key is the (empty) parity list.
    """
    if package_versions is None:
        package_versions = {
            name: importlib.metadata.version(name) for name in LOCK_PACKAGES
        }
    return {
        "package_versions": {
            **package_versions,
            "perception_models": PERCEPTION_MODELS_COMMIT,
        },
        "encoders": [_encoder_record(e) for e in (*G_FROZEN, *G_TUNED)],
        "datasets": _datasets(imagenet_revision),
        "plurals": dict(PLURALS),
        "t3_plurals": dict(T3_PLURALS),
        "base_loss_forms": {
            name: ENCODERS[name].loss_form for name in BASE_CANDIDATES
        },
        "seeds": dict(SEEDS),
        "parity": [],
    }


def _dump(path: pathlib.Path, lock: Mapping[str, Any]) -> None:
    staging = path.with_name(f"{path.name}.tmp")
    staging.write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)


def write_lock_file(
    path: pathlib.Path, lock: Mapping[str, Any], *, force: bool = False
) -> None:
    """Writes the lock file atomically as indented JSON.

    Args:
        path: Destination, usually `DEFAULT_LOCK_PATH` under the repository.
        lock: Contents from `build_lock`.
        force: Replace an existing lock file.

    Raises:
        FileExistsError: The lock file exists and `force` is not set.
    """
    if path.exists() and not force:
        raise FileExistsError(f"Lock file exists, refusing to replace: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _dump(path, lock)


def append_parity_result(path: pathlib.Path, record: Mapping[str, Any]) -> None:
    """Appends one loader parity result to an existing lock file.

    The parity list is the last key, so every byte before it is unchanged.

    Args:
        path: Lock file written by `write_lock_file`.
        record: JSON-serializable parity result.

    Raises:
        FileNotFoundError: There is no lock file at `path`.
    """
    lock = json.loads(path.read_text(encoding="utf-8"))
    lock["parity"].append(dict(record))
    _dump(path, lock)
