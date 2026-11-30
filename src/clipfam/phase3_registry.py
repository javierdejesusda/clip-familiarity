"""Pins the Phase 3 checkpoints, benchmarks and detector, and fetches them.

Every pin (repository, full revision, file name, byte size and, where known,
LFS SHA-256) is copied from the frozen Phase 3 design. The new checkpoints
load through `models.load_model`; this module only adds verified fetching.
"""

import dataclasses
import hashlib
import pathlib
import re
from types import MappingProxyType

import huggingface_hub

from clipfam import fetch
from clipfam import models


@dataclasses.dataclass(frozen=True)
class HubFile:
    """One pinned file in a Hugging Face repository.

    Attributes:
        repo_id: Public repository.
        revision: Full 40-character commit SHA.
        filename: Path of the file inside the repository.
        size: Expected size in bytes.
        sha256: Expected LFS SHA-256 hex digest, when pinned.
        repo_type: 'model' or 'dataset'.
    """

    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str | None = None
    repo_type: str = "model"


@dataclasses.dataclass(frozen=True)
class RepoPin:
    """One pinned Hugging Face repository revision without file pins.

    Attributes:
        repo_id: Public repository.
        revision: Full 40-character commit SHA.
        repo_type: 'model' or 'dataset'.
    """

    repo_id: str
    revision: str
    repo_type: str = "dataset"


def _spec(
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


PHASE3_MODEL_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            _spec(
                "siglip2-b16-webli",
                "timm/ViT-B-16-SigLIP2",
                "eee10eff6dd8cabae2d7f379d4e8cfcd352030aa",
                "ViT-B-16-SigLIP2",
                "webli",
            ),
            _spec(
                "siglip2-l16-256-webli",
                "timm/ViT-L-16-SigLIP2-256",
                "da9426945c7c5acbd3afd0c158c8bb9cfd4d8cc0",
                "ViT-L-16-SigLIP2-256",
                "webli",
            ),
            _spec(
                "metaclip-b16-fullcc",
                "timm/vit_base_patch16_clip_224.metaclip_2pt5b",
                "a984c098af95302ebc96bee023f7b8f69536f37b",
                "ViT-B-16",
                "metaclip_fullcc",
            ),
            _spec(
                "metaclip-l14-fullcc",
                "timm/vit_large_patch14_clip_224.metaclip_2pt5b",
                "1c09b97e09fb19bba2bf4548c9c7cca4b87f7888",
                "ViT-L-14",
                "metaclip_fullcc",
            ),
            _spec(
                "dfn-b16-dfn2b",
                "apple/DFN2B-CLIP-ViT-B-16",
                "8b023e8bb8b0a27c17859af548c9fc3105d6c29c",
                "ViT-B-16",
                "dfn2b",
                "open_clip_pytorch_model.bin",
            ),
            _spec(
                "dfn-l14-dfn2b",
                "apple/DFN2B-CLIP-ViT-L-14",
                "13d68e40771108ec1812f566404e8c6f7de85f67",
                "ViT-L-14",
                "dfn2b",
                "open_clip_pytorch_model.bin",
            ),
            _spec(
                "eva02-b16-merged2b",
                "timm/eva02_base_patch16_clip_224.merged2b_s8b_b131k",
                "1db484c6a022ce66497420e0f60800aeffae5fe3",
                "EVA02-B-16",
                "merged2b_s8b_b131k",
            ),
            _spec(
                "eva02-l14-merged2b",
                "timm/eva02_large_patch14_clip_224.merged2b_s4b_b131k",
                "bf4190eb65dd5204ffb03e980108beb1200e0873",
                "EVA02-L-14",
                "merged2b_s4b_b131k",
            ),
        )
    }
)
"""The eight new decision checkpoints of Phase 3."""
PHASE3_CONTEXT_SPECS = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            _spec(
                "b32-laion2b-countercurate",
                "CounterCurate/best-counting-clip-countercurate",
                "9f7232a32ae9b439d2b0f9703d10b24b903dddaa",
                "ViT-B-32",
                None,
                "checkpoints/epoch_15.pt",
            ),
            _spec(
                "b32-laion2b-s34b",
                "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
                "1a25a446712ba5ee05982a381eed697ef9b435cf",
                "ViT-B-32",
                "laion2b_s34b_b79k",
            ),
        )
    }
)
"""The counting fine-tune and its starting point, reported only."""
_CHECKPOINT_SIZES = MappingProxyType(
    {
        "siglip2-b16-webli": 1_500_786_832,
        "siglip2-l16-256-webli": 3_526_175_648,
        "metaclip-b16-fullcc": 598_516_980,
        "metaclip-l14-fullcc": 1_710_517_724,
        "dfn-b16-dfn2b": 598_597_605,
        "dfn-l14-dfn2b": 1_710_610_565,
        "eva02-b16-merged2b": 299_427_290,
        "eva02-l14-merged2b": 855_584_096,
        "b32-laion2b-countercurate": 1_815_699_342,
        "b32-laion2b-s34b": 605_143_316,
    }
)
# Same order as models.fetch_model_assets requests them.
_SIGLIP2_TOKENIZER_SIZES = (
    ("tokenizer_config.json", 46_382),
    ("tokenizer.json", 34_362_885),
    ("special_tokens_map.json", 327),
)


def _model_files(spec: models.ModelSpec) -> tuple[HubFile, ...]:
    extras = (
        _SIGLIP2_TOKENIZER_SIZES
        if models._hf_tokenizer_repo(spec) is not None
        else ()
    )
    return tuple(
        HubFile(spec.repo_id, spec.revision, filename, size)
        for filename, size in (
            (spec.filename, _CHECKPOINT_SIZES[spec.name]),
            *extras,
        )
    )


PHASE3_MODEL_FILES = MappingProxyType(
    {
        name: _model_files(spec)
        for name, spec in {
            **PHASE3_MODEL_SPECS,
            **PHASE3_CONTEXT_SPECS,
        }.items()
    }
)
"""Checkpoint first, then tokenizer files, per new or context checkpoint."""
PHASE3_LINEAGES = MappingProxyType(
    {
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
)
"""Lineage of each of the 18 decision checkpoints (7 lineages)."""
_PIXMO_MIRROR = "Jiwon-Kang/pixmo-count-filtered-imgContained"
_PIXMO_REVISION = "c598ca57e5d73154ad4daae57b6f9bb0456f82ac"
_TALLYQA_MIRROR = "mm-eval/TallyQA"
_TALLYQA_REVISION = "3e820ea1b6a6e859c028da4ecbeea65d37f50f3a"
_PIXMO_OFFICIAL = "allenai/pixmo-count"
_PIXMO_OFFICIAL_REVISION = "ebf51cf70e45d12374e64d475862e4f8d21d31d0"


def _dataset_file(
    repo_id: str,
    revision: str,
    filename: str,
    size: int,
    sha256: str | None = None,
) -> HubFile:
    return HubFile(repo_id, revision, filename, size, sha256, "dataset")


PHASE3_DATASET_FILES = MappingProxyType(
    {
        "pixmo-test": (
            _dataset_file(
                _PIXMO_MIRROR,
                _PIXMO_REVISION,
                "data/test-00000-of-00002.parquet",
                456_821_232,
                "e4a618b05d89c7d11978343077e16b20ad10989ec2a64501187f456391988788",
            ),
            _dataset_file(
                _PIXMO_MIRROR,
                _PIXMO_REVISION,
                "data/test-00001-of-00002.parquet",
                437_748_774,
                "d27d12dbb450364ec4f8d65da87787fdcfd80e7f7bcd972a915b000e8c067a6c",
            ),
        ),
        "pixmo-val": (
            _dataset_file(
                _PIXMO_MIRROR,
                _PIXMO_REVISION,
                "data/validation-00000-of-00002.parquet",
                469_019_651,
                "460de0d6efe8d9a3ee511472540ee9257b9c79303726a3790f2d4fb42d45c87b",
            ),
            _dataset_file(
                _PIXMO_MIRROR,
                _PIXMO_REVISION,
                "data/validation-00001-of-00002.parquet",
                468_477_868,
                "53acac125ab0a017baa6692e4e1d3a28bb370216fea84c518207332d9c2bae3c",
            ),
        ),
        "tallyqa-simple": tuple(
            _dataset_file(
                _TALLYQA_MIRROR,
                _TALLYQA_REVISION,
                f"data/test-0000{index}-of-00006.parquet",
                size,
            )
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
        "pixmo-official": (
            _dataset_file(
                _PIXMO_OFFICIAL,
                _PIXMO_OFFICIAL_REVISION,
                "data/test-00000-of-00001.parquet",
                59_010,
            ),
            _dataset_file(
                _PIXMO_OFFICIAL,
                _PIXMO_OFFICIAL_REVISION,
                "data/validation-00000-of-00001.parquet",
                59_161,
            ),
        ),
    }
)
"""Benchmark shards by key; 'pixmo-official' is the row identity reference."""
TALLYQA_FALLBACK = RepoPin(
    "vikhyatk/tallyqa-test", "2636200d9845bf54d545ed9e66b2957532c5bf13"
)
"""Per-image TallyQA mirror, a fetch-time fallback pinned by revision only."""
_DETECTOR_REPO = "google/owlv2-base-patch16-ensemble"
_DETECTOR_REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"
DETECTOR_FILES = tuple(
    HubFile(_DETECTOR_REPO, _DETECTOR_REVISION, filename, size)
    for filename, size in (
        ("model.safetensors", 619_918_824),
        ("config.json", 414),
        ("preprocessor_config.json", 425),
        ("vocab.json", 1_059_962),
        ("merges.txt", 524_619),
        ("tokenizer_config.json", 1_100),
        ("special_tokens_map.json", 121),
        ("added_tokens.json", 67),
    )
)
"""OWLv2 base detector files for the covariates."""
CANDIDATE_COUNTS = MappingProxyType(
    {
        "countbench": tuple(range(2, 11)),
        "pixmo-test": tuple(range(2, 11)),
        "pixmo-val": tuple(range(2, 11)),
        "tallyqa-simple": tuple(range(1, 11)),
    }
)
"""Candidate counts K per benchmark key."""
_SHA256 = re.compile("[0-9a-f]{64}")


def image_sha256(data: bytes) -> str:
    """Returns the image identity: the SHA-256 hex digest of its bytes.

    Args:
        data: Embedded image bytes exactly as stored in the benchmark.

    Returns:
        Lowercase 64-character hex digest.
    """
    return hashlib.sha256(data).hexdigest()


@dataclasses.dataclass(frozen=True)
class CountItem:
    """One counting item: an image, a noun phrase and its true count.

    Items that share an image share its embedding, so resampling is done
    over `image_sha256`, never over items.

    Attributes:
        image_sha256: SHA-256 hex digest of the embedded image bytes.
        noun_phrase: Plural noun phrase that is counted.
        count: True count N, one of the benchmark's candidate counts.
        category: Grouping key for within-category statistics.
        benchmark: Benchmark key in CANDIDATE_COUNTS.
    """

    image_sha256: str
    noun_phrase: str
    count: int
    category: str
    benchmark: str

    def __post_init__(self) -> None:
        """Validates the fields.

        Raises:
            ValueError: The hash is not a lowercase SHA-256 hex digest, the
                noun phrase or category is empty, the benchmark is unknown,
                or the count is not a candidate count of the benchmark.
        """
        if not _SHA256.fullmatch(self.image_sha256):
            raise ValueError(f"Not a SHA-256 hex digest: {self.image_sha256}")
        if not self.noun_phrase:
            raise ValueError("Empty noun phrase")
        if not self.category:
            raise ValueError("Empty category")
        if self.benchmark not in CANDIDATE_COUNTS:
            raise ValueError(f"Unknown benchmark: {self.benchmark}")
        if self.count not in CANDIDATE_COUNTS[self.benchmark]:
            raise ValueError(
                f"Invalid count {self.count} for benchmark {self.benchmark}"
            )


def _sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_pinned(pin: HubFile) -> pathlib.Path:
    """Returns one pinned file from the Hugging Face cache, fetching on miss.

    The size is checked on every call. The pinned SHA-256, when present, is
    checked after a fresh download, so cache hits stay cheap.

    Args:
        pin: The file to fetch.

    Returns:
        Local path in the standard Hugging Face cache.

    Raises:
        ValueError: The file's size or SHA-256 differs from the pin.
    """
    cached = huggingface_hub.try_to_load_from_cache(
        repo_id=pin.repo_id,
        filename=pin.filename,
        revision=pin.revision,
        repo_type=pin.repo_type,
    )
    path = fetch._fetch_hub(
        pin.repo_id, pin.filename, pin.revision, pin.repo_type
    )
    size = path.stat().st_size
    if size != pin.size:
        raise ValueError(
            f"{pin.repo_id}/{pin.filename}: size {size} differs from the "
            f"pinned {pin.size} bytes ({path})"
        )
    if pin.sha256 is not None and not isinstance(cached, str):
        digest = _sha256_of(path)
        if digest != pin.sha256:
            raise ValueError(
                f"{pin.repo_id}/{pin.filename}: SHA-256 {digest} differs "
                f"from the pinned {pin.sha256} ({path})"
            )
    return path


def fetch_model_files(spec: models.ModelSpec) -> tuple[pathlib.Path, ...]:
    """Fetches and verifies the files `models.load_model` reads for a spec.

    Args:
        spec: A Phase 3 decision or context checkpoint.

    Returns:
        Local paths, checkpoint first, then any tokenizer files.

    Raises:
        ValueError: The spec is not a Phase 3 checkpoint, or a file fails
            its size or hash check.
    """
    if spec.name not in PHASE3_MODEL_FILES:
        raise ValueError(f"Not a Phase 3 checkpoint: {spec.name}")
    return tuple(fetch_pinned(pin) for pin in PHASE3_MODEL_FILES[spec.name])


def fetch_dataset_files(key: str) -> tuple[pathlib.Path, ...]:
    """Fetches and verifies the pinned parquet shards of one benchmark.

    Args:
        key: A key of PHASE3_DATASET_FILES.

    Returns:
        Local parquet paths in shard order.

    Raises:
        ValueError: The key is unknown, or a shard fails its size or hash
            check.
    """
    if key not in PHASE3_DATASET_FILES:
        raise ValueError(f"Unknown Phase 3 dataset: {key}")
    return tuple(fetch_pinned(pin) for pin in PHASE3_DATASET_FILES[key])


def fetch_detector() -> pathlib.Path:
    """Fetches and verifies the OWLv2 base files.

    Returns:
        The local snapshot directory that holds every detector file, ready
        for `from_pretrained`.

    Raises:
        ValueError: A file fails its size check.
    """
    paths = [fetch_pinned(pin) for pin in DETECTOR_FILES]
    return paths[0].parent
