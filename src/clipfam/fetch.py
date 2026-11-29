"""Fetches pinned public count files, checkpoints, and parquet shards."""

from collections.abc import Sequence
import pathlib
import shutil
import tempfile
import urllib.request

import huggingface_hub

COUNTS_REVISION = "11ef009f9d0d9c0d190b4ede58e07d378ef79d32"
COUNTS_URL = (
    "https://raw.githubusercontent.com/bethgelab/"
    f"frequency_determines_performance/{COUNTS_REVISION}"
)
COUNT_KINDS = ("lemmatized", "rampp0.7", "integrated_tlemmatized_i0.7")
COUNT_DATASETS = (
    "birdsnap",
    "caltech101",
    "caltech256",
    "cifar100",
    "cifar10",
    "coco",
    "country211",
    "cub",
    "dtd",
    "eurosat",
    "fgvcaircraft",
    "flickr",
    "flowers102",
    "food101",
    "imagenet-r",
    "imagenet-sketch",
    "imagenet",
    "oxfordpets",
    "stanfordcars",
    "sun397",
    "ucf101",
)
GATE_COUNT_KIND = "lowercased"
GATE_CORPORA = ("cc12m", "yfcc15m", "laion400m")
GATE_DATASETS = (
    "birdsnap",
    "cifar10",
    "coco",
    "cub",
    "dtd",
    "eurosat",
    "fgvcaircraft",
    "flickr",
    "ucf101",
)
"""The datasets with caption counts in all three gate corpora."""
CLASS_LIST = "let_it_wag_class_list.txt"
LET_IT_WAG_SHARDS = (
    "data/train-00000-of-00009-c0b32a3397a20a0f.parquet",
    "data/train-00001-of-00009-bcdb291828e80ab7.parquet",
    "data/train-00002-of-00009-43d57420dc4ddf9e.parquet",
    "data/train-00003-of-00009-752797a4631733c8.parquet",
    "data/train-00004-of-00009-af74bfa50a49bf73.parquet",
    "data/train-00005-of-00009-3a75a4d76177d499.parquet",
    "data/train-00006-of-00009-26ea1b6aabe74a51.parquet",
    "data/train-00007-of-00009-b8faff867192e998.parquet",
    "data/train-00008-of-00009-cb22c58c345281ed.parquet",
)
_IMAGE_SOURCES = {
    "let-it-wag": (
        "bethgelab/Let-It-Wag",
        "e052bb4994db06c9dd44d6e2e17ed5cb2a6001fe",
        LET_IT_WAG_SHARDS,
    ),
    "cifar100": (
        "uoft-cs/cifar100",
        "aadb3af77e9048adbea6b47c21a81e47dd092ae5",
        ("cifar100/test-00000-of-00001.parquet",),
    ),
    "countbench": (
        "vikhyatk/CountBenchQA",
        "76d600309e9d6147bd3713b4cd431518ac1206c8",
        ("data/test-00000-of-00001.parquet",),
    ),
}


def _download_count(url: str, target: pathlib.Path) -> None:
    if target.is_file():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        path = pathlib.Path(staging) / target.name
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            path.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
        path.replace(target)


def fetch_counts(
    counts_dir: str | pathlib.Path = "data/counts",
) -> tuple[pathlib.Path, ...]:
    """Fetches the 63 count files and the class list, skipping existing files.

    Args:
        counts_dir: Local directory where the upstream files are stored.

    Returns:
        Local paths, with the class list last.
    """
    folder = pathlib.Path(counts_dir)
    folder.mkdir(parents=True, exist_ok=True)
    source_files = []
    for dataset in COUNT_DATASETS:
        for kind in COUNT_KINDS:
            source_files.append(
                f"search_counts/{dataset}_laion400m_{kind}_search_counts.json"
            )
    source_files.append(f"let_it_wag_datasets/{CLASS_LIST}")
    paths = []
    for source in source_files:
        target = folder / source.rsplit("/", 1)[-1]
        _download_count(f"{COUNTS_URL}/{source}", target)
        paths.append(target)
    return tuple(paths)


def fetch_gate_counts(
    counts_dir: str | pathlib.Path = "data/counts",
) -> tuple[pathlib.Path, ...]:
    """Fetches the 27 caption count files used by the data specificity gate.

    Args:
        counts_dir: Local directory where the upstream files are stored.

    Returns:
        Local paths, by dataset and then by corpus.
    """
    folder = pathlib.Path(counts_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for dataset in GATE_DATASETS:
        for corpus in GATE_CORPORA:
            name = f"{dataset}_{corpus}_{GATE_COUNT_KIND}_search_counts.json"
            target = folder / name
            _download_count(f"{COUNTS_URL}/search_counts/{name}", target)
            paths.append(target)
    return tuple(paths)


def _fetch_hub(
    repo_id: str, filename: str, revision: str, repo_type: str
) -> pathlib.Path:
    cached = huggingface_hub.try_to_load_from_cache(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type=repo_type,
    )
    if isinstance(cached, str):
        return pathlib.Path(cached)
    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type=repo_type,
            token=False,
        )
    )


def fetch_model_weights(
    repo_id: str, filename: str, revision: str
) -> pathlib.Path:
    """Returns one model checkpoint from the standard Hugging Face cache.

    Args:
        repo_id: Public model repository.
        filename: Checkpoint path within the repository.
        revision: Full immutable commit SHA.

    Returns:
        Local checkpoint path.
    """
    return _fetch_hub(repo_id, filename, revision, "model")


def fetch_image_shards(
    dataset: str, shard_indices: Sequence[int] | None = None
) -> tuple[pathlib.Path, ...]:
    """Fetches selected Let It Wag, CIFAR-100, or CountBenchQA shards.

    Args:
        dataset: 'let-it-wag', 'cifar100', or 'countbench'.
        shard_indices: Zero-based indices in the desired order, or all shards.

    Returns:
        Local parquet paths in the specified order.

    Raises:
        ValueError: Dataset is unsupported or a shard index is out of range.
    """
    if dataset not in _IMAGE_SOURCES:
        raise ValueError(f"Unknown image dataset: {dataset}")
    repo_id, revision, filenames = _IMAGE_SOURCES[dataset]
    indices = range(len(filenames)) if shard_indices is None else shard_indices
    if any(index < 0 or index >= len(filenames) for index in indices):
        raise ValueError(f"Invalid shard index for {dataset}")
    return tuple(
        _fetch_hub(repo_id, filenames[index], revision, "dataset")
        for index in indices
    )
