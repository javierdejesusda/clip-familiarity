"""Phase 5 step B replay pool: CC3M after the E and D closures, cut at 200,000.

Protocol section 1 (lines 13, 20 and 32): the pinned `pixparse/cc3m-wds`
train split is streamed shard by shard in ascending name order and sample
by sample in key order. Each sample goes through, in this order, the E
closure (difference hash within DHASH_MAX_DISTANCE of any image of E), the
D closure (within DHASH_MAX_DISTANCE of any dev image) and the cut (the
first REPLAY_SIZE surviving samples). An image that does not decode is
removed with reason "decode" and never substituted. Every finished shard
is persisted with its audit entry, so an interrupted stream resumes at the
next shard. The caption filter of the CD and DM runs (protocol line 94)
removes samples whose caption names a given category or its plural.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import hashlib
import io
import json
import pathlib
import re
import tarfile
from typing import Any
from typing import BinaryIO
from typing import cast

import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq

from clipfam import phase3_registry
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data as data
from clipfam import phase5_registry
from clipfam.near_index import NearIndex

DEFAULT_PIN = phase5_registry.CC3M
"""The replay source of protocol line 32."""
SPLIT = "train"
"""The split the replay pool is drawn from."""
REPLAY_SIZE = 200_000
"""The replay cut of protocol line 13, step (4)."""
E_SETS = (
    data.COCO_FRESH_LABEL,
    data.T3_LABEL,
    data.T2_LABEL,
    data.IMAGENET_LABEL,
    data.FLICKR_LABEL,
)
"""The reference sets of E (protocol line 20), in protocol order."""
D_SET = "D"
"""Set label of the dev images in the D closure."""
CACHE_FILES = {
    data.T2_LABEL: "dhash-countbench.json",
    data.IMAGENET_LABEL: "dhash-imagenet.json",
    data.FLICKR_LABEL: "dhash-flickr30k.json",
}
"""The step-A hash caches of the E sets not read from the manifests."""
COCO_CACHE = "dhash-coco.json"
"""The step-A hash cache of every COCO 2017 image, by image id."""
PROGRESS_FILE = "progress.json"
"""The inputs and the audit entry of every finished shard."""
AUDIT_FILE = "audit.json"
"""The audit record, written once the cut is complete."""
STORE_DIR = "shards"
"""Directory of the kept samples of each shard, one parquet file each."""
AUDIT_SCHEMA = 1
"""Schema version of the audit record."""
_HUB_BLOCK_SIZE = 16 * 2**20
_STORE_SCHEMA = pa.schema(
    [("key", pa.string()), ("caption", pa.string()), ("image", pa.binary())]
)

ShardOpener = Callable[[str], BinaryIO]
"""Opens a shard of the replay source by file name."""


@dataclasses.dataclass(frozen=True)
class Sample:
    """One replay sample.

    Attributes:
        key: The WebDataset key, zero-padded so text order is key order.
        image: The encoded image as stored in the shard.
        caption: The `.txt` caption.
    """

    key: str
    image: bytes
    caption: str


@dataclasses.dataclass(frozen=True)
class References:
    """The difference hashes the replay closures compare against.

    Attributes:
        exclusion: The hashes of each set of E by set label.
        dev: The hashes of the dev images of D.
    """

    exclusion: Mapping[str, tuple[int, ...]]
    dev: tuple[int, ...]

    def fingerprint(self) -> str:
        """Returns the SHA-256 of the reference hashes.

        The order of the sets and of the hashes inside a set is ignored.
        """
        content = {
            "exclusion": {
                name: sorted(f"{h:016x}" for h in hashes)
                for name, hashes in self.exclusion.items()
            },
            "dev": sorted(f"{h:016x}" for h in self.dev),
        }
        return hashlib.sha256(
            phase4_run._canonical(content).encode()
        ).hexdigest()


def train_shards(files: Iterable[str], split: str = SPLIT) -> list[str]:
    """Returns the shards of one split in ascending name order.

    Args:
        files: File names of the source repository.
        split: The split to keep.

    Returns:
        The `cc3m-<split>-NNNN.tar` names, sorted.
    """
    pattern = re.compile(rf"cc3m-{re.escape(split)}-\d+\.tar")
    return sorted(f for f in files if pattern.fullmatch(f))


def hub_shards(pin: phase3_registry.RepoPin = DEFAULT_PIN) -> list[str]:
    """Lists the train shards of the pinned source on the Hub.

    Args:
        pin: The pinned repository revision.

    Returns:
        The train shard names in ascending order.
    """
    files = huggingface_hub.HfApi().list_repo_files(
        pin.repo_id, repo_type=pin.repo_type, revision=pin.revision
    )
    return train_shards(files)


def hub_opener(pin: phase3_registry.RepoPin = DEFAULT_PIN) -> ShardOpener:
    """Returns an opener that streams shards of the pinned source.

    Args:
        pin: The pinned repository revision.

    Returns:
        Opens a shard as a sequential binary stream read by HTTP ranges.
    """
    system = huggingface_hub.HfFileSystem()
    root = f"{pin.repo_type}s/{pin.repo_id}@{pin.revision}"

    def open_shard(name: str) -> BinaryIO:
        stream = system.open(f"{root}/{name}", "rb", block_size=_HUB_BLOCK_SIZE)
        return cast(BinaryIO, stream)

    return open_shard


def _sample(key: str, parts: Mapping[str, bytes]) -> Sample:
    for suffix in ("jpg", "txt"):
        if suffix not in parts:
            raise p4.IntegrityError(f"Sample {key} has no .{suffix} member")
    try:
        caption = parts["txt"].decode("utf-8")
    except UnicodeDecodeError as error:
        raise p4.IntegrityError(f"Sample {key} caption is not UTF-8") from error
    return Sample(key, parts["jpg"], caption)


def read_shard(stream: BinaryIO) -> Iterator[Sample]:
    """Reads the samples of one WebDataset shard in stream order.

    Args:
        stream: The shard tar, read sequentially.

    Yields:
        Each sample with its `.jpg` image and `.txt` caption.

    Raises:
        IntegrityError: Keys are not strictly ascending, or a sample lacks
            its image or caption, or its caption is not UTF-8.
    """
    key: str | None = None
    parts: dict[str, bytes] = {}
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = pathlib.PurePosixPath(member.name).name
            member_key, _, suffix = name.partition(".")
            if member_key != key:
                if key is not None:
                    if member_key <= key:
                        raise p4.IntegrityError(
                            f"Shard is not in key order: {member_key} "
                            f"after {key}"
                        )
                    yield _sample(key, parts)
                key, parts = member_key, {}
            if suffix in ("jpg", "txt"):
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise p4.IntegrityError(f"Cannot read {member.name}")
                parts[suffix] = extracted.read()
    if key is not None:
        yield _sample(key, parts)


def _cache_hashes(
    path: pathlib.Path, pins: Mapping[str, Any]
) -> dict[str, int]:
    """Reads a step-A hash cache, refusing one written with other pins."""
    return data.read_hash_cache(path, pins[path.stem.removeprefix("dhash-")])


def load_references(
    cache_dir: pathlib.Path,
    manifests_dir: pathlib.Path = data.MANIFESTS_DIR,
    split_dir: pathlib.Path = pathlib.Path("results") / data.SPLIT_RUN,
    sources: data.Sources = data.DEFAULT_SOURCES,
) -> References:
    """Builds the replay references from the step-A outputs.

    Args:
        cache_dir: `cache/phase5/`, with the `dhash-*.json` caches that
            `phase5_data.prepare_split` writes.
        manifests_dir: `results/phase4-fetch/`, for `coco-fresh` and T3.
        split_dir: `results/phase5-split/`, for the dev image ids.
        sources: Gives the manifest loader.

    Returns:
        The hashes of every set of E in E_SETS order and of the dev images.

    Raises:
        IntegrityError: A cache is missing, was written with pins other than
            those `split.json` records, or lacks a dev image; or the
            manifests or the difference-hash distance differ from
            `split.json`.
    """
    split = data.load_split(split_dir)
    pins = split.pins
    _, labeled, manifest_pins = data.reference_sets(manifests_dir, sources)
    data.check_split_pins(split_dir / data.SPLIT_FILE, pins, manifest_pins)
    exclusion: dict[str, tuple[int, ...]] = {}
    for name in E_SETS:
        if name in CACHE_FILES:
            hashes = _cache_hashes(cache_dir / CACHE_FILES[name], pins)
            exclusion[name] = tuple(hashes.values())
        else:
            prefix = f"{name}:"
            exclusion[name] = tuple(
                v for k, v in labeled.items() if k.startswith(prefix)
            )
    coco = _cache_hashes(cache_dir / COCO_CACHE, pins)
    dev = []
    for item in split.dev.items:
        if str(item.image_id) not in coco:
            raise p4.IntegrityError(
                f"{cache_dir / COCO_CACHE} has no hash of dev image "
                f"{item.image_id}"
            )
        dev.append(coco[str(item.image_id)])
    return References(exclusion, tuple(dev))


def _replay_hash(image: bytes) -> int | None:
    try:
        return p4.difference_hash(p4.decode_rgb(image))
    except p4.DecodeError:
        return None


def _removal(
    key: str, reason: str, name: str | None, distance: int | None
) -> dict[str, Any]:
    return {"key": key, "reason": reason, "set": name, "distance": distance}


class _Closures:
    """The E and D difference-hash indexes of one replay build."""

    def __init__(self, references: References) -> None:
        self.e_index: NearIndex[tuple[str, int]] = NearIndex()
        for name, hashes in references.exclusion.items():
            for value in hashes:
                self.e_index.add(value, (name, value))
        self.d_index: NearIndex[int] = NearIndex()
        for value in references.dev:
            self.d_index.add(value, value)

    def removal(self, key: str, dhash: int | None) -> dict[str, Any] | None:
        """Returns the removal entry of a sample, or None when it is kept."""
        if dhash is None:
            return _removal(key, "decode", None, None)
        matches = self.e_index.near(dhash)
        if matches:
            name, value = min(
                matches, key=lambda m: (p4.hamming(dhash, m[1]), m[0])
            )
            return _removal(key, "E", name, p4.hamming(dhash, value))
        dev = self.d_index.near(dhash)
        if dev:
            distance = min(p4.hamming(dhash, v) for v in dev)
            return _removal(key, "D", D_SET, distance)
        return None


def _store_path(out_dir: pathlib.Path, shard: str) -> pathlib.Path:
    return out_dir / STORE_DIR / f"{shard.removesuffix('.tar')}.parquet"


def _write_store(path: pathlib.Path, samples: Sequence[Sample]) -> None:
    table = pa.table(
        {
            "key": [s.key for s in samples],
            "caption": [s.caption for s in samples],
            "image": [s.image for s in samples],
        },
        schema=_STORE_SCHEMA,
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    phase4_run._write_bytes(path, buffer.getvalue())


def _read_store(path: pathlib.Path) -> Iterator[Sample]:
    table = pq.read_table(path)
    for row in table.to_pylist():
        yield Sample(row["key"], row["image"], row["caption"])


def _close_shard(
    shard: str,
    samples: Sequence[Sample],
    closures: _Closures,
    room: int,
    last_key: str,
    pool: concurrent.futures.Executor | None,
) -> tuple[dict[str, Any], list[Sample]]:
    """Applies the closures and the cut to the samples of one shard.

    Returns:
        The audit entry of the shard and its kept samples.

    Raises:
        IntegrityError: The shard does not continue the key order.
    """
    if samples and samples[0].key <= last_key:
        raise p4.IntegrityError(
            f"{shard} starts at key {samples[0].key}, not after {last_key}"
        )
    images = [s.image for s in samples]
    if pool is None:
        hashes = [_replay_hash(image) for image in images]
    else:
        hashes = list(pool.map(_replay_hash, images, chunksize=64))
    kept: list[Sample] = []
    removals: list[dict[str, Any]] = []
    scanned = 0
    for sample, dhash in zip(samples, hashes, strict=True):
        if len(kept) == room:
            break
        scanned += 1
        removal = closures.removal(sample.key, dhash)
        if removal is None:
            kept.append(sample)
        else:
            removals.append(removal)
    entry = {
        "shard": shard,
        "scanned": scanned,
        "kept": len(kept),
        "last_key": samples[scanned - 1].key if scanned else last_key,
        "removals": removals,
    }
    return entry, kept


def _check_inputs(
    path: pathlib.Path, recorded: Mapping[str, Any], inputs: Mapping[str, Any]
) -> None:
    """Refuses a record of `path` written with other build inputs."""
    if recorded != inputs:
        raise p4.IntegrityError(
            f"{path} was written with other inputs: {dict(recorded)}; "
            f"this run uses {dict(inputs)}"
        )


def _load_progress(
    path: pathlib.Path, inputs: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    record = json.loads(phase4_run._read(path))
    _check_inputs(path, record["inputs"], inputs)
    entries: list[dict[str, Any]] = record["shards"]
    return entries


def _kept_keys_sha256(out_dir: pathlib.Path, shards: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for shard in shards:
        table = pq.read_table(_store_path(out_dir, shard), columns=["key"])
        for key in table.column("key").to_pylist():
            digest.update(f"{key}\n".encode())
    return digest.hexdigest()


def _audit(
    out_dir: pathlib.Path,
    inputs: Mapping[str, Any],
    references: References,
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    removals = [r for entry in entries for r in entry["removals"]]
    removed_e = {name: 0 for name in references.exclusion}
    for removal in removals:
        if removal["reason"] == "E":
            removed_e[removal["set"]] += 1
    shards = [entry["shard"] for entry in entries]
    counts = {name: len(h) for name, h in references.exclusion.items()}
    counts[D_SET] = len(references.dev)
    return {
        "schema": AUDIT_SCHEMA,
        "source": inputs["source"],
        "size": inputs["size"],
        "dhash_max_distance": inputs["dhash_max_distance"],
        "references": {"fingerprint": inputs["references"], "counts": counts},
        "shards_read": shards,
        "samples_scanned": sum(entry["scanned"] for entry in entries),
        "removed_e": removed_e,
        "removed_d": sum(r["reason"] == "D" for r in removals),
        "decode_failures": sum(r["reason"] == "decode" for r in removals),
        "kept": sum(entry["kept"] for entry in entries),
        "kept_keys_sha256": _kept_keys_sha256(out_dir, shards),
        "removals": removals,
    }


def build_replay(
    out_dir: pathlib.Path,
    references: References,
    shards: Sequence[str],
    open_shard: ShardOpener,
    *,
    size: int = REPLAY_SIZE,
    pin: phase3_registry.RepoPin = DEFAULT_PIN,
    pool: concurrent.futures.Executor | None = None,
) -> dict[str, Any]:
    """Builds the replay pool, resuming after the last finished shard.

    After each shard its kept samples are written to STORE_DIR and its
    audit entry to PROGRESS_FILE, both atomically. Once `size` samples are
    kept, AUDIT_FILE is written. `kept_keys_sha256` is the SHA-256 of the
    kept keys in order, each followed by a line feed.

    Args:
        out_dir: Directory of the replay pool.
        references: The E and D reference hashes.
        shards: The shard names in ascending order (`train_shards`).
        open_shard: Opens a shard by name.
        size: The cut.
        pin: The pinned source, recorded and checked on resume.
        pool: Decodes and hashes the images; None hashes in this process.

    Returns:
        The audit record.

    Raises:
        IntegrityError: The progress was written with another pin,
            reference fingerprint or size; keys are out of order; or the
            source runs out before `size` samples are kept.
    """
    inputs = {
        "source": {
            "repo": pin.repo_id,
            "revision": pin.revision,
            "split": SPLIT,
        },
        "references": references.fingerprint(),
        "size": size,
        "dhash_max_distance": p4.DHASH_MAX_DISTANCE,
    }
    progress_path = out_dir / PROGRESS_FILE
    entries = _load_progress(progress_path, inputs)
    audit_path = out_dir / AUDIT_FILE
    if audit_path.is_file():
        audit: dict[str, Any] = json.loads(phase4_run._read(audit_path))
        recorded = {
            "source": audit["source"],
            "references": audit["references"]["fingerprint"],
            "size": audit["size"],
            "dhash_max_distance": audit["dhash_max_distance"],
        }
        _check_inputs(audit_path, recorded, inputs)
        return audit
    closures = _Closures(references)
    finished = {entry["shard"] for entry in entries}
    kept = sum(entry["kept"] for entry in entries)
    last_key = entries[-1]["last_key"] if entries else ""
    for shard in shards:
        if kept >= size:
            break
        if shard in finished:
            continue
        with open_shard(shard) as stream:
            samples = list(read_shard(stream))
        entry, kept_samples = _close_shard(
            shard, samples, closures, size - kept, last_key, pool
        )
        _write_store(_store_path(out_dir, shard), kept_samples)
        entries.append(entry)
        phase4_run._write(
            progress_path,
            phase4_run._canonical({"inputs": inputs, "shards": entries}),
        )
        kept += entry["kept"]
        last_key = entry["last_key"]
    if kept < size:
        raise p4.IntegrityError(
            f"The source holds only {kept} replay samples after the "
            f"closures; the cut needs {size}"
        )
    audit = _audit(out_dir, inputs, references, entries)
    phase4_run._write(audit_path, phase4_run._canonical(audit))
    return audit


def load_replay(out_dir: pathlib.Path) -> Iterator[Sample]:
    """Reads a complete replay pool in key order.

    Args:
        out_dir: Directory of the replay pool.

    Yields:
        Each kept sample.

    Raises:
        IntegrityError: The pool has no audit record, so the cut is not
            complete.
    """
    audit_path = out_dir / AUDIT_FILE
    if not audit_path.is_file():
        raise p4.IntegrityError(f"No complete replay pool at {out_dir}")
    audit = json.loads(phase4_run._read(audit_path))
    for shard in audit["shards_read"]:
        yield from _read_store(_store_path(out_dir, shard))


def caption_matcher(
    categories: Iterable[str],
    plurals: Mapping[str, str] = phase5_registry.PLURALS,
) -> Callable[[str], bool]:
    """Returns whether a caption names any category or its plural.

    The match is case-insensitive and on whole words; a multiword name
    matches as a phrase, its words separated by any whitespace.

    Args:
        categories: Category names, keys of `plurals`.
        plurals: The plural of each category (protocol plural table).

    Returns:
        A predicate on captions.

    Raises:
        KeyError: A category has no plural.
    """
    names = {n for c in categories for n in (c, plurals[c])}
    phrases = sorted(names, key=lambda n: (-len(n), n))
    alternatives = "|".join(
        r"\s+".join(re.escape(word) for word in phrase.split())
        for phrase in phrases
    )
    if not alternatives:
        return lambda caption: False
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return lambda caption: pattern.search(caption) is not None


def filter_captions(
    samples: Iterable[Sample],
    categories: Iterable[str],
    plurals: Mapping[str, str] = phase5_registry.PLURALS,
) -> Iterator[Sample]:
    """Removes the samples whose caption names a category (line 94).

    Args:
        samples: Replay samples.
        categories: The categories to remove, keys of `plurals`.
        plurals: The plural of each category.

    Yields:
        The samples whose caption names none of the categories.
    """
    names = caption_matcher(categories, plurals)
    for sample in samples:
        if not names(sample.caption):
            yield sample
