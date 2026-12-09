import concurrent.futures
import contextlib
import functools
import hashlib
import io
import itertools
import json
import pathlib
import shutil
import tarfile
from typing import Any
from typing import BinaryIO

import numpy as np
from PIL import Image
import pytest

from clipfam import phase3_registry
from clipfam import phase4_registry as p4
from clipfam import phase5_data as data
from clipfam import phase5_registry
from clipfam import phase5_replay as replay

PIN = phase3_registry.RepoPin("test/cc3m", "1" * 40)


def _jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _dhash(image: bytes) -> int:
    return p4.difference_hash(p4.decode_rgb(image))


def _key(index: int) -> str:
    return f"{index:09d}"


def _shard(samples: list[tuple[str, bytes, str]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for key, image, caption in samples:
            meta = json.dumps({"caption": caption, "key": key}).encode()
            for suffix, content in (
                ("jpg", image),
                ("json", meta),
                ("txt", caption.encode()),
            ):
                info = tarfile.TarInfo(f"{key}.{suffix}")
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class Shards:
    """Synthetic shards served by name, recording every open."""

    def __init__(self, shards: dict[str, bytes]) -> None:
        self.shards = shards
        self.opened: list[str] = []
        self.fail_on: str | None = None

    def open(self, name: str) -> BinaryIO:
        self.opened.append(name)
        if name == self.fail_on:
            raise OSError(f"connection lost at {name}")
        return io.BytesIO(self.shards[name])


def _world(
    per_shard: int = 4, n_shards: int = 3
) -> tuple[Shards, list[tuple[str, bytes, str]]]:
    samples = [
        (_key(i), _jpeg(i), f"caption {i}") for i in range(per_shard * n_shards)
    ]
    shards = {
        f"cc3m-train-{s:04d}.tar": _shard(
            samples[s * per_shard : (s + 1) * per_shard]
        )
        for s in range(n_shards)
    }
    return Shards(shards), samples


def _empty_references() -> replay.References:
    return replay.References({name: () for name in replay.E_SETS}, dev=())


def _build(
    out: pathlib.Path,
    shards: Shards,
    references: replay.References,
    size: int,
) -> dict[str, Any]:
    return replay.build_replay(
        out,
        references,
        sorted(shards.shards),
        shards.open,
        size=size,
        pin=PIN,
    )


def _audit(out: pathlib.Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((out / replay.AUDIT_FILE).read_bytes())
    return result


def _keys_sha(keys: list[str]) -> str:
    return hashlib.sha256("".join(f"{k}\n" for k in keys).encode()).hexdigest()


def test_train_shards_keeps_train_tars_in_ascending_name_order() -> None:
    files = [
        "cc3m-train-0010.tar",
        "README.md",
        "cc3m-validation-0000.tar",
        "cc3m-train-0002.tar",
        "_info.json",
        "cc3m-train-0000.tar",
    ]
    assert replay.train_shards(files) == [
        "cc3m-train-0000.tar",
        "cc3m-train-0002.tar",
        "cc3m-train-0010.tar",
    ]


def test_read_shard_yields_samples_in_key_order_with_txt_captions() -> None:
    shards, samples = _world(per_shard=3, n_shards=1)
    stream = io.BytesIO(shards.shards["cc3m-train-0000.tar"])
    got = list(replay.read_shard(stream))
    assert [(s.key, s.image, s.caption) for s in got] == samples


def test_read_shard_rejects_keys_out_of_order() -> None:
    a, b = (_key(2), _jpeg(2), "b"), (_key(1), _jpeg(1), "a")
    with pytest.raises(p4.IntegrityError, match="key order"):
        list(replay.read_shard(io.BytesIO(_shard([a, b]))))


def test_read_shard_rejects_a_sample_without_caption() -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        image = _jpeg(0)
        info = tarfile.TarInfo(f"{_key(0)}.jpg")
        info.size = len(image)
        tar.addfile(info, io.BytesIO(image))
    with pytest.raises(p4.IntegrityError, match="txt"):
        list(replay.read_shard(io.BytesIO(buffer.getvalue())))


def test_read_shard_rejects_a_caption_that_is_not_utf8() -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for suffix, content in (("jpg", _jpeg(0)), ("txt", b"a \xff dog")):
            info = tarfile.TarInfo(f"{_key(0)}.{suffix}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    with pytest.raises(p4.IntegrityError, match="UTF-8"):
        list(replay.read_shard(io.BytesIO(buffer.getvalue())))


def test_build_replay_cuts_at_size_in_key_order(tmp_path: pathlib.Path) -> None:
    shards, samples = _world()
    out = tmp_path / "replay"
    audit = _build(out, shards, _empty_references(), size=6)
    kept = list(replay.load_replay(out))
    assert [(s.key, s.image, s.caption) for s in kept] == samples[:6]
    assert shards.opened == ["cc3m-train-0000.tar", "cc3m-train-0001.tar"]
    assert audit == _audit(out)
    assert audit["source"] == {
        "repo": "test/cc3m",
        "revision": "1" * 40,
        "split": "train",
    }
    assert audit["shards_read"] == [
        "cc3m-train-0000.tar",
        "cc3m-train-0001.tar",
    ]
    assert audit["samples_scanned"] == 6
    assert audit["kept"] == 6
    assert audit["size"] == 6
    assert audit["removed_e"] == {name: 0 for name in replay.E_SETS}
    assert audit["removed_d"] == 0
    assert audit["decode_failures"] == 0
    assert audit["kept_keys_sha256"] == _keys_sha([s[0] for s in samples[:6]])
    assert not list(out.rglob("*.partial"))


def test_e_closure_removes_within_distance_4_with_nearest_set(
    tmp_path: pathlib.Path,
) -> None:
    shards, samples = _world()
    h1, h2, h3 = (_dhash(samples[i][1]) for i in (1, 2, 3))
    exclusion: dict[str, tuple[int, ...]] = {n: () for n in replay.E_SETS}
    exclusion[data.IMAGENET_LABEL] = (h1 ^ 0b1111,)
    exclusion[data.FLICKR_LABEL] = (h1 ^ 0b1,)
    exclusion[data.T2_LABEL] = (h2 ^ 0b11111,)
    exclusion[data.COCO_FRESH_LABEL] = (h3,)
    references = replay.References(exclusion, dev=())
    out = tmp_path / "replay"
    audit = _build(out, shards, references, size=5)
    kept = [s.key for s in replay.load_replay(out)]
    assert kept == [_key(i) for i in (0, 2, 4, 5, 6)]
    expected_e = {name: 0 for name in replay.E_SETS}
    expected_e[data.FLICKR_LABEL] = 1
    expected_e[data.COCO_FRESH_LABEL] = 1
    assert audit["removed_e"] == expected_e
    assert audit["samples_scanned"] == 7
    assert audit["removals"] == [
        {
            "key": _key(1),
            "reason": "E",
            "set": data.FLICKR_LABEL,
            "distance": 1,
        },
        {
            "key": _key(3),
            "reason": "E",
            "set": data.COCO_FRESH_LABEL,
            "distance": 0,
        },
    ]


def test_d_closure_runs_after_e_and_before_the_cut(
    tmp_path: pathlib.Path,
) -> None:
    shards, samples = _world()
    h0, h1 = _dhash(samples[0][1]), _dhash(samples[1][1])
    exclusion: dict[str, tuple[int, ...]] = {n: () for n in replay.E_SETS}
    exclusion[data.T3_LABEL] = (h1,)
    references = replay.References(exclusion, dev=(h0 ^ 0b1111, h1))
    out = tmp_path / "replay"
    audit = _build(out, shards, references, size=3)
    assert [s.key for s in replay.load_replay(out)] == [
        _key(i) for i in (2, 3, 4)
    ]
    assert audit["removed_d"] == 1
    assert audit["removed_e"][data.T3_LABEL] == 1
    assert audit["removals"][0] == {
        "key": _key(0),
        "reason": "D",
        "set": replay.D_SET,
        "distance": 4,
    }
    assert audit["removals"][1]["reason"] == "E"


def test_undecodable_image_is_removed_and_never_substituted(
    tmp_path: pathlib.Path,
) -> None:
    samples = [(_key(i), _jpeg(i), f"c{i}") for i in range(4)]
    samples[1] = (_key(1), b"not an image", "c1")
    shards = Shards({"cc3m-train-0000.tar": _shard(samples)})
    out = tmp_path / "replay"
    audit = _build(out, shards, _empty_references(), size=3)
    assert [s.key for s in replay.load_replay(out)] == [
        _key(i) for i in (0, 2, 3)
    ]
    assert audit["decode_failures"] == 1
    assert audit["removals"] == [
        {"key": _key(1), "reason": "decode", "set": None, "distance": None}
    ]


def test_build_replay_hashes_in_a_pool_with_the_same_result(
    tmp_path: pathlib.Path,
) -> None:
    shards, samples = _world()
    references = replay.References(
        {
            **_empty_references().exclusion,
            data.T2_LABEL: (_dhash(samples[0][1]),),
        },
        dev=(),
    )
    serial = _build(tmp_path / "serial", Shards(shards.shards), references, 5)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        pooled = replay.build_replay(
            tmp_path / "pooled",
            references,
            sorted(shards.shards),
            shards.open,
            size=5,
            pin=PIN,
            pool=pool,
        )
    assert pooled == serial
    assert pooled["removed_e"][data.T2_LABEL] == 1


def test_build_replay_raises_when_the_source_runs_out(
    tmp_path: pathlib.Path,
) -> None:
    shards, _ = _world(per_shard=2, n_shards=2)
    out = tmp_path / "replay"
    with pytest.raises(p4.IntegrityError, match="only 4"):
        _build(out, shards, _empty_references(), size=5)
    assert not (out / replay.AUDIT_FILE).exists()


def test_build_replay_resumes_without_rereading_finished_shards(
    tmp_path: pathlib.Path,
) -> None:
    shards, _ = _world()
    whole = _build(
        tmp_path / "whole", Shards(shards.shards), _empty_references(), 10
    )
    out = tmp_path / "replay"
    shards.fail_on = "cc3m-train-0001.tar"
    with pytest.raises(OSError, match="connection lost"):
        _build(out, shards, _empty_references(), size=10)
    assert not (out / replay.AUDIT_FILE).exists()
    shards.fail_on = None
    shards.opened.clear()
    audit = _build(out, shards, _empty_references(), size=10)
    assert shards.opened == ["cc3m-train-0001.tar", "cc3m-train-0002.tar"]
    assert audit == whole
    assert [s.key for s in replay.load_replay(out)] == [
        _key(i) for i in range(10)
    ]


def test_build_replay_is_a_no_op_when_already_complete(
    tmp_path: pathlib.Path,
) -> None:
    shards, _ = _world()
    out = tmp_path / "replay"
    first = _build(out, shards, _empty_references(), size=5)
    shards.opened.clear()
    assert _build(out, shards, _empty_references(), size=5) == first
    assert shards.opened == []


@pytest.mark.parametrize("change", ["references", "size"])
def test_build_replay_refuses_a_finished_store_built_with_other_inputs(
    tmp_path: pathlib.Path, change: str
) -> None:
    shards, _ = _world()
    out = tmp_path / "replay"
    _build(out, shards, _empty_references(), size=5)
    (out / replay.PROGRESS_FILE).unlink()
    references = _empty_references()
    size = 5
    if change == "references":
        references = replay.References(
            {name: () for name in replay.E_SETS}, dev=(1,)
        )
    else:
        size = 6
    with pytest.raises(p4.IntegrityError, match="audit"):
        _build(out, shards, references, size=size)


@pytest.mark.parametrize(
    "change",
    ["pin", "references", "size"],
)
def test_build_replay_refuses_to_resume_against_other_inputs(
    tmp_path: pathlib.Path, change: str
) -> None:
    shards, _ = _world()
    out = tmp_path / "replay"
    shards.fail_on = "cc3m-train-0001.tar"
    with pytest.raises(OSError, match="connection lost"):
        _build(out, shards, _empty_references(), size=10)
    shards.fail_on = None
    references = _empty_references()
    pin, size = PIN, 10
    if change == "pin":
        pin = phase3_registry.RepoPin("test/cc3m", "2" * 40)
    elif change == "references":
        references = replay.References(references.exclusion, dev=(7,))
    else:
        size = 9
    with pytest.raises(p4.IntegrityError, match="other inputs"):
        replay.build_replay(
            out,
            references,
            sorted(shards.shards),
            shards.open,
            size=size,
            pin=pin,
        )


def test_references_fingerprint_ignores_order_but_not_content() -> None:
    a = replay.References({"x": (1, 2), "y": (3,)}, dev=(4, 5))
    b = replay.References({"y": (3,), "x": (2, 1)}, dev=(5, 4))
    c = replay.References({"x": (1, 2), "y": (3,)}, dev=(4, 6))
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


@functools.cache
def _split() -> data.LoadedSplit:
    return data.load_split()


@functools.cache
def _manifest_pins() -> dict[str, str]:
    _, _, manifests = data.reference_sets(
        data.MANIFESTS_DIR, data.DEFAULT_SOURCES
    )
    return manifests


def _write_cache(
    path: pathlib.Path, hashes: dict[str, int], pins: Any = None
) -> None:
    if pins is None:
        pins = _split().pins[path.stem.removeprefix("dhash-")]
    record = {
        "pins": pins,
        "hashes": {k: f"{v:016x}" for k, v in hashes.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def _step_a_caches(cache: pathlib.Path) -> None:
    dev_ids = [item.image_id for item in _split().dev.items]
    _write_cache(cache / "dhash-coco.json", {str(i): i for i in dev_ids})
    _write_cache(cache / "dhash-imagenet.json", {"0": 11})
    _write_cache(cache / "dhash-flickr30k.json", {"111.jpg": 13})
    _write_cache(cache / "dhash-countbench.json", {"5": 14})


def _split_copy(tmp_path: pathlib.Path, **pins: Any) -> pathlib.Path:
    source = pathlib.Path("results") / data.SPLIT_RUN
    target = tmp_path / "split"
    shutil.copytree(source, target)
    path = target / data.SPLIT_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["pins"].update(pins)
    path.write_text(json.dumps(record), encoding="utf-8")
    return target


def _local_split(tmp_path: pathlib.Path) -> pathlib.Path:
    """Copies the split with the manifest pins this checkout reads.

    A checkout with CRLF line endings hashes the committed manifests to
    other values, so the cache tests pin the bytes on disk.
    """
    return _split_copy(tmp_path, manifests=dict(_manifest_pins()))


def test_load_references_refuses_a_cache_with_other_pins(
    tmp_path: pathlib.Path,
) -> None:
    cache = tmp_path / "cache"
    _step_a_caches(cache)
    _write_cache(cache / "dhash-imagenet.json", {"0": 1}, {"repo": "stale"})
    with pytest.raises(p4.IntegrityError, match="other pins"):
        replay.load_references(cache, split_dir=_local_split(tmp_path))


def test_load_references_refuses_a_missing_cache(
    tmp_path: pathlib.Path,
) -> None:
    cache = tmp_path / "cache"
    _step_a_caches(cache)
    (cache / "dhash-flickr30k.json").unlink()
    with pytest.raises(p4.IntegrityError, match="dhash-flickr30k"):
        replay.load_references(cache, split_dir=_local_split(tmp_path))


@pytest.mark.parametrize(
    "pins",
    [{"manifests": {"other": "0" * 64}}, {"dhash_max_distance": 5}],
    ids=["manifests", "distance"],
)
def test_load_references_refuses_a_split_with_other_pins(
    tmp_path: pathlib.Path, pins: dict[str, Any]
) -> None:
    cache = tmp_path / "cache"
    _step_a_caches(cache)
    split_dir = _split_copy(tmp_path, **pins)
    with pytest.raises(p4.IntegrityError, match="records"):
        replay.load_references(cache, split_dir=split_dir)


def test_load_references_reads_the_step_a_caches(
    tmp_path: pathlib.Path,
) -> None:
    dev_ids = [item.image_id for item in _split().dev.items]
    cache = tmp_path / "cache"
    coco = {str(image_id): image_id * 7 for image_id in dev_ids}
    coco["999999999"] = 12345
    _write_cache(cache / "dhash-coco.json", coco)
    _write_cache(cache / "dhash-imagenet.json", {"0": 11, "1": 12})
    _write_cache(cache / "dhash-flickr30k.json", {"111.jpg": 13})
    _write_cache(cache / "dhash-countbench.json", {"5": 14})
    references = replay.load_references(cache, split_dir=_local_split(tmp_path))
    assert list(references.exclusion) == list(replay.E_SETS)
    assert len(references.exclusion[data.COCO_FRESH_LABEL]) == 6_731
    assert len(references.exclusion[data.T3_LABEL]) == 2_600
    assert references.exclusion[data.IMAGENET_LABEL] == (11, 12)
    assert references.exclusion[data.FLICKR_LABEL] == (13,)
    assert references.exclusion[data.T2_LABEL] == (14,)
    assert sorted(references.dev) == sorted(i * 7 for i in dev_ids)


def test_caption_matcher_whole_words_plurals_and_phrases() -> None:
    matches = replay.caption_matcher(["dog", "wine glass", "mouse", "tv"])
    assert matches("A Dog runs")
    assert matches("two dogs.")
    assert matches("wine glasses on a table")
    assert matches("a WINE  GLASS")
    assert matches("three mice")
    assert matches("an old tv, broken")
    assert not matches("hotdog stand")
    assert not matches("dogsled race")
    assert not matches("a glass of wine")
    assert not matches("mousepad")
    assert not matches("tvshow")


def test_filter_captions_removes_samples_naming_a_category() -> None:
    samples = [
        replay.Sample(_key(0), b"", "a person on a bench"),
        replay.Sample(_key(1), b"", "people walking"),
        replay.Sample(_key(2), b"", "a quiet street"),
        replay.Sample(_key(3), b"", "two benches"),
    ]
    kept = list(replay.filter_captions(samples, ["person", "bench"]))
    assert [s.key for s in kept] == [_key(2)]


def test_cc3m_pin_is_the_protocol_source() -> None:
    assert replay.DEFAULT_PIN == phase5_registry.CC3M


@pytest.mark.network
def test_hub_shards_and_first_samples_of_the_pinned_source() -> None:
    shards = replay.hub_shards()
    assert len(shards) == 576
    assert shards[0] == "cc3m-train-0000.tar"
    assert shards[-1] == "cc3m-train-0575.tar"
    with contextlib.closing(replay.hub_opener()(shards[0])) as stream:
        first = list(itertools.islice(replay.read_shard(stream), 3))
    assert [s.key for s in first] == ["000000000", "000000001", "000000003"]
    assert first[0].caption == (
        "a river has burst it 's banks and has spread out onto arable"
        " farmland alongside"
    )
    p4.decode_rgb(first[0].image)
