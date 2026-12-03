"""Tests the Phase 4 run orchestration: fetch, replay, gate G4 and run."""

from collections.abc import Iterable
from collections.abc import Iterator
import concurrent.futures
import dataclasses
import functools
import gc
import hashlib
import io
import itertools
import json
import pathlib
import time
from types import SimpleNamespace
from typing import Any
import urllib.request
import weakref
import zipfile

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clipfam import phase3_pipeline
from clipfam import phase3_registry
from clipfam import phase4_benchmarks as bench
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run as run
from clipfam import realbench
from clipfam.analysis import phase4_decision

_NAMES = tuple(phase3_registry.PHASE3_LINEAGES)
_COCO_CATEGORIES = (
    "boat",
    "book",
    "bottle",
    "broccoli",
    "car",
    "carrot",
    "chair",
    "cow",
    "cup",
    "person",
)
_PIXMO_CATEGORIES = p4.PIXMO_ALLOWLIST[:10]
_SECONDARY_EMPTY = {p4.COCO_PROMINENT: 0, p4.PIXMO_MIXED: 0}


def _noise_png(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, size=(8, 9, 3))
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _dhash(data: bytes) -> int:
    return p4.difference_hash(p4.decode_rgb(data))


def _flip(value: int, bits: int) -> int:
    for bit in range(bits):
        value ^= 1 << (3 * bit + 1)
    return value


@dataclasses.dataclass
class _Source:
    """Candidates, image bytes and pinned-table facts of a tiny fetch."""

    candidates: dict[str, list[bench.Candidate]]
    images: dict[str, bytes]


def _counts() -> Iterator[int]:
    for count in range(1, 11):
        yield from [count] * (30 if count <= 2 else 10)


@functools.cache
def _source() -> _Source:
    images: dict[str, bytes] = {}
    candidates: dict[str, list[bench.Candidate]] = {
        p4.COCO_FRESH: [],
        p4.PIXMO_POINTS: [],
        p4.COCO_PROMINENT: [],
        p4.PIXMO_MIXED: [],
    }
    seed = 0
    for category in _COCO_CATEGORIES:
        for count in _counts():
            seed += 1
            image_id = str(100 + seed)
            images[image_id] = _noise_png(seed)
            item = p4.Phase4Item(p4.COCO_FRESH, image_id, category, count)
            covariates = {
                "item_area": 0.01,
                "n_other": 2,
                "cover": 0.01 * count,
                "has_crowd": False,
            }
            candidates[p4.COCO_FRESH].append(bench.Candidate(item, covariates))
    for category in _PIXMO_CATEGORIES:
        for count in _counts():
            seed += 1
            data = _noise_png(seed)
            sha = hashlib.sha256(data).hexdigest()
            images[sha] = data
            item = p4.Phase4Item(p4.PIXMO_POINTS, sha, category, count)
            candidates[p4.PIXMO_POINTS].append(
                bench.Candidate(item, {"n_labels_other": 1})
            )
    for found in candidates.values():
        found.sort(key=lambda c: (c.item.category, c.item.count, c.item.key))
    return _Source(candidates, images)


_INVENTORY_IMAGES = tuple(_noise_png(90_000 + seed) for seed in range(3))


def _inventory() -> tuple[bench.InventoryEntry, ...]:
    return bench.build_inventory(
        ("countbench", data) for data in _INVENTORY_IMAGES
    )


def _coverage() -> dict[str, frozenset[str] | int]:
    return {"countbench": frozenset(e.sha256 for e in _inventory())}


def _prepared(**changes: Any) -> run.Prepared:
    source = _source()
    coco = [c.item.image_id for c in source.candidates[p4.COCO_FRESH]]
    pixmo = [c.item.image_id for c in source.candidates[p4.PIXMO_POINTS]]
    fields: dict[str, Any] = {
        "candidates": {
            name: tuple(found) for name, found in source.candidates.items()
        },
        "table_drops": {"coco": {"F1": 3, "F2": 1}, "pixmo": {"F2": 2}},
        "flickr": bench.FlickrIds(
            visual_genome=frozenset({7}),
            pixmo_count=frozenset({8}),
            coco=frozenset({9}),
        ),
        "vg_coco_ids": frozenset({5}),
        "coco_flickr_urls": {
            int(
                image_id
            ): f"http://farm.example/{int(image_id) + 10_000}_ab.jpg"
            for image_id in coco
        },
        "coco_members": {
            int(image_id): ("val2017", f"{int(image_id):012d}.jpg")
            for image_id in coco
        },
        "pixmo_aliases": {
            sha: (f"https://img.example/{sha}.png",) for sha in pixmo
        },
        "pixmo_count_sha256": frozenset({"f" * 64}),
    }
    return run.Prepared(**(fields | changes))


def _expected() -> dict[str, Any]:
    source = _source()
    tables = {
        name: bench.pre_eligible(source.candidates[name])
        for name in p4.PRIMARY_SETS
    }
    return {
        "expected_categories": {
            p4.COCO_FRESH: 10,
            p4.PIXMO_POINTS: 10,
            **_SECONDARY_EMPTY,
        },
        "expected_tables": tables,
    }


class _Network:
    """Stub readers that count every request."""

    def __init__(self) -> None:
        self.coco: list[int] = []
        self.pixmo: list[str] = []

    def read_coco(self, image_id: int) -> tuple[bytes, int]:
        self.coco.append(image_id)
        return _source().images[str(image_id)], 1

    def fetch_pixmo_many(
        self, pairs: Iterable[tuple[str, tuple[str, ...]]]
    ) -> Iterator[p4.ImageFetch]:
        for sha, urls in pairs:
            self.pixmo.append(sha)
            data = _source().images[sha]
            attempt = p4.AliasAttempt(
                0, p4.url_sha256(urls[0]), "ok", 200, len(data)
            )
            yield p4.ImageFetch(sha, (attempt,), data)


@pytest.fixture(autouse=True)
def _prominent_check(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def check(candidates: Iterable[bench.Candidate]) -> dict[str, int]:
        calls.append(len(list(candidates)))
        return {}

    monkeypatch.setattr(pipe, "check_prominent_tables", check)
    return calls


def _fetch(directory: pathlib.Path, network: _Network) -> bench.Selection:
    prepared = _prepared()
    store = run.ImageStore(directory / "data")
    obtain = run.obtainer(
        prepared,
        store,
        read_coco=network.read_coco,
        fetch_pixmo_many=network.fetch_pixmo_many,
    )
    return run.fetch(
        prepared,
        inventory=_inventory(),
        coverage=_coverage(),
        obtain=obtain,
        out_dir=directory / "fetch",
        **_expected(),
    )


@pytest.fixture(scope="module")
def fetched(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    directory = tmp_path_factory.mktemp("phase4-run")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipe, "check_prominent_tables", lambda c: {})
        selection = _fetch(directory, _Network())
    assert selection.status == {
        p4.COCO_FRESH: "available",
        p4.PIXMO_POINTS: "available",
        p4.COCO_PROMINENT: "unavailable",
        p4.PIXMO_MIXED: "unavailable",
    }
    return directory


def _copy(source: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    return target


def _replay(fetch_dir: pathlib.Path, **changes: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "coverage": _coverage(),
        "fetch_dir": fetch_dir,
        **_expected(),
    } | changes
    return run.replay_fetch(_prepared(), **arguments)


class TestFetch:
    def test_writes_the_records_of_memo_section_3_2(
        self, fetched: pathlib.Path
    ) -> None:
        names = sorted(path.name for path in (fetched / "fetch").iterdir())

        assert names == sorted(
            [
                run.SELECTION_LOG,
                run.INVENTORY,
                run.AUDIT_SAMPLE,
                *(f"manifest-{name}.json" for name in p4.SET_ORDER),
            ]
        )
        inventory = (fetched / "fetch" / run.INVENTORY).read_text("utf-8")
        assert bench.load_inventory(inventory) == _inventory()
        audit = json.loads(
            (fetched / "fetch" / run.AUDIT_SAMPLE).read_text("utf-8")
        )
        manifest = (fetched / "fetch" / "manifest-pixmo-points.json").read_text(
            "utf-8"
        )
        assert audit == bench.audit_sample(manifest)

    def test_writes_lf_line_ends(self, fetched: pathlib.Path) -> None:
        for path in (fetched / "fetch").iterdir():
            assert b"\r\n" not in path.read_bytes()

    def test_keeps_the_image_bytes_for_the_embedding(
        self, fetched: pathlib.Path
    ) -> None:
        store = run.ImageStore(fetched / "data")
        image = _source().candidates[p4.PIXMO_POINTS][0].item.image_id

        assert store.read(p4.PIXMO_POINTS, image) == _source().images[image]
        assert store.read(p4.COCO_FRESH, "101") == _source().images["101"]

    def test_checks_the_prominent_tables_before_any_image(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        network = _Network()
        seen: list[tuple[int, int]] = []

        def check(candidates: Iterable[bench.Candidate]) -> dict[str, int]:
            requests = len(network.coco) + len(network.pixmo)
            seen.append((len(list(candidates)), requests))
            return {}

        def stop(image_id: int) -> tuple[bytes, int]:
            network.coco.append(image_id)
            raise p4.IntegrityError("first image")

        network.read_coco = stop  # type: ignore[method-assign]
        monkeypatch.setattr(pipe, "check_prominent_tables", check)
        with pytest.raises(p4.IntegrityError, match="first image"):
            _fetch(tmp_path, network)

        assert seen == [(0, 0)]
        assert len(network.coco) >= 1

    def test_a_failed_prominent_check_stops_before_any_obtain(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.undo()
        network = _Network()

        with pytest.raises(p4.IntegrityError, match="coco-prominent"):
            _fetch(tmp_path, network)

        assert network.coco == []
        assert network.pixmo == []
        assert not (tmp_path / "fetch").exists()

    def test_a_coverage_mismatch_stops_before_any_obtain(
        self, tmp_path: pathlib.Path
    ) -> None:
        network = _Network()
        prepared = _prepared()
        obtain = run.obtainer(
            prepared,
            run.ImageStore(tmp_path / "data"),
            read_coco=network.read_coco,
            fetch_pixmo_many=network.fetch_pixmo_many,
        )

        with pytest.raises(p4.IntegrityError, match="coverage"):
            run.fetch(
                prepared,
                inventory=_inventory(),
                coverage={"countbench": 4},
                obtain=obtain,
                out_dir=tmp_path / "fetch",
                **_expected(),
            )

        assert network.coco == []
        assert network.pixmo == []
        assert not (tmp_path / "fetch").exists()


class TestReplay:
    def test_reproduces_the_manifests_and_records_gate_g4(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")

        record = _replay(fetch_dir)

        written = json.loads((fetch_dir / run.FRESHNESS).read_text("utf-8"))
        assert written == record
        assert record["statement"] == "no detected overlap under F1 to F6"
        assert record["coverage"] == "passed"
        log = (fetch_dir / run.SELECTION_LOG).read_text("utf-8")
        walk = bench.drop_counts(log)
        assert record["drops"] == {"F1": 3, "F2": 3, **walk}
        assert record["table_drops"] == {
            "coco": {"F1": 3, "F2": 1},
            "pixmo": {"F2": 2},
        }
        manifests = pipe.load_manifests(fetch_dir)
        assert record["manifests"] == {
            name: manifest.sha256 for name, manifest in manifests.items()
        }
        assert record["images"] == {"checked": 2800, "inventory": 3}

    def test_replay_needs_no_image_bytes(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")

        assert not (tmp_path / "data").exists()
        assert _replay(fetch_dir)["coverage"] == "passed"

    def test_an_edited_log_stops_without_a_freshness_record(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")
        log = fetch_dir / run.SELECTION_LOG
        lines = log.read_text("utf-8").splitlines(keepends=True)
        log.write_bytes("".join(lines[:-1]).encode("utf-8"))

        with pytest.raises(p4.IntegrityError, match="replay"):
            _replay(fetch_dir)

        assert not (fetch_dir / run.FRESHNESS).exists()

    def test_a_manifest_that_differs_by_one_byte_fails_gate_g1(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")
        path = fetch_dir / "manifest-coco-fresh.json"
        path.write_bytes(path.read_bytes() + b"\n")

        with pytest.raises(p4.IntegrityError, match="Gate G1"):
            _replay(fetch_dir)

        assert not (fetch_dir / run.FRESHNESS).exists()

    def test_a_missing_manifest_fails_gate_g1(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")
        (fetch_dir / "manifest-pixmo-mixed.json").unlink()

        with pytest.raises(p4.IntegrityError, match="Gate G1"):
            _replay(fetch_dir)

        assert not (fetch_dir / run.FRESHNESS).exists()

    def test_a_coverage_mismatch_stops_the_replay(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")

        with pytest.raises(p4.IntegrityError, match="coverage"):
            _replay(fetch_dir, coverage={"countbench": 2})

        assert not (fetch_dir / run.FRESHNESS).exists()

    def test_a_failed_prominent_check_stops_the_replay(
        self,
        fetched: pathlib.Path,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")
        monkeypatch.undo()

        with pytest.raises(p4.IntegrityError, match="coco-prominent"):
            _replay(fetch_dir)

        assert not (fetch_dir / run.FRESHNESS).exists()


def _manifest(
    set_name: str, images: list[tuple[str, bytes | str, int]]
) -> pipe.Manifest:
    items = []
    for image_id, data, dhash in images:
        sha = (
            data if isinstance(data, str) else hashlib.sha256(data).hexdigest()
        )
        items.append(
            {
                "image_id": int(image_id)
                if set_name in p4.COCO_SETS
                else image_id,
                "sha256": sha,
                "size": 10,
                "dhash": f"{dhash:016x}",
            }
        )
    return pipe.Manifest(set_name, "available", {}, tuple(items), "0" * 64)


def _g4_manifests(**extra: list[tuple[str, bytes | str, int]]) -> dict:
    coco = [
        (str(100 + i), _noise_png(i), _dhash(_noise_png(i))) for i in range(4)
    ]
    pixmo = []
    for seed in range(50, 54):
        data = _noise_png(seed)
        pixmo.append((hashlib.sha256(data).hexdigest(), data, _dhash(data)))
    sets = {
        p4.COCO_FRESH: coco,
        p4.PIXMO_POINTS: pixmo,
        p4.COCO_PROMINENT: coco[:2],
        p4.PIXMO_MIXED: pixmo[:2],
    }
    for key, images in extra.items():
        sets[key.replace("_", "-")] += images
    return {name: _manifest(name, images) for name, images in sets.items()}


def _aliases(manifests: dict) -> dict[str, tuple[str, ...]]:
    return {
        item["image_id"]: (f"https://img.example/{item['image_id']}.png",)
        for manifest in manifests.values()
        if manifest.set_name in p4.PIXMO_SETS
        for item in manifest.items
    }


def _g4_prepared(manifests: dict, **changes: Any) -> run.Prepared:
    coco = {
        int(item["image_id"])
        for manifest in manifests.values()
        if manifest.set_name in p4.COCO_SETS
        for item in manifest.items
    }
    fields = {
        "coco_flickr_urls": {
            image: f"http://farm.example/{image + 10_000}_ab.jpg"
            for image in coco
        },
        "pixmo_aliases": _aliases(manifests),
    } | changes
    return _prepared(**fields)


def _g4(manifests: dict, **changes: Any) -> dict:
    return run.check_g4(
        manifests,
        _g4_prepared(manifests, **changes),
        inventory=_inventory(),
        coverage=_coverage(),
        log="",
    )


class TestGateG4:
    def test_passes_without_overlap(self) -> None:
        record = _g4(_g4_manifests())

        assert record["statement"] == "no detected overlap under F1 to F6"
        assert record["images"] == {"checked": 8, "inventory": 3}

    def test_a_byte_duplicate_across_manifests_fails(self) -> None:
        data = _noise_png(2)
        copy = [(hashlib.sha256(data).hexdigest(), data, _dhash(data))]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*byte-identical"):
            _g4(_g4_manifests(pixmo_mixed=copy))

    def test_a_near_duplicate_within_distance_4_fails(self) -> None:
        near = _flip(_dhash(_noise_png(1)), 4)
        image = [("a" * 64, "b" * 64, near)]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*distance"):
            _g4(_g4_manifests(pixmo_points=image))

    def test_a_near_duplicate_inside_one_source_fails(self) -> None:
        near = _flip(_dhash(_noise_png(1)), 1)
        image = [("999", "c" * 64, near)]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*distance"):
            _g4(_g4_manifests(coco_prominent=image))

    def test_distance_5_passes(self) -> None:
        far = _flip(_dhash(_noise_png(1)), 5)
        image = [("a" * 64, "b" * 64, far)]

        assert _g4(_g4_manifests(pixmo_points=image))["images"]["checked"] == 9

    def test_the_same_image_in_two_sets_is_not_an_overlap(self) -> None:
        manifests = _g4_manifests()

        assert manifests[p4.COCO_PROMINENT].items[0]["image_id"] == 100
        assert _g4(manifests)["images"]["checked"] == 8

    def test_a_coco_image_with_a_visual_genome_id_fails_f1(self) -> None:
        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F1"):
            _g4(_g4_manifests(), vg_coco_ids=frozenset({101}))

    def test_a_coco_image_with_a_banned_flickr_id_fails_f2(self) -> None:
        manifests = _g4_manifests()
        urls = dict(_g4_prepared(manifests).coco_flickr_urls)
        urls[100] = "http://farm.example/8_ab.jpg"

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F2"):
            _g4(manifests, coco_flickr_urls=urls)

    def test_a_pixmo_alias_with_a_coco_flickr_id_fails_f2(self) -> None:
        manifests = _g4_manifests()
        aliases = _aliases(manifests)
        first = manifests[p4.PIXMO_POINTS].items[0]["image_id"]
        aliases[first] = (
            "https://x.example/a.png",
            "http://f.example/9_cd.jpg",
        )

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F2"):
            _g4(manifests, pixmo_aliases=aliases)

    def test_a_manifest_image_outside_the_tables_fails(self) -> None:
        manifests = _g4_manifests()

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*tables"):
            _g4(manifests, coco_flickr_urls={})

    def test_an_inventory_byte_hash_fails_f3(self) -> None:
        data = _INVENTORY_IMAGES[0]
        image = [("777", data, _flip(_dhash(data), 20))]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F3"):
            _g4(_g4_manifests(coco_fresh=image))

    def test_a_pixmo_count_byte_hash_fails_f3(self) -> None:
        image = [("e" * 64, "f" * 64, 12345)]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F3"):
            _g4(_g4_manifests(pixmo_mixed=image))

    def test_a_near_duplicate_of_the_inventory_fails_f4(self) -> None:
        near = _flip(_dhash(_INVENTORY_IMAGES[1]), 3)
        image = [("d" * 64, "d" * 64, near)]

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F4"):
            _g4(_g4_manifests(pixmo_points=image))


class TestObtainer:
    def _obtain(self, root: pathlib.Path, network: _Network) -> Any:
        return run.obtainer(
            _prepared(),
            run.ImageStore(root),
            read_coco=network.read_coco,
            fetch_pixmo_many=network.fetch_pixmo_many,
        )

    def test_returns_the_facts_of_the_bytes(
        self, tmp_path: pathlib.Path
    ) -> None:
        item = _source().candidates[p4.COCO_FRESH][0].item

        obtained = self._obtain(tmp_path, _Network())(item)

        assert obtained.outcome == "ok"
        assert obtained.range_attempts == 1
        assert obtained.facts == bench.inspect_image(
            _source().images[item.image_id]
        )

    def test_a_resumed_fetch_never_repeats_a_recorded_attempt(
        self, tmp_path: pathlib.Path
    ) -> None:
        items = [_source().candidates[name][0].item for name in p4.PRIMARY_SETS]
        first = _Network()
        before = [self._obtain(tmp_path, first)(item) for item in items]
        again = _Network()

        after = [self._obtain(tmp_path, again)(item) for item in items]

        assert after == before
        assert again.coco == []
        assert again.pixmo == []

    def test_an_unfetchable_pixmo_image_keeps_its_attempts(
        self, tmp_path: pathlib.Path
    ) -> None:
        item = _source().candidates[p4.PIXMO_POINTS][0].item
        attempt = p4.AliasAttempt(0, "a" * 64, "timeout", None, 0)

        def fail(pairs: Iterable[tuple[str, tuple[str, ...]]]) -> Iterator:
            for sha, _ in pairs:
                yield p4.ImageFetch(sha, (attempt,), None)

        for _ in range(2):
            obtain = run.obtainer(
                _prepared(),
                run.ImageStore(tmp_path),
                read_coco=_Network().read_coco,
                fetch_pixmo_many=fail,
            )
            obtained = obtain(item)
            assert obtained.outcome == "timeout"
            assert obtained.attempts == (attempt,)
            fail = _never

    def test_fetches_ahead_in_walk_order_and_skips_jumped_images(
        self, tmp_path: pathlib.Path
    ) -> None:
        network = _Network()
        requested: list[str] = []

        def fetch_in_threes(
            pairs: Iterable[tuple[str, tuple[str, ...]]],
        ) -> Iterator[p4.ImageFetch]:
            pairs = iter(pairs)
            while batch := list(itertools.islice(pairs, 3)):
                requested.extend(sha for sha, _ in batch)
                yield from network.fetch_pixmo_many(batch)

        obtain = run.obtainer(
            _prepared(),
            run.ImageStore(tmp_path),
            read_coco=network.read_coco,
            fetch_pixmo_many=fetch_in_threes,
        )
        order = run.walk_order(_prepared().candidates)["pixmo"]
        by_id = {
            c.item.image_id: c.item
            for c in _source().candidates[p4.PIXMO_POINTS]
        }

        obtain(by_id[order[0]])
        obtain(by_id[order[-1]])
        obtain(by_id[order[1]])

        assert len(order) > 4
        assert requested == [*order[:3], order[-1]]
        assert network.pixmo == requested

    def test_a_coco_read_failure_stops_when_the_walk_reaches_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        items = [c.item for c in _source().candidates[p4.COCO_FRESH]]
        order = run.walk_order(_prepared().candidates)["coco"]
        broken = order[1]

        def read(image_id: int) -> tuple[bytes, int]:
            if str(image_id) == broken:
                raise p4.IntegrityError(f"member {image_id} unreadable")
            return _source().images[str(image_id)], 1

        obtain = run.obtainer(
            _prepared(),
            run.ImageStore(tmp_path),
            read_coco=read,
            fetch_pixmo_many=_Network().fetch_pixmo_many,
        )
        by_id = {item.image_id: item for item in items}

        assert obtain(by_id[order[0]]).outcome == "ok"
        with pytest.raises(p4.IntegrityError, match="unreadable"):
            obtain(by_id[broken])


def _never(pairs: Iterable[tuple[str, tuple[str, ...]]]) -> Iterator:
    for _ in pairs:
        raise AssertionError("a recorded image must not be fetched again")
    yield from ()


class TestWalkOrder:
    def test_follows_the_walk_of_memo_section_3_2(self) -> None:
        order = run.walk_order(_prepared().candidates)
        fresh = [c.item for c in _source().candidates[p4.COCO_FRESH]]
        expected = [
            item.image_id
            for category in sorted(_COCO_CATEGORIES)
            for count in range(10, 0, -1)
            for item in sorted(
                (
                    i
                    for i in fresh
                    if (i.category, i.count) == (category, count)
                ),
                key=lambda i: i.key,
            )
        ]

        assert order["coco"] == tuple(expected)
        assert len(order["pixmo"]) == 1400


class _Recorder:
    """Records the pin and preprocessing given to embed_set and measure."""

    def __init__(self) -> None:
        self.embedded: list[tuple[str, str, str, pathlib.Path]] = []
        self.measured: list[tuple[str, str, tuple[str, ...]]] = []

    def embed_set(
        self, encoder: Any, manifest: pipe.Manifest, **kw: Any
    ) -> str:
        self.embedded.append(
            (
                manifest.set_name,
                kw["checkpoint_pin"],
                kw["preprocess"],
                kw["cache_path"],
            )
        )
        assert kw["read_image"]("7") == f"{manifest.set_name}/7".encode()
        return f"images of {manifest.set_name}"

    def measure(self, encoder: Any, **kw: Any) -> dict[str, Any]:
        self.measured.append(
            (kw["checkpoint_pin"], kw["preprocess"], tuple(kw["images"]))
        )
        return {"checkpoint": kw["checkpoint"]}


def _status_manifests() -> dict[str, pipe.Manifest]:
    return {
        name: pipe.Manifest(
            name,
            "available" if name != p4.PIXMO_MIXED else "unavailable",
            {},
            (),
            "0" * 64,
        )
        for name in p4.SET_ORDER
    }


class TestRunCheckpoint:
    def test_passes_the_same_pin_and_preprocess_to_both_calls(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = _Recorder()
        monkeypatch.setattr(pipe, "embed_set", recorder.embed_set)
        monkeypatch.setattr(pipe, "measure_checkpoint", recorder.measure)

        result = run.run_checkpoint(
            object(),
            checkpoint="b32-openai",
            references={},
            manifests=_status_manifests(),
            committed={},
            read_image=lambda name, image: f"{name}/{image}".encode(),
            cache_dir=tmp_path / "cache",
            checkpoint_pin="pin-1",
            preprocess="pre-1",
        )

        assert result == {"checkpoint": "b32-openai"}
        assert [entry[:3] for entry in recorder.embedded] == [
            (p4.COCO_FRESH, "pin-1", "pre-1"),
            (p4.PIXMO_POINTS, "pin-1", "pre-1"),
            (p4.COCO_PROMINENT, "pin-1", "pre-1"),
        ]
        assert recorder.measured == [
            (
                "pin-1",
                "pre-1",
                (p4.COCO_FRESH, p4.PIXMO_POINTS, p4.COCO_PROMINENT),
            )
        ]
        caches = {entry[3] for entry in recorder.embedded}
        assert len(caches) == 3
        assert all(path.parent == tmp_path / "cache" for path in caches)


def _freshness(fetch_dir: pathlib.Path, loaded: dict, **changes: Any) -> None:
    record = {
        "statement": run.NO_DETECTED_OVERLAP,
        "coverage": "passed",
        "drops": {f"F{rule}": rule for rule in range(1, 7)},
        "manifests": {name: m.sha256 for name, m in loaded.items()},
    } | changes
    fetch_dir.mkdir(parents=True, exist_ok=True)
    (fetch_dir / run.FRESHNESS).write_text(json.dumps(record), "utf-8")


class TestCheckFreshness:
    def test_accepts_the_record_of_the_loaded_manifests(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifests = _status_manifests()
        _freshness(tmp_path, manifests)

        run.check_freshness(tmp_path, manifests)

    def test_a_missing_record_fails_gate_g4(
        self, tmp_path: pathlib.Path
    ) -> None:
        with pytest.raises(p4.IntegrityError, match="Gate G4"):
            run.check_freshness(tmp_path, _status_manifests())

    def test_a_record_of_other_manifests_fails_gate_g4(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifests = _status_manifests()
        _freshness(tmp_path, manifests)
        manifests[p4.COCO_FRESH] = dataclasses.replace(
            manifests[p4.COCO_FRESH], sha256="1" * 64
        )

        with pytest.raises(p4.IntegrityError, match="Gate G4"):
            run.check_freshness(tmp_path, manifests)

    def test_a_record_without_the_statement_fails_gate_g4(
        self, tmp_path: pathlib.Path
    ) -> None:
        manifests = _status_manifests()
        _freshness(tmp_path, manifests, statement="overlap")

        with pytest.raises(p4.IntegrityError, match="Gate G4"):
            run.check_freshness(tmp_path, manifests)


_DIM = 9 * 8 * 3
_WORDS = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


class _StubEncoder:
    """Text rows carry log2 N on one axis; images embed their pixels."""

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).normal(size=_DIM)
            for word in text.split():
                if word in _WORDS:
                    vector[0] += 2.0 * np.log2(_WORDS[word])
            rows.append(vector)
        return np.asarray(rows, dtype=np.float32)

    def embed_images(self, images: Iterable[Image.Image]) -> np.ndarray:
        rows = [
            (np.asarray(image, dtype=np.float64).reshape(-1) - 128) / 40
            for image in images
        ]
        return np.asarray(rows, dtype=np.float32)

    def logit_scale(self) -> float:
        return 100.0


@dataclasses.dataclass
class _Measured:
    fetch_dir: pathlib.Path
    manifests: dict[str, pipe.Manifest]
    metrics: dict[str, Any]


@pytest.fixture(scope="module")
def measured(
    fetched: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> _Measured:
    root = tmp_path_factory.mktemp("measured")
    fetch_dir = _copy(fetched / "fetch", root / "fetch")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipe, "check_prominent_tables", lambda c: {})
        _replay(fetch_dir)
    manifests = pipe.load_manifests(fetch_dir)
    run.check_freshness(fetch_dir, manifests)
    encoder = _StubEncoder()
    side = pipe.text_side(encoder.embed_texts(pipe.caption_texts()))
    committed = {key: float(value) for key, value in side.scalars.items()}
    references = {
        name: pipe.Reference("reconstructed", None, committed, side.directions)
        for name in _NAMES
    }
    store = run.ImageStore(fetched / "data")
    metrics = run.run_checkpoint(
        encoder,
        checkpoint="b32-openai",
        references=references,
        manifests=manifests,
        committed=committed,
        read_image=store.read,
        cache_dir=root / "cache" / "b32-openai",
        checkpoint_pin="b32-openai@pin",
        preprocess="stub",
        replicates=25,
        null_samples=10,
    )
    return _Measured(fetch_dir, manifests, metrics)


def _decision_inputs(measured: _Measured, run_dir: pathlib.Path, names) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = phase4_decision.preregistered_settings()
    for name in names:
        record = measured.metrics | {"checkpoint": name, "settings": settings}
        (run_dir / f"{name}.json").write_text(
            pipe.metrics_json(record), "utf-8"
        )


class TestEndToEnd:
    def test_one_stubbed_checkpoint_runs_from_replay_to_json(
        self, measured: _Measured
    ) -> None:
        metrics = measured.metrics

        assert metrics["checkpoint"] == "b32-openai"
        assert metrics["reference"]["route"] == "reconstructed"
        for name in p4.PRIMARY_SETS:
            record = metrics["sets"][name]
            assert record["manifest_sha256"] == measured.manifests[name].sha256
            assert record["items"]["categories"] == 10
        assert metrics["sets"][p4.PIXMO_MIXED] == {"status": "unavailable"}
        assert json.loads(pipe.metrics_json(metrics)) == json.loads(
            pipe.metrics_json(metrics)
        )


class TestUpdateDecision:
    def test_all_18_checkpoints_write_the_decision(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)

        decided = run.update_decision(tmp_path, measured.manifests)

        assert decided is not None
        written = json.loads((tmp_path / run.DECISION).read_text("utf-8"))
        assert written == json.loads(json.dumps(decided.to_dict()))

    def test_17_checkpoints_write_no_decision_and_remove_a_stale_one(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES[:-1])
        (tmp_path / run.DECISION).write_text("{}", "utf-8")

        assert run.update_decision(tmp_path, measured.manifests) is None

        assert not (tmp_path / run.DECISION).exists()

    def test_a_record_of_other_manifests_fails_without_a_decision(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        manifests = dict(measured.manifests)
        manifests[p4.COCO_FRESH] = dataclasses.replace(
            manifests[p4.COCO_FRESH], sha256="1" * 64
        )

        with pytest.raises(p4.IntegrityError, match="manifest"):
            run.update_decision(tmp_path, manifests)

        assert not (tmp_path / run.DECISION).exists()

    def test_a_record_of_another_seed_fails_without_a_decision(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        path = tmp_path / f"{_NAMES[3]}.json"
        record = json.loads(path.read_text("utf-8")) | {"seed": 1}
        path.write_text(pipe.metrics_json(record), "utf-8")

        with pytest.raises(p4.IntegrityError, match="seed"):
            run.update_decision(tmp_path, measured.manifests)

        assert not (tmp_path / run.DECISION).exists()

    def test_other_settings_are_refused_by_the_decision(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        for name in _NAMES:
            path = tmp_path / f"{name}.json"
            record = json.loads(path.read_text("utf-8"))
            record["settings"]["bootstrap"] = 25
            path.write_text(pipe.metrics_json(record), "utf-8")

        with pytest.raises(ValueError, match="requires settings"):
            run.update_decision(tmp_path, measured.manifests)

        assert not (tmp_path / run.DECISION).exists()


def _reference(name: str, route: str = "verified") -> pipe.Reference:
    unit = np.zeros(4)
    unit[0] = 1.0
    return pipe.Reference(
        route,
        pipe.CACHE_SHA256[name] if route == "verified" else None,
        dict.fromkeys(pipe.SCALARS, 0.5),
        dict.fromkeys(pipe.DIRECTIONS, unit),
    )


class TestExportReferences:
    def _results(self, root: pathlib.Path) -> pathlib.Path:
        folder = root / "results" / "phase3"
        folder.mkdir(parents=True)
        for name in _NAMES:
            (folder / f"{name}.json").write_text(
                json.dumps({"checkpoint": name}), "utf-8"
            )
        return root / "results"

    def test_exports_all_18_with_their_caches_and_a_lazy_encoder(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        results = self._results(tmp_path)
        calls: list[tuple[str, pathlib.Path | None]] = []
        loaded: list[str] = []

        def export(name, phase3_result, *, cache_path, embed_captions):
            assert phase3_result == {"checkpoint": name}
            calls.append((name, cache_path))
            if name == "b16-openai":
                embed_captions(("a",))
                return _reference(name, "reconstructed")
            return _reference(name)

        def embedder(name: str):
            loaded.append(name)
            return lambda texts: np.zeros((len(texts), 4))

        monkeypatch.setattr(pipe, "export_reference", export)

        references = run.export_references(
            results_dir=results,
            cache_dir=tmp_path / "cache",
            out_dir=results / "phase4-reference",
            embedder=embedder,
        )

        assert [name for name, _ in calls] == list(_NAMES)
        assert calls[0][1] == tmp_path / "cache" / _NAMES[0] / pipe.CACHE_FILE
        assert loaded == ["b16-openai"]
        assert set(references) == set(_NAMES)
        assert pipe.load_references(results / "phase4-reference").keys() == set(
            _NAMES
        )

    def test_a_failed_checkpoint_writes_nothing(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        results = self._results(tmp_path)

        def export(name, phase3_result, *, cache_path, embed_captions):
            if name == _NAMES[-1]:
                raise p4.IntegrityError(f"{name}: no route")
            return _reference(name)

        monkeypatch.setattr(pipe, "export_reference", export)

        with pytest.raises(p4.IntegrityError, match="no route"):
            run.export_references(
                results_dir=results,
                cache_dir=tmp_path / "cache",
                out_dir=results / "phase4-reference",
                embedder=lambda name: None,
            )

        assert not (results / "phase4-reference").exists()


class _Blob:
    """A fetch result whose lifetime a test can observe."""

    def __init__(self, key: str) -> None:
        self.key = key


class _BlobStore:
    """Keeps a copy of every saved result and counts every load."""

    def __init__(self, keys: Iterable[str] = ()) -> None:
        self.saved = {key: _Blob(key) for key in keys}
        self.loads: list[str] = []

    def has(self, key: str) -> bool:
        return key in self.saved

    def load(self, key: str) -> _Blob | None:
        self.loads.append(key)
        return self.saved.get(key)

    def save(self, key: str, value: _Blob) -> None:
        self.saved[key] = _Blob(value.key)


class _Streams:
    """A fetch_many that answers by a rule and refuses to spin."""

    def __init__(self, answer: Any, limit: int = 20) -> None:
        self.answer = answer
        self.limit = limit
        self.opened = 0
        self.requested: list[str] = []
        self.made: list[weakref.ref[_Blob]] = []

    def blob(self, key: str) -> _Blob:
        found = _Blob(key)
        self.made.append(weakref.ref(found))
        return found

    def __call__(self, keys: Iterator[str]) -> Iterator[tuple[str, Any]]:
        self.opened += 1
        if self.opened > self.limit:
            raise AssertionError("the read-ahead keeps opening streams")
        return self.answer(self, keys)


def _read_ahead(order: str, streams: _Streams, store: _BlobStore) -> Any:
    return run._ReadAhead(
        tuple(order), streams, store.has, store.load, store.save
    )


class TestReadAhead:
    def test_keeps_no_result_it_saved(self) -> None:
        def reverse(streams: _Streams, keys: Iterator[str]) -> Iterator:
            found = list(keys)
            streams.requested.extend(found)
            for key in reversed(found):
                yield key, streams.blob(key)

        streams = _Streams(reverse)
        store = _BlobStore()
        ahead = _read_ahead("abcde", streams, store)

        assert ahead.get("a").key == "a"
        gc.collect()

        assert [ref() for ref in streams.made] == [None] * 5
        assert sorted(store.saved) == list("abcde")
        assert ahead.get("d").key == "d"
        assert streams.requested == list("abcde")

    def test_tests_presence_without_reading_stored_bytes(self) -> None:
        def eager(streams: _Streams, keys: Iterator[str]) -> Iterator:
            streams.requested.extend(keys)
            for key in streams.requested:
                yield key, streams.blob(key)

        streams = _Streams(eager)
        store = _BlobStore("bcde")
        ahead = _read_ahead("abcdef", streams, store)

        assert ahead.get("a").key == "a"

        assert store.loads == ["a"]
        assert streams.requested == ["a", "f"]

    def test_a_failed_key_is_fetched_again_on_retry(self) -> None:
        failed: set[str] = set()

        def flaky(streams: _Streams, keys: Iterator[str]) -> Iterator:
            for key in keys:
                streams.requested.append(key)
                if key in "bc" and key not in failed:
                    failed.add(key)
                    yield key, p4.IntegrityError(f"{key} unreadable")
                else:
                    yield key, streams.blob(key)

        streams = _Streams(flaky)
        ahead = _read_ahead("abcd", streams, _BlobStore())

        assert ahead.get("a").key == "a"
        with pytest.raises(p4.IntegrityError, match="b unreadable"):
            ahead.get("b")
        assert ahead.get("b").key == "b"
        with pytest.raises(p4.IntegrityError, match="c unreadable"):
            ahead.get("c")
        assert ahead.get("c").key == "c"
        assert ahead.get("d").key == "d"

        assert streams.requested.count("b") == 2
        assert streams.requested.count("c") == 2
        assert streams.requested.count("d") == 1

    def test_a_key_the_fetch_never_answers_raises(self) -> None:
        def drop(streams: _Streams, keys: Iterator[str]) -> Iterator:
            for key in keys:
                if key != "b":
                    yield key, streams.blob(key)

        ahead = _read_ahead("abc", _Streams(drop), _BlobStore())

        with pytest.raises(p4.IntegrityError, match="no result for b"):
            ahead.get("b")

    def test_close_ends_the_stream(self) -> None:
        closed: list[str] = []

        def tracked(streams: _Streams, keys: Iterator[str]) -> Iterator:
            try:
                for key in keys:
                    yield key, streams.blob(key)
            finally:
                closed.append("closed")

        ahead = _read_ahead("abc", _Streams(tracked), _BlobStore())
        ahead.get("a")

        ahead.close()

        assert closed == ["closed"]


class TestObtainerClose:
    def test_close_ends_both_read_aheads(self, tmp_path: pathlib.Path) -> None:
        network = _Network()
        closed: list[str] = []

        def tracked(pairs: Iterable[tuple[str, tuple[str, ...]]]) -> Iterator:
            try:
                yield from network.fetch_pixmo_many(pairs)
            finally:
                closed.append("pixmo")

        obtain = run.obtainer(
            _prepared(),
            run.ImageStore(tmp_path),
            read_coco=network.read_coco,
            fetch_pixmo_many=tracked,
        )
        obtain(_source().candidates[p4.PIXMO_POINTS][0].item)
        obtain(_source().candidates[p4.COCO_FRESH][0].item)

        obtain.close()

        assert closed == ["pixmo"]

    def test_fetch_closes_the_obtainer_when_the_walk_raises(
        self, tmp_path: pathlib.Path
    ) -> None:
        events: list[str] = []

        class Stop:
            def __call__(self, item: p4.Phase4Item) -> bench.Obtained:
                events.append("obtain")
                raise p4.IntegrityError("stopped")

            def close(self) -> None:
                events.append("close")

        with pytest.raises(p4.IntegrityError, match="stopped"):
            run.fetch(
                _prepared(),
                inventory=_inventory(),
                coverage=_coverage(),
                obtain=Stop(),  # type: ignore[arg-type]
                out_dir=tmp_path / "fetch",
                **_expected(),
            )

        assert events == ["obtain", "close"]


class _InterruptedError(Exception):
    """Stands for a fetch killed in the middle of the walk."""


class TestResume:
    def test_an_interrupted_fetch_resumes_without_repeating_an_attempt(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        first = _Network()

        def killed(image_id: int) -> tuple[bytes, int]:
            if len(first.coco) == 60:
                raise _InterruptedError
            return first.read_coco(image_id)

        prepared = _prepared()
        obtain = run.obtainer(
            prepared,
            run.ImageStore(tmp_path / "data"),
            read_coco=killed,
            fetch_pixmo_many=first.fetch_pixmo_many,
        )
        with pytest.raises(_InterruptedError):
            run.fetch(
                prepared,
                inventory=_inventory(),
                coverage=_coverage(),
                obtain=obtain,
                out_dir=tmp_path / "fetch",
                **_expected(),
            )
        assert not (tmp_path / "fetch").exists()
        recorded = {p.stem for p in (tmp_path / "data/coco").glob("*.json")}
        again = _Network()

        _fetch(tmp_path, again)

        assert first.pixmo == []
        assert 40 <= len(recorded) <= 60
        assert again.coco
        assert recorded.isdisjoint(str(image) for image in again.coco)
        for path in (fetched / "fetch").iterdir():
            assert (tmp_path / "fetch" / path.name).read_bytes() == (
                path.read_bytes()
            )


class TestImageStore:
    def test_a_write_stopped_before_its_rename_leaves_no_record(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = run.ImageStore(tmp_path)

        def refuse(self: pathlib.Path, target: Any) -> pathlib.Path:
            raise OSError("disk full")

        monkeypatch.setattr(pathlib.Path, "replace", refuse)

        with pytest.raises(OSError, match="disk full"):
            store.save_coco("5", (b"jpeg", 1))
        fetch = p4.ImageFetch("a" * 64, (), b"png")
        with pytest.raises(OSError, match="disk full"):
            store.save_pixmo("a" * 64, fetch)

        assert not (tmp_path / "coco" / "5").exists()
        assert store.load_coco("5") is None
        assert store.load_pixmo("a" * 64) is None

    def test_recorded_tests_the_record(self, tmp_path: pathlib.Path) -> None:
        store = run.ImageStore(tmp_path)
        store.save_coco("5", (b"jpeg", 1))

        assert store.recorded("coco", "5")
        assert not store.recorded("coco", "6")
        assert not store.recorded("pixmo", "5")


class _Response:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.data


def _pin(name: str, data: bytes) -> p4.ReferenceFile:
    return p4.ReferenceFile(
        name,
        len(data),
        hashlib.sha256(data).hexdigest(),
        f"https://pins.example/{name}",
    )


class TestFetchReference:
    def test_a_download_that_fails_its_pin_keeps_no_file(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            urllib.request, "urlopen", lambda url, timeout: _Response(b"abx")
        )

        with pytest.raises(p4.IntegrityError, match="pin"):
            run._fetch_reference(_pin("t.zip", b"abc"), tmp_path)

        assert sorted(tmp_path.iterdir()) == []

    def test_a_matching_download_is_kept_and_read_from_disk_later(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        urls: list[str] = []
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda url, timeout: urls.append(url) or _Response(b"abc"),
        )
        pin = _pin("t.zip", b"abc")

        assert run._fetch_reference(pin, tmp_path) == b"abc"
        assert run._fetch_reference(pin, tmp_path) == b"abc"

        assert urls == [pin.url]
        assert sorted(path.name for path in tmp_path.iterdir()) == ["t.zip"]


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


class TestLoadPinnedTables:
    def _hub(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hub = tmp_path / "hub"
        hub.mkdir()
        annotations = hub / "annotations.zip"
        annotations.write_bytes(
            _zip(
                {
                    f"annotations/instances_{split}.json": json.dumps(
                        {"split": split}
                    ).encode()
                    for split in run.COCO_INSTANCES
                }
            )
        )
        files = {}
        for index, pin in enumerate(
            (p4.PIXMO_COUNT_TRAIN, *p4.PIXMO_POINTS_FILES)
        ):
            path = hub / f"table-{index}.parquet"
            pq.write_table(
                pa.table(
                    {
                        "image_url": [f"https://img.example/{index}.png"],
                        "image_sha256": [f"{index}" * 64],
                        "label": ["cup"],
                        "points": [[1.0, 2.0]],
                        "collection_method": ["pointing"],
                        "extra": [index],
                    }
                ),
                path,
            )
            files[pin] = path
        official = hub / "official.parquet"
        pq.write_table(
            pa.table({"image_url": ["u"], "image_sha256": ["e" * 64]}),
            official,
        )
        files[p4.COCO_FILES[0]] = annotations
        monkeypatch.setattr(phase3_registry, "fetch_pinned", files.__getitem__)
        monkeypatch.setattr(
            phase3_registry,
            "fetch_dataset_files",
            lambda key: (official,) if key == "pixmo-official" else (),
        )

    def test_parses_the_tables_and_never_requests_tallyqa(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._hub(tmp_path, monkeypatch)
        vg = _zip({run.VG_MEMBER: json.dumps([{"image_id": 1}]).encode()})
        pins = (_pin("image_data.json.zip", vg), _pin("tallyqa.zip", b"tq"))
        monkeypatch.setattr(p4, "REFERENCE_FILES", pins)
        urls: list[str] = []
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda url, timeout: urls.append(url) or _Response(vg),
        )

        tables = run.load_pinned_tables(tmp_path / "reference")

        assert urls == [pins[0].url]
        assert tables.coco_instances == {
            split: {"split": split} for split in run.COCO_INSTANCES
        }
        assert tables.vg_images == [{"image_id": 1}]
        assert tables.pixmo_count_rows == [
            {
                "image_url": "https://img.example/0.png",
                "image_sha256": "0" * 64,
            },
            {"image_url": "u", "image_sha256": "e" * 64},
        ]
        assert len(tables.pixmo_points_rows) == len(p4.PIXMO_POINTS_FILES)
        assert set(tables.pixmo_points_rows[0]) == {
            "image_url",
            "image_sha256",
            "label",
            "points",
            "collection_method",
        }

    def test_a_reference_file_that_differs_from_its_pin_stops(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._hub(tmp_path, monkeypatch)
        vg = _zip({run.VG_MEMBER: b"[]"})
        monkeypatch.setattr(
            p4, "REFERENCE_FILES", (_pin("image_data.json.zip", vg),)
        )
        folder = tmp_path / "reference"
        folder.mkdir()
        (folder / "image_data.json.zip").write_bytes(vg + b"x")

        with pytest.raises(p4.IntegrityError, match="differs from its pin"):
            run.load_pinned_tables(folder)


class TestLoadCoverage:
    def _results(self, root: pathlib.Path, pools: list[int]) -> pathlib.Path:
        covariates = root / phase3_pipeline.COVARIATES_RUN
        covariates.mkdir(parents=True)
        for name in phase3_pipeline.COVARIATE_BENCHMARKS:
            images = {f"{name}-{i}": {} for i in range(2)}
            (covariates / f"{name}.json").write_text(
                json.dumps({"metrics": {"images": images}}), "utf-8"
            )
        phase3 = root / phase3_pipeline.RUN
        phase3.mkdir()
        for name, items in zip(pipe.CHECKPOINTS, pools, strict=True):
            record = {"metrics": {"pool_scan": {"items": items}}}
            (phase3 / f"{name}.json").write_text(json.dumps(record), "utf-8")
        return root

    def test_reads_the_hashes_and_the_agreed_pool_scan(
        self, tmp_path: pathlib.Path
    ) -> None:
        results = self._results(tmp_path, [501] * 18)

        coverage = run.load_coverage(results)

        assert coverage == {
            **{
                name: frozenset({f"{name}-0", f"{name}-1"})
                for name in phase3_pipeline.COVARIATE_BENCHMARKS
            },
            phase3_pipeline.POOL: 501,
        }

    def test_a_disagreeing_pool_scan_stops(
        self, tmp_path: pathlib.Path
    ) -> None:
        results = self._results(tmp_path, [501] * 17 + [500])

        with pytest.raises(p4.IntegrityError, match="disagree"):
            run.load_coverage(results)


class TestPrepare:
    def test_builds_the_table_facts_and_passes_them_to_the_tables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: dict[str, Any] = {}

        def coco_tables(instances, *, vg_coco_ids, flickr):
            calls["coco"] = (list(instances), vg_coco_ids, flickr)
            return SimpleNamespace(
                candidates={p4.COCO_FRESH: ("c",)}, drops={"F1": 1}
            )

        def pixmo_tables(rows, *, flickr):
            calls["pixmo"] = (rows, flickr)
            return SimpleNamespace(
                candidates={p4.PIXMO_POINTS: ("p",)},
                drops={"F2": 2},
                aliases={"a" * 64: ("u",)},
            )

        monkeypatch.setattr(bench, "coco_tables", coco_tables)
        monkeypatch.setattr(bench, "pixmo_tables", pixmo_tables)
        instances = {
            "val2017": {
                "images": [
                    {
                        "id": 101,
                        "flickr_url": "http://farm.example/11_ab.jpg",
                        "file_name": "000000000101.jpg",
                    }
                ]
            }
        }
        points = [{"image_url": "x"}]
        tables = run.PinnedTables(
            coco_instances=instances,
            vg_images=[
                {"coco_id": 5, "flickr_id": 7},
                {"coco_id": None, "flickr_id": None},
                {"coco_id": 6, "flickr_id": 0},
            ],
            pixmo_count_rows=[
                {
                    "image_url": "http://farm.example/12_cd.jpg",
                    "image_sha256": "b" * 64,
                }
            ],
            pixmo_points_rows=points,
        )

        prepared = run.prepare(tables)

        flickr = bench.FlickrIds(
            visual_genome=frozenset({7}),
            pixmo_count=frozenset({12}),
            coco=frozenset({11}),
        )
        assert prepared.flickr == flickr
        assert prepared.vg_coco_ids == frozenset({5, 6})
        assert calls["coco"] == ([instances["val2017"]], {5, 6}, flickr)
        assert calls["pixmo"] == (points, flickr)
        assert prepared.candidates == {
            p4.COCO_FRESH: ("c",),
            p4.PIXMO_POINTS: ("p",),
        }
        assert prepared.table_drops == {"coco": {"F1": 1}, "pixmo": {"F2": 2}}
        assert prepared.coco_flickr_urls == {
            101: "http://farm.example/11_ab.jpg"
        }
        assert prepared.coco_members == {101: ("val2017", "000000000101.jpg")}
        assert prepared.pixmo_aliases == {"a" * 64: ("u",)}
        assert prepared.pixmo_count_sha256 == frozenset({"b" * 64})


class TestCocoReader:
    def _reader(self, monkeypatch: pytest.MonkeyPatch, built: list[str]) -> Any:
        def members(read: Any, size: int) -> dict[str, str]:
            time.sleep(0.05)
            return {
                f"val2017/{image:012d}.jpg": f"m{image}" for image in (1, 2)
            }

        monkeypatch.setattr(p4, "zip_members", members)
        monkeypatch.setattr(
            p4,
            "read_stored_member",
            lambda read, member: (member.encode(), 2),
        )
        prepared = _prepared(
            coco_members={
                image: ("val2017", f"{image:012d}.jpg") for image in (1, 2, 3)
            }
        )
        return run.coco_reader(
            prepared, range_reader=lambda url: built.append(url) or url
        )

    def test_reads_the_member_of_the_image(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[str] = []
        read = self._reader(monkeypatch, built)

        assert read(2) == (b"m2", 2)
        with pytest.raises(p4.IntegrityError, match="not in the pinned zip"):
            read(3)

        assert built == [p4.hub_url(p4.COCO_ZIPS["val2017"])]

    def test_builds_the_member_table_once_under_concurrent_reads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[str] = []
        read = self._reader(monkeypatch, built)

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            found = list(pool.map(read, [1, 2] * 8))

        assert found == [(b"m1", 2), (b"m2", 2)] * 8
        assert len(built) == 1


class TestPhase3Images:
    def test_reads_each_benchmark_with_its_wanted_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def benchmark(*hashes: str) -> SimpleNamespace:
            items = [SimpleNamespace(image_sha256=h) for h in hashes]
            return SimpleNamespace(
                paths=(f"{hashes[0]}.parquet",),
                scan=SimpleNamespace(items=items),
            )

        monkeypatch.setattr(
            phase3_pipeline,
            "load_benchmarks",
            lambda: {
                "countbench": benchmark("a", "b"),
                "pixmo": benchmark("c"),
            },
        )
        seen: list[tuple[Any, str, set[str]]] = []

        def iter_images(paths, key, *, wanted):
            seen.append((paths, key, set(wanted)))
            yield from (
                (index, f"{key}{h}".encode())
                for index, h in enumerate(sorted(wanted))
            )

        monkeypatch.setattr(realbench, "iter_images", iter_images)

        found = list(run.phase3_images())

        assert seen == [
            (("a.parquet",), "countbench", {"a", "b"}),
            (("c.parquet",), "pixmo", {"c"}),
        ]
        assert found == [
            ("countbench", b"countbencha"),
            ("countbench", b"countbenchb"),
            ("pixmo", b"pixmoc"),
        ]


class TestGateG4Edges:
    @pytest.mark.parametrize(("bits", "fails"), [(4, True), (5, False)])
    def test_f4_against_the_inventory_stops_at_distance_4(
        self, bits: int, fails: bool
    ) -> None:
        near = _flip(_dhash(_INVENTORY_IMAGES[1]), bits)
        manifests = _g4_manifests(pixmo_points=[("d" * 64, "d" * 64, near)])

        if fails:
            with pytest.raises(p4.IntegrityError, match=r"Gate G4.*F4"):
                _g4(manifests)
        else:
            assert _g4(manifests)["images"]["checked"] == 9

    def test_a_near_duplicate_at_distance_4_in_one_set_fails(self) -> None:
        near = _flip(_dhash(_noise_png(1)), 4)

        with pytest.raises(p4.IntegrityError, match=r"Gate G4.*distance 4"):
            _g4(_g4_manifests(coco_fresh=[("998", "c" * 64, near)]))

    def test_a_byte_duplicate_in_one_source_fails(self) -> None:
        data = _noise_png(1)
        far = _flip(_dhash(data), 20)

        with pytest.raises(p4.IntegrityError, match="byte-identical"):
            _g4(_g4_manifests(coco_fresh=[("997", data, far)]))

    def test_one_image_under_two_categories_is_checked_once(self) -> None:
        data = _noise_png(0)
        manifests = _g4_manifests(coco_fresh=[("100", data, _dhash(data))])

        assert len(manifests[p4.COCO_FRESH].items) == 5
        assert _g4(manifests)["images"]["checked"] == 8

    def test_two_byte_records_of_one_image_fail(self) -> None:
        manifests = _g4_manifests(coco_prominent=[("100", "d" * 64, 77)])

        with pytest.raises(p4.IntegrityError, match="two byte records"):
            _g4(manifests)


class TestReplayRecords:
    def test_a_failed_replay_removes_an_earlier_freshness_record(
        self, fetched: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        fetch_dir = _copy(fetched / "fetch", tmp_path / "fetch")
        _replay(fetch_dir)
        assert (fetch_dir / run.FRESHNESS).is_file()
        log = fetch_dir / run.SELECTION_LOG
        lines = log.read_text("utf-8").splitlines(keepends=True)
        log.write_bytes("".join(lines[:-1]).encode("utf-8"))

        with pytest.raises(p4.IntegrityError, match="replay"):
            _replay(fetch_dir)

        assert not (fetch_dir / run.FRESHNESS).exists()

    def test_an_unavailable_primary_set_stops_at_gate_g1(
        self, tmp_path: pathlib.Path
    ) -> None:
        candidates = {
            name: tuple(found) for name, found in _source().candidates.items()
        } | {p4.COCO_FRESH: ()}
        expected = _expected()
        expected["expected_categories"][p4.COCO_FRESH] = 0
        expected["expected_tables"][p4.COCO_FRESH] = {}
        network = _Network()
        prepared = _prepared(candidates=candidates)
        obtain = run.obtainer(
            prepared,
            run.ImageStore(tmp_path / "data"),
            read_coco=network.read_coco,
            fetch_pixmo_many=network.fetch_pixmo_many,
        )
        selection = run.fetch(
            prepared,
            inventory=_inventory(),
            coverage=_coverage(),
            obtain=obtain,
            out_dir=tmp_path / "fetch",
            **expected,
        )
        assert selection.status[p4.COCO_FRESH] == "unavailable"
        assert network.coco == []
        assert network.pixmo == []

        with pytest.raises(p4.IntegrityError, match=r"Gate G1.*coco-fresh"):
            run.replay_fetch(
                prepared,
                coverage=_coverage(),
                fetch_dir=tmp_path / "fetch",
                **expected,
            )

        assert not (tmp_path / "fetch" / run.FRESHNESS).exists()


class TestFreshnessRecord:
    @pytest.mark.parametrize(
        "text",
        [
            "[]",
            "null",
            '"no detected overlap under F1 to F6"',
            "{",
        ],
    )
    def test_a_record_that_is_not_an_object_fails_gate_g4(
        self, text: str, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / run.FRESHNESS).write_text(text, "utf-8")

        with pytest.raises(p4.IntegrityError, match="Gate G4"):
            run.check_freshness(tmp_path, _status_manifests())

    @pytest.mark.parametrize(
        "changes",
        [
            {"coverage": "failed"},
            {"coverage": None},
            {"drops": None},
            {"drops": {f"F{rule}": 0 for rule in range(1, 6)}},
            {"drops": {f"F{rule}": 0 for rule in range(1, 8)}},
            {"drops": {f"F{rule}": -1 for rule in range(1, 7)}},
            {"drops": {f"F{rule}": True for rule in range(1, 7)}},
            {"drops": {f"F{rule}": 1.0 for rule in range(1, 7)}},
            {"statement": None},
            {"manifests": None},
        ],
    )
    def test_a_record_with_a_defect_fails_gate_g4(
        self, changes: dict[str, Any], tmp_path: pathlib.Path
    ) -> None:
        manifests = _status_manifests()
        _freshness(tmp_path, manifests, **changes)
        path = tmp_path / run.FRESHNESS
        record = json.loads(path.read_text("utf-8"))
        path.write_text(
            json.dumps({k: v for k, v in record.items() if v is not None}),
            "utf-8",
        )

        with pytest.raises(p4.IntegrityError, match="Gate G4"):
            run.check_freshness(tmp_path, manifests)


class TestDecisionRecords:
    def _edit(self, run_dir: pathlib.Path, edit: Any) -> None:
        path = run_dir / f"{_NAMES[3]}.json"
        record = edit(json.loads(path.read_text("utf-8")))
        path.write_text(json.dumps(record), "utf-8")

    @pytest.mark.parametrize("seed", [False, 0.0, "0", None])
    def test_a_seed_that_is_not_the_integer_0_fails(
        self, seed: Any, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        self._edit(tmp_path, lambda record: record | {"seed": seed})

        with pytest.raises(p4.IntegrityError, match="seed 0"):
            run.update_decision(tmp_path, measured.manifests)

        assert not (tmp_path / run.DECISION).exists()

    def test_an_unavailable_set_recorded_as_available_fails(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        assert measured.manifests[p4.PIXMO_MIXED].status == "unavailable"

        def edit(record: dict[str, Any]) -> dict[str, Any]:
            record["sets"][p4.PIXMO_MIXED] = {
                "status": "available",
                "manifest_sha256": "0" * 64,
            }
            return record

        self._edit(tmp_path, edit)

        with pytest.raises(p4.IntegrityError, match="status of pixmo-mixed"):
            run.update_decision(tmp_path, measured.manifests)

    @pytest.mark.parametrize(
        "edit",
        [
            lambda record: [record],
            lambda record: {k: v for k, v in record.items() if k != "sets"},
            lambda record: record | {"sets": {}},
            lambda record: record | {"sets": []},
            lambda record: {k: v for k, v in record.items() if k != "seed"},
            lambda record: {k: v for k, v in record.items() if k != "settings"},
        ],
        ids=[
            "list",
            "no-sets",
            "empty-sets",
            "sets-list",
            "no-seed",
            "no-settings",
        ],
    )
    def test_a_malformed_record_fails_as_an_integrity_error(
        self, edit: Any, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)
        self._edit(tmp_path, edit)

        with pytest.raises(p4.IntegrityError, match=_NAMES[3]):
            run.update_decision(tmp_path, measured.manifests)

        assert not (tmp_path / run.DECISION).exists()

    def test_records_with_differing_settings_fail(
        self, measured: _Measured, tmp_path: pathlib.Path
    ) -> None:
        _decision_inputs(measured, tmp_path, _NAMES)

        def edit(record: dict[str, Any]) -> dict[str, Any]:
            record["settings"]["bootstrap"] += 1
            return record

        self._edit(tmp_path, edit)

        with pytest.raises(p4.IntegrityError, match="differ in settings"):
            run.update_decision(tmp_path, measured.manifests)

        assert not (tmp_path / run.DECISION).exists()


class TestSummary:
    def test_lists_the_failed_conditions_and_the_reconstructed_references(
        self,
    ) -> None:
        decided = SimpleNamespace(
            decision="HOLD", reasons=("P1: 9 of 18 pass", "P3: undefined")
        )
        references = {
            name: SimpleNamespace(
                route="reconstructed" if name in _NAMES[2:4] else "verified"
            )
            for name in _NAMES
        }

        found = run.summary(decided, references)  # type: ignore[arg-type]

        assert found.decision == "HOLD"
        assert found.reasons == (
            "P1: 9 of 18 pass",
            "P3: undefined",
            "Reconstructed reference directions (Route B): "
            f"{_NAMES[2]}, {_NAMES[3]}",
        )

    def test_says_none_when_every_reference_is_verified(self) -> None:
        decided = SimpleNamespace(decision="CONTINUE", reasons=())
        references = {
            name: SimpleNamespace(route="verified") for name in _NAMES
        }

        found = run.summary(decided, references)  # type: ignore[arg-type]

        assert found.reasons == (
            "Reconstructed reference directions (Route B): none",
        )
