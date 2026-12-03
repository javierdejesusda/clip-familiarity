"""Tests the Phase 4 run orchestration: fetch, replay, gate G4 and run."""

from collections.abc import Iterable
from collections.abc import Iterator
import dataclasses
import functools
import hashlib
import io
import itertools
import json
import pathlib
from typing import Any

import numpy as np
from PIL import Image
import pytest

from clipfam import phase3_registry
from clipfam import phase4_benchmarks as bench
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run as run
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

        monkeypatch.setattr(pipe, "check_prominent_tables", check)
        _fetch(tmp_path, network)

        assert seen == [(0, 0)]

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


def _freshness(
    fetch_dir: pathlib.Path, manifests: dict, **changes: Any
) -> None:
    record = {
        "statement": run.NO_DETECTED_OVERLAP,
        "manifests": {name: m.sha256 for name, m in manifests.items()},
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
