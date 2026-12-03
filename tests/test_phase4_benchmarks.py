import hashlib
import io
import json
import math
import pathlib
import random

from PIL import Image
import pytest

from clipfam import covariates
from clipfam import phase4_benchmarks as bench
from clipfam import phase4_registry as p4

_FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "phase4"
_FULL = {1: 30, 2: 30, **{n: 10 for n in range(3, 11)}}
_NO_REFS = bench.References(inventory=(), pixmo_count_sha256=frozenset())


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _pixmo_id(number):
    return _sha(f"pixmo-image:{number}")


def _facts(image_id, **changes):
    values = {
        "sha256": _sha(f"bytes:{image_id}"),
        "size": 1000 + len(str(image_id)),
        "dhash": int(_sha(f"dhash:{image_id}")[:16], 16),
        "mean_gradient": 0.125,
        "jpeg_bpp": 1.5,
    }
    values.update(changes)
    return bench.ImageFacts(**values)


def _candidate(set_name, image_id, category, count):
    item = p4.Phase4Item(set_name, str(image_id), category, count)
    if set_name in p4.COCO_SETS:
        covariates = {
            "item_area": 0.01,
            "n_other": 2,
            "cover": 0.1,
            "has_crowd": False,
        }
    else:
        covariates = {"n_labels_other": 3}
        if set_name == p4.PIXMO_MIXED:
            covariates["method"] = "pointing"
    return bench.Candidate(item, covariates)


class _Ids:
    def __init__(self, start=1):
        self.next = start

    def take(self, set_name):
        number = self.next
        self.next += 1
        if set_name in p4.COCO_SETS:
            return str(number)
        return _pixmo_id(number)


def _category(set_name, category, ids, sizes=None):
    sizes = _FULL if sizes is None else sizes
    return [
        _candidate(set_name, ids.take(set_name), category, count)
        for count, size in sizes.items()
        for _ in range(size)
    ]


def _categories(set_name, names, ids, sizes=None):
    candidates = []
    for name in names:
        candidates += _category(set_name, name, ids, sizes)
    return candidates


def _names(prefix, number=10):
    return [f"{prefix}{index:02d}" for index in range(number)]


def _pixmo_names(number=10):
    return list(p4.PIXMO_ALLOWLIST[:number])


class _Obtain:
    def __init__(self, overrides=None):
        self.calls = []
        self.overrides = overrides or {}

    def __call__(self, item):
        self.calls.append(item.image_id)
        if item.image_id in self.overrides:
            return self.overrides[item.image_id]
        return _ok(item, _facts(item.image_id))


def _ok(item, facts):
    if item.benchmark in p4.COCO_SETS:
        return bench.Obtained("ok", facts, range_attempts=1)
    attempt = p4.AliasAttempt(
        0, _sha(f"url:{item.image_id}"), "ok", 200, facts.size
    )
    return bench.Obtained("ok", facts, attempts=(attempt,))


def _coverage(references):
    found = {}
    for entry in references.inventory:
        found.setdefault(entry.benchmark, set()).add(entry.sha256)
    return {name: frozenset(hashes) for name, hashes in found.items()}


def _expect(candidates, references=_NO_REFS):
    tables = {
        name: bench.pre_eligible(cells) for name, cells in candidates.items()
    }
    return {
        "coverage": _coverage(references),
        "expected_categories": {name: len(t) for name, t in tables.items()},
        "expected_tables": tables,
    }


def _select(candidates, obtain=None, references=_NO_REFS):
    return bench.select(
        candidates,
        obtain or _Obtain(),
        references,
        **_expect(candidates, references),
    )


def _log(selection):
    return [json.loads(line) for line in selection.log.splitlines()]


def _manifest(selection, set_name):
    return json.loads(selection.manifests[set_name])


def _items(manifest, category=None, count=None):
    return [
        item
        for item in manifest["items"]
        if (category is None or item["category"] == category)
        and (count is None or item["count"] == count)
    ]


def _outcome(selection, image_id):
    found = {
        line["outcome"]
        for line in _log(selection)
        if str(line["image_id"]) == str(image_id)
    }
    assert len(found) == 1, (image_id, found)
    return found.pop()


def _key_sorted(candidates, category, count):
    return sorted(
        (
            c
            for c in candidates
            if c.item.category == category and c.item.count == count
        ),
        key=lambda c: c.item.key,
    )


def _coco_tables(images, annotations, categories, **ids):
    instances = [
        {"images": images, "annotations": annotations, "categories": categories}
    ]
    return bench.coco_tables(
        instances,
        vg_coco_ids=ids.get("vg_coco_ids", frozenset()),
        flickr=ids.get("flickr", bench.FlickrIds()),
    )


def _image(image_id, url=None, width=100, height=50):
    return {
        "id": image_id,
        "width": width,
        "height": height,
        "flickr_url": url
        or f"http://farm1.staticflickr.com/1/9{image_id}_ab.jpg",
    }


def _annotation(image_id, category_id, area, crowd=0):
    return {
        "image_id": image_id,
        "category_id": category_id,
        "area": area,
        "iscrowd": crowd,
    }


_CATEGORIES = [{"id": 1, "name": "cup"}, {"id": 2, "name": "wine glass"}]


def _by_cell(candidates):
    return {
        (c.item.image_id, c.item.category): (c.item.count, dict(c.covariates))
        for c in candidates
    }


def test_coco_crowd_cells_are_excluded_and_flagged():
    annotations = [
        _annotation(1, 1, 50),
        _annotation(1, 1, 100, crowd=1),
        _annotation(1, 2, 500),
        _annotation(1, 2, 1000),
        _annotation(2, 2, 250),
    ]
    tables = _coco_tables([_image(1), _image(2)], annotations, _CATEGORIES)
    cells = _by_cell(tables.candidates[p4.COCO_FRESH])
    assert ("1", "cup") not in cells
    assert cells[("1", "wine glass")] == (
        2,
        {"item_area": 0.15, "n_other": 1, "cover": 0.3, "has_crowd": True},
    )
    assert cells[("2", "wine glass")][1]["has_crowd"] is False


def test_coco_cell_covariates_counts_and_prominence():
    annotations = [_annotation(1, 1, area) for area in (100, 200, 900)]
    annotations += [_annotation(1, 2, 25), _annotation(1, 2, 75, crowd=1)]
    annotations += [_annotation(2, 1, 10) for _ in range(11)]
    annotations += [_annotation(3, 1, 249)]
    annotations += [_annotation(4, 1, 250)]
    images = [_image(i) for i in (1, 2, 3, 4)]
    tables = _coco_tables(images, annotations, _CATEGORIES)
    fresh = _by_cell(tables.candidates[p4.COCO_FRESH])
    assert fresh[("1", "cup")] == (
        3,
        {"item_area": 0.04, "n_other": 1, "cover": 0.24, "has_crowd": True},
    )
    assert ("1", "wine glass") not in fresh
    assert ("2", "cup") not in fresh
    assert set(fresh) == {("1", "cup"), ("3", "cup"), ("4", "cup")}
    prominent = _by_cell(tables.candidates[p4.COCO_PROMINENT])
    assert set(prominent) == {("1", "cup"), ("4", "cup")}
    assert all(
        c.item.benchmark == p4.COCO_PROMINENT
        for c in tables.candidates[p4.COCO_PROMINENT]
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "http://farm4.staticflickr.com/3170/2902340542_c3a4b8f2b1_z.jpg",
            2902340542,
        ),
        ("https://live.staticflickr.com/65535/123_abc.png", 123),
        ("https://live.staticflickr.com/65535/123_ABC_B.JPG", 123),
        ("http://example.com/photo.jpg", None),
        ("http://example.com/12_ab.gif", None),
    ],
)
def test_flickr_photo_id_pattern(url, expected):
    assert bench.flickr_photo_id(url) == expected


def test_coco_f1_and_f2_drop_images_before_the_walk():
    images = [
        _image(1),
        _image(2, "http://farm1.staticflickr.com/1/777_ab.jpg"),
        _image(3, "http://farm1.staticflickr.com/1/888_ab.jpg"),
        _image(4, "http://example.com/no-id.jpg"),
        _image(5, "http://farm1.staticflickr.com/1/777_cd.jpg"),
    ]
    annotations = [_annotation(i, 1, 10) for i in (1, 2, 3, 4, 5)]
    flickr = bench.FlickrIds(
        visual_genome=frozenset({777}), pixmo_count=frozenset({888})
    )
    tables = _coco_tables(
        images,
        annotations,
        _CATEGORIES,
        vg_coco_ids=frozenset({1, 5}),
        flickr=flickr,
    )
    kept = {c.item.image_id for c in tables.candidates[p4.COCO_FRESH]}
    assert kept == {"4"}
    assert tables.drops == {"F1": 2, "F2": 2}


def test_coco_f2_ignores_the_coco_flickr_ids():
    images = [_image(1, "http://farm1.staticflickr.com/1/33_ab.jpg")]
    tables = _coco_tables(
        images,
        [_annotation(1, 1, 10)],
        _CATEGORIES,
        flickr=bench.FlickrIds(coco=frozenset({33})),
    )
    kept = {c.item.image_id for c in tables.candidates[p4.COCO_FRESH]}
    assert kept == {"1"}
    assert tables.drops == {"F1": 0, "F2": 0}


def _row(sha, label, points, method="pointing", url=None):
    return {
        "image_sha256": sha,
        "image_url": url or f"https://example.com/{sha[:8]}.jpg",
        "label": label,
        "points": [{"x": 1.0, "y": 2.0}] * points,
        "collection_method": method,
    }


def test_pixmo_labels_grouping_and_conflicts():
    a, b, c, d = (_pixmo_id(i) for i in range(4))
    rows = [
        _row(a, " People ", 3),
        _row(a, "person", 3, url="https://example.com/other.jpg"),
        _row(a, "Persons", 2),
        _row(a, "tree", 0),
        _row(a, "sky", 1),
        _row(a, "Sky ", 1, method="counting"),
        _row(a, "fishes", 1),
        _row(b, "fish", 2),
        _row(b, "fish", 4),
        _row(b, "shoe", 11),
        _row(b, "hat", 0),
        _row(c, "cars", 5, method="counting"),
        _row(d, "dog", 1),
        _row(d, "dog", 1, method="counting"),
    ]
    tables = bench.pixmo_tables(rows, flickr=bench.FlickrIds())
    points = _by_cell(tables.candidates[p4.PIXMO_POINTS])
    assert points == {
        (a, "person"): (3, {"n_labels_other": 3}),
        (a, "fish"): (1, {"n_labels_other": 4}),
        (d, "dog"): (1, {"n_labels_other": 0}),
    }
    mixed = _by_cell(tables.candidates[p4.PIXMO_MIXED])
    assert mixed == {
        (a, "person"): (3, {"n_labels_other": 3, "method": "pointing"}),
        (a, "fish"): (1, {"n_labels_other": 4, "method": "pointing"}),
        (c, "car"): (5, {"n_labels_other": 0, "method": "counting"}),
    }
    assert tables.aliases[a] == (
        f"https://example.com/{a[:8]}.jpg",
        "https://example.com/other.jpg",
    )
    assert tables.drops == {"F2": 0}


def test_pixmo_f2_drops_an_image_by_any_alias():
    a, b, c, d = (_pixmo_id(i) for i in range(4))
    flickr = bench.FlickrIds(
        visual_genome=frozenset({11}),
        pixmo_count=frozenset({22}),
        coco=frozenset({33}),
    )
    rows = [
        _row(a, "tree", 2),
        _row(a, "tree", 2, url="https://live.staticflickr.com/1/11_ab.jpg"),
        _row(b, "tree", 2, url="https://live.staticflickr.com/1/22_ab.jpg"),
        _row(c, "tree", 2, url="https://live.staticflickr.com/1/33_ab.jpg"),
        _row(d, "tree", 2, url="https://live.staticflickr.com/1/44_ab.jpg"),
    ]
    tables = bench.pixmo_tables(rows, flickr=flickr)
    for set_name in (p4.PIXMO_POINTS, p4.PIXMO_MIXED):
        kept = {c.item.image_id for c in tables.candidates[set_name]}
        assert kept == {d}
    assert tables.drops == {"F2": 3}


def test_flickr_ids_from_urls():
    urls = ["https://live.staticflickr.com/1/5_ab.jpg", "http://x.org/a.jpg"]
    assert bench.flickr_ids(urls) == frozenset({5})


def test_quota_rule_and_pre_eligibility():
    assert bench.quota_of((90, 90, *[30] * 8)) == 30
    assert bench.quota_of((300, 300, *[40] * 8)) == 30
    assert bench.quota_of((45, 300, 15, *[40] * 7)) == 15
    assert bench.quota_of((300, 36, *[40] * 8)) == 12
    assert bench.quota_of((29, 300, *[40] * 8)) == 9
    ids = _Ids()
    candidates = _category(p4.COCO_FRESH, "a", ids)
    candidates += _category(p4.COCO_FRESH, "b", ids, {**_FULL, 7: 9})
    candidates += _category(p4.COCO_FRESH, "c", ids, {**_FULL, 1: 60, 2: 90})
    table = bench.pre_eligible(candidates)
    assert list(table) == ["a", "c"]
    assert table["a"] == p4.QuotaRow(10, (30, 30, *[10] * 8))
    assert table["c"] == p4.QuotaRow(10, (60, 90, *[10] * 8))


def test_pre_eligible_mismatch_stops_the_fetch():
    ids = _Ids()
    candidates = {p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids)}
    expect = _expect(candidates)
    wrong_count = {p4.COCO_FRESH: 11}
    with pytest.raises(p4.IntegrityError, match="pre-eligible"):
        bench.select(
            candidates,
            _Obtain(),
            _NO_REFS,
            coverage={},
            expected_categories=wrong_count,
            expected_tables=expect["expected_tables"],
        )
    table = dict(expect["expected_tables"][p4.COCO_FRESH])
    table["c00"] = p4.QuotaRow(11, table["c00"].available)
    obtain = _Obtain()
    with pytest.raises(p4.IntegrityError, match="quota table"):
        bench.select(
            candidates,
            obtain,
            _NO_REFS,
            coverage={},
            expected_categories=expect["expected_categories"],
            expected_tables={p4.COCO_FRESH: table},
        )
    assert obtain.calls == []


@pytest.mark.parametrize("failure", ["categories", "table", "misplaced"])
def test_a_later_set_failing_pre_eligibility_stops_before_any_fetch(failure):
    ids = _Ids()
    candidates = {
        p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids),
        p4.PIXMO_POINTS: _categories(p4.PIXMO_POINTS, _pixmo_names(), ids),
        p4.PIXMO_MIXED: _categories(p4.PIXMO_MIXED, _pixmo_names(), ids),
    }
    expect = _expect(candidates)
    error = p4.IntegrityError
    if failure == "categories":
        expect["expected_categories"][p4.PIXMO_MIXED] = 11
    elif failure == "table":
        table = dict(expect["expected_tables"][p4.PIXMO_MIXED])
        table["book"] = p4.QuotaRow(11, table["book"].available)
        expect["expected_tables"][p4.PIXMO_MIXED] = table
    else:
        stray = candidates[p4.PIXMO_POINTS][0]
        candidates[p4.PIXMO_MIXED] = [stray, *candidates[p4.PIXMO_MIXED]]
        error = ValueError
    obtain = _Obtain()
    with pytest.raises(error):
        bench.select(candidates, obtain, _NO_REFS, **expect)
    assert obtain.calls == []


def test_registry_tables_are_the_default_expectation():
    ids = _Ids()
    candidates = {p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids)}
    with pytest.raises(p4.IntegrityError, match="pre-eligible"):
        bench.select(candidates, _Obtain(), _NO_REFS, coverage={})


@pytest.mark.parametrize(
    "change",
    ["extra hash", "missing hash", "missing benchmark", "extra benchmark"],
)
def test_select_checks_coverage_before_any_fetch(change):
    candidates, overrides, references, _ = _planted()
    expect = _expect(candidates, references)
    coverage = dict(expect["coverage"])
    if change == "extra hash":
        coverage["countbench"] |= {_sha("not embedded")}
    elif change == "missing hash":
        coverage["countbench"] = frozenset()
    elif change == "missing benchmark":
        del coverage["countbench"]
    else:
        coverage["pixmo-val"] = 0
    expect["coverage"] = coverage
    obtain = _Obtain(overrides)
    with pytest.raises(p4.IntegrityError, match="coverage"):
        bench.select(candidates, obtain, references, **expect)
    assert obtain.calls == []
    selection = _select(candidates, _Obtain(overrides), references)
    with pytest.raises(p4.IntegrityError, match="coverage"):
        bench.replay(candidates, selection.log, references, **expect)


def test_quotas_and_exact_balance():
    ids = _Ids()
    names = _names("c")
    candidates = _categories(p4.COCO_FRESH, names[:8], ids)
    candidates += _category(
        p4.COCO_FRESH,
        names[8],
        ids,
        {1: 200, 2: 200, **{n: 50 for n in range(3, 11)}},
    )
    candidates += _category(
        p4.COCO_FRESH,
        names[9],
        ids,
        {1: 60, 2: 51, **{n: 25 for n in range(3, 11)}},
    )
    selection = _select({p4.COCO_FRESH: candidates})
    manifest = _manifest(selection, p4.COCO_FRESH)
    assert selection.status == {p4.COCO_FRESH: "available"}
    assert manifest["status"] == "available"
    quotas = {name: 10 for name in names[:8]}
    quotas[names[8]] = 30
    quotas[names[9]] = 17
    assert manifest["quotas"] == quotas
    for name, quota in quotas.items():
        for count in range(1, 11):
            items = _items(manifest, name, count)
            ranking = [i for i in items if i["ranking"]]
            boundary = [i for i in items if i["boundary"]]
            if count >= 3:
                assert len(items) == len(ranking) == quota
                assert not boundary
            elif count == 2:
                assert len(boundary) == 3 * quota
                assert len(ranking) == quota
                assert ranking == boundary[:quota]
            else:
                assert len(boundary) == len(items) == 3 * quota
                assert not ranking
            expected = _key_sorted(candidates, name, count)[: len(items)]
            assert [i["key"] for i in items] == [c.item.key for c in expected]
    lines = _log(selection)
    reached = [line for line in lines if line["category"] == names[8]]
    per_count = {
        n: sum(line["count"] == n for line in reached) for n in range(1, 11)
    }
    assert per_count == {1: 90, 2: 90, **{n: 30 for n in range(3, 11)}}


def test_key_order_drives_the_walk_and_the_manifest():
    ids = _Ids()
    names = ["Zebra", "apple", "wine glass", "wine", *_names("m", 7)]
    candidates = _categories(p4.COCO_FRESH, names, ids)
    random.Random(4).shuffle(candidates)
    selection = _select({p4.COCO_FRESH: candidates})
    lines = _log(selection)
    walked = []
    for line in lines:
        cell = (line["category"], line["count"])
        if not walked or walked[-1] != cell:
            walked.append(cell)
    assert walked == [
        (name, count)
        for name in sorted(names, key=lambda n: n.encode())
        for count in range(10, 0, -1)
    ]
    for name, count in walked:
        keys = [
            line["key"]
            for line in lines
            if (line["category"], line["count"]) == (name, count)
        ]
        assert keys == [
            c.item.key for c in _key_sorted(candidates, name, count)
        ]
        ranks = [
            line["rank"]
            for line in lines
            if (line["category"], line["count"]) == (name, count)
        ]
        assert ranks == list(range(1, len(keys) + 1))
    items = _manifest(selection, p4.COCO_FRESH)["items"]
    assert [(i["category"], i["count"], i["key"]) for i in items] == sorted(
        (i["category"], i["count"], i["key"]) for i in items
    )


def test_short_cell_abandons_its_category_and_keeps_accepted_images():
    ids = _Ids()
    short = _category(p4.COCO_FRESH, "aaa", ids)
    names = _names("c")
    rest = _categories(p4.COCO_FRESH, names, ids, {**_FULL, 10: 11})
    first_accepted = _key_sorted(short, "aaa", 10)[0].item.image_id
    broken = _key_sorted(short, "aaa", 3)[4].item.image_id
    late = _key_sorted(rest, names[0], 10)[0].item.image_id
    near = _facts(late, dhash=_facts(first_accepted).dhash ^ 0b101)
    obtain = _Obtain(
        {
            late: bench.Obtained("ok", near, range_attempts=1),
            broken: bench.Obtained("decode_error", range_attempts=1),
        }
    )
    selection = _select({p4.COCO_FRESH: short + rest}, obtain)
    manifest = _manifest(selection, p4.COCO_FRESH)
    assert "aaa" not in manifest["quotas"]
    assert not _items(manifest, "aaa")
    walked = {
        line["count"] for line in _log(selection) if line["category"] == "aaa"
    }
    assert walked == set(range(3, 11))
    assert _outcome(selection, first_accepted) == "available"
    assert _outcome(selection, late) == "F6"
    assert manifest["quotas"][names[0]] == 10


def test_an_unavailable_candidate_shrinks_the_quota_uniformly():
    ids = _Ids()
    sizes = {1: 45, 2: 45, **{n: 15 for n in range(3, 11)}}
    target = _category(p4.COCO_FRESH, "ccc", ids, sizes)
    rest = _categories(p4.COCO_FRESH, _names("d", 9), ids)
    lost = [c.item.image_id for c in _key_sorted(target, "ccc", 7)[2:5]]
    failed = bench.Obtained("decode_error", range_attempts=1)
    obtain = _Obtain({image_id: failed for image_id in lost})
    selection = _select({p4.COCO_FRESH: target + rest}, obtain)
    manifest = _manifest(selection, p4.COCO_FRESH)
    assert manifest["quotas"]["ccc"] == 12
    for count in range(3, 11):
        assert len(_items(manifest, "ccc", count)) == 12
    assert len(_items(manifest, "ccc", 1)) == 36
    assert len(_items(manifest, "ccc", 2)) == 36
    kept = [i["image_id"] for i in _items(manifest, "ccc", 7)]
    expected = [
        int(c.item.image_id)
        for c in _key_sorted(target, "ccc", 7)
        if c.item.image_id not in lost
    ][:12]
    assert kept == expected
    for image_id in lost:
        assert _outcome(selection, image_id) == "decode_error"


def test_an_image_past_the_stop_point_is_never_accepted():
    ids = _Ids()
    long = _category(p4.COCO_FRESH, "ddd", ids, {**_FULL, 10: 35})
    rest = _categories(p4.COCO_FRESH, _names("e", 9), ids)
    queue = _key_sorted(long, "ddd", 10)
    beyond = [c.item.image_id for c in queue[30:]]
    later = _key_sorted(rest, "e00", 10)[0].item.image_id
    near = _facts(later, dhash=_facts(beyond[0]).dhash ^ 1)
    obtain = _Obtain({later: bench.Obtained("ok", near, range_attempts=1)})
    selection = _select({p4.COCO_FRESH: long + rest}, obtain)
    assert not set(beyond) & set(obtain.calls)
    logged = {str(line["image_id"]) for line in _log(selection)}
    assert not set(beyond) & logged
    assert _outcome(selection, later) == "available"
    assert len(_items(_manifest(selection, p4.COCO_FRESH), "ddd", 10)) == 10


def _planted():
    ids = _Ids()
    roomy = {1: 32, 2: 32, **{n: 12 for n in range(3, 10)}, 10: 16}
    coco = _categories(p4.COCO_FRESH, _names("c"), ids, roomy)
    pixmo = _categories(p4.PIXMO_POINTS, _pixmo_names(), ids, roomy)
    first = _key_sorted(coco, "c00", 10)
    second = _key_sorted(coco, "c01", 10)
    pix = _key_sorted(pixmo, "book", 10)
    pix2 = _key_sorted(pixmo, "building", 10)
    keep, kept_pixmo = first[0].item.image_id, pix[0].item.image_id
    keep_facts, pixmo_facts = _facts(keep), _facts(kept_pixmo)
    official = _sha("official pixmo-count image")
    inventory = (
        bench.InventoryEntry("countbench", _sha("cb"), 0x0F0F0F0F0F0F0F0F),
        bench.InventoryEntry("pixmo-test", _sha("pt"), 0x0F0F0F0F0F0F0F0E),
        bench.InventoryEntry("tallyqa-simple", _sha("tq"), 0x123456789ABCDEF0),
    )
    references = bench.References(inventory, frozenset({official}))
    plants = {
        "F3 official": (first[1], {"sha256": official}),
        "F3 inventory": (first[2], {"sha256": _sha("tq")}),
        "F4:tallyqa-simple": (first[3], {"dhash": 0x123456789ABCDEF3}),
        "F4:countbench": (first[4], {"dhash": 0x0F0F0F0F0F0F0F1E}),
        "F6 coco": (second[0], {"dhash": keep_facts.dhash ^ 0b1111}),
        "F5 bytes": (pix[1], {"sha256": keep_facts.sha256}),
        "F5 near": (pix[2], {"dhash": keep_facts.dhash ^ 0b11}),
        "F6 pixmo": (pix2[0], {"dhash": pixmo_facts.dhash ^ 0b1}),
    }
    overrides = {
        c.item.image_id: _ok(c.item, _facts(c.item.image_id, **v))
        for c, v in plants.values()
    }
    attempt = p4.AliasAttempt(
        0, _sha("https://example.com/x.jpg"), "http_404", 404, 12
    )
    failed_id, broken_id = pix[3].item.image_id, pix[4].item.image_id
    overrides[failed_id] = bench.Obtained("http_404", attempts=(attempt,))
    overrides[broken_id] = bench.Obtained(
        "decode_error", attempts=(p4.AliasAttempt(0, _sha("u"), "ok", 200, 9),)
    )
    overrides[first[5].item.image_id] = bench.Obtained(
        "ok", _facts(first[5].item.image_id), range_attempts=2
    )
    candidates = {p4.COCO_FRESH: coco, p4.PIXMO_POINTS: pixmo}
    plants["http_404"] = (pix[3], {})
    plants["decode_error"] = (pix[4], {})
    return candidates, overrides, references, plants


def test_planted_duplicates_are_dropped_with_the_right_outcome():
    candidates, overrides, references, plants = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    expected = {
        "F3 official": "F3",
        "F3 inventory": "F3",
        "F4:tallyqa-simple": "F4:tallyqa-simple",
        "F4:countbench": "F4:countbench",
        "F6 coco": "F6",
        "F5 bytes": "F5",
        "F5 near": "F5",
        "F6 pixmo": "F6",
        "http_404": "http_404",
        "decode_error": "decode_error",
    }
    manifest_ids = {
        str(item["image_id"])
        for name in (p4.COCO_FRESH, p4.PIXMO_POINTS)
        for item in _manifest(selection, name)["items"]
    }
    for label, outcome in expected.items():
        image_id = plants[label][0].item.image_id
        assert _outcome(selection, image_id) == outcome, label
        assert image_id not in manifest_ids, label
    assert selection.status == {
        p4.COCO_FRESH: "available",
        p4.PIXMO_POINTS: "available",
    }
    assert bench.drop_counts(selection.log) == {
        "F3": 2,
        "F4": 2,
        "F5": 2,
        "F6": 2,
    }


def _replant(candidates, overrides, set_name, category, index, **changes):
    candidate = _key_sorted(candidates[set_name], category, 10)[index]
    image_id = candidate.item.image_id
    overrides[image_id] = _ok(candidate.item, _facts(image_id, **changes))
    return image_id


def _planted_ids(candidates):
    coco = _key_sorted(candidates[p4.COCO_FRESH], "c00", 10)
    pixmo = _key_sorted(candidates[p4.PIXMO_POINTS], "book", 10)
    return coco, _facts(coco[0].item.image_id), _facts(pixmo[0].item.image_id)


def test_freshness_rules_apply_in_order_f3_f4_f5_f6():
    candidates, overrides, references, _ = _planted()
    _, keep, kept_pixmo = _planted_ids(candidates)
    official = next(iter(references.pixmo_count_sha256))
    countbench = references.inventory[0].dhash
    plants = {
        "F3": _replant(
            candidates,
            overrides,
            p4.COCO_FRESH,
            "c01",
            1,
            sha256=official,
            dhash=countbench,
        ),
        "F4:countbench": _replant(
            candidates,
            overrides,
            p4.PIXMO_POINTS,
            "building",
            2,
            sha256=keep.sha256,
            dhash=countbench ^ 0b1,
        ),
        "F5": _replant(
            candidates,
            overrides,
            p4.PIXMO_POINTS,
            "building",
            3,
            sha256=keep.sha256,
            dhash=kept_pixmo.dhash ^ 0b10,
        ),
    }
    selection = _select(candidates, _Obtain(overrides), references)
    for outcome, image_id in plants.items():
        assert _outcome(selection, image_id) == outcome


@pytest.mark.parametrize(("bits", "outcome"), [(5, "available"), (4, "F4")])
def test_inventory_near_duplicate_threshold(bits, outcome):
    ids = _Ids()
    candidates = {p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids)}
    inventory = (bench.InventoryEntry("countbench", _sha("cb"), 0),)
    references = bench.References(inventory, frozenset())
    image_id = _key_sorted(candidates[p4.COCO_FRESH], "c01", 10)[
        0
    ].item.image_id
    obtain = _Obtain()
    _replant(
        candidates,
        obtain.overrides,
        p4.COCO_FRESH,
        "c01",
        0,
        dhash=(1 << bits) - 1,
    )
    selection = _select(candidates, obtain, references)
    expected = "F4:countbench" if outcome == "F4" else outcome
    assert _outcome(selection, image_id) == expected


@pytest.mark.parametrize(("bits", "outcome"), [(5, "available"), (4, "F6")])
def test_accepted_near_duplicate_threshold(bits, outcome):
    ids = _Ids()
    candidates = {p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids)}
    first = _key_sorted(candidates[p4.COCO_FRESH], "c00", 10)[0].item.image_id
    obtain = _Obtain()
    image_id = _replant(
        candidates,
        obtain.overrides,
        p4.COCO_FRESH,
        "c01",
        0,
        dhash=_facts(first).dhash ^ ((1 << bits) - 1),
    )
    selection = _select(candidates, obtain)
    assert _outcome(selection, first) == "available"
    assert _outcome(selection, image_id) == outcome


@pytest.mark.parametrize("count", [1, 2])
def test_a_boundary_cell_with_29_available_abandons_its_category(count):
    ids = _Ids()
    target = _category(p4.COCO_FRESH, "aaa", ids)
    rest = _categories(p4.COCO_FRESH, _names("c"), ids)
    lost = _key_sorted(target, "aaa", count)[7].item.image_id
    obtain = _Obtain({lost: bench.Obtained("decode_error", range_attempts=1)})
    selection = _select({p4.COCO_FRESH: target + rest}, obtain)
    manifest = _manifest(selection, p4.COCO_FRESH)
    assert "aaa" not in manifest["quotas"]
    assert not _items(manifest, "aaa")
    lines = [line for line in _log(selection) if line["category"] == "aaa"]
    assert {line["count"] for line in lines} == set(range(count, 11))
    reached = [line for line in lines if line["count"] == count]
    assert len(reached) == 30
    assert sum(line["outcome"] == "available" for line in reached) == 29
    assert len(manifest["quotas"]) == 10


def test_an_image_accepted_beyond_the_quota_still_blocks_later_images():
    candidates, overrides, references, _ = _planted()
    coco, _, _ = _planted_ids(candidates)
    beyond = coco[15].item.image_id
    near = _facts(beyond).dhash
    later_coco = _replant(
        candidates, overrides, p4.COCO_FRESH, "c01", 5, dhash=near ^ 0b111
    )
    later_pixmo = _replant(
        candidates, overrides, p4.PIXMO_POINTS, "book", 5, dhash=near ^ 0b1
    )
    selection = _select(candidates, _Obtain(overrides), references)
    manifest = _manifest(selection, p4.COCO_FRESH)
    assert manifest["quotas"]["c00"] == 10
    assert len(_items(manifest, "c00", 10)) == 10
    assert int(beyond) not in {i["image_id"] for i in manifest["items"]}
    assert _outcome(selection, beyond) == "available"
    assert _outcome(selection, later_coco) == "F6"
    assert _outcome(selection, later_pixmo) == "F5"


def test_log_lines_record_attempts_and_byte_facts_without_urls():
    candidates, overrides, references, plants = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    lines = {str(line["image_id"]): line for line in _log(selection)}
    failed = lines[plants["http_404"][0].item.image_id]
    assert failed["attempts"] == [
        {
            "index": 0,
            "url_sha256": _sha("https://example.com/x.jpg"),
            "outcome": "http_404",
            "status": 404,
            "received": 12,
        }
    ]
    assert "sha256" not in failed
    assert "example.com" not in selection.log
    broken = lines[plants["decode_error"][0].item.image_id]
    assert broken["outcome"] == "decode_error"
    assert set(broken) == {
        "set",
        "category",
        "count",
        "rank",
        "image_id",
        "key",
        "outcome",
        "attempts",
    }
    coco_line = next(
        line for line in _log(selection) if line["set"] == p4.COCO_FRESH
    )
    facts = _facts(str(coco_line["image_id"]))
    assert isinstance(coco_line["image_id"], int)
    assert coco_line["range_attempts"] == 1
    assert coco_line["sha256"] == facts.sha256
    assert coco_line["size"] == facts.size
    assert coco_line["dhash"] == f"{facts.dhash:016x}"
    assert coco_line["mean_gradient"] == facts.mean_gradient
    assert coco_line["jpeg_bpp"] == facts.jpeg_bpp
    retried = next(i for i, o in overrides.items() if o.range_attempts == 2)
    assert lines[retried]["range_attempts"] == 2
    pixmo_line = next(
        line for line in _log(selection) if line["set"] == p4.PIXMO_POINTS
    )
    assert isinstance(pixmo_line["image_id"], str)
    assert selection.log.endswith("\n")
    for raw in selection.log.splitlines():
        parsed = json.loads(raw)
        assert raw == json.dumps(
            parsed, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        )


def test_an_image_reached_again_repeats_its_outcome_without_a_new_fetch():
    ids = _Ids()
    names = _names("c")
    candidates = _categories(p4.COCO_FRESH, names, ids)
    shared = _key_sorted(candidates, names[0], 10)[0].item.image_id
    candidates.append(_candidate(p4.COCO_FRESH, shared, names[1], 1))
    prominent = [
        _candidate(
            p4.COCO_PROMINENT, c.item.image_id, c.item.category, c.item.count
        )
        for c in candidates
    ]
    obtain = _Obtain()
    selection = _select(
        {p4.COCO_FRESH: candidates, p4.COCO_PROMINENT: prominent}, obtain
    )
    assert obtain.calls.count(shared) == 1
    assert len(obtain.calls) == len(set(obtain.calls))
    shared_lines = [
        line for line in _log(selection) if str(line["image_id"]) == shared
    ]
    assert len(shared_lines) == 4
    strip = ("set", "category", "count", "rank", "key")
    values = [
        {k: v for k, v in line.items() if k not in strip}
        for line in shared_lines
    ]
    assert values[0] == values[1] == values[2] == values[3]
    assert values[0]["outcome"] == "available"
    assert _manifest(selection, p4.COCO_PROMINENT)["status"] == "available"


def test_manifest_format_is_canonical():
    ids = _Ids()
    coco = _categories(p4.COCO_FRESH, _names("c"), ids)
    mixed = _categories(p4.PIXMO_MIXED, _pixmo_names(), ids)
    selection = _select({p4.COCO_FRESH: coco, p4.PIXMO_MIXED: mixed})
    for name in (p4.COCO_FRESH, p4.PIXMO_MIXED):
        text = selection.manifests[name]
        parsed = json.loads(text)
        assert (
            text
            == json.dumps(parsed, sort_keys=True, indent=1, ensure_ascii=True)
            + "\n"
        )
        assert parsed["set"] == name
        assert "url" not in text
    coco_item = _manifest(selection, p4.COCO_FRESH)["items"][0]
    facts = _facts(str(coco_item["image_id"]))
    assert coco_item == {
        "image_id": coco_item["image_id"],
        "category": "c00",
        "count": 1,
        "key": p4.coco_key(coco_item["image_id"], "c00"),
        "ranking": False,
        "boundary": True,
        "sha256": facts.sha256,
        "size": facts.size,
        "dhash": f"{facts.dhash:016x}",
        "item_area": 0.01,
        "n_other": 2,
        "cover": 0.1,
        "has_crowd": False,
        "mean_gradient": 0.125,
        "jpeg_bpp": 1.5,
    }
    assert isinstance(coco_item["image_id"], int)
    mixed_item = _manifest(selection, p4.PIXMO_MIXED)["items"][0]
    assert isinstance(mixed_item["image_id"], str)
    assert mixed_item["method"] == "pointing"
    assert mixed_item["n_labels_other"] == 3
    assert "item_area" not in mixed_item


def test_a_non_finite_covariate_stops_the_fetch():
    ids = _Ids()
    candidates = _categories(p4.COCO_FRESH, _names("c"), ids)
    image_id = _key_sorted(candidates, "c03", 5)[0].item.image_id
    bad = bench.Obtained(
        "ok", _facts(image_id, mean_gradient=math.nan), range_attempts=1
    )
    with pytest.raises(p4.IntegrityError, match="finite"):
        _select({p4.COCO_FRESH: candidates}, _Obtain({image_id: bad}))


def test_fewer_than_ten_categories_gives_unavailable():
    ids = _Ids()
    candidates = _categories(p4.COCO_FRESH, _names("c", 10), ids)
    short = _categories(p4.PIXMO_POINTS, _pixmo_names(10), ids)
    lost = _key_sorted(short, "book", 10)[0].item.image_id
    obtain = _Obtain({lost: bench.Obtained("timeout")})
    selection = _select(
        {p4.COCO_FRESH: candidates, p4.PIXMO_POINTS: short}, obtain
    )
    assert selection.status == {
        p4.COCO_FRESH: "available",
        p4.PIXMO_POINTS: "unavailable",
    }
    manifest = _manifest(selection, p4.PIXMO_POINTS)
    assert manifest["status"] == "unavailable"
    assert len(manifest["quotas"]) == 9


@pytest.mark.parametrize("primary", [p4.COCO_FRESH, p4.PIXMO_POINTS])
def test_an_unavailable_primary_set_stops_the_walk(primary):
    ids = _Ids()
    candidates = {
        p4.COCO_FRESH: _categories(p4.COCO_FRESH, _names("c"), ids),
        p4.PIXMO_POINTS: _categories(p4.PIXMO_POINTS, _pixmo_names(), ids),
        p4.COCO_PROMINENT: _categories(p4.COCO_PROMINENT, _names("p"), ids),
        p4.PIXMO_MIXED: _categories(p4.PIXMO_MIXED, _pixmo_names(), ids),
    }
    first = _names("c")[0] if primary == p4.COCO_FRESH else "book"
    lost = _key_sorted(candidates[primary], first, 10)[0].item.image_id
    attempts = ()
    if primary in p4.PIXMO_SETS:
        attempts = (p4.AliasAttempt(0, _sha("alias"), "ok", 200, 9),)
    obtain = _Obtain({lost: bench.Obtained("decode_error", attempts=attempts)})
    selection = _select(candidates, obtain)
    walked = p4.SET_ORDER[: p4.SET_ORDER.index(primary) + 1]
    assert list(selection.manifests) == list(walked)
    assert selection.status == {
        name: "unavailable" if name == primary else "available"
        for name in walked
    }
    manifest = _manifest(selection, primary)
    assert set(manifest) == {"set", "status", "quotas", "items"}
    assert (manifest["set"], manifest["status"]) == (primary, "unavailable")
    assert len(manifest["quotas"]) == 9
    assert manifest["items"]
    later = {
        c.item.image_id
        for name in p4.SET_ORDER
        if name not in walked
        for c in candidates[name]
    }
    assert not later & set(obtain.calls)
    assert {line["set"] for line in _log(selection)} == set(walked)
    replayed = bench.replay(
        candidates, selection.log, _NO_REFS, **_expect(candidates)
    )
    assert replayed.manifests == selection.manifests


def test_replay_reproduces_every_manifest_byte_for_byte():
    candidates, overrides, references, _ = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    replayed = bench.replay(
        candidates, selection.log, references, **_expect(candidates, references)
    )
    assert replayed.manifests == selection.manifests
    assert replayed.log == selection.log
    assert replayed.status == selection.status


def _edited(log, image_id, **changes):
    lines = []
    for raw in log.splitlines():
        line = json.loads(raw)
        if str(line["image_id"]) == str(image_id):
            line.update(changes)
            for key in [k for k, v in changes.items() if v is None]:
                del line[key]
        lines.append(
            json.dumps(
                line, sort_keys=True, ensure_ascii=True, separators=(",", ":")
            )
        )
    return "\n".join(lines) + "\n"


def test_replay_fails_on_an_edited_log():
    candidates, overrides, references, plants = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    expect = _expect(candidates, references)
    available = next(
        line["image_id"]
        for line in _log(selection)
        if line["outcome"] == "available"
    )
    dropped = plants["F6 coco"][0].item.image_id
    keep = _key_sorted(candidates[p4.COCO_FRESH], "c00", 10)[0].item.image_id
    lines = selection.log.splitlines(keepends=True)
    edits = [
        _edited(selection.log, dropped, outcome="available"),
        _edited(selection.log, keep, dhash=f"{_facts(dropped).dhash:016x}"),
        _edited(
            selection.log,
            available,
            outcome="http_404",
            sha256=None,
            size=None,
            dhash=None,
            mean_gradient=None,
            jpeg_bpp=None,
        ),
        "".join(lines[:-1]),
        selection.log + lines[-1],
        "".join([lines[1], lines[0], *lines[2:]]),
    ]
    for log in edits:
        with pytest.raises(p4.IntegrityError, match="replay"):
            bench.replay(candidates, log, references, **expect)


_NO_FACTS = dict.fromkeys(
    ("sha256", "size", "dhash", "mean_gradient", "jpeg_bpp")
)


def _tamper_targets(candidates):
    coco = _key_sorted(candidates[p4.COCO_FRESH], "c02", 10)
    pixmo = _key_sorted(candidates[p4.PIXMO_POINTS], "building", 10)
    return {
        "coco in manifest": coco[0].item.image_id,
        "coco beyond quota": coco[15].item.image_id,
        "pixmo in manifest": pixmo[1].item.image_id,
    }


@pytest.mark.parametrize(
    ("target", "outcome"),
    [
        ("coco in manifest", "F3"),
        ("coco in manifest", "F4:countbench"),
        ("coco in manifest", "F5"),
        ("coco in manifest", "F6"),
        ("coco in manifest", "lost"),
        ("coco in manifest", "http_404"),
        ("coco in manifest", "timeout"),
        ("coco in manifest", "available"),
        ("coco beyond quota", "available"),
        ("coco beyond quota", "F3"),
        ("pixmo in manifest", "F3"),
        ("pixmo in manifest", "F4:pixmo-test"),
        ("pixmo in manifest", "F6"),
        ("pixmo in manifest", "available"),
        ("pixmo in manifest", "http_4o4"),
    ],
)
def test_replay_refuses_an_outcome_without_byte_facts(target, outcome):
    candidates, overrides, references, _ = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    image_id = _tamper_targets(candidates)[target]
    assert _outcome(selection, image_id) == "available"
    log = _edited(selection.log, image_id, outcome=outcome, **_NO_FACTS)
    with pytest.raises(p4.IntegrityError, match="replay"):
        bench.replay(
            candidates, log, references, **_expect(candidates, references)
        )


@pytest.mark.parametrize(
    ("set_name", "outcome"),
    [
        (p4.COCO_FRESH, "decode_error"),
        (p4.PIXMO_POINTS, "decode_error"),
        (p4.PIXMO_POINTS, "http_404"),
        (p4.PIXMO_POINTS, "timeout"),
        (p4.PIXMO_POINTS, "too_large"),
        (p4.PIXMO_POINTS, "redirect_limit"),
        (p4.PIXMO_POINTS, "connection_error"),
        (p4.PIXMO_POINTS, "hash_mismatch"),
        (p4.PIXMO_POINTS, "blocked_address"),
    ],
)
def test_replay_keeps_a_failure_without_byte_facts(set_name, outcome):
    candidates, overrides, references, _ = _planted()
    category = "c02" if set_name in p4.COCO_SETS else "building"
    image_id = _key_sorted(candidates[set_name], category, 10)[3].item.image_id
    if set_name in p4.COCO_SETS:
        overrides[image_id] = bench.Obtained(outcome, range_attempts=1)
    elif outcome == "decode_error":
        attempt = p4.AliasAttempt(0, _sha("alias"), "ok", 200, 9)
        overrides[image_id] = bench.Obtained(outcome, attempts=(attempt,))
    else:
        attempt = p4.AliasAttempt(0, _sha("alias"), outcome, None, 0)
        overrides[image_id] = bench.Obtained(outcome, attempts=(attempt,))
    selection = _select(candidates, _Obtain(overrides), references)
    assert _outcome(selection, image_id) == outcome
    replayed = bench.replay(
        candidates, selection.log, references, **_expect(candidates, references)
    )
    assert replayed.manifests == selection.manifests


def _attempt(index, outcome, status=None, received=0):
    return {
        "index": index,
        "url_sha256": _sha(f"alias:{index}"),
        "outcome": outcome,
        "status": status,
        "received": received,
    }


def _replay_edited(target, **changes):
    candidates, overrides, references, plants = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    image_id = {
        "available": _tamper_targets(candidates)["pixmo in manifest"],
        "failed": plants["http_404"][0].item.image_id,
        "decoded": plants["decode_error"][0].item.image_id,
    }[target]
    changes = {
        key: value(_facts(image_id).size) if callable(value) else value
        for key, value in changes.items()
    }
    log = _edited(selection.log, image_id, **changes)
    replayed = bench.replay(
        candidates, log, references, **_expect(candidates, references)
    )
    assert replayed.manifests == selection.manifests
    return replayed


_OK = _attempt(0, "ok", 200, 9)


@pytest.mark.parametrize(
    ("target", "changes"),
    [
        pytest.param(
            "failed",
            {"outcome": "timeout", "attempts": [_attempt(0, "ok", 200, 9)]},
            id="fetch failure after an ok attempt",
        ),
        pytest.param(
            "decoded",
            {"outcome": "timeout"},
            id="decode line edited to a fetch failure",
        ),
        pytest.param(
            "failed",
            {
                "outcome": "timeout",
                "attempts": [
                    _attempt(0, "timeout"),
                    _attempt(1, "ok", 200, 9),
                ],
            },
            id="final attempt ok under a fetch failure",
        ),
        pytest.param(
            "failed",
            {"outcome": "timeout"},
            id="outcome differs from the first attempt",
        ),
        pytest.param(
            "failed",
            {
                "outcome": "http_404",
                "attempts": [
                    _attempt(0, "timeout"),
                    _attempt(1, "http_404", 404),
                ],
            },
            id="outcome is the last attempt, not the first",
        ),
        pytest.param(
            "available",
            {
                "attempts": lambda size: [
                    _attempt(0, "ok", 200, size),
                    _attempt(1, "ok", 200, size),
                ]
            },
            id="non-final attempt ok with byte facts",
        ),
        pytest.param(
            "decoded",
            {"attempts": [_OK, _attempt(1, "ok", 200, 9)]},
            id="non-final attempt ok on a decode failure",
        ),
        pytest.param(
            "available",
            {
                "attempts": lambda size: [
                    _attempt(0, "timeout"),
                    _attempt(2, "ok", 200, size),
                ]
            },
            id="index gap",
        ),
        pytest.param(
            "available",
            {"attempts": lambda size: [_attempt(1, "ok", 200, size)]},
            id="index does not start at zero",
        ),
        pytest.param("available", {"attempts": []}, id="empty with facts"),
        pytest.param("decoded", {"attempts": []}, id="empty on decode"),
        pytest.param("failed", {"attempts": []}, id="empty on failure"),
        pytest.param("available", {"attempts": None}, id="missing attempts"),
        pytest.param(
            "available",
            {"attempts": lambda size: [_attempt(0, "ok", 200, size + 1)]},
            id="received differs from size",
        ),
        pytest.param(
            "available",
            {"attempts": lambda size: [_attempt(0, "ok", 201, size)]},
            id="final status not 200 with facts",
        ),
        pytest.param(
            "available",
            {
                "attempts": lambda size: [
                    _attempt(0, "hash_mismatch", 200, size)
                ]
            },
            id="final attempt a failure with facts",
        ),
        pytest.param(
            "decoded",
            {"attempts": [_attempt(0, "timeout")]},
            id="decode failure after a fetch failure",
        ),
        pytest.param(
            "decoded",
            {"attempts": [_attempt(0, "ok", 404, 9)]},
            id="decode failure after a non-200 ok",
        ),
        *(
            pytest.param(
                "failed",
                {
                    "outcome": f"http_{status:03d}",
                    "attempts": [_attempt(0, f"http_{status:03d}", status)],
                },
                id=f"http_{status:03d}",
            )
            for status in (200, 0, 99, 100)
        ),
        pytest.param(
            "failed",
            {
                "outcome": "http_404",
                "attempts": [_attempt(0, "http_200", 200), _OK],
            },
            id="non-final http_200",
        ),
    ],
)
def test_replay_refuses_an_internally_inconsistent_pixmo_line(target, changes):
    with pytest.raises(p4.IntegrityError, match="replay"):
        _replay_edited(target, **changes)


@pytest.mark.parametrize(
    ("target", "changes"),
    [
        *(
            pytest.param(
                "failed",
                {
                    "outcome": f"http_{status}",
                    "attempts": [_attempt(0, f"http_{status}", status)],
                },
                id=f"http_{status}",
            )
            for status in (101, 404, 999)
        ),
        pytest.param(
            "failed",
            {
                "outcome": "timeout",
                "attempts": [
                    _attempt(0, "timeout"),
                    _attempt(1, "http_503", 503),
                    _attempt(2, "blocked_address"),
                ],
            },
            id="every attempt failed, outcome of the first",
        ),
        pytest.param(
            "available",
            {
                "attempts": lambda size: [
                    _attempt(0, "redirect_limit", 302),
                    _attempt(1, "ok", 200, size),
                ]
            },
            id="ok after a failed alias",
        ),
        pytest.param(
            "decoded",
            {
                "attempts": [
                    _attempt(0, "too_large", 200, 99),
                    _attempt(1, "ok", 200, 9),
                ]
            },
            id="decode failure after a failed alias",
        ),
    ],
)
def test_replay_keeps_a_consistent_pixmo_line(target, changes):
    _replay_edited(target, **changes)


@pytest.mark.parametrize(
    ("set_name", "outcome"),
    [
        (p4.COCO_FRESH, "F3"),
        (p4.COCO_FRESH, "F4:countbench"),
        (p4.COCO_FRESH, "F5"),
        (p4.COCO_FRESH, "F6"),
        (p4.COCO_FRESH, "available"),
        (p4.COCO_FRESH, "http_404"),
        (p4.COCO_FRESH, "timeout"),
        (p4.PIXMO_POINTS, "F3"),
        (p4.PIXMO_POINTS, "available"),
        (p4.PIXMO_POINTS, "lost"),
        (p4.PIXMO_POINTS, "http_200"),
        (p4.PIXMO_POINTS, "http_100"),
        (p4.PIXMO_POINTS, "http_000"),
    ],
)
def test_select_refuses_an_outcome_without_byte_facts(set_name, outcome):
    ids = _Ids()
    names = _names("c") if set_name in p4.COCO_SETS else _pixmo_names()
    candidates = _categories(set_name, names, ids)
    image_id = _key_sorted(candidates, names[0], 10)[0].item.image_id
    obtain = _Obtain({image_id: bench.Obtained(outcome)})
    with pytest.raises(p4.IntegrityError, match="without byte facts"):
        _select({set_name: candidates}, obtain)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dhash", "1" + "0" * 16),
        ("dhash", "0" * 15),
        ("dhash", "ABCDEF0123456789"),
        ("dhash", "0x00000000000001"),
        ("dhash", 12),
        ("sha256", "A" * 64),
        ("sha256", "0" * 63),
        ("size", True),
        ("size", 1000.0),
        ("size", "1000"),
        ("mean_gradient", True),
        ("mean_gradient", "0.125"),
        ("mean_gradient", math.nan),
        ("jpeg_bpp", math.inf),
        ("jpeg_bpp", False),
        ("jpeg_bpp", None),
    ],
)
def test_replay_refuses_malformed_byte_facts(key, value):
    candidates, overrides, references, _ = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    image_id = _tamper_targets(candidates)["coco in manifest"]
    lines = []
    for raw in selection.log.splitlines():
        line = json.loads(raw)
        if str(line["image_id"]) == image_id:
            line[key] = value
        lines.append(json.dumps(line, sort_keys=True, separators=(",", ":")))
    log = "\n".join(lines) + "\n"
    with pytest.raises(p4.IntegrityError, match="replay"):
        bench.replay(
            candidates, log, references, **_expect(candidates, references)
        )


def test_drop_counts_count_distinct_images_per_rule():
    log = "".join(
        json.dumps({"set": s, "image_id": i, "outcome": o}) + "\n"
        for s, i, o in [
            (p4.COCO_FRESH, 1, "F3"),
            (p4.COCO_PROMINENT, 1, "F3"),
            (p4.COCO_FRESH, 2, "F4:countbench"),
            (p4.PIXMO_POINTS, "a" * 64, "F4:pixmo-val"),
            (p4.PIXMO_POINTS, "b" * 64, "F6"),
            (p4.PIXMO_POINTS, "c" * 64, "available"),
            (p4.PIXMO_POINTS, "d" * 64, "timeout"),
        ]
    )
    assert bench.drop_counts(log) == {"F3": 1, "F4": 2, "F5": 0, "F6": 1}


def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _fixture_image():
    with Image.open(_FIXTURES / "dhash.png") as image:
        return image.convert("RGB")


def test_inspect_image_facts():
    data = (_FIXTURES / "dhash.png").read_bytes()
    facts = bench.inspect_image(data)
    image = p4.decode_rgb(data)
    assert facts.sha256 == hashlib.sha256(data).hexdigest()
    assert facts.size == len(data)
    assert facts.dhash == p4.difference_hash(image)
    stats = covariates.image_statistics(image)
    assert facts.mean_gradient == stats.mean_gradient
    assert facts.jpeg_bpp == stats.jpeg_bpp
    assert bench.inspect_image(b"not an image") is None


def test_obtain_pixmo_maps_fetch_results():
    data = (_FIXTURES / "dhash.png").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    ok = p4.AliasAttempt(1, _sha("b"), "ok", 200, len(data))
    miss = p4.AliasAttempt(0, _sha("a"), "timeout", None, 0)
    blocked = p4.AliasAttempt(1, _sha("b"), "blocked_address", None, 0)
    results = {
        sha: p4.ImageFetch(sha, (miss, ok), data),
        _pixmo_id(1): p4.ImageFetch(_pixmo_id(1), (miss, blocked), None),
        _pixmo_id(2): p4.ImageFetch(_pixmo_id(2), (ok,), b"garbage"),
    }
    obtain = bench.obtain_images(
        read_coco=lambda image_id: pytest.fail("no COCO read"),
        fetch_pixmo=results.__getitem__,
    )
    got = obtain(p4.Phase4Item(p4.PIXMO_POINTS, sha, "tree", 2))
    assert got == bench.Obtained(
        "ok", bench.inspect_image(data), attempts=(miss, ok)
    )
    failed = obtain(p4.Phase4Item(p4.PIXMO_MIXED, _pixmo_id(1), "tree", 2))
    assert failed == bench.Obtained("timeout", attempts=(miss, blocked))
    broken = obtain(p4.Phase4Item(p4.PIXMO_POINTS, _pixmo_id(2), "tree", 2))
    assert broken == bench.Obtained("decode_error", attempts=(ok,))


def test_obtain_coco_records_range_attempts_and_stops_on_integrity():
    data = (_FIXTURES / "dhash.png").read_bytes()

    def read(image_id):
        if image_id == 7:
            return data, 2
        raise p4.IntegrityError("unreadable")

    obtain = bench.obtain_images(
        read_coco=read, fetch_pixmo=lambda sha: pytest.fail("no PixMo fetch")
    )
    got = obtain(p4.Phase4Item(p4.COCO_FRESH, "7", "cup", 2))
    assert got == bench.Obtained(
        "ok", bench.inspect_image(data), range_attempts=2
    )
    with pytest.raises(p4.IntegrityError):
        obtain(p4.Phase4Item(p4.COCO_PROMINENT, "8", "cup", 2))


def test_reference_inventory_entries_and_coverage():
    image = _fixture_image()
    first = (_FIXTURES / "dhash.png").read_bytes()
    second = _png(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    inventory = bench.build_inventory(
        [("pixmo-val", second), ("countbench", first), ("pixmo-val", first)]
    )
    hashes = [hashlib.sha256(d).hexdigest() for d in (first, second)]
    assert inventory == tuple(
        sorted(
            [
                bench.InventoryEntry(
                    "countbench", hashes[0], bench.inspect_image(first).dhash
                ),
                bench.InventoryEntry(
                    "pixmo-val", hashes[0], bench.inspect_image(first).dhash
                ),
                bench.InventoryEntry(
                    "pixmo-val", hashes[1], bench.inspect_image(second).dhash
                ),
            ]
        )
    )
    bench.check_coverage(
        inventory, {"countbench": frozenset({hashes[0]}), "pixmo-val": 2}
    )
    text = bench.inventory_json(inventory)
    parsed = json.loads(text)
    assert (
        text
        == json.dumps(parsed, sort_keys=True, indent=1, ensure_ascii=True)
        + "\n"
    )
    assert parsed["entries"][0] == {
        "benchmark": "countbench",
        "sha256": hashes[0],
        "dhash": f"{inventory[0].dhash:016x}",
    }


def test_load_inventory_round_trips_and_refuses_bad_text():
    first = (_FIXTURES / "dhash.png").read_bytes()
    second = _png(_fixture_image().transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    inventory = bench.build_inventory(
        [("pixmo-val", second), ("countbench", first), ("pixmo-val", first)]
    )
    text = bench.inventory_json(inventory)
    assert bench.load_inventory(text) == inventory
    assert bench.load_inventory(bench.inventory_json(())) == ()
    entries = json.loads(text)["entries"]

    def render(rows):
        return json.dumps(
            {"entries": rows}, sort_keys=True, indent=1, ensure_ascii=True
        )

    bad = [
        render(entries) + " ",
        render(entries[::-1]) + "\n",
        render([*entries, entries[0]]) + "\n",
        render([{**entries[0], "dhash": entries[0]["dhash"].upper()}]) + "\n",
        render([{**entries[0], "dhash": "0" * 17}]) + "\n",
        render([{**entries[0], "sha256": "0" * 63}]) + "\n",
        render([{k: v for k, v in entries[0].items() if k != "sha256"}]) + "\n",
        render([{**entries[0], "extra": 1}]) + "\n",
        render([{**entries[0], "benchmark": 3}]) + "\n",
        "[]\n",
        "not json",
    ]
    for text in bad:
        with pytest.raises(p4.IntegrityError, match="inventory"):
            bench.load_inventory(text)


def test_an_unknown_set_name_is_refused():
    log = json.dumps({"set": "coco-stale", "image_id": 1, "outcome": "F3"})
    with pytest.raises(ValueError, match="coco-stale"):
        bench.drop_counts(log + "\n")
    candidates, overrides, references, _ = _planted()
    selection = _select(candidates, _Obtain(overrides), references)
    edited = selection.log.replace(p4.COCO_FRESH, "coco-stale", 1)
    with pytest.raises(p4.IntegrityError, match="replay"):
        bench.replay(
            candidates, edited, references, **_expect(candidates, references)
        )


def test_inventory_coverage_mismatch_stops_the_fetch():
    first = (_FIXTURES / "dhash.png").read_bytes()
    inventory = bench.build_inventory(
        [("countbench", first), ("pixmo-val", first)]
    )
    digest = hashlib.sha256(first).hexdigest()
    wrong = [
        {"countbench": frozenset({digest, "f" * 64}), "pixmo-val": 1},
        {"countbench": frozenset(), "pixmo-val": 1},
        {"countbench": frozenset({digest}), "pixmo-val": 2},
        {"countbench": frozenset({digest})},
        {"countbench": frozenset({digest}), "pixmo-val": 1, "pixmo-test": 0},
    ]
    for expected in wrong:
        with pytest.raises(p4.IntegrityError, match="coverage"):
            bench.check_coverage(inventory, expected)
    with pytest.raises(p4.IntegrityError, match="undecodable"):
        bench.build_inventory([("countbench", b"not an image")])


def test_covariate_hashes_reads_the_committed_image_keys(tmp_path):
    path = tmp_path / "countbench.json"
    path.write_text(
        json.dumps({"metrics": {"images": {"a" * 64: {}, "b" * 64: {}}}}),
        encoding="utf-8",
    )
    assert bench.covariate_hashes(path) == frozenset({"a" * 64, "b" * 64})


def test_audit_sample_takes_ten_per_count_in_audit_key_order():
    ids = _Ids()
    candidates = _categories(p4.PIXMO_POINTS, _pixmo_names(), ids)
    selection = _select({p4.PIXMO_POINTS: candidates})
    manifest = _manifest(selection, p4.PIXMO_POINTS)
    sample = bench.audit_sample(selection.manifests[p4.PIXMO_POINTS])
    assert len(sample) == 10 * 10
    for count in range(1, 11):
        chosen = [item for item in sample if item["count"] == count]
        pool = [
            item
            for item in _items(manifest, count=count)
            if item["boundary" if count == 1 else "ranking"]
        ]
        pool.sort(key=lambda i: p4.audit_key(i["image_id"], i["category"]))
        assert chosen == pool[:10]
    assert [i["count"] for i in sample] == sorted(i["count"] for i in sample)


@pytest.mark.parametrize("count", [1, 2, 10])
def test_audit_sample_refuses_a_short_or_unavailable_manifest(count):
    ids = _Ids()
    candidates = _categories(p4.PIXMO_POINTS, _pixmo_names(), ids)
    selection = _select({p4.PIXMO_POINTS: candidates})
    manifest = _manifest(selection, p4.PIXMO_POINTS)
    unavailable = dict(manifest, status="unavailable")
    with pytest.raises(ValueError, match="available"):
        bench.audit_sample(json.dumps(unavailable))
    role = "boundary" if count == 1 else "ranking"
    pool = [i for i in manifest["items"] if i["count"] == count and i[role]]
    pool.sort(key=lambda i: p4.audit_key(i["image_id"], i["category"]))
    dropped = {id(i) for i in pool[9:]}
    short = dict(
        manifest, items=[i for i in manifest["items"] if id(i) not in dropped]
    )
    with pytest.raises(ValueError, match=f"count {count}"):
        bench.audit_sample(json.dumps(short))
