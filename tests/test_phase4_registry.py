import dataclasses
import hashlib
import http.server
import io
import pathlib
import re
import socket
import threading
import time
import urllib.request
import zipfile

import huggingface_hub
import numpy as np
from PIL import Image
import pytest

from clipfam import phase3_registry as p3
from clipfam import phase4_registry as p4

_HEX40 = re.compile("[0-9a-f]{40}")
_HEX64 = re.compile("[0-9a-f]{64}")
_SHA_A = "a" * 64
_FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "phase4"


def _hub_pins():
    return (*p4.COCO_FILES, *p4.PIXMO_POINTS_FILES)


def test_pins_are_full_revisions_and_lfs_hashes():
    for pin in _hub_pins():
        assert _HEX40.fullmatch(pin.revision), pin.filename
        assert pin.sha256 is not None
        assert _HEX64.fullmatch(pin.sha256), pin.filename
        assert pin.repo_type == "dataset"
        assert pin.size > 0
    assert _HEX40.fullmatch(p4.PIXMO_COUNT.revision)
    for reference in p4.REFERENCE_FILES:
        assert _HEX64.fullmatch(reference.sha256), reference.name
        assert reference.size > 0


def test_every_pinned_file_has_the_memo_size_and_hash():
    assert [(pin.filename, pin.size, pin.sha256) for pin in p4.COCO_FILES] == [
        (
            "annotations_trainval2017.zip",
            252_907_541,
            "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        ),
        (
            "train2017.zip",
            19_336_861_798,
            "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929",
        ),
        (
            "val2017.zip",
            815_585_330,
            "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        ),
    ]
    assert [
        (pin.filename, pin.size, pin.sha256) for pin in p4.PIXMO_POINTS_FILES
    ] == [
        (
            "data/train-00000-of-00002.parquet",
            129_576_317,
            "593831aff098c9bb3cd5bd74bfb05e3b319c0382f858d9d37b85de1a87813688",
        ),
        (
            "data/train-00001-of-00002.parquet",
            68_760_454,
            "083a308df3fcea2fd6312c66d489ce2d8c300de26d8249e3f14387f3e8b62c8c",
        ),
    ]
    assert [(ref.name, ref.size, ref.sha256) for ref in p4.REFERENCE_FILES] == [
        (
            "image_data.json.zip",
            1_780_854,
            "b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a",
        ),
        (
            "tallyqa.zip",
            5_691_198,
            "e805199fa25c91d2f9df964920c6c36ce8d6cb941c970176f38a92f971bab5ea",
        ),
    ]


def test_pins_copy_the_memo_values():
    coco = {pin.filename: pin for pin in p4.COCO_FILES}
    assert coco["val2017.zip"] == p3.HubFile(
        "pcuenq/coco-2017-mirror",
        "a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe",
        "val2017.zip",
        815_585_330,
        "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        "dataset",
    )
    assert coco["train2017.zip"].size == 19_336_861_798
    assert coco["annotations_trainval2017.zip"].size == 252_907_541
    assert {
        "train2017": coco["train2017.zip"],
        "val2017": coco["val2017.zip"],
    } == p4.COCO_ZIPS
    assert [pin.filename for pin in p4.PIXMO_POINTS_FILES] == [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    assert {pin.revision for pin in p4.PIXMO_POINTS_FILES} == {
        "2b5c6931e790e00ae00d4a2857e5f95d88f09a66"
    }
    assert (
        p3.RepoPin(
            "allenai/pixmo-count", "ebf51cf70e45d12374e64d475862e4f8d21d31d0"
        )
        == p4.PIXMO_COUNT
    )
    assert [(ref.name, ref.size) for ref in p4.REFERENCE_FILES] == [
        ("image_data.json.zip", 1_780_854),
        ("tallyqa.zip", 5_691_198),
    ]
    assert [ref.url for ref in p4.REFERENCE_FILES] == [
        "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/"
        "image_data.json.zip",
        "https://raw.githubusercontent.com/manoja328/TallyQA_dataset/"
        "7985e2aab34a056fa90dd601d2009c0287a1db91/tallyqa.zip",
    ]
    assert (
        p3.HubFile(
            "allenai/pixmo-count",
            "ebf51cf70e45d12374e64d475862e4f8d21d31d0",
            "data/train-00000-of-00001.parquet",
            5_117_597,
            None,
            "dataset",
        )
        == p4.PIXMO_COUNT_TRAIN
    )


def test_constants_follow_the_memo():
    assert (p4.COUNT_MIN, p4.COUNT_MAX) == (2, 10)
    assert (p4.QUOTA_CAP, p4.QUOTA_FLOOR, p4.BOUNDARY_FACTOR) == (30, 10, 3)
    assert p4.MIN_CATEGORIES == 10
    assert p4.DHASH_MAX_DISTANCE == 4
    assert p4.PROBE_FOLDS == 5
    assert p4.AUDIT_PER_COUNT == 10
    assert p4.PROMINENCE_HIGH == 0.05
    assert p4.PROMINENCE_LOW == 0.02
    assert p4.FETCH_CONNECT_TIMEOUT_S == 10
    assert p4.FETCH_TIMEOUT_S == 20
    assert p4.FETCH_MAX_BYTES == 10_000_000
    assert p4.FETCH_MAX_REDIRECTS == 5
    assert p4.FETCH_CONCURRENCY == 16
    assert p4.FETCH_PER_HOST == 2
    assert p4.COCO_RANGE_ATTEMPTS == 3
    assert p4.COCO_RANGE_TIMEOUT_S == 60
    assert p4.FETCH_HEADERS == {
        "User-Agent": "Mozilla/5.0 (compatible; image-dataset-fetch/1.0)",
        "Accept": "*/*",
    }


def test_walk_targets_and_abandon_floors():
    assert [p4.cell_need(n) for n in range(1, 11)] == [90, 90] + [30] * 8
    assert [p4.cell_floor(n) for n in range(1, 11)] == [30, 30] + [10] * 8
    for bad in (0, 11):
        with pytest.raises(ValueError, match="count"):
            p4.cell_need(bad)
        with pytest.raises(ValueError, match="count"):
            p4.cell_floor(bad)


def test_sets_are_walked_in_the_memo_order():
    assert p4.SET_ORDER == (
        "coco-fresh",
        "pixmo-points",
        "coco-prominent",
        "pixmo-mixed",
    )
    assert p4.PRIMARY_SETS == ("coco-fresh", "pixmo-points")
    assert p4.PRE_ELIGIBLE_CATEGORIES == {
        "coco-fresh": 24,
        "pixmo-points": 16,
        "coco-prominent": 17,
        "pixmo-mixed": 26,
    }


def _quota(available):
    ranking = min(available[1:])
    return min(
        p4.QUOTA_CAP,
        ranking,
        available[0] // p4.BOUNDARY_FACTOR,
        available[1] // p4.BOUNDARY_FACTOR,
    )


@pytest.mark.parametrize("benchmark", ["coco-fresh", "pixmo-points"])
def test_quota_tables_obey_the_quota_rule(benchmark):
    table = p4.QUOTA_TABLES[benchmark]
    assert len(table) == p4.PRE_ELIGIBLE_CATEGORIES[benchmark]
    for category, row in table.items():
        assert len(row.available) == 10, category
        assert row.quota == _quota(row.available), category
        assert row.quota >= p4.QUOTA_FLOOR, category


def test_quota_tables_give_the_memo_totals():
    coco = p4.QUOTA_TABLES["coco-fresh"]
    pixmo = p4.QUOTA_TABLES["pixmo-points"]
    assert sum(row.quota for row in coco.values()) == 515
    assert sum(row.quota for row in pixmo.values()) * 9 == 3_105
    assert coco["person"].available == (
        15_609,
        6_503,
        3_517,
        2_277,
        1_622,
        1_212,
        949,
        812,
        718,
        666,
    )
    assert coco["cow"].quota == 23
    assert pixmo["shirt"].available[-1] == 10
    assert pixmo["car"].quota == 26
    assert set(pixmo) <= set(p4.PIXMO_ALLOWLIST)


def test_allowlist_has_26_entries_and_disjoint_label_forms():
    assert len(p4.PIXMO_ALLOWLIST) == 26
    assert len(set(p4.PIXMO_ALLOWLIST)) == 26
    assert len(p4.PIXMO_LABEL_FORMS) == 52
    assert set(p4.PIXMO_LABEL_FORMS.values()) == set(p4.PIXMO_ALLOWLIST)
    for category in p4.PIXMO_ALLOWLIST:
        singular, plural = p4.pixmo_label_forms(category)
        assert singular == category
        assert plural != singular
        assert p4.PIXMO_LABEL_FORMS[singular] == category
        assert p4.PIXMO_LABEL_FORMS[plural] == category


def test_label_plurals_use_the_two_exceptions():
    assert p4.pixmo_label_forms("person") == ("person", "people")
    assert p4.pixmo_label_forms("fish") == ("fish", "fishes")
    assert p4.pixmo_label_forms("tree") == ("tree", "trees")
    assert "persons" not in p4.PIXMO_LABEL_FORMS
    assert "fishs" not in p4.PIXMO_LABEL_FORMS
    with pytest.raises(ValueError, match="allowlist"):
        p4.pixmo_label_forms("wheel")


@pytest.mark.parametrize(
    ("category", "phrase"),
    [
        ("book", "books"),
        ("person", "people"),
        ("sheep", "sheep"),
        ("broccoli", "broccoli"),
        ("fish", "fish"),
        ("knife", "knives"),
        ("wine glass", "wine glasses"),
        ("shoe", "shoes"),
    ],
)
def test_prompt_plurals(category, phrase):
    assert p4.prompt_plural(category) == phrase


def test_coco_key_is_pinned():
    assert p4.coco_key(139, "person") == (
        "b6523c113e1d602bbda082139d38b04e89d1aca0da6597abe7080f60e0f63728"
    )
    assert p4.coco_key(0, "wine glass") == (
        "78748778e3dcfc449556541c3d01ad0c807e5fe33533913ae5db7b5eef2492f6"
    )
    with pytest.raises(ValueError, match="image id"):
        p4.coco_key(-1, "person")
    with pytest.raises(ValueError, match="category"):
        p4.coco_key(139, "")


def test_pixmo_key_is_pinned_for_both_pixmo_sets():
    assert p4.pixmo_key(_SHA_A, "person") == (
        "8d804eea7eb080e875e239efa2d3f4af443f0284e97439e53ce0d2de1e6f212c"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        p4.pixmo_key("A" * 64, "person")
    assert p4.item_key("pixmo-mixed", _SHA_A, "person") == p4.pixmo_key(
        _SHA_A, "person"
    )
    assert p4.item_key("pixmo-points", _SHA_A, "person") == p4.pixmo_key(
        _SHA_A, "person"
    )
    assert p4.item_key("coco-prominent", "139", "person") == p4.coco_key(
        139, "person"
    )
    with pytest.raises(ValueError, match="benchmark"):
        p4.item_key("countbench", "139", "person")


def test_fold_and_audit_keys_are_pinned():
    assert p4.fold_of("139") == 1
    assert p4.fold_of(_SHA_A) == 1
    assert p4.fold_of("42") == 2
    assert p4.audit_key(_SHA_A, "fish") == (
        "3f0f7118bc0c2ad999e46702837e3758aedf9d4118208368294202fd6acf3f3e"
    )
    assert p4.url_sha256("https://example.com/a.jpg") == (
        "276a1ac00ba4f0ea47eeeafca24284f41bc78dc593af1f048615aceba44ab9d9"
    )


def test_phase4_item_validates_and_carries_its_key():
    item = p4.Phase4Item("coco-fresh", "139", "person", 2)
    assert item.key == p4.coco_key(139, "person")
    pixmo = p4.Phase4Item("pixmo-points", _SHA_A, "fish", 10)
    assert pixmo.key == p4.pixmo_key(_SHA_A, "fish")
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.count = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("countbench", "139", "person", 2), "benchmark"),
        (("coco-fresh", "0139", "person", 2), "image id"),
        (("coco-fresh", _SHA_A, "person", 2), "image id"),
        (("pixmo-points", "139", "person", 2), "SHA-256"),
        (("pixmo-points", _SHA_A, "wheel", 2), "allowlist"),
        (("coco-fresh", "139", "", 2), "category"),
        (("coco-fresh", "139", "person", 0), "count"),
        (("coco-fresh", "139", "person", 11), "count"),
    ],
)
def test_phase4_item_rejects_invalid_fields(args, message):
    with pytest.raises(ValueError, match=message):
        p4.Phase4Item(*args)


def _encoded(image, image_format, **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, image_format, **kwargs)
    return buffer.getvalue()


def test_decode_returns_an_rgb_image():
    data = _encoded(Image.new("L", (5, 3), 128), "PNG")
    image = p4.decode_rgb(data)
    assert image.mode == "RGB"
    assert image.size == (5, 3)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not an image",
        _encoded(Image.new("RGB", (64, 64), (10, 200, 30)), "JPEG")[:200],
    ],
    ids=["empty", "garbage", "truncated"],
)
def test_decode_rejects_unreadable_bytes(data):
    with pytest.raises(p4.DecodeError):
        p4.decode_rgb(data)


def test_decode_rejects_a_decompression_bomb_warning(monkeypatch):
    data = _encoded(Image.new("RGB", (40, 30)), "PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1_000)
    with pytest.raises(p4.DecodeError, match="decompression bomb"):
        p4.decode_rgb(data)


def test_difference_hash_is_pinned_on_the_fixture():
    image = p4.decode_rgb((_FIXTURES / "dhash.png").read_bytes())
    assert p4.difference_hash(image) == 0x23D29E3C24343BBB


def test_difference_hash_is_stable_under_reencoding():
    image = p4.decode_rgb((_FIXTURES / "dhash.png").read_bytes())
    reencoded = p4.decode_rgb(_encoded(image, "JPEG", quality=90))
    distance = p4.hamming(
        p4.difference_hash(image), p4.difference_hash(reencoded)
    )
    assert distance <= p4.DHASH_MAX_DISTANCE
    assert p4.near_duplicate(
        p4.difference_hash(image), p4.difference_hash(reencoded)
    )


def test_difference_hash_bits_are_row_major_most_significant_first():
    pixels = np.zeros((8, 9), dtype=np.uint8)
    pixels[0, 0] = 255
    image = Image.fromarray(pixels, "L").convert("RGB")
    assert p4.difference_hash(image) == 1 << 63
    pixels = np.zeros((8, 9), dtype=np.uint8)
    pixels[7, 7] = 255
    image = Image.fromarray(pixels, "L").convert("RGB")
    assert p4.difference_hash(image) == 1


def test_near_duplicate_threshold_is_inclusive():
    assert p4.hamming(0b1111, 0) == 4
    assert p4.near_duplicate(0b1111, 0)
    assert not p4.near_duplicate(0b11111, 0)


def _stored_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("val2017/", b"")
        archive.writestr(
            "val2017/000000000139.jpg",
            _encoded(Image.new("RGB", (8, 8), (1, 2, 3)), "JPEG"),
            compress_type=zipfile.ZIP_STORED,
        )
        archive.writestr(
            "val2017/notes.txt",
            b"stored text " * 20,
            compress_type=zipfile.ZIP_STORED,
        )
        archive.writestr(
            "deflated.txt", b"z" * 500, compress_type=zipfile.ZIP_DEFLATED
        )
    return buffer.getvalue()


class _Reader:
    def __init__(self, data, *, fail_calls=(), corrupt=False, short=False):
        self.data = data
        self.calls = 0
        self.fail_calls = set(fail_calls)
        self.corrupt = corrupt
        self.short = short

    def __call__(self, start, length):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise OSError("connection reset")
        chunk = self.data[start : start + length]
        if length > 30 and self.corrupt:
            chunk = bytes([chunk[0] ^ 0xFF]) + chunk[1:]
        if length > 30 and self.short:
            chunk = chunk[:-1]
        return chunk


def test_zip_members_lists_the_central_directory():
    data = _stored_zip()
    members = p4.zip_members(_Reader(data), len(data))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            member = members[info.filename]
            assert member.header_offset == info.header_offset
            assert member.size == info.file_size
            assert member.crc32 == info.CRC
            assert member.compress_type == info.compress_type


@pytest.mark.parametrize(
    "name", ["val2017/000000000139.jpg", "val2017/notes.txt"]
)
def test_read_stored_member_equals_the_zipfile_read(name):
    data = _stored_zip()
    members = p4.zip_members(_Reader(data), len(data))
    payload, attempts = p4.read_stored_member(_Reader(data), members[name])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert payload == archive.read(name)
    assert attempts == 1


def test_read_stored_member_retries_a_failed_range_read():
    data = _stored_zip()
    member = p4.zip_members(_Reader(data), len(data))["val2017/notes.txt"]
    reader = _Reader(data, fail_calls={1, 3})
    payload, attempts = p4.read_stored_member(reader, member)
    assert payload == b"stored text " * 20
    assert attempts == 3


@pytest.mark.parametrize(
    "reader_kwargs",
    [{"corrupt": True}, {"short": True}, {"fail_calls": set(range(1, 99))}],
    ids=["crc", "size", "error"],
)
def test_read_stored_member_stops_after_three_attempts(reader_kwargs):
    data = _stored_zip()
    member = p4.zip_members(_Reader(data), len(data))["val2017/notes.txt"]
    reader = _Reader(data, **reader_kwargs)
    with pytest.raises(p4.IntegrityError, match="3 attempts"):
        p4.read_stored_member(reader, member)
    assert p4.COCO_RANGE_ATTEMPTS == 3


def test_read_stored_member_refuses_a_compressed_member():
    data = _stored_zip()
    member = p4.zip_members(_Reader(data), len(data))["deflated.txt"]
    reader = _Reader(data)
    with pytest.raises(p4.IntegrityError, match="not stored"):
        p4.read_stored_member(reader, member)
    assert reader.calls == 0


_IMAGE_A = b"image a bytes"
_IMAGE_B = b"image b bytes, different"
_HOLD_S = 0.3


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, status, body=b"", headers=()):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        server = self.server
        with server.lock:
            server.requests.append((self.path, dict(self.headers.items())))
        parts = self.path.split("?")[0].strip("/").split("/")
        route = getattr(self, f"_route_{parts[0]}")
        route(*parts[1:])

    def _route_img(self, name):
        self._send(200, {"a": _IMAGE_A, "b": _IMAGE_B}[name])

    def _route_status(self, code):
        self._send(int(code), b"error page")

    def _route_big(self, size):
        self._send(200, b"x" * int(size))

    def _route_slow(self):
        time.sleep(2)
        self._send(200, _IMAGE_A)

    def _route_stall(self):
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b"y" * 10)
        self.wfile.flush()
        time.sleep(2)

    def _route_drip(self):
        head = b"HTTP/1.0 200 OK\r\nX-Pad: " + b"p" * 60 + b"\r\n"
        response = head + b"Content-Length: 13\r\n\r\n" + _IMAGE_A
        for value in response:
            self.wfile.write(bytes([value]))
            time.sleep(0.05)

    def _route_late(self):
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.flush()
        time.sleep(0.3)
        self.wfile.write(b"y" * 10)
        self.wfile.flush()
        time.sleep(2)

    def _route_short(self):
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b"y" * 10)
        self.close_connection = True

    def _route_redirect(self, remaining):
        if int(remaining) == 0:
            self._send(302, headers=[("Location", "/img/a")])
        else:
            target = f"/redirect/{int(remaining) - 1}"
            self._send(302, headers=[("Location", target)])

    def _route_to(self, host):
        self._send(302, headers=[("Location", f"http://{host}/x")])

    def _route_down(self, remaining):
        if int(remaining) == 0:
            port = self.server.server_address[1]
            target = f"http://127.0.0.1:{port}/img/a"
        else:
            target = f"/down/{int(remaining) - 1}"
        self._send(302, headers=[("Location", target)])

    def _route_cookie(self):
        self._send(
            302, headers=[("Set-Cookie", "session=1"), ("Location", "/img/a")]
        )

    def _route_ftp(self):
        self._send(302, headers=[("Location", "ftp://127.0.0.1/a")])

    def _route_drop(self):
        self.close_connection = True

    def _route_hold(self, name):
        server = self.server
        with server.lock:
            server.in_flight += 1
            server.max_in_flight = max(server.max_in_flight, server.in_flight)
        time.sleep(_HOLD_S)
        with server.lock:
            server.in_flight -= 1
        self._send(200, _held(name))

    def _route_blob(self, mode):
        data = self.server.blob
        header = self.headers.get("Range")
        if mode == "ranged" and header:
            start, end = (int(v) for v in header.split("=")[1].split("-"))
            self._send(
                206,
                data[start : end + 1],
                [("Content-Range", f"bytes {start}-{end}/{len(data)}")],
            )
        else:
            self._send(200, data)


def _held(name):
    return f"held image {name}".encode()


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


@pytest.fixture(scope="module")
def stub():
    server = _Server(("127.0.0.1", 0), _Handler)
    server.lock = threading.Lock()
    server.blob = _stored_zip()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def base(stub):
    stub.requests = []
    stub.in_flight = 0
    stub.max_in_flight = 0
    return f"http://127.0.0.1:{stub.server_address[1]}"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


_FAST = p4.FetchLimits(connect_timeout=1, timeout=0.5, max_bytes=1_000)
_PATIENT = p4.FetchLimits(connect_timeout=5, timeout=5, max_bytes=1_000)


def test_fetch_limits_default_to_the_memo_constants():
    assert p4.FetchLimits() == p4.FetchLimits(
        connect_timeout=10, timeout=20, max_bytes=10_000_000, max_redirects=5
    )


def test_http_range_reader_reads_a_member_by_range(base, stub):
    read_range = p4.http_range_reader(f"{base}/blob/ranged")
    members = p4.zip_members(read_range, len(stub.blob))
    payload, attempts = p4.read_stored_member(
        read_range, members["val2017/notes.txt"]
    )
    assert payload == b"stored text " * 20
    assert attempts == 1


def test_http_range_reader_refuses_a_full_answer(base):
    read_range = p4.http_range_reader(f"{base}/blob/full")
    with pytest.raises(OSError, match="200"):
        read_range(0, 10)


def test_alias_ok_when_status_200_and_hash_match(base):
    attempt = p4.fetch_alias(
        f"{base}/img/a", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("ok", 200)
    assert attempt.received == len(_IMAGE_A)
    assert attempt.data == _IMAGE_A


def test_alias_sends_only_the_two_pinned_headers(base, stub):
    p4.fetch_alias(
        f"{base}/img/a", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    ((path, headers),) = stub.requests
    assert path == "/img/a"
    assert {name.lower() for name in headers} == {
        "host",
        "user-agent",
        "accept",
    }
    assert headers["User-Agent"] == p4.FETCH_HEADERS["User-Agent"]
    assert headers["Accept"] == "*/*"


def test_alias_percent_encodes_non_ascii_and_keeps_escapes(base, stub):
    url = f"{base}/img/a?q=grün x&r=%2F"
    attempt = p4.fetch_alias(
        url, _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert attempt.outcome == "ok"
    ((path, _),) = stub.requests
    assert path == "/img/a?q=gr%C3%BCn%20x&r=%2F"


@pytest.mark.parametrize("code", [404, 403, 500])
def test_alias_http_status_outcome(base, code):
    attempt = p4.fetch_alias(
        f"{base}/status/{code}",
        _sha(_IMAGE_A),
        limits=_FAST,
        allow_loopback=True,
    )
    assert (attempt.outcome, attempt.status) == (f"http_{code}", code)
    assert attempt.data is None


def test_alias_hash_mismatch(base):
    attempt = p4.fetch_alias(
        f"{base}/img/b", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("hash_mismatch", 200)
    assert attempt.received == len(_IMAGE_B)
    assert attempt.data is None


def test_alias_size_cap_is_inclusive(base):
    body = b"x" * _FAST.max_bytes
    ok = p4.fetch_alias(
        f"{base}/big/{len(body)}", _sha(body), limits=_FAST, allow_loopback=True
    )
    assert ok.outcome == "ok"
    large = p4.fetch_alias(
        f"{base}/big/{len(body) + 500}",
        _sha(body),
        limits=_FAST,
        allow_loopback=True,
    )
    assert (large.outcome, large.status) == ("too_large", 200)
    assert large.received == _FAST.max_bytes + 1
    assert large.data is None


def test_alias_timeout_before_the_answer(base):
    start = time.monotonic()
    attempt = p4.fetch_alias(
        f"{base}/slow", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status, attempt.received) == (
        "timeout",
        None,
        0,
    )
    assert time.monotonic() - start < 1.5


def test_alias_timeout_while_streaming_the_body(base):
    attempt = p4.fetch_alias(
        f"{base}/stall", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("timeout", 200)
    assert attempt.received == 10


def test_alias_deadline_covers_a_dripped_header(base):
    start = time.monotonic()
    attempt = p4.fetch_alias(
        f"{base}/drip", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("timeout", None)
    assert time.monotonic() - start < 1.5


def test_alias_deadline_covers_a_late_body_stall(base):
    start = time.monotonic()
    attempt = p4.fetch_alias(
        f"{base}/late", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status, attempt.received) == (
        "timeout",
        200,
        10,
    )
    assert time.monotonic() - start < _FAST.timeout + 0.2


def test_alias_deadline_covers_a_slow_resolver(monkeypatch):
    def slow_lookup(*args, **kwargs):
        time.sleep(2)
        raise OSError("resolver gave up")

    monkeypatch.setattr(p4.socket, "getaddrinfo", slow_lookup)
    start = time.monotonic()
    attempt = p4.fetch_alias("http://slow.test/x", _sha(_IMAGE_A), limits=_FAST)
    assert (attempt.outcome, attempt.status) == ("timeout", None)
    assert time.monotonic() - start < _FAST.timeout + 0.2


def test_alias_truncated_body_is_a_connection_error(base):
    attempt = p4.fetch_alias(
        f"{base}/short", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("connection_error", 200)
    assert attempt.received == 10


def test_alias_follows_at_most_five_redirects(base):
    ok = p4.fetch_alias(
        f"{base}/redirect/4", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert ok.outcome == "ok"
    limited = p4.fetch_alias(
        f"{base}/redirect/5", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (limited.outcome, limited.status) == ("redirect_limit", 302)
    assert limited.received == 0


@pytest.mark.parametrize("path_or_url", ["/ftp", "ftp://127.0.0.1/a", "/drop"])
def test_alias_connection_error(base, path_or_url):
    url = path_or_url if "://" in path_or_url else f"{base}{path_or_url}"
    attempt = p4.fetch_alias(
        url, _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert attempt.outcome == "connection_error"
    assert attempt.data is None


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "::1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "fe80::1",
        "224.0.0.1",
        "0.0.0.0",
        "::",
        "240.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "100.64.0.1",
        "2002:7f00:1::",
        "64:ff9b::a00:1",
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",
        "2001:0:0a00:0001::f7f7:f7f7",
        "::ffff:0:127.0.0.1",
        "::7f00:1",
        "4000::1",
        "2002:5db8:d822::",
        "64:ff9b::5db8:d822",
        "64:ff9b:1::5db8:d822",
        "fd00::1",
    ],
)
def test_check_address_refuses_non_public_addresses(address):
    with pytest.raises(p4.BlockedAddressError):
        p4.check_address(address)


def test_check_address_accepts_public_and_opt_in_loopback():
    p4.check_address("8.8.8.8")
    p4.check_address("93.184.216.34")
    p4.check_address("2001:4860:4860::8888")
    p4.check_address("2606:2800:220:1:248:1893:25c8:1946")
    p4.check_address("127.0.0.1", allow_loopback=True)
    p4.check_address("::1", allow_loopback=True)
    with pytest.raises(p4.BlockedAddressError):
        p4.check_address("10.0.0.1", allow_loopback=True)


def test_follow_redirect_refuses_https_to_http():
    assert p4.follow_redirect("https://a.test/x", "/y") == "https://a.test/y"
    assert p4.follow_redirect("http://a.test/x", "https://b.test/y") == (
        "https://b.test/y"
    )
    with pytest.raises(p4.BlockedAddressError, match="https to http"):
        p4.follow_redirect("https://a.test/x", "http://a.test/y")


def test_alias_refuses_loopback_by_default(base, stub):
    attempt = p4.fetch_alias(f"{base}/img/a", _sha(_IMAGE_A), limits=_FAST)
    assert (attempt.outcome, attempt.status) == ("blocked_address", None)
    assert stub.requests == []


@pytest.mark.parametrize("host", ["10.0.0.1", "169.254.169.254"])
def test_alias_refuses_a_non_public_target(host):
    attempt = p4.fetch_alias(f"http://{host}/x", _sha(_IMAGE_A), limits=_FAST)
    assert attempt.outcome == "blocked_address"


@pytest.mark.parametrize("host", ["10.0.0.1", "169.254.169.254"])
def test_alias_refuses_a_redirect_to_a_non_public_target(base, host):
    attempt = p4.fetch_alias(
        f"{base}/to/{host}", _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )
    assert (attempt.outcome, attempt.status) == ("blocked_address", None)


def test_aliases_are_distinct_in_utf8_byte_order():
    urls = ["http://h/é", "http://h/z", "http://h/a", "http://h/z"]
    assert p4.pixmo_aliases(urls) == (
        "http://h/a",
        "http://h/z",
        "http://h/é",
    )


def test_fetch_image_tries_aliases_in_order_and_stops_at_the_first_ok(
    base, stub
):
    urls = [
        f"{base}/status/404",
        f"{base}/redirect/0",
        f"{base}/img/b",
        f"{base}/redirect/0",
    ]
    result = p4.fetch_image(
        _sha(_IMAGE_A), urls, limits=_FAST, allow_loopback=True
    )
    assert result.data == _IMAGE_A
    assert [(a.index, a.outcome) for a in result.attempts] == [
        (0, "hash_mismatch"),
        (1, "ok"),
    ]
    assert [path for path, _ in stub.requests] == [
        "/img/b",
        "/redirect/0",
        "/img/a",
    ]


def test_fetch_image_logs_every_failed_alias(base):
    urls = [f"{base}/status/404", f"{base}/status/410", f"{base}/img/b"]
    result = p4.fetch_image(
        _sha(_IMAGE_A), urls, limits=_FAST, allow_loopback=True
    )
    assert result.data is None
    assert [
        (a.index, a.url_sha256, a.outcome, a.status) for a in result.attempts
    ] == [
        (0, p4.url_sha256(urls[2]), "hash_mismatch", 200),
        (1, p4.url_sha256(urls[0]), "http_404", 404),
        (2, p4.url_sha256(urls[1]), "http_410", 410),
    ]


def test_fetch_images_caps_requests_per_host(base, stub):
    images = {_sha(_held(k)): [f"{base}/hold/{k}"] for k in range(6)}
    results = {
        result.image_sha256: result
        for result in p4.fetch_images(
            images.items(),
            limits=_PATIENT,
            allow_loopback=True,
            concurrency=16,
            per_host=2,
        )
    }
    assert set(results) == set(images)
    assert all(result.data is not None for result in results.values())
    assert stub.max_in_flight == 2
    assert len(stub.requests) == 6


def test_fetch_images_caps_requests_in_flight(base, stub):
    images = {_sha(_held(k)): [f"{base}/hold/{k}"] for k in range(6)}
    results = list(
        p4.fetch_images(
            images.items(),
            limits=_PATIENT,
            allow_loopback=True,
            concurrency=3,
            per_host=16,
        )
    )
    assert all(result.data is not None for result in results)
    assert stub.max_in_flight == 3


def test_hub_url_resolves_the_pinned_revision():
    pin = p4.COCO_ZIPS["val2017"]
    assert p4.hub_url(pin) == (
        "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/"
        "a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe/val2017.zip"
    )


@pytest.mark.network
def test_hub_metadata_matches_the_pins():
    api = huggingface_hub.HfApi(token=False)
    for pins in (p4.COCO_FILES, p4.PIXMO_POINTS_FILES):
        repo_id, revision = pins[0].repo_id, pins[0].revision
        info = api.repo_info(repo_id, revision=revision, repo_type="dataset")
        assert info.sha == revision
        entries = {
            entry.path: entry
            for entry in api.get_paths_info(
                repo_id,
                [pin.filename for pin in pins],
                revision=revision,
                repo_type="dataset",
            )
        }
        for pin in pins:
            entry = entries[pin.filename]
            assert entry.size == pin.size, pin.filename
            assert entry.lfs is not None
            assert entry.lfs.sha256 == pin.sha256, pin.filename
    count = p4.PIXMO_COUNT
    info = api.repo_info(
        count.repo_id, revision=count.revision, repo_type="dataset"
    )
    assert info.sha == count.revision
    train = p4.PIXMO_COUNT_TRAIN
    (entry,) = api.get_paths_info(
        train.repo_id,
        [train.filename],
        revision=train.revision,
        repo_type="dataset",
    )
    assert entry.size == train.size


@pytest.mark.network
@pytest.mark.parametrize(
    "reference", p4.REFERENCE_FILES, ids=lambda reference: reference.name
)
def test_reference_urls_serve_the_pinned_bytes(reference):
    with urllib.request.urlopen(reference.url, timeout=60) as response:
        data = response.read()
    assert len(data) == reference.size
    assert hashlib.sha256(data).hexdigest() == reference.sha256


@pytest.mark.network
def test_one_val2017_member_reads_by_range():
    pin = p4.COCO_ZIPS["val2017"]
    read_range = p4.http_range_reader(p4.hub_url(pin))
    members = p4.zip_members(read_range, pin.size)
    images = [name for name in members if name.endswith(".jpg")]
    assert len(images) == 5_000
    assert {members[name].compress_type for name in images} == {0}
    member = members["val2017/000000000139.jpg"]
    payload, attempts = p4.read_stored_member(read_range, member)
    assert len(payload) == member.size
    assert attempts == 1
    assert p4.decode_rgb(payload).mode == "RGB"


class _Resolver:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, host, port, *args, **kwargs):
        self.calls.append((host, port))
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in self.answers[host]
        ]


class _PlainContext:
    def __init__(self):
        self.server_hostnames = []

    def wrap_socket(self, sock, server_hostname):
        self.server_hostnames.append(server_hostname)
        return sock


@pytest.fixture
def resolver(monkeypatch):
    fake = _Resolver({"stub.test": ["127.0.0.1"]})
    monkeypatch.setattr(p4.socket, "getaddrinfo", fake)
    return fake


@pytest.fixture
def tls(monkeypatch):
    context = _PlainContext()
    monkeypatch.setattr(p4.ssl, "create_default_context", lambda: context)
    return context


def _stub_url(stub, scheme, path):
    return f"{scheme}://stub.test:{stub.server_address[1]}{path}"


def _local(url):
    return p4.fetch_alias(
        url, _sha(_IMAGE_A), limits=_FAST, allow_loopback=True
    )


def test_alias_explicit_port_zero_is_a_connection_error(base, resolver):
    attempt = _local("http://stub.test:0/img/a")
    assert attempt.outcome == "connection_error"
    assert resolver.calls == []


def test_alias_redirect_past_the_limit_wins_over_a_downgrade(
    base, stub, tls, resolver
):
    attempt = _local(_stub_url(stub, "https", "/down/5"))
    assert (attempt.outcome, attempt.status) == ("redirect_limit", 302)


def test_alias_refuses_an_https_to_http_redirect(base, stub, tls, resolver):
    attempt = _local(_stub_url(stub, "https", "/down/0"))
    assert (attempt.outcome, attempt.status) == ("blocked_address", None)
    assert [path for path, _ in stub.requests] == ["/down/0"]


def test_alias_resolves_once_per_hop(base, stub, resolver):
    attempt = _local(_stub_url(stub, "http", "/redirect/2"))
    assert attempt.outcome == "ok"
    assert resolver.calls == [("stub.test", stub.server_address[1])] * 4


def test_alias_refuses_a_mixed_public_and_private_answer(monkeypatch):
    fake = _Resolver({"mixed.test": ["93.184.216.34", "10.0.0.1"]})
    monkeypatch.setattr(p4.socket, "getaddrinfo", fake)
    attempt = p4.fetch_alias(
        "http://mixed.test/x", _sha(_IMAGE_A), limits=_FAST
    )
    assert (attempt.outcome, attempt.status) == ("blocked_address", None)
    assert fake.calls == [("mixed.test", 80)]


def test_alias_sends_the_host_name_in_host_and_sni(base, stub, tls, resolver):
    attempt = _local(_stub_url(stub, "https", "/img/a"))
    assert attempt.outcome == "ok"
    ((_, headers),) = stub.requests
    assert headers["Host"] == f"stub.test:{stub.server_address[1]}"
    assert tls.server_hostnames == ["stub.test"]


def test_alias_keeps_no_cookie_across_redirects(base, stub, resolver):
    attempt = _local(_stub_url(stub, "http", "/cookie"))
    assert attempt.outcome == "ok"
    assert [path for path, _ in stub.requests] == ["/cookie", "/img/a"]
    for _, headers in stub.requests:
        assert "cookie" not in {name.lower() for name in headers}
