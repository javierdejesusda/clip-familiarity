"""Pins, keys and fetch primitives of the Phase 4 study.

Every value is copied from the frozen Phase 4 design memo (sections 2.1, 3.2,
4 and 7). Nothing here may change after the first fetch of new data.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import http.client
import io
import ipaddress
import itertools
import re
import socket
import ssl
import struct
import threading
import time
from types import MappingProxyType
from typing import Any
from typing import cast
import urllib.parse
import urllib.request
import warnings
import zipfile
import zlib

import huggingface_hub
from PIL import Image

from clipfam import phase3_registry

COCO_SOURCE = "pcuenq/coco-2017-mirror"
COCO_REVISION = "a4cd8b69bd45a35e9a0a9c8692f3a7f4f23321fe"
COCO_FILES = tuple(
    phase3_registry.HubFile(
        COCO_SOURCE, COCO_REVISION, filename, size, sha256, "dataset"
    )
    for filename, size, sha256 in (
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
    )
)
"""COCO 2017 annotations and image zips of the pinned mirror."""
COCO_ZIPS = MappingProxyType(
    {"train2017": COCO_FILES[1], "val2017": COCO_FILES[2]}
)
"""Image zips by COCO split; their members are stored uncompressed."""

PIXMO_POINTS_SOURCE = "allenai/pixmo-points"
PIXMO_POINTS_REVISION = "2b5c6931e790e00ae00d4a2857e5f95d88f09a66"
PIXMO_POINTS_FILES = tuple(
    phase3_registry.HubFile(
        PIXMO_POINTS_SOURCE,
        PIXMO_POINTS_REVISION,
        filename,
        size,
        sha256,
        "dataset",
    )
    for filename, size, sha256 in (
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
    )
)
"""The official PixMo-Points table, URL-only with `image_sha256`."""
PIXMO_COUNT = phase3_registry.RepoPin(
    "allenai/pixmo-count", "ebf51cf70e45d12374e64d475862e4f8d21d31d0"
)
"""Official PixMo-Count, the identity reference of rules F2 and F3."""
PIXMO_COUNT_TRAIN = phase3_registry.HubFile(
    PIXMO_COUNT.repo_id,
    PIXMO_COUNT.revision,
    "data/train-00000-of-00001.parquet",
    5_117_597,
    None,
    "dataset",
)
"""The PixMo-Count train split; test and validation are pinned in Phase 3."""


@dataclasses.dataclass(frozen=True)
class ReferenceFile:
    """A reference table pinned by its source URL, size and content hash.

    Attributes:
        name: File name.
        size: Expected size in bytes.
        sha256: Expected SHA-256 hex digest of the file.
        url: Source URL that serves exactly these bytes.
    """

    name: str
    size: int
    sha256: str
    url: str


REFERENCE_FILES = (
    ReferenceFile(
        "image_data.json.zip",
        1_780_854,
        "b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a",
        "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/"
        "image_data.json.zip",
    ),
    ReferenceFile(
        "tallyqa.zip",
        5_691_198,
        "e805199fa25c91d2f9df964920c6c36ce8d6cb941c970176f38a92f971bab5ea",
        "https://raw.githubusercontent.com/manoja328/TallyQA_dataset/"
        "7985e2aab34a056fa90dd601d2009c0287a1db91/tallyqa.zip",
    ),
)
"""Visual Genome image data and the original TallyQA archive (F1, F2)."""

COCO_FRESH = "coco-fresh"
PIXMO_POINTS = "pixmo-points"
COCO_PROMINENT = "coco-prominent"
PIXMO_MIXED = "pixmo-mixed"
SET_ORDER = (COCO_FRESH, PIXMO_POINTS, COCO_PROMINENT, PIXMO_MIXED)
"""All four sets in walk order."""
PRIMARY_SETS = (COCO_FRESH, PIXMO_POINTS)
"""The decision sets; the other two are secondary."""
COCO_SETS = frozenset({COCO_FRESH, COCO_PROMINENT})
PIXMO_SETS = frozenset({PIXMO_POINTS, PIXMO_MIXED})
PRE_ELIGIBLE_CATEGORIES = MappingProxyType(
    {COCO_FRESH: 24, PIXMO_POINTS: 16, COCO_PROMINENT: 17, PIXMO_MIXED: 26}
)
"""Categories with `m_c >= 10` when every candidate counts as available."""

COUNT_MIN = 2
COUNT_MAX = 10
QUOTA_CAP = 30
QUOTA_FLOOR = 10
BOUNDARY_FACTOR = 3
MIN_CATEGORIES = 10
PROMINENCE_HIGH = 0.05
"""Minimum `cover` of a `coco-prominent` candidate cell."""
PROMINENCE_LOW = 0.02
"""Lower `cover` threshold of memo section 7; not a selection rule."""
DHASH_MAX_DISTANCE = 4
PROBE_FOLDS = 5
AUDIT_PER_COUNT = 10

FETCH_CONNECT_TIMEOUT_S = 10
FETCH_TIMEOUT_S = 20
FETCH_MAX_BYTES = 10_000_000
FETCH_MAX_REDIRECTS = 5
FETCH_CONCURRENCY = 16
FETCH_PER_HOST = 2
COCO_RANGE_ATTEMPTS = 3
FETCH_HEADERS = MappingProxyType(
    {
        "User-Agent": "Mozilla/5.0 (compatible; image-dataset-fetch/1.0)",
        "Accept": "*/*",
    }
)
"""The only request headers of a PixMo alias attempt besides Host."""


def _check_count(count: int) -> None:
    if not 1 <= count <= COUNT_MAX:
        raise ValueError(f"Invalid count {count}; expected 1..{COUNT_MAX}")


def cell_need(count: int) -> int:
    """Returns the walk target of a cell: where its walk stops.

    Args:
        count: Ground-truth count N of the cell, 1..10.

    Returns:
        `BOUNDARY_FACTOR * QUOTA_CAP` for N in 1, 2, else `QUOTA_CAP`.

    Raises:
        ValueError: The count is outside 1..10.
    """
    _check_count(count)
    return BOUNDARY_FACTOR * QUOTA_CAP if count <= COUNT_MIN else QUOTA_CAP


def cell_floor(count: int) -> int:
    """Returns the fewest available candidates a finished cell may hold.

    A cell that ends with fewer abandons its category.

    Args:
        count: Ground-truth count N of the cell, 1..10.

    Returns:
        `BOUNDARY_FACTOR * QUOTA_FLOOR` for N in 1, 2, else `QUOTA_FLOOR`.

    Raises:
        ValueError: The count is outside 1..10.
    """
    _check_count(count)
    return BOUNDARY_FACTOR * QUOTA_FLOOR if count <= COUNT_MIN else QUOTA_FLOOR


@dataclasses.dataclass(frozen=True)
class QuotaRow:
    """One row of a quota table of memo section 2.1.

    Attributes:
        quota: The quota `m_c` of the category.
        available: Candidates at counts 1..10, all counted as available.
    """

    quota: int
    available: tuple[int, ...]


QUOTA_TABLES = MappingProxyType(
    {
        COCO_FRESH: MappingProxyType(
            {
                "book": QuotaRow(
                    30, (1_253, 576, 311, 225, 165, 122, 94, 93, 100, 79)
                ),
                "bottle": QuotaRow(
                    30, (2_707, 1_138, 526, 365, 206, 147, 96, 92, 60, 57)
                ),
                "broccoli": QuotaRow(
                    30, (463, 217, 135, 113, 95, 66, 62, 43, 33, 45)
                ),
                "car": QuotaRow(
                    30, (2_351, 1_288, 798, 591, 449, 287, 230, 197, 155, 120)
                ),
                "carrot": QuotaRow(
                    30, (304, 169, 124, 115, 83, 74, 58, 67, 38, 33)
                ),
                "chair": QuotaRow(
                    30, (3_791, 1_703, 850, 537, 373, 228, 162, 117, 97, 75)
                ),
                "cup": QuotaRow(
                    30, (3_274, 1_355, 552, 309, 170, 107, 85, 58, 40, 41)
                ),
                "person": QuotaRow(
                    30,
                    (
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
                    ),
                ),
                "cow": QuotaRow(
                    23, (374, 169, 140, 78, 51, 45, 28, 32, 26, 23)
                ),
                "boat": QuotaRow(
                    22, (677, 255, 141, 85, 70, 55, 32, 44, 22, 25)
                ),
                "banana": QuotaRow(
                    20, (759, 195, 89, 72, 54, 41, 24, 30, 24, 20)
                ),
                "bowl": QuotaRow(
                    20, (2_856, 1_021, 417, 263, 103, 66, 45, 28, 22, 20)
                ),
                "cake": QuotaRow(
                    20, (1_368, 295, 104, 71, 32, 22, 22, 27, 21, 20)
                ),
                "kite": QuotaRow(
                    20, (724, 130, 61, 41, 56, 28, 20, 34, 26, 27)
                ),
                "umbrella": QuotaRow(
                    20, (1_278, 337, 166, 115, 68, 46, 35, 25, 26, 20)
                ),
                "donut": QuotaRow(
                    18, (417, 124, 65, 57, 46, 48, 18, 22, 20, 18)
                ),
                "sheep": QuotaRow(
                    18, (160, 122, 109, 55, 75, 41, 27, 26, 18, 23)
                ),
                "wine glass": QuotaRow(
                    18, (770, 336, 160, 117, 66, 54, 50, 27, 20, 18)
                ),
                "motorcycle": QuotaRow(
                    16, (1_130, 328, 130, 72, 58, 28, 38, 16, 32, 18)
                ),
                "orange": QuotaRow(
                    14, (465, 198, 133, 84, 51, 37, 35, 29, 20, 14)
                ),
                "apple": QuotaRow(
                    13, (410, 228, 132, 84, 39, 35, 32, 33, 17, 13)
                ),
                "bird": QuotaRow(
                    13, (994, 288, 128, 55, 43, 32, 25, 25, 17, 13)
                ),
                "elephant": QuotaRow(
                    10, (535, 312, 133, 63, 44, 25, 20, 23, 12, 10)
                ),
                "knife": QuotaRow(
                    10, (1_927, 510, 153, 105, 73, 42, 24, 23, 11, 10)
                ),
            }
        ),
        PIXMO_POINTS: MappingProxyType(
            {
                "building": QuotaRow(
                    30, (2_251, 576, 420, 263, 185, 148, 97, 71, 39, 36)
                ),
                "flower": QuotaRow(
                    30, (1_592, 302, 259, 211, 130, 114, 68, 61, 46, 43)
                ),
                "person": QuotaRow(
                    30, (3_019, 1_285, 818, 656, 462, 320, 268, 207, 170, 151)
                ),
                "shoe": QuotaRow(
                    30, (963, 1_153, 143, 302, 106, 136, 39, 68, 38, 32)
                ),
                "tree": QuotaRow(
                    30, (4_909, 1_321, 1_144, 902, 578, 453, 299, 243, 209, 147)
                ),
                "window": QuotaRow(
                    30, (3_735, 1_297, 765, 565, 345, 306, 203, 208, 122, 129)
                ),
                "car": QuotaRow(
                    26, (1_686, 369, 223, 158, 114, 70, 55, 47, 32, 26)
                ),
                "chair": QuotaRow(
                    23, (1_911, 535, 244, 196, 91, 65, 45, 37, 23, 28)
                ),
                "plant": QuotaRow(
                    23, (1_525, 296, 199, 135, 99, 70, 45, 52, 25, 23)
                ),
                "rock": QuotaRow(
                    23, (1_649, 329, 275, 185, 135, 96, 82, 51, 43, 23)
                ),
                "sign": QuotaRow(
                    17, (1_793, 276, 166, 100, 68, 43, 38, 27, 20, 17)
                ),
                "fish": QuotaRow(12, (615, 67, 55, 38, 23, 22, 14, 14, 19, 12)),
                "hat": QuotaRow(
                    11, (2_436, 453, 259, 138, 54, 54, 34, 32, 18, 11)
                ),
                "boat": QuotaRow(
                    10, (772, 132, 96, 41, 31, 25, 18, 14, 10, 11)
                ),
                "book": QuotaRow(
                    10, (979, 163, 98, 86, 42, 25, 12, 17, 18, 10)
                ),
                "shirt": QuotaRow(
                    10, (2_695, 493, 178, 93, 64, 25, 28, 18, 13, 10)
                ),
            }
        ),
    }
)
"""Pre-eligible categories of the primary sets with their quota rows."""

PIXMO_ALLOWLIST = (
    "person",
    "window",
    "tree",
    "shoe",
    "car",
    "book",
    "chair",
    "flower",
    "shirt",
    "building",
    "table",
    "plant",
    "rock",
    "dog",
    "plate",
    "bottle",
    "spoon",
    "sign",
    "pen",
    "hat",
    "helmet",
    "candle",
    "flag",
    "cat",
    "boat",
    "fish",
)
"""The 26 singular PixMo categories."""
_LABEL_PLURALS = MappingProxyType({"person": "people", "fish": "fishes"})


def pixmo_label_forms(category: str) -> tuple[str, str]:
    """Returns the two label forms that match a PixMo category.

    Args:
        category: Singular allowlist entry.

    Returns:
        The singular and its plural (singular plus 's', except 'people'
        and 'fishes').

    Raises:
        ValueError: The category is not on the allowlist.
    """
    if category not in PIXMO_ALLOWLIST:
        raise ValueError(f"Not on the PixMo allowlist: {category!r}")
    return category, _LABEL_PLURALS.get(category, f"{category}s")


PIXMO_LABEL_FORMS = MappingProxyType(
    {
        form: category
        for category in PIXMO_ALLOWLIST
        for form in pixmo_label_forms(category)
    }
)
"""Normalized label form to singular category."""
_PROMPT_PLURALS = MappingProxyType(
    {
        "person": "people",
        "sheep": "sheep",
        "broccoli": "broccoli",
        "fish": "fish",
        "knife": "knives",
        "wine glass": "wine glasses",
    }
)


def prompt_plural(category: str) -> str:
    """Returns the plural phrase of a category in zero-shot prompts.

    Args:
        category: COCO category name or PixMo allowlist entry.

    Returns:
        The singular plus 's', except the six exceptions of memo section 4.
    """
    return _PROMPT_PLURALS.get(category, f"{category}s")


_SHA256 = re.compile("[0-9a-f]{64}")
_COCO_ID = re.compile("0|[1-9][0-9]*")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_category(category: str) -> None:
    if not category:
        raise ValueError("Empty category")


def _check_sha256(value: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ValueError(f"Not a lowercase SHA-256 hex digest: {value!r}")


def coco_key(image_id: int, category: str) -> str:
    """Returns the order key of a COCO candidate (both COCO sets).

    Args:
        image_id: COCO image id.
        category: COCO category name.

    Returns:
        SHA-256 hex digest of 'phase4:coco:<image_id>:<category>'.

    Raises:
        ValueError: The image id is negative or the category is empty.
    """
    if image_id < 0:
        raise ValueError(f"Invalid COCO image id: {image_id}")
    _check_category(category)
    return _digest(f"phase4:coco:{image_id}:{category}")


def pixmo_key(image_sha256: str, category: str) -> str:
    """Returns the order key of a PixMo candidate (both PixMo sets).

    Args:
        image_sha256: The table's `image_sha256`.
        category: Singular allowlist entry.

    Returns:
        SHA-256 hex digest of 'phase4:pixmo-points:<image_sha256>:<category>'.

    Raises:
        ValueError: The hash is malformed or the category is empty.
    """
    _check_sha256(image_sha256)
    _check_category(category)
    return _digest(f"phase4:pixmo-points:{image_sha256}:{category}")


def _check_image_id(benchmark: str, image_id: str) -> None:
    if benchmark in COCO_SETS:
        if not _COCO_ID.fullmatch(image_id):
            raise ValueError(f"Invalid COCO image id: {image_id!r}")
    elif benchmark in PIXMO_SETS:
        _check_sha256(image_id)
    else:
        raise ValueError(f"Unknown Phase 4 benchmark: {benchmark!r}")


def item_key(benchmark: str, image_id: str, category: str) -> str:
    """Returns the order key of a candidate of any Phase 4 set.

    Args:
        benchmark: One of SET_ORDER.
        image_id: Decimal COCO image id or PixMo `image_sha256`.
        category: Category of the candidate.

    Returns:
        `coco_key` or `pixmo_key` of the candidate.

    Raises:
        ValueError: The benchmark is unknown or an argument is malformed.
    """
    _check_image_id(benchmark, image_id)
    if benchmark in COCO_SETS:
        return coco_key(int(image_id), category)
    return pixmo_key(image_id, category)


def fold_of(image_id: str) -> int:
    """Returns the probe fold of an image.

    Args:
        image_id: Manifest image identifier (decimal COCO id or
            `image_sha256`).

    Returns:
        int(sha256('phase4:fold:<image_id>'), 16) % PROBE_FOLDS.
    """
    return int(_digest(f"phase4:fold:{image_id}"), 16) % PROBE_FOLDS


def audit_key(image_sha256: str, category: str) -> str:
    """Returns the order key of the PixMo points audit sample.

    Args:
        image_sha256: The item's `image_sha256`.
        category: Singular allowlist entry.

    Returns:
        SHA-256 hex digest of 'phase4:audit:<image_sha256>:<category>'.

    Raises:
        ValueError: The hash is malformed or the category is empty.
    """
    _check_sha256(image_sha256)
    _check_category(category)
    return _digest(f"phase4:audit:{image_sha256}:{category}")


def url_sha256(url: str) -> str:
    """Returns the SHA-256 of a URL string, logged in place of the URL.

    Args:
        url: Alias URL.

    Returns:
        SHA-256 hex digest of the UTF-8 URL string.
    """
    return _digest(url)


@dataclasses.dataclass(frozen=True)
class Phase4Item:
    """One Phase 4 item: an image, a category and its ground-truth count.

    Attributes:
        benchmark: One of SET_ORDER.
        image_id: Decimal COCO image id without padding, or the PixMo
            `image_sha256`.
        category: COCO category name or PixMo allowlist entry.
        count: Ground-truth count N, 1..10.
    """

    benchmark: str
    image_id: str
    category: str
    count: int

    def __post_init__(self) -> None:
        """Validates the fields.

        Raises:
            ValueError: The benchmark is unknown, the image id does not
                match its source, the category is empty or not on the PixMo
                allowlist, or the count is outside 1..10.
        """
        _check_image_id(self.benchmark, self.image_id)
        _check_category(self.category)
        if (
            self.benchmark in PIXMO_SETS
            and self.category not in PIXMO_ALLOWLIST
        ):
            raise ValueError(f"Not on the PixMo allowlist: {self.category!r}")
        _check_count(self.count)

    @property
    def key(self) -> str:
        """The order key of the item inside its cell."""
        return item_key(self.benchmark, self.image_id, self.category)


class DecodeError(ValueError):
    """The bytes are not an image the Phase 3 decoder accepts."""


def decode_rgb(data: bytes) -> Image.Image:
    """Decodes image bytes as Phase 3 does, rejecting any warning or error.

    Pillow runs with its defaults: no EXIF transpose, the first frame,
    truncated files rejected and the default decompression-bomb limit.

    Args:
        data: Encoded image bytes.

    Returns:
        The decoded image in RGB mode.

    Raises:
        DecodeError: Pillow raised, or warned of a decompression bomb.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as decoded:
                return decoded.convert("RGB")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as e:
        raise DecodeError(f"decompression bomb: {e}") from e
    except Exception as e:
        raise DecodeError(f"undecodable image: {e}") from e


def difference_hash(image: Image.Image) -> int:
    """Returns the 64-bit difference hash of a decoded image.

    Args:
        image: Decoded RGB image.

    Returns:
        Bit (r, c) is 1 when pixel (r, c) of the 9 by 8 grayscale LANCZOS
        thumbnail exceeds pixel (r, c + 1); row-major, most significant first.
    """
    thumbnail = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = thumbnail.tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(left > right)
    return value


def hamming(first: int, second: int) -> int:
    """Returns the number of differing bits of two difference hashes."""
    return (first ^ second).bit_count()


def near_duplicate(first: int, second: int) -> bool:
    """Returns whether two difference hashes are within DHASH_MAX_DISTANCE."""
    return hamming(first, second) <= DHASH_MAX_DISTANCE


class IntegrityError(RuntimeError):
    """Pinned content could not be read as pinned; the fetch must stop."""


RangeReader = Callable[[int, int], bytes]
"""Reads `length` bytes at byte offset `start` of one remote file."""
COCO_RANGE_TIMEOUT_S = 60
"""Socket timeout of one COCO range request (content is pinned)."""


def http_range_reader(
    url: str, *, timeout: float = COCO_RANGE_TIMEOUT_S
) -> RangeReader:
    """Returns a reader of byte ranges of a remote file over HTTP.

    Args:
        url: URL of the file; redirects are followed.
        timeout: Socket timeout of each request in seconds.

    Returns:
        A RangeReader that raises OSError unless the answer is a 206.
    """

    def read(start: int, length: int) -> bytes:
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{start + length - 1}"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 206:
                raise OSError(f"Range request answered {response.status}")
            data: bytes = response.read()
            return data

    return read


def hub_url(pin: phase3_registry.HubFile) -> str:
    """Returns the download URL of a pinned file at its pinned revision.

    Args:
        pin: Pinned Hugging Face file.

    Returns:
        The resolve URL, which answers range requests.
    """
    url: str = huggingface_hub.hf_hub_url(
        pin.repo_id,
        pin.filename,
        repo_type=pin.repo_type,
        revision=pin.revision,
    )
    return url


class _RangeFile(io.RawIOBase):
    """A read-only seekable file over a RangeReader, one request per read."""

    def __init__(self, read_range: RangeReader, size: int) -> None:
        super().__init__()
        self._read_range = read_range
        self._size = size
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._position = offset
        elif whence == io.SEEK_CUR:
            self._position += offset
        else:
            self._position = self._size + offset
        return self._position

    def readinto(self, buffer: Any) -> int:
        length = min(len(buffer), self._size - self._position)
        if length <= 0:
            return 0
        chunk = self._read_range(self._position, length)
        buffer[: len(chunk)] = chunk
        self._position += len(chunk)
        return len(chunk)


@dataclasses.dataclass(frozen=True)
class ZipMember:
    """One entry of a zip central directory.

    Attributes:
        name: Member path inside the archive.
        header_offset: Byte offset of its local file header.
        size: Uncompressed size in bytes.
        crc32: CRC-32 of the uncompressed bytes.
        compress_type: Zip compression method; 0 means stored.
    """

    name: str
    header_offset: int
    size: int
    crc32: int
    compress_type: int


def zip_members(read_range: RangeReader, size: int) -> Mapping[str, ZipMember]:
    """Reads the central directory of a remote zip, ZIP64 included.

    Args:
        read_range: Reader of the remote archive.
        size: Size of the archive in bytes.

    Returns:
        Members by name.
    """
    with zipfile.ZipFile(_RangeFile(read_range, size)) as archive:
        return MappingProxyType(
            {
                info.filename: ZipMember(
                    info.filename,
                    info.header_offset,
                    info.file_size,
                    info.CRC,
                    info.compress_type,
                )
                for info in archive.infolist()
            }
        )


_LOCAL_HEADER = struct.Struct("<4s22xHH")
_LOCAL_SIGNATURE = b"PK\x03\x04"


def _read_member_once(read_range: RangeReader, member: ZipMember) -> bytes:
    header = read_range(member.header_offset, _LOCAL_HEADER.size)
    if len(header) != _LOCAL_HEADER.size:
        raise ValueError("Short local header")
    signature, name_length, extra_length = _LOCAL_HEADER.unpack(header)
    if signature != _LOCAL_SIGNATURE:
        raise ValueError("Bad local header signature")
    start = (
        member.header_offset + _LOCAL_HEADER.size + name_length + extra_length
    )
    data = read_range(start, member.size) if member.size else b""
    if len(data) != member.size:
        raise ValueError(f"Read {len(data)} bytes, expected {member.size}")
    if zlib.crc32(data) != member.crc32:
        raise ValueError("CRC-32 mismatch")
    return data


def read_stored_member(
    read_range: RangeReader,
    member: ZipMember,
    *,
    attempts: int = COCO_RANGE_ATTEMPTS,
) -> tuple[bytes, int]:
    """Reads one uncompressed zip member by range, checking size and CRC-32.

    Args:
        read_range: Reader of the remote archive.
        member: Central directory entry of the member.
        attempts: Most attempts before giving up.

    Returns:
        The member bytes and the number of attempts used.

    Raises:
        IntegrityError: The member is not stored uncompressed, or no attempt
            returned bytes of the right size and CRC-32.
    """
    if member.compress_type != zipfile.ZIP_STORED:
        raise IntegrityError(f"{member.name} is not stored uncompressed")
    error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return _read_member_once(read_range, member), attempt
        except (OSError, ValueError, http.client.HTTPException) as e:
            error = e
    raise IntegrityError(
        f"{member.name} unreadable after {attempts} attempts: {error}"
    )


@dataclasses.dataclass(frozen=True)
class FetchLimits:
    """Limits of one alias attempt (memo section 3.2).

    Attributes:
        connect_timeout: Seconds allowed to open each connection.
        timeout: Seconds allowed for the whole attempt, redirects included.
        max_bytes: Largest accepted body; a longer body is aborted.
        max_redirects: Most redirects followed.
    """

    connect_timeout: float = FETCH_CONNECT_TIMEOUT_S
    timeout: float = FETCH_TIMEOUT_S
    max_bytes: int = FETCH_MAX_BYTES
    max_redirects: int = FETCH_MAX_REDIRECTS


@dataclasses.dataclass(frozen=True)
class AliasFetch:
    """The result of one GET of one alias.

    Attributes:
        outcome: 'ok', 'http_<status>', 'timeout', 'too_large',
            'redirect_limit', 'connection_error', 'hash_mismatch' or
            'blocked_address'.
        status: Final HTTP status, if a final answer arrived.
        received: Body bytes received from the final answer.
        data: The body, only when the outcome is 'ok'.
    """

    outcome: str
    status: int | None
    received: int
    data: bytes | None = None


@dataclasses.dataclass(frozen=True)
class AliasAttempt:
    """One logged alias attempt; the URL itself is never logged.

    Attributes:
        index: Position of the alias in `pixmo_aliases` order.
        url_sha256: SHA-256 of the alias URL string.
        outcome: As in AliasFetch.
        status: Final HTTP status, if any.
        received: Body bytes received.
    """

    index: int
    url_sha256: str
    outcome: str
    status: int | None
    received: int


@dataclasses.dataclass(frozen=True)
class ImageFetch:
    """The fetch of one PixMo image over its aliases.

    Attributes:
        image_sha256: The table's `image_sha256`.
        attempts: Every alias attempt, in order.
        data: The verified bytes, or None when the image is unfetchable.
    """

    image_sha256: str
    attempts: tuple[AliasAttempt, ...]
    data: bytes | None


_DEFAULT_PORTS = MappingProxyType({"http": 80, "https": 443})
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_CHUNK = 1 << 16
_URL_SAFE = "/:@!$&'()*+,;=%?"


_IPV6_GLOBAL_UNICAST = ipaddress.IPv6Network("2000::/3")
_IPV6_TUNNELS = (
    ipaddress.IPv6Network("2002::/16"),
    ipaddress.IPv6Network("2001::/32"),
)


class BlockedAddressError(Exception):
    """A request would reach a non-public address or downgrade to http."""


def check_address(address: str, *, allow_loopback: bool = False) -> None:
    """Refuses an IP address that is not global unicast.

    IPv4 must be global, not multicast and not reserved. IPv6 must lie in
    2000::/3, be global and not multicast, and lie outside the 6to4
    (2002::/16) and Teredo (2001::/32) tunnels; every IPv6 form that embeds
    an IPv4 address outside those prefixes is thereby refused too.

    Args:
        address: Resolved IPv4 or IPv6 address, optionally with a zone.
        allow_loopback: Accept loopback addresses; only local tests set it.

    Raises:
        BlockedAddressError: The address fails the rule above, except
            loopback when `allow_loopback` is set.
    """
    ip = ipaddress.ip_address(address.split("%")[0])
    if allow_loopback and ip.is_loopback:
        return
    if isinstance(ip, ipaddress.IPv4Address):
        allowed = ip.is_global and not ip.is_multicast and not ip.is_reserved
    else:
        allowed = (
            ip in _IPV6_GLOBAL_UNICAST
            and ip.is_global
            and not ip.is_multicast
            and not any(ip in tunnel for tunnel in _IPV6_TUNNELS)
        )
    if not allowed:
        raise BlockedAddressError(f"Non-global address: {address}")


def follow_redirect(url: str, location: str) -> str:
    """Returns the target of a redirect, refusing an https to http downgrade.

    Args:
        url: URL that answered with the redirect.
        location: Its Location header.

    Returns:
        The absolute target URL.

    Raises:
        BlockedAddressError: The redirect goes from https to http.
    """
    target = urllib.parse.urljoin(url, location)
    if (
        urllib.parse.urlsplit(url).scheme == "https"
        and urllib.parse.urlsplit(target).scheme == "http"
    ):
        raise BlockedAddressError("Refused https to http redirect")
    return target


def pixmo_aliases(urls: Iterable[str]) -> tuple[str, ...]:
    """Returns the aliases of an image: distinct URLs in UTF-8 byte order.

    Args:
        urls: Every `image_url` of the image's rows, duplicates included.

    Returns:
        The distinct URLs in ascending UTF-8 byte order.
    """
    return tuple(sorted(set(urls), key=lambda url: url.encode("utf-8")))


def _shutdown(sock: socket.socket) -> None:
    # The base method skips the TLS layer, whose shutdown would mutate state
    # under a reader blocked in another thread.
    with contextlib.suppress(OSError):
        socket.socket.shutdown(sock, socket.SHUT_RDWR)


class _Deadline:
    """The time cap of one alias attempt, enforced by a watchdog.

    A per-read socket timeout does not bound a server that drips bytes, so
    when the cap passes the watchdog shuts the watched socket down, which
    ends any blocked read.
    """

    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True
        self.expired = False

    def __enter__(self) -> "_Deadline":
        self._timer.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._timer.cancel()

    def remaining(self) -> float:
        """Returns the seconds left, raising TimeoutError when none are."""
        left = self._end - time.monotonic()
        if left <= 0:
            raise TimeoutError("Attempt deadline passed")
        return left

    def watch(self, sock: socket.socket) -> None:
        """Makes `sock` the socket shut down when the cap passes."""
        with self._lock:
            self._sock = sock
            if self.expired:
                _shutdown(sock)

    def _expire(self) -> None:
        with self._lock:
            self.expired = True
            if self._sock is not None:
                _shutdown(self._sock)


class _DeadlineReader(io.RawIOBase):
    """Reads a socket, re-arming its timeout to the time left before each read.

    The watchdog alone may not wake a blocked read on every platform, so
    each read is also bounded by what remains of the cap.
    """

    def __init__(self, sock: socket.socket, deadline: _Deadline) -> None:
        super().__init__()
        self._sock = sock
        self._deadline = deadline

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._sock.settimeout(self._deadline.remaining())
        return self._sock.recv_into(buffer)


class _ResponseSocket:
    """The only socket method HTTPResponse calls, over a _DeadlineReader."""

    def __init__(self, sock: socket.socket, deadline: _Deadline) -> None:
        self._sock = sock
        self._deadline = deadline

    def makefile(self, mode: str) -> io.BufferedReader:
        return io.BufferedReader(_DeadlineReader(self._sock, self._deadline))


def _resolve(
    host: str, port: int, deadline: _Deadline
) -> list[tuple[Any, ...]]:
    # getaddrinfo has no timeout, so it runs in a daemon thread that the
    # attempt stops waiting for when the cap passes.
    found: list[list[tuple[Any, ...]]] = []
    failed: list[Exception] = []

    def lookup() -> None:
        try:
            found.append(
                socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            )
        except Exception as e:
            failed.append(e)

    thread = threading.Thread(target=lookup, daemon=True)
    thread.start()
    thread.join(deadline.remaining())
    if failed:
        raise failed[0]
    if not found:
        raise TimeoutError(f"Lookup of {host!r} passed the deadline")
    return found[0]


class _SocketConnection(http.client.HTTPConnection):
    """An HTTP connection over a socket that is already connected."""

    def __init__(
        self, host: str, port: int, sock: socket.socket, default_port: int
    ) -> None:
        super().__init__(host, port)
        self.sock = sock
        self.default_port = default_port

    def connect(self) -> None:
        """Keeps the given socket; it is already connected."""


def _connect(
    host: str,
    port: int,
    limits: FetchLimits,
    deadline: _Deadline,
    allow_loopback: bool,
) -> socket.socket:
    # Every resolved address is checked first, then the socket connects to
    # a checked address, so a second lookup cannot swap in another one.
    infos = _resolve(host, port, deadline)
    for *_, sockaddr in infos:
        check_address(str(sockaddr[0]), allow_loopback=allow_loopback)
    error: OSError = OSError(f"No address for {host!r}")
    for family, kind, proto, _, sockaddr in infos:
        sock = socket.socket(family, kind, proto)
        deadline.watch(sock)
        try:
            sock.settimeout(min(limits.connect_timeout, deadline.remaining()))
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            sock.close()
            error = e
    raise error


def _open(
    url: str, limits: FetchLimits, deadline: _Deadline, allow_loopback: bool
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise ValueError(f"Unsupported URL scheme or host: {parts.scheme!r}")
    target = urllib.parse.quote(parts.path or "/", safe=_URL_SAFE)
    if parts.query:
        target += "?" + urllib.parse.quote(parts.query, safe=_URL_SAFE)
    default_port = _DEFAULT_PORTS[parts.scheme]
    port = default_port if parts.port is None else parts.port
    if port == 0:
        raise ValueError("Port 0 cannot be requested")
    sock = _connect(parts.hostname, port, limits, deadline, allow_loopback)
    try:
        sock.settimeout(deadline.remaining())
        if parts.scheme == "https":
            sock = ssl.create_default_context().wrap_socket(
                sock, server_hostname=parts.hostname
            )
            deadline.watch(sock)
    except BaseException:
        sock.close()
        raise
    connection = _SocketConnection(parts.hostname, port, sock, default_port)
    try:
        connection.putrequest("GET", target, skip_accept_encoding=True)
        for name, value in FETCH_HEADERS.items():
            connection.putheader(name, value)
        connection.endheaders()
        response = http.client.HTTPResponse(
            cast(socket.socket, _ResponseSocket(sock, deadline)),
            method="GET",
        )
        response.begin()
        return connection, response
    except BaseException:
        connection.close()
        raise


def _read_body(
    response: http.client.HTTPResponse, limits: FetchLimits, body: bytearray
) -> None:
    while len(body) <= limits.max_bytes and not response.isclosed():
        body += response.read1(min(_CHUNK, limits.max_bytes + 1 - len(body)))
    if response.isclosed() and response.length:
        raise http.client.IncompleteRead(bytes(body), response.length)


def _attempt(
    url: str,
    expected_sha256: str,
    limits: FetchLimits,
    deadline: _Deadline,
    allow_loopback: bool,
) -> AliasFetch:
    status: int | None = None
    body = bytearray()
    redirects = 0
    try:
        while True:
            status = None
            connection, response = _open(url, limits, deadline, allow_loopback)
            try:
                status = response.status
                location = response.getheader("Location")
                if status in _REDIRECTS and location:
                    if redirects == limits.max_redirects:
                        return AliasFetch("redirect_limit", status, 0)
                    redirects += 1
                    url = follow_redirect(url, location)
                    continue
                if status != 200:
                    return AliasFetch(f"http_{status}", status, 0)
                _read_body(response, limits, body)
            finally:
                response.close()
                connection.close()
            if len(body) > limits.max_bytes:
                return AliasFetch("too_large", status, len(body))
            data = bytes(body)
            if hashlib.sha256(data).hexdigest() != expected_sha256:
                return AliasFetch("hash_mismatch", status, len(data))
            return AliasFetch("ok", status, len(data), data)
    except TimeoutError:
        return AliasFetch("timeout", status, len(body))
    except BlockedAddressError:
        return AliasFetch("blocked_address", None, 0)
    except (OSError, ValueError, http.client.HTTPException):
        return AliasFetch("connection_error", status, len(body))


def fetch_alias(
    url: str,
    expected_sha256: str,
    *,
    limits: FetchLimits = FetchLimits(),
    allow_loopback: bool = False,
) -> AliasFetch:
    """Makes exactly one GET of one alias, following redirects, no retry.

    Only http and https are requested; any other scheme, also as a redirect
    target, is a connection error. Before each connection the host is
    resolved and every address must pass `check_address`; the socket then
    connects to a checked address, with Host and TLS SNI on the host name.
    An https to http redirect is refused. Only the Host header and
    FETCH_HEADERS are sent, and no cookies are kept. The time cap covers
    the whole attempt, header parsing and redirects included.

    Args:
        url: Alias URL.
        expected_sha256: The table's `image_sha256` the body must match.
        limits: Time, size and redirect limits.
        allow_loopback: Accept loopback addresses; only local tests set it.

    Returns:
        The outcome, with the body only when the outcome is 'ok'.
    """
    with _Deadline(limits.timeout) as deadline:
        result = _attempt(
            url, expected_sha256, limits, deadline, allow_loopback
        )
    if deadline.expired:
        return AliasFetch("timeout", result.status, result.received)
    return result


class _HostSlots:
    """Caps the requests in flight per host name."""

    def __init__(self, per_host: int) -> None:
        self._per_host = per_host
        self._lock = threading.Lock()
        self._slots: dict[str, threading.Semaphore] = {}

    @contextlib.contextmanager
    def hold(self, url: str) -> Iterator[None]:
        host = urllib.parse.urlsplit(url).hostname or ""
        with self._lock:
            slot = self._slots.setdefault(
                host, threading.Semaphore(self._per_host)
            )
        with slot:
            yield


def _fetch_image(
    image_sha256: str,
    urls: Iterable[str],
    limits: FetchLimits,
    slots: _HostSlots | None,
    allow_loopback: bool,
) -> ImageFetch:
    _check_sha256(image_sha256)
    attempts = []
    for index, alias in enumerate(pixmo_aliases(urls)):
        with slots.hold(alias) if slots else contextlib.nullcontext():
            result = fetch_alias(
                alias,
                image_sha256,
                limits=limits,
                allow_loopback=allow_loopback,
            )
        attempts.append(
            AliasAttempt(
                index,
                url_sha256(alias),
                result.outcome,
                result.status,
                result.received,
            )
        )
        if result.data is not None:
            return ImageFetch(image_sha256, tuple(attempts), result.data)
    return ImageFetch(image_sha256, tuple(attempts), None)


def fetch_image(
    image_sha256: str,
    urls: Iterable[str],
    *,
    limits: FetchLimits = FetchLimits(),
    allow_loopback: bool = False,
) -> ImageFetch:
    """Fetches one PixMo image: one GET per alias until the first success.

    Args:
        image_sha256: The table's `image_sha256`.
        urls: Every `image_url` of the image's rows.
        limits: Limits of each alias attempt.
        allow_loopback: Accept loopback addresses; only local tests set it.

    Returns:
        Every attempt in alias order and the bytes of the first success.

    Raises:
        ValueError: The image hash is malformed.
    """
    return _fetch_image(image_sha256, urls, limits, None, allow_loopback)


def fetch_images(
    images: Iterable[tuple[str, Iterable[str]]],
    *,
    limits: FetchLimits = FetchLimits(),
    concurrency: int = FETCH_CONCURRENCY,
    per_host: int = FETCH_PER_HOST,
    allow_loopback: bool = False,
) -> Iterator[ImageFetch]:
    """Fetches many PixMo images in parallel within the request caps.

    Each image is fetched once. At most `concurrency` requests are in flight
    and at most `per_host` per host name of the requested alias.

    Args:
        images: Pairs of `image_sha256` and its row URLs.
        limits: Limits of each alias attempt.
        concurrency: Most requests in flight.
        per_host: Most requests in flight per alias host.
        allow_loopback: Accept loopback addresses; only local tests set it.

    Yields:
        One ImageFetch per image, in completion order.
    """
    slots = _HostSlots(per_host)
    work = iter(images)
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        pending: set[concurrent.futures.Future[ImageFetch]] = set()
        while True:
            for image_sha256, urls in itertools.islice(
                work, 2 * concurrency - len(pending)
            ):
                pending.add(
                    pool.submit(
                        _fetch_image,
                        image_sha256,
                        tuple(urls),
                        limits,
                        slots,
                        allow_loopback,
                    )
                )
            if not pending:
                return
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                yield future.result()
