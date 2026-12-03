"""Phase 4 pipeline: reference directions, integrity gates and metrics.

The frozen design (memo sections 3 to 7) fixes every rule used here. This
module exports the reference directions of the 18 checkpoints (section 3.1,
gate G3), binds image embeddings to the committed manifests (gate G2) and
computes the per-checkpoint statistics of sections 5 and 6 through the
public functions of `number`, `sensitivity`, `confounds`, `seen`,
`phase4_stats` and `phase4_decision`. Models, files and image bytes are
injected, so nothing here downloads data.
"""

from collections import defaultdict
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import io
import json
import math
import pathlib
import re
from types import MappingProxyType
from typing import Any
from typing import Protocol
import zipfile

import numpy as np
import numpy.typing as npt
from PIL import Image

from clipfam import captions
from clipfam import phase3_registry
from clipfam import phase4_benchmarks
from clipfam import phase4_registry as p4
from clipfam import realbench
from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import confounds
from clipfam.analysis import number
from clipfam.analysis import phase4_decision as decision
from clipfam.analysis import phase4_stats as st
from clipfam.analysis import seen
from clipfam.analysis import sensitivity

CHECKPOINTS = tuple(phase3_registry.PHASE3_LINEAGES)
"""The 18 decision checkpoints, in the order of PHASE3_LINEAGES."""

CACHE_FILE = "concepts-raw-0915659df0d5bd6a00ac.npz"
"""Name of the Phase 3 caption cache file of a checkpoint (Route A)."""

CACHE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "b32-openai": (
            "8baa6eebc230f34583a009531643041bf317b3da10ebb144514b366a2e8d56e8"
        ),
        "b16-openai": (
            "a59b34dd5b93395f2c4cb6ace67fc4d0e529ce0df7e272ac66911271a6dc143e"
        ),
        "l14-openai": (
            "f112fc5ecec717c178ad475a31195ba45b2cc814f9c07836a1e28b2a723a88f2"
        ),
        "b32-laion400m-e32": (
            "c4110c3bf93836d9eead2c3698f5504ce9eaa3b4293aaef64bc23c4d6c4a201c"
        ),
        "b32-400m-3b": (
            "5ec2c22887ab1c8092c2a2c2ea7b3bc929a2e882239b7c83d87bc3acc8a28213"
        ),
        "b32-400m-13b": (
            "c45ecc9a950bd032353d8060a3d1063850dbe8dd77c2a39d85dcd309bf2906ce"
        ),
        "b32-400m-34b": (
            "fb9a6b1f212224257eb4c91db561040b3fa3b329500f8ee44176146106304cbd"
        ),
        "b16-laion400m-e32": (
            "41ffc69decfc1a18b7ca2dbfc53d864e7bd99bc93c01d21e0003f0757933168e"
        ),
        "l14-laion400m-e32": (
            "f5d51eda8e0589d9a4ebc4870e6e814fb64d3f9c179113e11f9d3f2e03408c55"
        ),
        "siglip-b16-webli": (
            "a6e029a921c8264b8b0543a5d8d408c00eff4d63ce5b8110c194ad65b4798446"
        ),
        "siglip2-b16-webli": (
            "64876b5ebb9da84843bfca6396eac0a953f0e695945218db5c1555cf741632e4"
        ),
        "siglip2-l16-256-webli": (
            "8d4506a0aa7955593fe18164d539526c597e981cab37e9e4c827f6fefaaebdb9"
        ),
        "metaclip-b16-fullcc": (
            "f42d1f7b6f0fff5fc666d5d88546ba7913d99a51303e9e1dd66ede242e2be63a"
        ),
        "metaclip-l14-fullcc": (
            "7843b1efa9ebd103e06ce3bb22dd8d5371b43707b977d87d483bab73b4c7002c"
        ),
        "dfn-b16-dfn2b": (
            "697251fa359f4874b4b92c602c09e21494e0ca8f28aa78b7a313227ed588a620"
        ),
        "dfn-l14-dfn2b": (
            "5d931eb87fb06132f8744e1415e858beed95c501afe58a81dff951ab6a9674c4"
        ),
        "eva02-b16-merged2b": (
            "83c8c99c64d640d059ffb5bbb54438a8910e781e95a1475ba024dd9171bc3eee"
        ),
        "eva02-l14-merged2b": (
            "bd0e779052c09863ecd8f0f2a61eb0e65865558f626cb0873bfb2b1716405971"
        ),
    }
)
"""SHA-256 of the Phase 3 caption cache file per checkpoint (memo 3.1)."""

CAPTION_ORDER_SHA256 = (
    "66eab982d4a515df8d6ebc69338b7f999d93f2f1e4bea3b5a6ccefc435d1e4f8"
)
"""SHA-256 of the 7,512 caption texts joined with a newline, UTF-8."""

DIRECTIONS = (
    "w",
    "w_AA",
    "w_BB",
    "v_pl",
    "w_2to10",
    "w_2to10_AA",
    "w_2to10_BB",
)
"""The seven reference directions of memo section 3.1."""

SCALARS = (
    "cos_aa_bb",
    "cos_aa_w",
    "cos_bb_w",
    "reading_bb_on_aa",
    "reading_aa_on_bb",
    "r0_slope",
    "r0_intercept",
    "r0_sigma",
)
"""The eight committed Phase 3 scalars an export must reproduce."""

VERIFIED_TOLERANCE = 1e-9
RECONSTRUCTED_TOLERANCE = 1e-4
G3_MIN_COSINE = 1 - 1e-6
VERIFIED = "verified"
RECONSTRUCTED = "reconstructed"
REFERENCE_ARRAYS = "directions.npz"
REFERENCE_SIDECAR = "directions.json"

_DIRECTION_METHOD = "difference_of_means"
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def _canonical(obj: object) -> str:
    """Serializes obj as the canonical JSON of the Phase 4 records."""
    return (
        json.dumps(
            obj, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False
        )
        + "\n"
    )


def _caption_items() -> tuple[captions.Caption, ...]:
    return (
        *captions.count_captions(),
        *captions.readout_captions(),
        *captions.plural_captions(),
        *captions.label_captions(),
    )


def caption_texts() -> tuple[str, ...]:
    """Returns the 7,512 caption texts in the pinned order of memo 3.1.

    Raises:
        IntegrityError: The texts do not hash to CAPTION_ORDER_SHA256.
    """
    texts = tuple(item.text for item in _caption_items())
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    if digest != CAPTION_ORDER_SHA256:
        raise p4.IntegrityError(
            f"The caption order hashes to {digest}, not the pinned "
            f"{CAPTION_ORDER_SHA256}"
        )
    return texts


@dataclasses.dataclass(frozen=True)
class TextSide:
    """Directions, caption sets and scalars built from caption embeddings.

    Attributes:
        directions: Unit vector per name of DIRECTIONS.
        captions: Caption set behind each count direction (all but v_pl),
            the input of its null bands.
        scalars: The eight scalars of SCALARS, None where undefined.
    """

    directions: Mapping[str, _arrays.FloatArray]
    captions: Mapping[str, number.Captions]
    scalars: Mapping[str, float | None]


def _subset(
    data: number.Captions, rows: npt.NDArray[np.bool_]
) -> number.Captions:
    return number.Captions(
        x=data.x[rows],
        n=data.n[rows],
        groups=data.groups[rows],
        nouns=data.nouns[rows],
    )


def text_side(raw: npt.ArrayLike) -> TextSide:
    """Builds the seven directions and eight scalars from raw embeddings.

    Row i of `raw` embeds text i of caption_texts(). The objects are the
    1,920 count captions with N in 1..10 and an object noun; w, w_AA and
    w_BB come from sensitivity.split_half, v_pl from number.plural_direction
    over the 48 plural-control captions, w_2to10 and its halves from
    number.count_direction on the captions with N in 2..10, and R0 from
    axiscount.text_calibration of the objects on w.

    Args:
        raw: Raw caption embeddings, shape (7512, dim).

    Returns:
        The text side of one checkpoint.

    Raises:
        ValueError: `raw` does not hold one row per caption.
    """
    items = _caption_items()
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 2 or len(array) != len(items):
        raise ValueError(
            f"Expected {len(items)} caption rows, got shape {array.shape}"
        )
    unit = _arrays.unit_rows(array)
    rows = [
        index
        for index, item in enumerate(items)
        if item.kind == "count"
        and item.n is not None
        and 1 <= item.n <= p4.COUNT_MAX
        and item.noun in captions.OBJECT_NOUNS
    ]
    chosen = [items[index] for index in rows]
    nouns = np.array([item.noun for item in chosen])
    formats = np.array([item.format for item in chosen])
    templates = np.array(
        [captions.COUNT_TEMPLATES.index(item.template) for item in chosen]
    )
    objects = number.Captions(
        x=unit[rows],
        n=np.array([item.n for item in chosen]),
        groups=np.array([f"{item.noun}|{item.format}" for item in chosen]),
        nouns=nouns,
    )
    split = sensitivity.split_half(
        objects.x, objects.n, nouns, formats, templates
    )
    half_a = sensitivity.half_rows(
        nouns, templates, sensitivity.NOUNS_A, sensitivity.TEMPLATES_A
    )
    half_b = sensitivity.half_rows(
        nouns, templates, sensitivity.NOUNS_B, sensitivity.TEMPLATES_B
    )
    many = objects.n >= p4.COUNT_MIN
    sets = {
        "w": objects,
        "w_AA": _subset(objects, half_a),
        "w_BB": _subset(objects, half_b),
        "w_2to10": _subset(objects, many),
        "w_2to10_AA": _subset(objects, many & half_a),
        "w_2to10_BB": _subset(objects, many & half_b),
    }
    plural_rows = [i for i, item in enumerate(items) if item.kind == "plural"]
    singular = [i for i in plural_rows if items[i].format == "singular"]
    plural = [i for i in plural_rows if items[i].format != "singular"]
    directions = {
        "w": split.w,
        "w_AA": split.w_aa,
        "w_BB": split.w_bb,
        "v_pl": number.plural_direction(unit[singular], unit[plural]),
        **{
            name: number.count_direction(sets[name], _DIRECTION_METHOD)
            for name in ("w_2to10", "w_2to10_AA", "w_2to10_BB")
        },
    }
    r0 = axiscount.text_calibration(objects.x @ split.w, objects.n)
    scalars = {
        "cos_aa_bb": split.cos_aa_bb,
        "cos_aa_w": split.cos_aa_w,
        "cos_bb_w": split.cos_bb_w,
        "reading_bb_on_aa": split.reading_bb_on_aa,
        "reading_aa_on_bb": split.reading_aa_on_bb,
        "r0_slope": r0.slope,
        "r0_intercept": r0.intercept,
        "r0_sigma": r0.sigma,
    }
    return TextSide(
        directions={name: directions[name] for name in DIRECTIONS},
        captions=sets,
        scalars=scalars,
    )


def committed_scalars(phase3_result: Mapping[str, Any]) -> dict[str, float]:
    """Reads the eight scalars of a committed Phase 3 checkpoint JSON.

    Args:
        phase3_result: Parsed `results/phase3/<checkpoint>.json`.

    Returns:
        The values of SCALARS: `metrics.direction` and
        `metrics.calibrations.R0`.

    Raises:
        KeyError: A scalar is missing.
    """
    metrics = phase3_result["metrics"]
    direction = metrics["direction"]
    r0 = metrics["calibrations"]["R0"]
    values = {name: direction[name] for name in SCALARS[:5]}
    values |= {
        f"r0_{name}": r0[name] for name in ("slope", "intercept", "sigma")
    }
    return {name: float(values[name]) for name in SCALARS}


@dataclasses.dataclass(frozen=True)
class Reference:
    """The frozen reference directions of one checkpoint.

    Attributes:
        route: VERIFIED (Route A, digest matched) or RECONSTRUCTED (Route B).
        cache_sha256: The verified cache digest on Route A, else None.
        scalars: The eight recomputed scalars.
        directions: Unit vector per name of DIRECTIONS.
    """

    route: str
    cache_sha256: str | None
    scalars: Mapping[str, float]
    directions: Mapping[str, _arrays.FloatArray]


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_scalars(
    checkpoint: str,
    side: TextSide,
    committed: Mapping[str, float],
    tolerance: float,
) -> dict[str, float]:
    values = {}
    for name in SCALARS:
        value, expected = side.scalars[name], committed[name]
        if (
            value is None
            or not math.isfinite(value)
            or not math.isfinite(expected)
            or not abs(value - expected) <= tolerance
        ):
            raise p4.IntegrityError(
                f"{checkpoint}: scalar {name} is {value}, committed "
                f"{expected} (tolerance {tolerance})"
            )
        values[name] = float(value)
    return values


def _unit_vector(member: str, vector: npt.ArrayLike) -> _arrays.FloatArray:
    """Returns vector as float64 when it is a finite 1D unit vector.

    Raises:
        IntegrityError: The vector is not one-dimensional, not finite or
            not of unit norm.
    """
    array = np.asarray(vector, dtype=np.float64)
    if (
        array.ndim != 1
        or not np.all(np.isfinite(array))
        or not math.isclose(float(np.linalg.norm(array)), 1.0, abs_tol=1e-9)
    ):
        raise p4.IntegrityError(
            f"{member} is not a finite one-dimensional unit vector"
        )
    return array


def _reference(
    checkpoint: str,
    route: str,
    digest: str | None,
    side: TextSide,
    committed: Mapping[str, float],
) -> Reference:
    tolerance = (
        VERIFIED_TOLERANCE if route == VERIFIED else (RECONSTRUCTED_TOLERANCE)
    )
    scalars = _check_scalars(checkpoint, side, committed, tolerance)
    directions = {
        name: _unit_vector(f"{checkpoint}/{name}", side.directions[name])
        for name in DIRECTIONS
    }
    return Reference(route, digest, scalars, directions)


def export_reference(
    checkpoint: str,
    phase3_result: Mapping[str, Any],
    *,
    cache_path: pathlib.Path | None,
    embed_captions: Callable[[tuple[str, ...]], npt.NDArray[Any]] | None,
) -> Reference:
    """Exports the reference directions of one checkpoint (memo 3.1).

    Route A loads the array `raw` of the Phase 3 caption cache when the file
    exists and its SHA-256 equals CACHE_SHA256; the eight scalars must then
    equal the committed ones within VERIFIED_TOLERANCE. Otherwise Route B
    embeds the captions again with `embed_captions` and needs the scalars
    within RECONSTRUCTED_TOLERANCE.

    Args:
        checkpoint: One of CHECKPOINTS.
        phase3_result: Parsed `results/phase3/<checkpoint>.json`.
        cache_path: The checkpoint's `cache/<checkpoint>/` CACHE_FILE, or
            None.
        embed_captions: Raw embeddings of texts in the given order, for
            Route B, or None.

    Returns:
        The reference with its route.

    Raises:
        ValueError: The checkpoint is not one of the 18.
        IntegrityError: A recomputed or committed scalar is not finite or
            the two differ beyond the route's tolerance, a direction is not
            a finite one-dimensional unit vector, or neither route is
            possible.
    """
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Not a decision checkpoint: {checkpoint!r}")
    committed = committed_scalars(phase3_result)
    texts = caption_texts()
    if cache_path is not None and cache_path.is_file():
        digest = _sha256_file(cache_path)
        if digest == CACHE_SHA256[checkpoint]:
            with np.load(cache_path, allow_pickle=False) as data:
                side = text_side(data["raw"])
            return _reference(checkpoint, VERIFIED, digest, side, committed)
    if embed_captions is None:
        raise p4.IntegrityError(
            f"{checkpoint}: no route; the pinned cache is absent or fails its "
            "digest and no encoder was given"
        )
    side = text_side(embed_captions(texts))
    return _reference(checkpoint, RECONSTRUCTED, None, side, committed)


def _npy(array: _arrays.FloatArray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, np.asarray(array, dtype=np.float64))
    return buffer.getvalue()


def write_references(
    directory: pathlib.Path, references: Mapping[str, Reference]
) -> None:
    """Writes `directions.npz` and its sidecar `directions.json`.

    The arrays are float64 under `<checkpoint>/<name>`; the archive is
    written with sorted members and a fixed timestamp, so equal references
    give equal bytes. The sidecar records the route, the verified digest and
    the eight scalars per checkpoint.

    Args:
        directory: Target directory, created when missing.
        references: Reference per checkpoint.

    Raises:
        IntegrityError: A direction is not a finite one-dimensional unit
            vector.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(directory / REFERENCE_ARRAYS, "w") as archive:
        for name in sorted(references):
            for key in sorted(DIRECTIONS):
                member = f"{name}/{key}"
                vector = _unit_vector(member, references[name].directions[key])
                info = zipfile.ZipInfo(f"{member}.npy", _ZIP_DATE)
                archive.writestr(info, _npy(vector))
    sidecar = {
        "caption_order_sha256": CAPTION_ORDER_SHA256,
        "directions": list(DIRECTIONS),
        "checkpoints": {
            name: {
                "route": ref.route,
                "cache_sha256": ref.cache_sha256,
                "scalars": dict(ref.scalars),
            }
            for name, ref in references.items()
        },
    }
    (directory / REFERENCE_SIDECAR).write_text(
        _canonical(sidecar), encoding="utf-8", newline="\n"
    )


def _expected_digest(name: str, route: object) -> str | None:
    if route == VERIFIED:
        return CACHE_SHA256[name]
    if route == RECONSTRUCTED:
        return None
    raise p4.IntegrityError(f"{name}: unknown route {route!r}")


def load_references(directory: pathlib.Path) -> dict[str, Reference]:
    """Loads the committed reference directions.

    Args:
        directory: The directory of write_references.

    Returns:
        Reference per checkpoint, in the order of CHECKPOINTS.

    Raises:
        IntegrityError: A file is missing, the sidecar names an unknown
            checkpoint, another caption order, another direction list, a
            route other than VERIFIED or RECONSTRUCTED, a cache digest other
            than the pinned one on a verified route or any digest on a
            reconstructed one, or a scalar that is missing or not finite, or
            a direction has no finite one-dimensional unit array.
    """
    sidecar_path = directory / REFERENCE_SIDECAR
    arrays_path = directory / REFERENCE_ARRAYS
    for path in (sidecar_path, arrays_path):
        if not path.is_file():
            raise p4.IntegrityError(f"No committed reference file {path}")
    sidecar = json.loads(sidecar_path.read_text("utf-8"))
    if sidecar.get("caption_order_sha256") != CAPTION_ORDER_SHA256:
        raise p4.IntegrityError(
            "The references were built on another caption order"
        )
    if sidecar.get("directions") != list(DIRECTIONS):
        raise p4.IntegrityError(
            f"The references hold the directions {sidecar.get('directions')}"
        )
    entries = sidecar["checkpoints"]
    unknown = sorted(set(entries) - set(CHECKPOINTS))
    if unknown:
        raise p4.IntegrityError(f"References of unknown checkpoints: {unknown}")
    references = {}
    with np.load(arrays_path, allow_pickle=False) as data:
        for name in (n for n in CHECKPOINTS if n in entries):
            entry = entries[name]
            route = entry["route"]
            digest = _expected_digest(name, route)
            if entry["cache_sha256"] != digest:
                raise p4.IntegrityError(
                    f"{name}: route {route} records the cache digest "
                    f"{entry['cache_sha256']!r}, expected {digest!r}"
                )
            scalars = entry["scalars"]
            if set(scalars) != set(SCALARS) or not all(
                _is_real(scalars[key]) for key in SCALARS
            ):
                raise p4.IntegrityError(
                    f"{name}: the scalars {scalars} are not the eight finite "
                    "values of SCALARS"
                )
            directions = {}
            for key in DIRECTIONS:
                member = f"{name}/{key}"
                if member not in data.files:
                    raise p4.IntegrityError(f"No reference array {member}")
                directions[key] = _unit_vector(member, data[member])
            references[name] = Reference(
                route=route,
                cache_sha256=digest,
                scalars={key: float(scalars[key]) for key in SCALARS},
                directions=directions,
            )
    return references


def check_g3(
    references: Mapping[str, Reference],
    checkpoint: str,
    recomputed: Mapping[str, npt.ArrayLike],
) -> dict[str, Any]:
    """Applies gate G3 to the directions recomputed at run time.

    Args:
        references: The committed references.
        checkpoint: The checkpoint being run.
        recomputed: Direction per name of DIRECTIONS, recomputed from the
            caption embeddings of this run.

    Returns:
        The route of the checkpoint's reference and the cosine of every
        recomputed direction with its reference.

    Raises:
        IntegrityError: The checkpoint is not one of the 18, a reference
            of the 18 checkpoints is missing, a direction is missing or has
            another shape than its reference, or a cosine is undefined or
            below G3_MIN_COSINE.
    """
    if checkpoint not in CHECKPOINTS:
        raise p4.IntegrityError(
            f"Gate G3: {checkpoint!r} is not a decision checkpoint"
        )
    missing = [name for name in CHECKPOINTS if name not in references]
    if missing:
        raise p4.IntegrityError(
            f"Gate G3: no committed reference for {missing}"
        )
    reference = references[checkpoint]
    cosines = {}
    for name in DIRECTIONS:
        if name not in recomputed:
            raise p4.IntegrityError(
                f"Gate G3: {checkpoint} has no direction {name}"
            )
        vector = np.asarray(recomputed[name], dtype=np.float64)
        ref = reference.directions[name]
        if vector.shape != ref.shape:
            raise p4.IntegrityError(
                f"Gate G3: {checkpoint} direction {name} has shape "
                f"{vector.shape}, its reference {ref.shape}"
            )
        norm = float(np.linalg.norm(vector) * np.linalg.norm(ref))
        cosine = (
            float(vector @ ref) / norm
            if norm > 0 and math.isfinite(norm)
            else math.nan
        )
        if not cosine >= G3_MIN_COSINE:
            raise p4.IntegrityError(
                f"Gate G3: {checkpoint} direction {name} has cosine {cosine} "
                f"with its reference, below {G3_MIN_COSINE}"
            )
        cosines[name] = cosine
    return {"route": reference.route, "cosines": cosines}


PROMINENT_RANKING_ITEMS = 2574
"""Ranking items of `coco-prominent` at full availability (memo 2.1, A15)."""

_STATUSES = ("available", "unavailable")


@dataclasses.dataclass(frozen=True)
class Manifest:
    """One committed manifest of `results/phase4-fetch/`.

    Attributes:
        set_name: One of SET_ORDER.
        status: 'available' or 'unavailable'.
        quotas: The quota m_c of each eligible category.
        items: The manifest items, as written by phase4_benchmarks.
        sha256: SHA-256 of the manifest file, its manifest hash.
    """

    set_name: str
    status: str
    quotas: Mapping[str, int]
    items: tuple[Mapping[str, Any], ...]
    sha256: str


_HEX64 = re.compile("[0-9a-f]{64}")
_DHASH = re.compile("[0-9a-f]{16}")
_METHODS = ("pointing", "counting")
_MANIFEST_FIELDS = frozenset({"set", "status", "quotas", "items"})


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _matches(pattern: re.Pattern[str]) -> Callable[[object], bool]:
    def check(value: object) -> bool:
        return isinstance(value, str) and pattern.fullmatch(value) is not None

    return check


_KINDS: Mapping[str, Callable[[object], bool]] = MappingProxyType(
    {
        "an integer": _is_int,
        "a boolean": lambda value: isinstance(value, bool),
        "a finite number": _is_real,
        "a string": lambda value: isinstance(value, str),
        "64 lowercase hex digits": _matches(_HEX64),
        "16 lowercase hex digits": _matches(_DHASH),
        "pointing or counting": lambda value: value in _METHODS,
    }
)
"""Type rule of every kind of manifest field, by its description."""


def _fields(set_name: str) -> dict[str, str]:
    """Returns the kind of every field of an item of the set.

    The fields are those the U2 manifest writer records (memo 3.2 and the
    covariates of memo 3.3): COCO image ids are JSON integers, PixMo ids
    the lowercase hex `image_sha256`, and `dhash` 16 hex digits (A12).
    """
    coco = set_name in p4.COCO_SETS
    fields = {
        "image_id": "an integer" if coco else "64 lowercase hex digits",
        "category": "a string",
        "count": "an integer",
        "key": "a string",
        "ranking": "a boolean",
        "boundary": "a boolean",
        "sha256": "64 lowercase hex digits",
        "size": "an integer",
        "dhash": "16 lowercase hex digits",
        "mean_gradient": "a finite number",
        "jpeg_bpp": "a finite number",
    }
    if coco:
        fields |= {
            "item_area": "a finite number",
            "n_other": "an integer",
            "cover": "a finite number",
            "has_crowd": "a boolean",
        }
    else:
        fields["n_labels_other"] = "an integer"
    if set_name == p4.PIXMO_MIXED:
        fields["method"] = "pointing or counting"
    return fields


def _check_item(set_name: str, item: object) -> None:
    fields = _fields(set_name)
    if not isinstance(item, Mapping) or set(item) != set(fields):
        raise p4.IntegrityError(
            f"Gate G1: {set_name} item {item} does not hold exactly the "
            f"fields {sorted(fields)}"
        )
    for field, kind in fields.items():
        if not _KINDS[kind](item[field]):
            raise p4.IntegrityError(
                f"Gate G1: {set_name} item {item['key']!r} has {field} "
                f"{item[field]!r}, not {kind}"
            )
    try:
        key = p4.Phase4Item(
            set_name, str(item["image_id"]), item["category"], item["count"]
        ).key
    except ValueError as error:
        raise p4.IntegrityError(
            f"Gate G1: {set_name} item {item['key']!r} is invalid: {error}"
        ) from error
    if item["key"] != key:
        raise p4.IntegrityError(
            f"Gate G1: {set_name} item {item['key']!r} does not carry its "
            f"key {key!r}"
        )


def _check_balance(manifest: Manifest) -> None:
    """Checks the quotas, the item order and the exact balance (memo 3.2).

    Each category holds m_c items at each count 3..10, all ranking, and
    BOUNDARY_FACTOR * m_c items at N = 1 and at N = 2, all boundary; the
    first m_c items at N = 2 in key order are also ranking items, as the
    U2 walk accepts them.
    """
    name = manifest.set_name
    quotas = manifest.quotas
    if len(quotas) < p4.MIN_CATEGORIES:
        raise p4.IntegrityError(
            f"Gate G1: {name} has {len(quotas)} categories, fewer "
            f"than {p4.MIN_CATEGORIES}"
        )
    for category, quota in quotas.items():
        if not _is_int(quota) or not p4.QUOTA_FLOOR <= quota <= p4.QUOTA_CAP:
            raise p4.IntegrityError(
                f"Gate G1: {name} category {category} has quota {quota!r}"
            )
    items = manifest.items
    order = [(item["category"], item["count"], item["key"]) for item in items]
    if order != sorted(order):
        raise p4.IntegrityError(
            f"Gate G1: {name} items are not sorted by (category, N, key)"
        )
    pairs = {(item["image_id"], item["category"]) for item in items}
    keys = {item["key"] for item in items}
    if len(pairs) != len(items) or len(keys) != len(items):
        raise p4.IntegrityError(f"Gate G1: {name} repeats an item")
    cells: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        cells[(item["category"], item["count"])].append(item)
    expected = {
        (category, count): quota
        if count > p4.COUNT_MIN
        else p4.BOUNDARY_FACTOR * quota
        for category, quota in quotas.items()
        for count in range(1, p4.COUNT_MAX + 1)
    }
    sizes = {cell: len(found) for cell, found in cells.items()}
    if sizes != expected:
        wrong = sorted(
            cell
            for cell in set(sizes) | set(expected)
            if sizes.get(cell) != expected.get(cell)
        )
        raise p4.IntegrityError(
            f"Gate G1: {name} breaks the exact balance at {wrong[:5]}"
        )
    for (category, count), found in cells.items():
        for index, item in enumerate(found):
            ranking = count >= p4.COUNT_MIN and index < quotas[category]
            boundary = count <= p4.COUNT_MIN
            if (item["ranking"], item["boundary"]) != (ranking, boundary):
                raise p4.IntegrityError(
                    f"Gate G1: {name} breaks the exact balance: item "
                    f"{item['key']!r} has ranking {item['ranking']} and "
                    f"boundary {item['boundary']}, expected {ranking} and "
                    f"{boundary}"
                )


def manifest_images(
    manifest: Manifest,
) -> tuple[npt.NDArray[Any], tuple[str, ...], tuple[int, ...]]:
    """Returns the distinct images of a manifest with their byte records.

    Args:
        manifest: A loaded manifest.

    Returns:
        The ascending distinct image identifiers (COCO ids as integers in
        numeric order, PixMo hashes as strings), and the byte SHA-256 and
        length of each.

    Raises:
        IntegrityError: Two items of one image carry different byte records.
    """
    records: dict[Any, tuple[str, int]] = {}
    for item in manifest.items:
        record = (item["sha256"], item["size"])
        if records.setdefault(item["image_id"], record) != record:
            raise p4.IntegrityError(
                f"Gate G1: {manifest.set_name} image {item['image_id']} has "
                "two byte records"
            )
    coco = manifest.set_name in p4.COCO_SETS
    ids = sorted(records, key=int if coco else str)
    array = np.array(ids, dtype=np.int64 if coco else np.str_)
    return (
        array,
        tuple(records[i][0] for i in ids),
        tuple(records[i][1] for i in ids),
    )


def load_manifest(path: pathlib.Path) -> Manifest:
    """Loads one committed manifest and checks gate G1 on it.

    An available manifest needs at least MIN_CATEGORIES categories, integer
    quotas in QUOTA_FLOOR..QUOTA_CAP, items of exactly the fields and JSON
    types the U2 writer records (memo 3.2 and 3.3) with their own keys and
    finite covariates, the canonical item order (category, N, key), no
    repeated item, exact balance (m_c ranking items at each count 2..10,
    3 * m_c boundary items at N = 1 and at N = 2, the first m_c of N = 2 in
    key order being the ranking ones) and one byte record per image.

    Args:
        path: `manifest-<set>.json`.

    Returns:
        The manifest with its manifest hash.

    Raises:
        IntegrityError: The file is missing, names another set, or fails G1.
    """
    if not path.is_file():
        raise p4.IntegrityError(f"No committed manifest at {path}")
    data = path.read_bytes()
    content = json.loads(data.decode("utf-8"))
    if (
        not isinstance(content, dict)
        or set(content) != _MANIFEST_FIELDS
        or not isinstance(content["quotas"], dict)
        or not isinstance(content["items"], list)
    ):
        raise p4.IntegrityError(
            f"Gate G1: {path} does not hold exactly the fields "
            f"{sorted(_MANIFEST_FIELDS)} with a quota table and an item list"
        )
    expected = path.name.removeprefix("manifest-").removesuffix(".json")
    if content["set"] != expected or content["set"] not in p4.SET_ORDER:
        raise p4.IntegrityError(
            f"{path} holds the manifest of {content['set']}"
        )
    if content["status"] not in _STATUSES:
        raise p4.IntegrityError(f"{path} has status {content['status']}")
    manifest = Manifest(
        set_name=content["set"],
        status=content["status"],
        quotas=dict(content["quotas"]),
        items=tuple(content["items"]),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    if manifest.status == "available":
        for item in manifest.items:
            _check_item(manifest.set_name, item)
        _check_balance(manifest)
        manifest_images(manifest)
    return manifest


def load_manifests(directory: pathlib.Path) -> dict[str, Manifest]:
    """Loads the four committed manifests; both primary sets must be available.

    The primary sets are loaded and checked first, so an unavailable primary
    set reports G1 even when the walk stopped before any secondary set (A14).

    Args:
        directory: `results/phase4-fetch/`.

    Returns:
        Manifest per set, in SET_ORDER.

    Raises:
        IntegrityError: A manifest is missing or fails G1, or a primary set
            is unavailable (the run stops at G1 before any embedding).
    """
    secondary = [name for name in p4.SET_ORDER if name not in p4.PRIMARY_SETS]
    manifests = {}
    for name in (*p4.PRIMARY_SETS, *secondary):
        manifests[name] = load_manifest(directory / f"manifest-{name}.json")
        if name in p4.PRIMARY_SETS and manifests[name].status != "available":
            raise p4.IntegrityError(
                f"Gate G1: primary set {name} is {manifests[name].status}"
            )
    return {name: manifests[name] for name in p4.SET_ORDER}


def check_prominent_tables(
    candidates: Iterable[phase4_benchmarks.Candidate],
) -> dict[str, int]:
    """Checks the `coco-prominent` candidates against memo section 2.1 (A15).

    Args:
        candidates: The `coco-prominent` candidates of the pinned tables.

    Returns:
        The quota m_c of each pre-eligible category.

    Raises:
        IntegrityError: The tables do not give 17 pre-eligible categories
            and 2574 ranking items.
    """
    table = phase4_benchmarks.pre_eligible(candidates)
    quotas = {name: row.quota for name, row in table.items()}
    ranking = len(st.RANKING_COUNTS) * sum(quotas.values())
    categories = p4.PRE_ELIGIBLE_CATEGORIES[p4.COCO_PROMINENT]
    if len(quotas) != categories or ranking != PROMINENT_RANKING_ITEMS:
        raise p4.IntegrityError(
            f"{p4.COCO_PROMINENT}: {len(quotas)} categories and {ranking} "
            f"ranking items, expected {categories} and "
            f"{PROMINENT_RANKING_ITEMS}"
        )
    return quotas


class Encoder(Protocol):
    """One checkpoint's towers, as the Phase 4 pipeline uses them."""

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Returns raw embeddings of texts used verbatim."""
        ...

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Returns raw embeddings of RGB images, in order."""
        ...

    def logit_scale(self) -> float:
        """Returns the exponentiated logit scale, as Phase 3 reads it."""
        ...


@dataclasses.dataclass(frozen=True)
class SetImages:
    """Unit image embeddings of one set.

    Attributes:
        ids: Ascending distinct image identifiers of the manifest.
        x: Unit embedding of each image, shape (images, dim).
        key: The G2 cache key the embeddings are bound to.
    """

    ids: npt.NDArray[Any]
    x: _arrays.FloatArray
    key: str


def image_cache_key(
    manifest: Manifest, *, checkpoint_pin: str, preprocess: str
) -> str:
    """Returns the G2 key of the image embeddings of one set.

    Args:
        manifest: The committed manifest.
        checkpoint_pin: Identifier of the pinned checkpoint files.
        preprocess: Identifier of the image preprocessing.

    Returns:
        SHA-256 of the canonical JSON of the set, the manifest hash, the
        ordered byte hashes of its images, the checkpoint pin and the
        preprocessing identifier.
    """
    _, hashes, _ = manifest_images(manifest)
    parts = {
        "set": manifest.set_name,
        "manifest_sha256": manifest.sha256,
        "image_sha256": list(hashes),
        "checkpoint": checkpoint_pin,
        "preprocess": preprocess,
    }
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _verified(
    manifest: Manifest,
    read_image: Callable[[str], bytes],
    image_id: Any,
    sha256: str,
    size: int,
) -> bytes:
    try:
        data = read_image(str(image_id))
    except OSError as error:
        raise p4.IntegrityError(
            f"Gate G2: {manifest.set_name} image {image_id} is missing: {error}"
        ) from error
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
        raise p4.IntegrityError(
            f"Gate G2: {manifest.set_name} image {image_id} differs from its "
            "manifest entry"
        )
    return data


def _check_raw(source: str, raw: npt.NDArray[Any], images: int) -> None:
    """Refuses embeddings that are not one finite row per image (G2)."""
    if raw.ndim != 2 or len(raw) != images:
        raise p4.IntegrityError(
            f"Gate G2: {source} holds embeddings of shape {raw.shape}, "
            f"expected one row per image of {images}"
        )
    if not np.all(np.isfinite(raw)):
        raise p4.IntegrityError(
            f"Gate G2: {source} holds embeddings that are not finite"
        )


def embed_set(
    encoder: Encoder,
    manifest: Manifest,
    *,
    read_image: Callable[[str], bytes],
    cache_path: pathlib.Path,
    checkpoint_pin: str,
    preprocess: str,
) -> SetImages:
    """Embeds the images of one available set under gate G2.

    The bytes of every image are checked against the manifest on every call,
    with or without a cache. A cache is used only when its stored key equals
    image_cache_key; a cache with another key is refused, never rebuilt.

    Args:
        encoder: The checkpoint's towers.
        manifest: The committed manifest of the set.
        read_image: Bytes of an image by its manifest identifier as a string.
        cache_path: The embedding cache file of this set and checkpoint.
        checkpoint_pin: Identifier of the pinned checkpoint files.
        preprocess: Identifier of the image preprocessing.

    Returns:
        The unit embeddings of the distinct images, in id order.

    Raises:
        IntegrityError: The set is unavailable, an image is missing or
            differs from its manifest entry, the cache lacks its key or
            embeddings or was built for another manifest or image set, or
            the cached or fresh embeddings are not one finite row per image.
    """
    if manifest.status != "available":
        raise p4.IntegrityError(
            f"{manifest.set_name} is unavailable; nothing to embed"
        )
    ids, hashes, sizes = manifest_images(manifest)
    key = image_cache_key(
        manifest, checkpoint_pin=checkpoint_pin, preprocess=preprocess
    )
    records = list(zip(ids.tolist(), hashes, sizes, strict=True))

    def images() -> Iterator[Image.Image]:
        for image_id, sha256, size in records:
            data = _verified(manifest, read_image, image_id, sha256, size)
            yield p4.decode_rgb(data)

    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            missing = sorted({"key", "raw"} - set(cached.files))
            if missing:
                raise p4.IntegrityError(
                    f"Gate G2: {cache_path} has no array {missing}"
                )
            stored, raw = str(cached["key"]), np.asarray(cached["raw"])
        if stored != key:
            raise p4.IntegrityError(
                f"Gate G2: {cache_path} was built for another manifest, image "
                "set, checkpoint or preprocessing"
            )
        _check_raw(str(cache_path), raw, len(ids))
        for image_id, sha256, size in records:
            _verified(manifest, read_image, image_id, sha256, size)
    else:
        raw = np.asarray(encoder.embed_images(images()), dtype=np.float32)
        _check_raw("the encoder", raw, len(ids))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_path.with_name(cache_path.name + ".partial.npz")
        np.savez(partial, raw=raw, key=np.array(key))
        partial.replace(cache_path)
    return SetImages(
        ids=ids, x=_arrays.unit_rows(raw.astype(np.float64)), key=key
    )


_CONTROLS = MappingProxyType(
    {
        p4.COCO_FRESH: ("item_area", "n_other", "mean_gradient", "jpeg_bpp"),
        p4.COCO_PROMINENT: (
            "item_area",
            "n_other",
            "mean_gradient",
            "jpeg_bpp",
        ),
        p4.PIXMO_POINTS: ("n_labels_other", "mean_gradient", "jpeg_bpp"),
        p4.PIXMO_MIXED: ("n_labels_other", "mean_gradient", "jpeg_bpp"),
    }
)
"""Control columns of partial_wc per set (memo 3.4), before the method."""

_COUNTING = "counting"
Q6_LABEL = "R0 with a told support"
"""Name of the told-prior analysis in every output (memo section 5, Q6)."""
_RANKED_DIRECTIONS = (
    "w",
    "w_AA",
    "w_BB",
    "w_2to10",
    "w_2to10_AA",
    "w_2to10_BB",
)


@dataclasses.dataclass(frozen=True)
class _Sample:
    """The items of one available set, aligned with its image embeddings."""

    name: str
    quotas: Mapping[str, int]
    ids: npt.NDArray[Any]
    rows: npt.NDArray[np.intp]
    count: npt.NDArray[np.int64]
    category: npt.NDArray[np.str_]
    image: npt.NDArray[Any]
    ranking: npt.NDArray[np.bool_]
    boundary: npt.NDArray[np.bool_]
    controls: _arrays.FloatArray
    columns: Mapping[str, npt.NDArray[Any]]
    x: _arrays.FloatArray

    def items(
        self,
        score: npt.ArrayLike,
        mask: npt.NDArray[np.bool_],
        *,
        controls: bool = False,
    ) -> st.Items:
        values = np.asarray(score, dtype=np.float64)
        return st.Items(
            score=values[mask],
            count=self.count[mask],
            category=self.category[mask],
            image=self.image[mask],
            controls=self.controls[mask] if controls else None,
        )


def _sample(
    manifest: Manifest, images: SetImages, checkpoint_pin: str, preprocess: str
) -> _Sample:
    ids, _, _ = manifest_images(manifest)
    if not np.array_equal(ids, images.ids) or images.x.shape[0] != len(ids):
        raise p4.IntegrityError(
            f"The image embeddings given for {manifest.set_name} are not those "
            "of its manifest"
        )
    key = image_cache_key(
        manifest, checkpoint_pin=checkpoint_pin, preprocess=preprocess
    )
    if images.key != key:
        raise p4.IntegrityError(
            f"Gate G2: the image embeddings given for {manifest.set_name} "
            f"were not built for its manifest, the checkpoint pin "
            f"{checkpoint_pin!r} and the preprocessing {preprocess!r}"
        )
    index = {image_id: row for row, image_id in enumerate(ids.tolist())}
    items = manifest.items
    names = _CONTROLS[manifest.set_name]
    controls = [[float(item[name]) for name in names] for item in items]
    if manifest.set_name == p4.PIXMO_MIXED:
        for row, item in zip(controls, items, strict=True):
            row.append(float(item["method"] == _COUNTING))
    keys = ("cover", "n_other", "has_crowd")
    columns = {
        key: np.array([item.get(key, 0) for item in items], dtype=np.float64)
        for key in keys
    }
    rows = np.array([index[item["image_id"]] for item in items], dtype=np.intp)
    return _Sample(
        name=manifest.set_name,
        quotas=dict(manifest.quotas),
        ids=ids,
        rows=rows,
        count=np.array([item["count"] for item in items], dtype=np.int64),
        category=np.array([item["category"] for item in items], dtype=np.str_),
        image=ids[rows],
        ranking=np.array([bool(item["ranking"]) for item in items]),
        boundary=np.array([bool(item["boundary"]) for item in items]),
        controls=np.asarray(controls, dtype=np.float64),
        columns=columns,
        x=images.x[rows],
    )


def _float(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def _estimate(
    value: float | None, replicates: list[float | None]
) -> dict[str, Any]:
    interval = st.percentile_interval(replicates)
    return {
        "value": _float(value),
        "low": interval.low,
        "high": interval.high,
        "undefined": interval.undefined,
    }


class _Bootstrap:
    """Full-sample value and replicate values of statistics on one set."""

    def __init__(self, sample: _Sample, replicates: int) -> None:
        self._draws = st.image_draws(sample.ids, replicates)

    def run(
        self, statistic: Callable[..., float | None], *samples: st.Items
    ) -> tuple[float | None, list[float | None]]:
        return statistic(*samples), st.replicate_values(
            statistic, self._draws, *samples
        )


def _difference(
    first: tuple[float | None, list[float | None]],
    second: tuple[float | None, list[float | None]],
) -> dict[str, Any]:
    value = (
        None if first[0] is None or second[0] is None else first[0] - second[0]
    )
    return _estimate(value, st.paired_difference(first[1], second[1]))


def _ranked(
    sample: _Sample,
    projection: _arrays.FloatArray,
    caption_set: number.Captions,
    null_samples: int,
    seed: int,
) -> dict[str, Any]:
    """rho_wc of a projection with T1 and T2 against its own null bands."""
    value = _ranking_rho(sample, projection)
    rho = None if math.isnan(value) else value
    bands = sensitivity.null_bands(
        sample.x[sample.ranking],
        lambda values: _ranking_rho(sample, values),
        caption_set.x,
        caption_set.n,
        caption_set.groups,
        n_samples=null_samples,
        seed=seed,
    )
    q95 = dict(zip(decision.NULL_BANDS, bands.as_tuple(), strict=True))
    t2 = rho is not None and all(
        band is not None and abs(rho) > band for band in q95.values()
    )
    return {
        "rho_wc": _float(rho),
        "null_q95": q95,
        "t1": rho is not None and rho >= decision.MIN_RHO,
        "t2": t2,
    }


def _ranking_rho(sample: _Sample, values: npt.NDArray[Any]) -> float:
    """rho_wc of a projection of the ranking items, NaN when undefined."""
    mask = sample.ranking
    items = st.Items(
        score=values,
        count=sample.count[mask],
        category=sample.category[mask],
        image=sample.image[mask],
    )
    rho = st.rho_wc(items, sample.quotas)
    return math.nan if rho is None else rho


def _within(result: confounds.WithinCategory) -> dict[str, Any]:
    return {
        "rho": _float(result.rho),
        "n_items": result.n_items,
        "categories": len(result.categories),
    }


def _strata(sample: _Sample, p: _arrays.FloatArray) -> dict[str, Any]:
    """The exploratory Q3 strata of the coco-fresh ranking set."""
    mask = sample.ranking
    score, count, category = p[mask], sample.count[mask], sample.category[mask]
    options = {
        "min_category": decision.MIN_CATEGORY,
        "min_distinct": decision.MIN_DISTINCT,
    }

    def within(rows: npt.NDArray[np.bool_]) -> dict[str, Any]:
        return _within(
            confounds.within_category_rho(
                score[rows], count[rows], category[rows], **options
            )
        )

    image = sample.image[mask]
    _, inverse, per_image = np.unique(
        image, return_inverse=True, return_counts=True
    )
    terciles = confounds.tercile_strata(
        score, count, category, sample.columns["n_other"][mask], **options
    )
    return {
        "low_prominence": within(
            sample.columns["cover"][mask] < p4.PROMINENCE_LOW
        ),
        "clutter_terciles": [
            {
                "index": stratum.index,
                "low": stratum.low,
                "high": stratum.high,
                **_within(stratum.result),
            }
            for stratum in terciles
        ],
        "no_crowd": within(sample.columns["has_crowd"][mask] == 0),
        "single_item_images": within(per_image[inverse] == 1),
    }


def _q7(sample: _Sample, p: _arrays.FloatArray) -> dict[str, Any]:
    """Per-category structure of rho_wc (exploratory).

    The unweighted mean is undefined when any category value is undefined
    (memo 3.4).
    """
    mask = sample.ranking
    items = sample.items(p, mask)
    per_category = {
        name: _float(seen.spearman(*items.of(name, "score", "count")))
        for name in sorted(sample.quotas)
    }
    values = list(per_category.values())
    defined = [v for v in values if v is not None]

    def over(names: Sequence[str]) -> float | None:
        if not names:
            return None
        rows = np.isin(sample.category, list(names)) & mask
        quotas = {name: sample.quotas[name] for name in names}
        return _float(st.rho_wc(sample.items(p, rows), quotas))

    names = sorted(sample.quotas)
    overlap = sensitivity.overlaps_object_noun(names)
    return {
        "per_category": per_category,
        "unweighted_mean": float(np.mean(defined))
        if len(defined) == len(values)
        else None,
        "without_person": over([n for n in names if n != "person"])
        if "person" in names
        else None,
        "overlap": over([n for n, o in zip(names, overlap, strict=True) if o]),
        "no_overlap": over(
            [n for n, o in zip(names, overlap, strict=True) if not o]
        ),
    }


def _prompt_x(
    encoder: Encoder, categories: Sequence[str]
) -> dict[str, _arrays.FloatArray]:
    """Unit prompt embeddings for counts 2..10 per category (memo 4, S2)."""
    phrases = {name: p4.prompt_plural(name) for name in categories}
    prompts = realbench.build_prompts(
        sorted(set(phrases.values())), st.RANKING_COUNTS, "single"
    )
    texts = [text for row in prompts.texts for prompt in row for text in prompt]
    unit = _arrays.unit_rows(
        np.asarray(encoder.embed_texts(texts), dtype=np.float64)
    )
    width = len(st.RANKING_COUNTS)
    by_phrase = {
        phrase: unit[index * width : (index + 1) * width]
        for index, phrase in enumerate(prompts.noun_phrases)
    }
    return {name: by_phrase[phrase] for name, phrase in phrases.items()}


def _primary(
    encoder: Encoder,
    sample: _Sample,
    directions: Mapping[str, _arrays.FloatArray],
    side: TextSide,
    committed: Mapping[str, float],
    replicates: int,
    null_samples: int,
    seed: int,
) -> dict[str, Any]:
    """Q1 to Q7 of one primary set (memo section 5)."""
    rank, bound = sample.ranking, sample.boundary
    quotas = sample.quotas
    boot = _Bootstrap(sample, replicates)
    p = sample.x @ directions["w"]
    p_pl = sample.x @ directions["v_pl"]
    p_refit = sample.x @ directions["w_2to10"]

    def rho(items: st.Items) -> float | None:
        return st.rho_wc(items, quotas)

    def a12(items: st.Items) -> float | None:
        return st.a12(items, quotas)

    rho_p = boot.run(rho, sample.items(p, rank))
    rho_pl = boot.run(rho, sample.items(p_pl, rank))
    rho_refit = boot.run(rho, sample.items(p_refit, rank))
    a_adj = boot.run(lambda i: st.a_adj(i, quotas), sample.items(p, rank))
    partial = boot.run(
        lambda i: st.partial_wc(i, quotas), sample.items(p, rank, controls=True)
    )
    a12_p = boot.run(a12, sample.items(p, bound))
    a12_pl = boot.run(a12, sample.items(p_pl, bound))
    helper = confounds.within_category_rho(
        p[rank],
        sample.count[rank],
        sample.category[rank],
        min_category=decision.MIN_CATEGORY,
        min_distinct=decision.MIN_DISTINCT,
    )
    ranked = {
        name: _ranked(
            sample,
            sample.x[rank] @ directions[name],
            side.captions[name],
            null_samples,
            seed,
        )
        for name in _RANKED_DIRECTIONS
    }
    curve = {"1": float(np.mean(p[bound & (sample.count == 1)]))}
    for n in st.RANKING_COUNTS:
        curve[str(n)] = float(np.mean(p[rank & (sample.count == n)]))
    zero_shot_x = _prompt_x(encoder, sorted(quotas))
    class_x = np.stack([zero_shot_x[name] for name in sample.category[rank]])
    zero_shot = st.zero_shot_expectation(
        sample.x[rank], class_x, encoder.logit_scale()
    )
    full = np.zeros(len(p))
    full[rank] = zero_shot
    rho_zs = boot.run(rho, sample.items(full, rank))
    probe = np.zeros(len(p))
    probe[rank] = st.probe_scores(
        sample.x[rank], sample.count[rank], sample.image[rank]
    )
    told = st.told_support(
        p[rank],
        sample.count[rank],
        sample.image[rank],
        committed["r0_slope"],
        committed["r0_intercept"],
        committed["r0_sigma"],
    )
    q3: dict[str, Any] = {
        "partial_wc": _estimate(*partial),
        "controls": list(_CONTROLS[sample.name]),
        "object_size": sample.name in p4.COCO_SETS,
    }
    if sample.name == p4.COCO_FRESH:
        q3["strata"] = _strata(sample, p)
    return {
        "q1": {
            "rho_wc": _estimate(*rho_p),
            "rho_wc_helper": _float(helper.rho),
            "a_adj": _estimate(*a_adj),
            "snr": dataclasses.asdict(st.snr(sample.items(p, rank))),
        },
        "directions": ranked,
        "plural": {
            "rho_wc": _estimate(*rho_pl),
            "difference": _difference(rho_p, rho_pl),
        },
        "q2": {
            "a12": _estimate(*a12_p),
            "a12_plural": _estimate(*a12_pl),
            "d": _difference(a12_pl, a12_p),
            "a1m": _float(
                st.a1m(sample.items(p, rank), sample.items(p, bound), quotas)
            ),
            "a1m_plural": _float(
                st.a1m(
                    sample.items(p_pl, rank), sample.items(p_pl, bound), quotas
                )
            ),
            "curve": curve,
        },
        "q3": q3,
        "q4": {
            "probe": {
                "rho_wc": _float(rho(sample.items(probe, rank))),
                "a_adj": _float(st.a_adj(sample.items(probe, rank), quotas)),
            },
            "zero_shot": {
                "rho_wc": _float(rho_zs[0]),
                "a_adj": _float(st.a_adj(sample.items(full, rank), quotas)),
                "difference": _difference(rho_p, rho_zs),
            },
        },
        "q5": {
            "rho_wc": _estimate(*rho_refit),
            "a_adj": _float(st.a_adj(sample.items(p_refit, rank), quotas)),
            "difference": _difference(rho_refit, rho_p),
        },
        "q6": {"label": Q6_LABEL, **dataclasses.asdict(told)},
        "q7": _q7(sample, p),
    }


def _settings(replicates: int, null_samples: int) -> dict[str, float]:
    settings = decision.preregistered_settings()
    settings["bootstrap"] = replicates
    settings["null_samples"] = null_samples
    return settings


def _provenance(
    manifest: Manifest, images: SetImages, sample: _Sample
) -> dict[str, Any]:
    return {
        "status": manifest.status,
        "manifest_sha256": manifest.sha256,
        "cache_key": images.key,
        "items": {
            "ranking": int(sample.ranking.sum()),
            "boundary": int(sample.boundary.sum()),
            "images": len(sample.ids),
            "categories": len(sample.quotas),
        },
    }


def _secondary(
    sample: _Sample,
    directions: Mapping[str, _arrays.FloatArray],
    side: TextSide,
    replicates: int,
    null_samples: int,
    seed: int,
) -> dict[str, Any]:
    """S4 on `coco-prominent` and S7 on `pixmo-mixed` (memo section 7)."""
    p = sample.x @ directions["w"]
    rank = sample.ranking
    record: dict[str, Any] = {
        "directions": {
            "w": _ranked(
                sample, p[rank], side.captions["w"], null_samples, seed
            )
        }
    }
    if sample.name == p4.PIXMO_MIXED:
        boot = _Bootstrap(sample, replicates)
        quotas = sample.quotas
        record["a_adj"] = _estimate(
            *boot.run(lambda i: st.a_adj(i, quotas), sample.items(p, rank))
        )
        record["partial_wc"] = _estimate(
            *boot.run(
                lambda i: st.partial_wc(i, quotas),
                sample.items(p, rank, controls=True),
            )
        )
        record["controls"] = [*_CONTROLS[sample.name], "method_counting"]
    return record


def _cross_probe(train: _Sample, test: _Sample) -> dict[str, Any]:
    """The probe fitted on one primary set and scored on the other."""
    scores = np.zeros(len(test.count))
    scores[test.ranking] = st.cross_probe_scores(
        train.x[train.ranking], train.count[train.ranking], test.x[test.ranking]
    )
    items = test.items(scores, test.ranking)
    return {
        "rho_wc": _float(st.rho_wc(items, test.quotas)),
        "a_adj": _float(st.a_adj(items, test.quotas)),
        "trained_on": train.name,
    }


def measure_checkpoint(
    encoder: Encoder,
    *,
    checkpoint: str,
    references: Mapping[str, Reference],
    manifests: Mapping[str, Manifest],
    images: Mapping[str, SetImages],
    committed: Mapping[str, float],
    checkpoint_pin: str,
    preprocess: str,
    replicates: int = st.BOOTSTRAP,
    null_samples: int = decision.NULL_SAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Computes the per-checkpoint statistics of memo sections 5 to 7.

    The captions are embedded again, their directions must pass gate G3,
    and every projection then uses the committed reference vectors. Primary
    sets get Q1 to Q7 with the shared image bootstrap; `coco-prominent` gets
    S4 and `pixmo-mixed` S7; an unavailable secondary set is skipped.

    Args:
        encoder: The checkpoint's towers.
        checkpoint: One of CHECKPOINTS.
        references: The committed references of all 18 checkpoints.
        manifests: Manifest per set, from load_manifests.
        images: Embeddings per available set, from embed_set.
        committed: committed_scalars of the checkpoint; R0 is read from it.
        checkpoint_pin: The pin the embeddings were built with (embed_set);
            every SetImages must carry the image_cache_key of its manifest,
            this pin and `preprocess`.
        preprocess: The preprocessing identifier given to embed_set.
        replicates: Bootstrap replicates (BOOTSTRAP).
        null_samples: Draws per null band (NULL_SAMPLES).
        seed: Run seed of the null bands.

    Returns:
        The per-checkpoint record, JSON-serializable with metrics_json.

    Raises:
        IntegrityError: Gate G3 fails, a primary set is unavailable, or the
            embeddings of a set are not those of its manifest, checkpoint pin
            and preprocessing (G2).
    """
    side = text_side(encoder.embed_texts(caption_texts()))
    reference = check_g3(references, checkpoint, side.directions)
    directions = references[checkpoint].directions
    samples: dict[str, _Sample] = {}
    sets: dict[str, Any] = {}
    for name in p4.SET_ORDER:
        manifest = manifests[name]
        if manifest.status != "available":
            if name in p4.PRIMARY_SETS:
                raise p4.IntegrityError(
                    f"Gate G1: primary set {name} is unavailable"
                )
            sets[name] = {"status": manifest.status}
            continue
        if name not in images:
            raise p4.IntegrityError(f"No image embeddings for {name}")
        sample = _sample(manifest, images[name], checkpoint_pin, preprocess)
        samples[name] = sample
        record = _provenance(manifest, images[name], sample)
        if name in p4.PRIMARY_SETS:
            record |= _primary(
                encoder,
                sample,
                directions,
                side,
                committed,
                replicates,
                null_samples,
                seed,
            )
        else:
            record |= _secondary(
                sample, directions, side, replicates, null_samples, seed
            )
        sets[name] = record
    first, second = p4.PRIMARY_SETS
    for train, test in ((second, first), (first, second)):
        sets[test]["q4"]["cross_probe"] = _cross_probe(
            samples[train], samples[test]
        )
    return {
        "checkpoint": checkpoint,
        "lineage": phase3_registry.PHASE3_LINEAGES[checkpoint],
        "seed": seed,
        "settings": _settings(replicates, null_samples),
        "reference": reference,
        "text": {"scalars": {k: _float(v) for k, v in side.scalars.items()}},
        "sets": sets,
    }


def metrics_json(metrics: Mapping[str, Any]) -> str:
    """Serializes a per-checkpoint record as canonical JSON.

    Raises:
        ValueError: A value is NaN or infinite.
    """
    return _canonical(metrics)


def benchmark_results(
    metrics: Mapping[str, Any],
) -> dict[str, decision.BenchmarkResult]:
    """Builds the inputs of phase4_decision.decide_phase4 of one checkpoint.

    Args:
        metrics: The record of measure_checkpoint, or its parsed JSON.

    Returns:
        BenchmarkResult per decision benchmark.
    """
    results = {}
    for name in decision.DECISION_BENCHMARKS:
        record = metrics["sets"][name]
        q2 = record["q2"]
        results[name] = decision.BenchmarkResult(
            directions={
                key: decision.DirectionResult(
                    rho_wc=record["directions"][key]["rho_wc"],
                    null_q95=dict(record["directions"][key]["null_q95"]),
                )
                for key in decision.DIRECTIONS
            },
            a_adj_lower=record["q1"]["a_adj"]["low"],
            partial_lower=record["q3"]["partial_wc"]["low"],
            plural_rho_wc=record["plural"]["rho_wc"]["value"],
            a12=q2["a12"]["value"],
            a12_lower=q2["a12"]["low"],
            a12_upper=q2["a12"]["high"],
            a12_plural=q2["a12_plural"]["value"],
            a12_plural_lower=q2["a12_plural"]["low"],
            d_lower=q2["d"]["low"],
        )
    return results
