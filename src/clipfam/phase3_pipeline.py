"""Phase 3 orchestration behind the fetch, covariates and phase3 commands.

The integrity gates of amendment A7 run before any embedding: every PixMo
mirror row must match the official table on hash, count and label (read by
column projection), and the TallyQA scan must consider exactly the rows the
design read with the documented retention. The commands in `cli` only parse
arguments and call the functions here.
"""

from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import contextlib
import dataclasses
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any
from typing import Protocol

import numpy as np
import numpy.typing as npt
from PIL import Image
from pyarrow import parquet
import torch

from clipfam import captions
from clipfam import captions_wide
from clipfam import countbench as countbench_data
from clipfam import covariates
from clipfam import dotarrays
from clipfam import fetch
from clipfam import phase3_methods
from clipfam import phase3_registry
from clipfam import phase3_scale_confounds
from clipfam import phase3_secondary
from clipfam import phase3_transductive
from clipfam import realbench
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import axiscount
from clipfam.analysis import confounds
from clipfam.analysis import number
from clipfam.analysis import phase3_decision
from clipfam.analysis import seen
from clipfam.analysis import sensitivity

RUN = "phase3"
"""Default run name of the phase3 command."""
COVARIATES_RUN = "phase3-covariates"
"""Default run name of the covariates command, read by phase3."""
PIXMO_EXPECTED_ROWS: Mapping[str, int] = {"pixmo-test": 464, "pixmo-val": 501}
"""Mirror rows per PixMo split that must match the official table (L4)."""
BENCHMARKS = ("countbench", "pixmo-test", "pixmo-val", "tallyqa-simple")
"""Every benchmark the study reads, in scan order."""
COVARIATE_BENCHMARKS = ("countbench", "pixmo-test", "tallyqa-simple")
"""Benchmarks that get detector covariates; pixmo-val is only a pool."""
DET_SCORE_SENSITIVITY = (0.1, 0.3)
"""Detector thresholds of the T4 sensitivity analysis (memo R3 item 2)."""
_OFFICIAL = "pixmo-official"
_IDENTITY_COLUMNS = ["image_sha256", "count", "label"]


def _identity_rows(path: Path) -> list[tuple[str, int, str]]:
    table = parquet.read_table(path, columns=list(_IDENTITY_COLUMNS))
    return [
        (str(sha), int(count), str(label))
        for sha, count, label in zip(
            *(table.column(name).to_pylist() for name in _IDENTITY_COLUMNS),
            strict=True,
        )
    ]


def verify_pixmo_rows(
    mirror_paths: Sequence[Path],
    official_path: Path,
    *,
    expected_rows: int,
    split: str,
) -> dict[str, int]:
    """Checks the PixMo mirror rows against the official table (gate A7).

    Only the image_sha256, count and label columns are read, so the image
    bytes of the mirror never load.

    Args:
        mirror_paths: Mirror shards of one split.
        official_path: The official table of the same split.
        expected_rows: Mirror rows the design verified for the split.
        split: "pixmo-test" or "pixmo-val", for the messages.

    Returns:
        The mirror row count, the matched row count and the official rows.

    Raises:
        ValueError: The mirror has another row count, duplicate rows, or a
            row whose hash, count and label match no official row.
    """
    rows = [row for path in mirror_paths for row in _identity_rows(path)]
    if len(rows) != expected_rows:
        raise ValueError(
            f"{split}: {len(rows)} mirror rows, expected {expected_rows}"
        )
    if len(set(rows)) != len(rows):
        raise ValueError(f"{split}: the mirror holds duplicate rows")
    official = _identity_rows(official_path)
    known = set(official)
    unmatched = [row for row in rows if row not in known]
    if unmatched:
        hashes = ", ".join(row[0] for row in unmatched[:5])
        raise ValueError(
            f"{split}: {len(unmatched)} mirror rows do not match the official "
            f"table on hash, count and label (first: {hashes})"
        )
    return {
        "rows": len(rows),
        "matched": len(rows),
        "official_rows": len(official),
    }


@dataclasses.dataclass(frozen=True)
class Benchmark:
    """One scanned benchmark and its local shards.

    Attributes:
        key: Benchmark key in `phase3_registry.CANDIDATE_COUNTS`.
        paths: Local shards in pinned order.
        scan: Items and row counts from `realbench`.
        integrity: The scan summary, with the PixMo row check merged in
            for the two PixMo splits.
    """

    key: str
    paths: tuple[Path, ...]
    scan: realbench.BenchmarkScan
    integrity: dict[str, object]

    def limited(self, max_images: int) -> "Benchmark":
        """Keeps the items of about `max_images` images, spread over counts.

        For smoke runs only: the first ceil(max_images / |K|) images of each
        count, by the count of their first item, in scan order.

        Args:
            max_images: Approximate number of images to keep.

        Returns:
            A benchmark with the same paths and a reduced scan.
        """
        counts = phase3_registry.CANDIDATE_COUNTS[self.key]
        per_count = math.ceil(max_images / len(counts))
        first: dict[str, int] = {}
        for item in self.scan.items:
            first.setdefault(item.image_sha256, item.count)
        kept: set[str] = set()
        taken = dict.fromkeys(counts, 0)
        for image, count in first.items():
            if taken[count] < per_count:
                taken[count] += 1
                kept.add(image)
        items = tuple(
            item for item in self.scan.items if item.image_sha256 in kept
        )
        return dataclasses.replace(
            self, scan=dataclasses.replace(self.scan, items=items)
        )


def load_benchmarks() -> dict[str, Benchmark]:
    """Fetches and scans every benchmark behind the integrity gates.

    Returns:
        Benchmark per key of BENCHMARKS, in that order.

    Raises:
        ValueError: A shard fails its pin, a PixMo split fails
            `verify_pixmo_rows`, or the TallyQA scan fails
            `realbench.verify_tallyqa_scan`.
    """
    official = dict(
        zip(
            ("pixmo-test", "pixmo-val"),
            phase3_registry.fetch_dataset_files(_OFFICIAL),
            strict=True,
        )
    )
    loaded: dict[str, Benchmark] = {}
    for key in BENCHMARKS:
        gate: dict[str, object] | None = None
        if key == "countbench":
            paths = fetch.fetch_image_shards("countbench")
            if len(paths) != 1:
                raise ValueError("CountBenchQA must be a single shard")
            scan = realbench.scan_countbench(paths[0])
        elif key in PIXMO_EXPECTED_ROWS:
            paths = phase3_registry.fetch_dataset_files(key)
            gate = dict(
                verify_pixmo_rows(
                    paths,
                    official[key],
                    expected_rows=PIXMO_EXPECTED_ROWS[key],
                    split=key,
                )
            )
            scan = realbench.scan_pixmo(paths, key)
        else:
            paths = phase3_registry.fetch_dataset_files(key)
            scan = realbench.scan_tallyqa(paths)
            realbench.verify_tallyqa_scan(scan)
        integrity: dict[str, object] = {**scan.summary(), **(gate or {})}
        loaded[key] = Benchmark(key, tuple(paths), scan, integrity)
    return loaded


@dataclasses.dataclass(frozen=True)
class FetchResult:
    """What `fetch --phase3` fetched and what its gates found.

    Attributes:
        assets: Local paths per checkpoint, detector and benchmark.
        integrity: Gate results per PixMo split and the TallyQA scan.
    """

    assets: dict[str, tuple[Path, ...]]
    integrity: dict[str, dict[str, object]]


def fetch_phase3() -> FetchResult:
    """Fetches every new Phase 3 input and runs the integrity gates.

    The new checkpoints and the CounterCurate pair, the OWLv2 detector, the
    benchmark shards and the official PixMo table are fetched cache-first;
    the ten earlier checkpoints come from the existing fetch options.

    Returns:
        The fetched paths and the gate results.

    Raises:
        ValueError: A file fails its pin or a gate fails.
    """
    assets: dict[str, tuple[Path, ...]] = {}
    for specs in (
        phase3_registry.PHASE3_MODEL_SPECS,
        phase3_registry.PHASE3_CONTEXT_SPECS,
    ):
        for name, spec in specs.items():
            assets[name] = phase3_registry.fetch_model_files(spec)
    detector = phase3_registry.fetch_detector()
    assets["owlv2"] = tuple(
        detector / pin.filename for pin in phase3_registry.DETECTOR_FILES
    )
    benchmarks = load_benchmarks()
    for key, benchmark in benchmarks.items():
        assets[key] = benchmark.paths
    assets[_OFFICIAL] = phase3_registry.fetch_dataset_files(_OFFICIAL)
    integrity = {key: item.integrity for key, item in benchmarks.items()}
    return FetchResult(assets, integrity)


class Detector(Protocol):
    """The detector interface of `covariates.OwlDetector`."""

    def detect(
        self,
        images: Sequence[Image.Image],
        queries: Sequence[str],
        *,
        batch_size: int = 8,
    ) -> list[covariates.RawDetections]:
        """Returns raw detections, one per image and query."""
        ...


def _thresholds() -> tuple[float, ...]:
    return (phase3_decision.DET_SCORE, *DET_SCORE_SENSITIVITY)


_Covariates = dict[str, dict[str, object]]
"""Detector covariates of one item, keyed by score threshold."""


def _summaries(raw: covariates.RawDetections) -> _Covariates:
    return {
        str(threshold): dataclasses.asdict(
            covariates.summarize_detections(
                raw,
                det_score=threshold,
                nms_iou=phase3_decision.NMS_IOU,
                objectness=phase3_decision.OBJECTNESS,
            )
        )
        for threshold in _thresholds()
    }


def compute_covariates(
    benchmark: Benchmark, detector: Detector, *, batch_size: int
) -> dict[str, object]:
    """Computes the detector covariates and image statistics of one benchmark.

    Each item is queried once with "a photo of {singular noun phrase}" and
    summarized at DET_SCORE and at each DET_SCORE_SENSITIVITY threshold.
    The instrument check uses DET_SCORE.

    Args:
        benchmark: A scanned benchmark.
        detector: The OWLv2 detector or a compatible stub.
        batch_size: Images per detector forward pass.

    Returns:
        Metrics keyed by image hash, with the scan summary, the settings and
        the instrument check.

    Raises:
        ValueError: An item's image is absent from the shards.
    """
    by_image: dict[str, list[str]] = {}
    for item in benchmark.scan.items:
        by_image.setdefault(item.image_sha256, []).append(item.noun_phrase)
    queries: dict[str, str] = {}
    images: dict[str, dict[str, object]] = {}
    found: dict[str, dict[str, _Covariates]] = {}
    pending: list[tuple[str, str, Image.Image, str]] = []
    det_count: dict[tuple[str, str], int] = {}

    def flush() -> None:
        raw = detector.detect(
            [entry[2] for entry in pending],
            [entry[3] for entry in pending],
            batch_size=batch_size,
        )
        for (sha, phrase, _, _), result in zip(pending, raw, strict=True):
            found[sha][phrase] = _summaries(result)
            det_count[sha, phrase] = covariates.summarize_detections(
                result,
                det_score=phase3_decision.DET_SCORE,
                nms_iou=phase3_decision.NMS_IOU,
                objectness=phase3_decision.OBJECTNESS,
            ).det_count
        pending.clear()

    for sha, data in realbench.iter_images(
        benchmark.paths, benchmark.key, wanted=set(by_image)
    ):
        with Image.open(io.BytesIO(data)) as decoded:
            image = decoded.convert("RGB")
        statistics = covariates.image_statistics(image)
        found[sha] = {}
        images[sha] = {
            **dataclasses.asdict(statistics),
            "items": found[sha],
        }
        for phrase in by_image[sha]:
            if phrase not in queries:
                queries[phrase] = covariates.detector_query(
                    realbench.singular_phrase(phrase)
                )
            pending.append((sha, phrase, image, queries[phrase]))
            if len(pending) >= batch_size:
                flush()
    if pending:
        flush()
    missing = [sha for sha in by_image if sha not in images]
    if missing:
        raise ValueError(
            f"{len(missing)} images of {benchmark.key} are absent from its "
            f"shards (first: {missing[0]})"
        )
    instrument = confounds.instrument_check(
        [
            det_count[item.image_sha256, item.noun_phrase]
            for item in benchmark.scan.items
        ],
        [item.count for item in benchmark.scan.items],
        min_rho=phase3_decision.INSTRUMENT_MIN_RHO,
    )
    return {
        "benchmark": benchmark.key,
        "scan": benchmark.scan.summary(),
        "settings": {
            "det_score": phase3_decision.DET_SCORE,
            "nms_iou": phase3_decision.NMS_IOU,
            "objectness": phase3_decision.OBJECTNESS,
            "det_score_sensitivity": list(DET_SCORE_SENSITIVITY),
        },
        "instrument": dataclasses.asdict(instrument),
        "n_images": len(images),
        "n_items": len(benchmark.scan.items),
        "queries": dict(sorted(queries.items())),
        "images": {sha: images[sha] for sha in by_image},
    }


DECISION_MODELS = tuple(phase3_registry.PHASE3_LINEAGES)
"""The 18 decision checkpoints, in lineage order."""
CONTEXT_MODELS = tuple(phase3_registry.PHASE3_CONTEXT_SPECS)
"""The CounterCurate pair, reported only (exploratory tier)."""
PHASE3_MODELS = (*DECISION_MODELS, *CONTEXT_MODELS)
"""Every checkpoint the phase3 command measures, in run order."""
EVAL_BENCHMARKS = ("countbench", "pixmo-test", "tallyqa-simple")
"""Benchmarks evaluated per checkpoint; countbench is development only."""
POOL = "pixmo-val"
"""The pool of R2, R3 and B4, never an evaluation set."""
_PRIMARY_MAX_N = max(dotarrays.PRIMARY_N_VALUES)
_CLASS_CHUNK = 256
_COVARIATE_COLUMNS = (
    "det_count",
    "item_area",
    "n_objects",
    "mean_gradient",
    "jpeg_bpp",
)


@dataclasses.dataclass(frozen=True)
class Settings:
    """Sample sizes of one run; only the defaults can feed the decision.

    Attributes:
        null_samples: Null band draws, permutations and the partial
            Spearman and OLS bootstrap resamples (NULL_SAMPLES).
        bootstrap: Paired bootstrap resamples (BOOTSTRAP).
        kshot_draws: k-shot draws per k (KSHOT_DRAWS).
        thinning_subsamples: Prior-shift subsamples (memo 4.6).
    """

    null_samples: int = phase3_decision.NULL_SAMPLES
    bootstrap: int = phase3_decision.BOOTSTRAP
    kshot_draws: int = phase3_decision.KSHOT_DRAWS
    thinning_subsamples: int = axiscount.THINNING_SUBSAMPLES

    def recorded(self) -> dict[str, float]:
        """Returns the settings in the form `decide_phase3` checks."""
        values = phase3_decision.preregistered_settings()
        values["null_samples"] = self.null_samples
        values["bootstrap"] = self.bootstrap
        values["kshot_draws"] = self.kshot_draws
        return values


_Arrays = Mapping[str, npt.NDArray[Any]]


class CheckpointError(Exception):
    """A checkpoint could not be loaded or embedded (memo section 6).

    The message is "<ExceptionType>: <message>" of the original failure,
    which is kept as the cause.
    """


ENVIRONMENT_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    torch.cuda.OutOfMemoryError,
)
"""Failures of the machine, not the checkpoint: never a load failure."""


class _InputError(Exception):
    def __init__(self, error: Exception) -> None:
        super().__init__(error)
        self.error = error


@contextlib.contextmanager
def checkpoint_errors() -> Iterator[None]:
    """Re-raises a failure of the enclosed load or embedding as CheckpointError.

    An error raised by an input wrapped with `checkpoint_inputs`, and any of
    ENVIRONMENT_ERRORS (disk, network, cache, CUDA memory), pass through
    unchanged, since they are not the checkpoint's.

    Yields:
        None.

    Raises:
        CheckpointError: The enclosed block raised any other exception.
    """
    try:
        yield
    except CheckpointError:
        raise
    except ENVIRONMENT_ERRORS:
        raise
    except _InputError as wrapped:
        raise wrapped.error from None
    except Exception as error:
        raise CheckpointError(f"{type(error).__name__}: {error}") from error


def checkpoint_inputs[T](items: Iterable[T]) -> Iterator[T]:
    """Marks the items fed to an embedding so their own errors pass through.

    Args:
        items: Inputs consumed inside `checkpoint_errors`, such as decoded
            benchmark images.

    Yields:
        The items unchanged.
    """
    iterator = iter(items)
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        except Exception as error:
            raise _InputError(error) from error
        yield item


def was_measured(results_dir: Path, run: str, name: str, seed: int) -> bool:
    """Tells whether `<run>/<name>.json` holds a measurement at this seed.

    A checkpoint measured once loads from its pinned weights, so a later
    load failure of the same run and seed is environmental and must not
    replace the measurement.

    Args:
        results_dir: Root directory of the results.
        run: Run directory of the per-checkpoint JSON.
        name: Checkpoint name.
        seed: Run seed.

    Returns:
        True when the JSON exists, has that seed and has decision inputs.
    """
    path = results_dir / run / f"{name}.json"
    if not path.is_file():
        return False
    found = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    return found.get("seed") == seed and "decision_inputs" in found


def load_failure(
    name: str, seed: int, error: CheckpointError
) -> dict[str, object]:
    """Returns the metrics of a checkpoint that could not be measured.

    The record has no decision inputs; at seed 0 `update_decision` counts it
    as present and failing every condition (memo section 6).

    Args:
        name: Checkpoint name.
        seed: Run seed.
        error: The load or embedding failure.

    Returns:
        The model name, the seed and the failure under "load_failed".
    """
    return {"model": name, "seed": seed, "load_failed": str(error)}


class Encoder(Protocol):
    """One checkpoint's towers behind the embedding caches."""

    def captions(
        self, texts: tuple[str, ...]
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """Returns raw caption embeddings and the token count of each text."""
        ...

    def stimuli(self, seed: int) -> number.Images:
        """Returns the embedded dot-array stimuli of one stimulus seed."""
        ...

    def cached(
        self,
        prefix: str,
        parts: tuple[object, ...],
        build: Callable[[], dict[str, npt.NDArray[Any]]],
    ) -> _Arrays:
        """Returns the arrays cached under prefix and parts, else builds."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Returns raw embeddings of texts used verbatim."""
        ...

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Returns raw embeddings of RGB images."""
        ...

    def logit_scale(self) -> float:
        """Returns the checkpoint's logit scale."""
        ...


@dataclasses.dataclass(frozen=True)
class _TextSide:
    objects: number.Captions
    split: sensitivity.SplitHalf
    halves: Mapping[str, npt.NDArray[np.bool_]]
    plural: _arrays.FloatArray


def _caption_items() -> tuple[captions.Caption, ...]:
    # The tuple of the existing number commands, so the cache is shared.
    return (
        *captions.count_captions(),
        *captions.readout_captions(),
        *captions.plural_captions(),
        *captions.label_captions(),
    )


def _text_side(encoder: Encoder) -> _TextSide:
    items = _caption_items()
    raw, _ = encoder.captions(tuple(item.text for item in items))
    unit = _arrays.unit_rows(np.asarray(raw, dtype=np.float64))
    rows = [
        index
        for index, item in enumerate(items)
        if item.kind == "count"
        and item.n is not None
        and item.n <= _PRIMARY_MAX_N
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
    plural_rows = [i for i, item in enumerate(items) if item.kind == "plural"]
    singular = [i for i in plural_rows if items[i].format == "singular"]
    plural = [i for i in plural_rows if items[i].format != "singular"]
    return _TextSide(
        objects=objects,
        split=sensitivity.split_half(
            objects.x, objects.n, nouns, formats, templates
        ),
        halves={
            "w_AA": sensitivity.half_rows(
                nouns, templates, sensitivity.NOUNS_A, sensitivity.TEMPLATES_A
            ),
            "w_BB": sensitivity.half_rows(
                nouns, templates, sensitivity.NOUNS_B, sensitivity.TEMPLATES_B
            ),
        },
        plural=number.plural_direction(unit[singular], unit[plural]),
    )


@dataclasses.dataclass(frozen=True)
class _Data:
    key: str
    counts: npt.NDArray[np.int64]
    n: npt.NDArray[np.int64]
    category: npt.NDArray[np.str_]
    image_ids: npt.NDArray[np.int64]
    shas: tuple[str, ...]
    phrases: tuple[str, ...]
    x: _arrays.FloatArray
    single: _arrays.FloatArray
    ensemble: _arrays.FloatArray
    logit_scale: float


def _image_arrays(encoder: Encoder, benchmark: Benchmark) -> _Arrays:
    shas = tuple(
        dict.fromkeys(item.image_sha256 for item in benchmark.scan.items)
    )

    def build() -> dict[str, npt.NDArray[Any]]:
        order: list[str] = []

        def images() -> Iterator[Image.Image]:
            for sha, data in realbench.iter_images(
                benchmark.paths, benchmark.key, wanted=set(shas)
            ):
                order.append(sha)
                with Image.open(io.BytesIO(data)) as decoded:
                    yield decoded.convert("RGB")

        raw = np.asarray(encoder.embed_images(images()))
        seen = set(order)
        missing = [sha for sha in shas if sha not in seen]
        if missing:
            raise ValueError(
                f"{len(missing)} images of {benchmark.key} are absent from "
                f"its shards (first: {missing[0]})"
            )
        index = {sha: row for row, sha in enumerate(order)}
        return {
            "raw": raw[[index[sha] for sha in shas]],
            "logit_scale": np.asarray(encoder.logit_scale()),
        }

    return encoder.cached("phase3-images", (benchmark.key, list(shas)), build)


def _class_arrays(
    encoder: Encoder, key: str, phrases: tuple[str, ...], counts: Sequence[int]
) -> _Arrays:
    def unit(texts: Sequence[str]) -> _arrays.FloatArray:
        return _arrays.unit_rows(
            np.asarray(encoder.embed_texts(texts), dtype=np.float64)
        )

    def build() -> dict[str, npt.NDArray[Any]]:
        single = realbench.build_prompts(phrases, counts, "single")
        flat = [text for row in single.texts for cell in row for text in cell]
        shape = (len(phrases), len(counts))
        chunks = []
        for start in range(0, len(phrases), _CLASS_CHUNK):
            part = phrases[start : start + _CLASS_CHUNK]
            texts = realbench.build_prompts(part, counts, "ensemble").texts
            embedded = unit(
                [text for row in texts for cell in row for text in cell]
            )
            chunks.append(
                axiscount.ensemble_class_embeddings(
                    embedded.reshape(
                        len(part), len(counts), -1, embedded.shape[1]
                    )
                )
            )
        return {
            "single": unit(flat).reshape(*shape, -1),
            "ensemble": np.concatenate(chunks),
        }

    return encoder.cached(
        "phase3-classes", (key, list(phrases), list(counts)), build
    )


def _base_scores(
    x: _arrays.FloatArray,
    phrase_index: npt.NDArray[np.int64],
    classes: npt.NDArray[Any],
) -> _arrays.FloatArray:
    # One phrase at a time keeps the (items, counts, dim) view a broadcast.
    out = np.empty((len(x), classes.shape[1]), dtype=np.float64)
    class_x = np.asarray(classes, dtype=np.float64)
    for phrase in np.unique(phrase_index):
        rows = np.flatnonzero(phrase_index == phrase)
        out[rows] = axiscount.zero_shot_scores(
            x[rows],
            np.broadcast_to(class_x[phrase], (len(rows), *class_x.shape[1:])),
        )
    return out


def _benchmark_data(encoder: Encoder, benchmark: Benchmark) -> _Data:
    items = benchmark.scan.items
    images = _image_arrays(encoder, benchmark)
    shas = tuple(dict.fromkeys(item.image_sha256 for item in items))
    image_index = {sha: row for row, sha in enumerate(shas)}
    phrases = tuple(sorted({item.noun_phrase for item in items}))
    counts = phase3_registry.CANDIDATE_COUNTS[benchmark.key]
    classes = _class_arrays(encoder, benchmark.key, phrases, counts)
    image_ids = np.array([image_index[item.image_sha256] for item in items])
    x = _arrays.unit_rows(np.asarray(images["raw"], dtype=np.float64))[
        image_ids
    ]
    phrase_index = np.searchsorted(
        np.array(phrases), np.array([item.noun_phrase for item in items])
    )
    return _Data(
        key=benchmark.key,
        counts=np.asarray(counts, dtype=np.int64),
        n=np.array([item.count for item in items], dtype=np.int64),
        category=np.array([item.category for item in items], dtype=np.str_),
        image_ids=image_ids,
        shas=tuple(item.image_sha256 for item in items),
        phrases=tuple(item.noun_phrase for item in items),
        x=x,
        single=_base_scores(x, phrase_index, classes["single"]),
        ensemble=_base_scores(x, phrase_index, classes["ensemble"]),
        logit_scale=float(images["logit_scale"]),
    )


def _undefined(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _covariate_columns(
    found: Mapping[str, Any], data: _Data, threshold: float
) -> dict[str, _arrays.FloatArray]:
    images = found["images"]
    columns: dict[str, list[float]] = {name: [] for name in _COVARIATE_COLUMNS}
    missing = 0
    for sha, phrase in zip(data.shas, data.phrases, strict=True):
        entry = images.get(sha)
        detected = None if entry is None else entry["items"].get(phrase)
        if detected is None:
            missing += 1
            continue
        summary = detected[str(threshold)]
        columns["det_count"].append(_undefined(summary["det_count"]))
        columns["item_area"].append(_undefined(summary["item_area"]))
        columns["n_objects"].append(_undefined(summary["n_objects"]))
        columns["mean_gradient"].append(_undefined(entry["mean_gradient"]))
        columns["jpeg_bpp"].append(_undefined(entry["jpeg_bpp"]))
    if missing:
        raise ValueError(
            f"covariates of {data.key} lack {missing} items; rerun clipfam "
            "covariates"
        )
    return {name: np.asarray(values) for name, values in columns.items()}


def _within(
    score: _arrays.FloatArray,
    data: _Data,
    rows: npt.NDArray[np.bool_] | None = None,
) -> confounds.WithinCategory:
    keep = np.ones(len(score), dtype=bool) if rows is None else rows
    return confounds.within_category_rho(
        score[keep],
        data.n[keep],
        data.category[keep],
        min_category=phase3_decision.MIN_CATEGORY,
        min_distinct=phase3_decision.MIN_DISTINCT,
    )


def _q95(bands: sensitivity.NullBands) -> dict[str, float | None]:
    return {
        "random": bands.random,
        "permuted_text": bands.permuted_text,
        "covariance_matched": bands.covariance_matched,
    }


def _ranking(
    direction: _arrays.FloatArray,
    refits: number.Captions,
    data: _Data,
    settings: Settings,
    seed: int,
) -> phase3_decision.Ranking:
    def statistic(projection: _arrays.FloatArray) -> float:
        return _undefined(_within(projection, data).rho)

    bands = sensitivity.null_bands(
        data.x,
        statistic,
        refits.x,
        refits.n,
        refits.groups,
        n_samples=settings.null_samples,
        seed=seed,
    )
    return phase3_decision.Ranking(
        rho_wc=_within(data.x @ direction, data).rho, null_q95=_q95(bands)
    )


def _p1(
    data: _Data,
    text: _TextSide,
    found: Mapping[str, Any],
    settings: Settings,
    seed: int,
) -> tuple[phase3_decision.P1Result, dict[str, object]]:
    p = data.x @ text.split.w
    ranking = _ranking(text.split.w, text.objects, data, settings, seed)
    many = data.n >= 2
    within = _within(p, data)
    within_many = _within(p, data, many)
    plural = _within(data.x @ text.plural, data, many)
    partial = {
        label: confounds.partial_within_category(
            p,
            data.n,
            data.category,
            data.image_ids,
            **_covariate_columns(found, data, threshold),
            min_category=phase3_decision.MIN_CATEGORY,
            min_distinct=phase3_decision.MIN_DISTINCT,
            n_resamples=settings.null_samples,
            level=phase3_decision.LEVEL,
            seed=seed,
            exact_only=exact,
        )
        for label, threshold, exact in (
            ("primary", phase3_decision.DET_SCORE, False),
            ("exact_only", phase3_decision.DET_SCORE, True),
            *((str(value), value, False) for value in DET_SCORE_SENSITIVITY),
        )
    }
    t4 = confounds.evaluate_t4(
        partial["primary"], confounds.Instrument(**found["instrument"])
    )
    result = phase3_decision.P1Result(
        rho_wc=within.rho,
        null_q95=ranking.null_q95,
        rho_wc_many=within_many.rho,
        plural_rho_wc=plural.rho,
        partial_lower=partial["primary"].interval[0],
    )
    return result, {
        "within_category": dataclasses.asdict(within),
        "null_q95": dict(ranking.null_q95),
        "within_category_many": dataclasses.asdict(within_many),
        "plural_many": dataclasses.asdict(plural),
        "partial": dataclasses.asdict(partial["primary"]),
        "partial_sensitivity": {
            label: dataclasses.asdict(value)
            for label, value in partial.items()
            if label != "primary"
        },
        "t4": {"status": t4.status, "cause": t4.cause},
        "instrument": dict(found["instrument"]),
    }


def _fused(data: _Data, log2_counts: _arrays.FloatArray) -> npt.NDArray[Any]:
    rows = np.atleast_2d(log2_counts)
    predictions = np.stack(
        [
            axiscount.predict(
                axiscount.axiscount_nt_scores(
                    data.ensemble,
                    row,
                    data.counts,
                    alpha=phase3_decision.ALPHA,
                ),
                data.counts,
            )
            for row in rows
        ]
    )
    return predictions if log2_counts.ndim == 2 else predictions[0]


def _p2(
    data: _Data,
    log2_counts: Mapping[str, _arrays.FloatArray],
    pool: _Data,
    settings: Settings,
    seed: int,
) -> tuple[
    dict[str, phase3_decision.P2Result],
    dict[str, object],
    dict[str, npt.NDArray[Any]],
]:
    debiased = axiscount.pool_debiased_scores(
        data.ensemble,
        axiscount.pool_column_means(pool.ensemble, pool.counts, data.counts),
    )
    baselines = {
        "B1": axiscount.predict(data.single, data.counts),
        "B2": axiscount.predict(data.ensemble, data.counts),
        "B4": axiscount.predict(debiased, data.counts),
    }
    errors = {
        name: axiscount.absolute_errors(predictions, data.n)
        for name, predictions in baselines.items()
    }
    b2_hits = axiscount.hits(baselines["B2"], data.n)

    def interval(
        values: _arrays.FloatArray, other: _arrays.FloatArray
    ) -> axiscount.PairedInterval:
        return axiscount.paired_bootstrap(
            values,
            other,
            data.image_ids,
            n_resamples=settings.bootstrap,
            level=phase3_decision.LEVEL,
            seed=seed,
        )

    results = {}
    rungs: dict[str, object] = {}
    found: dict[str, npt.NDArray[Any]] = dict(baselines)
    for rung, values in log2_counts.items():
        predictions = _fused(data, values)
        found[f"axiscount_nt_{rung}"] = predictions
        fused_errors = axiscount.absolute_errors(predictions, data.n)
        fused_hits = axiscount.hits(predictions, data.n)
        differences = {
            name: interval(fused_errors, errors[name])
            for name in phase3_decision.REQUIRED_BASELINES[rung]
        }
        top1 = interval(fused_hits, b2_hits)
        null = axiscount.permuted_projection_null(
            data.ensemble,
            values,
            data.n,
            data.counts,
            data.image_ids,
            alpha=phase3_decision.ALPHA,
            n_samples=settings.null_samples,
            seed=seed,
        )
        results[rung] = phase3_decision.P2Result(
            mae=float(fused_errors.mean()),
            mae_b2=float(errors["B2"].mean()),
            perm_mae_q05=null.mae_q05,
            mae_diff_upper={
                name: value.upper for name, value in differences.items()
            },
            top1_diff_upper=top1.upper,
        )
        rungs[rung] = {
            "mae": float(fused_errors.mean()),
            "top1": float(fused_hits.mean()),
            "mae_diff": {
                name: dataclasses.asdict(value)
                for name, value in differences.items()
            },
            "top1_diff_b2": dataclasses.asdict(top1),
            "perm_mae_q05": null.mae_q05,
        }
    detail = {
        "baselines": {
            name: dataclasses.asdict(
                axiscount.counting_metrics(predictions, data.n)
            )
            for name, predictions in baselines.items()
        },
        "rungs": rungs,
    }
    return results, detail, found


def _confounds(
    data: _Data,
    score: _arrays.FloatArray,
    found: Mapping[str, Any],
    predictions: Mapping[str, npt.NDArray[Any]],
    transductive: Collection[str],
    settings: Settings,
    seed: int,
) -> dict[str, object]:
    overlap = sensitivity.overlaps_object_noun(data.category)
    return {
        **phase3_scale_confounds.confound_analyses(
            score,
            data.n,
            data.category,
            data.image_ids,
            columns=_covariate_columns(found, data, phase3_decision.DET_SCORE),
            predictions=predictions,
            transductive=transductive,
            n_resamples=settings.null_samples,
            seed=seed,
        ),
        "noun_overlap": {
            "object_noun": dataclasses.asdict(_within(score, data, overlap)),
            "other": dataclasses.asdict(_within(score, data, ~overlap)),
        },
    }


def _synthetic(
    encoder: Encoder, text: _TextSide, settings: Settings, seed: int
) -> tuple[
    dict[str, object],
    sensitivity.SeedAggregation,
    number.Images,
    dict[int, number.Images],
]:
    rho: dict[int, float | None] = {}
    bands: dict[int, tuple[float | None, ...]] = {}
    found: dict[str, object] = {}
    primaries: dict[int, number.Images] = {}
    stimuli: dict[int, number.Images] = {}
    for stimulus_seed in phase3_decision.SEEDS:
        images = encoder.stimuli(stimulus_seed)
        stimuli[stimulus_seed] = images
        primary = images.subset(images.n <= _PRIMARY_MAX_N)
        primaries[stimulus_seed] = primary

        def statistic(
            projection: _arrays.FloatArray, primary: number.Images = primary
        ) -> float:
            return _undefined(
                seen.within_group_spearman(
                    projection, primary.n, primary.shapes, number.MIN_GROUP_SIZE
                ).mean
            )

        projection = primary.x @ text.split.w
        value = statistic(projection)
        rho[stimulus_seed] = None if math.isnan(value) else value
        null = sensitivity.null_bands(
            primary.x,
            statistic,
            text.objects.x,
            text.objects.n,
            text.objects.groups,
            n_samples=settings.null_samples,
            seed=seed,
        )
        bands[stimulus_seed] = tuple(_q95(null).values())
        found[str(stimulus_seed)] = {
            "rho_t": rho[stimulus_seed],
            "null_q95": _q95(null),
            "calibration": dataclasses.asdict(
                axiscount.synthetic_calibration(projection, primary.n)
            ),
        }
    aggregation = sensitivity.aggregate_seeds(
        rho,
        bands,
        required_seeds=phase3_decision.SEEDS,
        min_rho=phase3_decision.MIN_RHO,
        seed_range_max=phase3_decision.SEED_RANGE_MAX,
    )
    return found, aggregation, primaries[0], stimuli


_TOKEN_PREFIX = "a"
"""Word that puts a numeral in its form after a word (A10)."""


def _numeral_tokens(
    encoder: Encoder, wide: Sequence[captions_wide.WideCaption]
) -> dict[str, float]:
    """Mean token count of each numeral over its captions (A10).

    A numeral that opens a caption has its bare count; elsewhere it has the
    tokens it adds after a word, those of "a N" minus those of "a". The two
    agree for tokenizers that split on whitespace or add a dummy prefix; a
    tokenizer without one (SigLIP2) marks a word start that a bare numeral
    lacks.

    Args:
        encoder: Encoder whose tokenizer counts the tokens.
        wide: The R5 captions.

    Returns:
        Mean token count per numeral, keyed by the numeral as written.
    """
    numerals = tuple(dict.fromkeys(caption.numeral for caption in wide))
    _, tokens = encoder.captions(
        (
            _TOKEN_PREFIX,
            *numerals,
            *(f"{_TOKEN_PREFIX} {numeral}" for numeral in numerals),
        )
    )
    bare = dict(zip(numerals, tokens[1 : len(numerals) + 1], strict=True))
    after = dict(
        zip(numerals, tokens[len(numerals) + 1 :] - tokens[0], strict=True)
    )
    counts: dict[str, list[int]] = {}
    for caption in wide:
        table = bare if caption.text.startswith(caption.numeral) else after
        counts.setdefault(caption.numeral, []).append(
            int(table[caption.numeral])
        )
    return {
        numeral: sum(found) / len(found) for numeral, found in counts.items()
    }


def _scale(
    encoder: Encoder,
    direction: _arrays.FloatArray,
    stimuli: Mapping[int, number.Images],
    settings: Settings,
    seed: int,
) -> dict[str, object]:
    wide = captions_wide.wide_count_captions()
    raw, _ = encoder.captions(tuple(caption.text for caption in wide))
    return {
        **phase3_scale_confounds.caption_scale(
            raw,
            wide,
            _numeral_tokens(encoder, wide),
            n_resamples=settings.bootstrap,
            seed=seed,
        ),
        "image": phase3_scale_confounds.image_controls(
            stimuli, direction, n_resamples=settings.bootstrap, seed=seed
        ),
    }


def measure_model(
    encoder: Encoder,
    benchmarks: Mapping[str, Benchmark],
    covariates: Mapping[str, Mapping[str, Any]],
    *,
    seed: int,
    settings: Settings,
) -> dict[str, object]:
    """Measures one checkpoint for the Phase 3 decision (memo sections 4-7).

    The direction w is fit on the object count captions and never refit on
    real data. Stimulus seed 0 gives R1; seeds 1 and 2 enter only the seed
    gate of P3.

    Args:
        encoder: The checkpoint's towers behind its caches.
        benchmarks: Every key of BENCHMARKS, scanned and gated.
        covariates: Metrics of the covariates command per EVAL_BENCHMARKS
            key, as read back from JSON.
        seed: Run seed of every random stream.
        settings: Sample sizes; only Settings() feeds the decision.

    Returns:
        Settings, calibrations, the synthetic seeds, per-benchmark details,
        the methods block of phase3_methods (per benchmark, beside the
        Paiss et al. context rows),
        the scan summary of the POOL benchmark under "pool_scan" (with its
        hash mismatch count), the transductive tier per evaluated benchmark
        under "transductive", the exploratory CountBenchQA re-evaluation
        under "countbench_robustness", the decision inputs (P1Result,
        P2Result and P3Result as dicts), R3 analyses 3 to 5 and the
        noun-overlap split per evaluated benchmark under "confounds", and the
        R5 scale with its controls (a) and (b) under "scale".

    Raises:
        ValueError: A benchmark image is absent, or covariates are missing
            for a benchmark or an item.
    """
    for key in EVAL_BENCHMARKS:
        if key not in covariates:
            raise ValueError(
                f"no covariates for {key}; run clipfam covariates first"
            )
    text = _text_side(encoder)
    split = text.split
    data = {
        key: _benchmark_data(encoder, benchmarks[key]) for key in BENCHMARKS
    }
    synthetic, aggregation, primary, stimuli = _synthetic(
        encoder, text, settings, seed
    )
    pool = data[POOL]
    pool_p = pool.x @ split.w
    draws = axiscount.kshot_draws(
        pool.n,
        phase3_decision.KSHOT,
        counts=pool.counts,
        n_draws=settings.kshot_draws,
        seed=seed,
    )
    calibrations = {
        "R0": axiscount.text_calibration(
            text.objects.x @ split.w, text.objects.n
        ),
        "R1": axiscount.synthetic_calibration(primary.x @ split.w, primary.n),
        "R2": axiscount.pool_calibration(pool_p),
    }
    kshot = [
        axiscount.kshot_calibration(pool_p, pool.n, draw) for draw in draws
    ]
    details: dict[str, object] = {}
    methods: dict[str, object] = {}
    transductive: dict[str, object] = {}
    confound_blocks: dict[str, object] = {}
    p1: dict[str, dict[str, object]] = {}
    p2: dict[str, dict[str, object]] = {
        rung: {} for rung in phase3_decision.RUNGS
    }
    halves: dict[str, dict[str, phase3_decision.Ranking]] = {
        half: {} for half in phase3_decision.HALVES
    }
    for key in EVAL_BENCHMARKS:
        bench = data[key]
        p = bench.x @ split.w
        log2_counts = {
            rung: calibration.log2_counts(p)
            for rung, calibration in calibrations.items()
        }
        log2_counts["R3"] = np.stack([item.log2_counts(p) for item in kshot])
        p1_result, p1_detail = _p1(bench, text, covariates[key], settings, seed)
        p2_results, p2_detail, predictions = _p2(
            bench, log2_counts, pool, settings, seed
        )
        methods[key], method_predictions = phase3_methods.benchmark_methods(
            bench,
            pool,
            p=p,
            pool_p=pool_p,
            calibrations=calibrations,
            n_draws=settings.kshot_draws,
            n_resamples=settings.bootstrap,
            seed=seed,
        )
        transductive[key], transductive_predictions = _transductive(
            bench, split.w, settings, seed
        )
        confound_blocks[key] = _confounds(
            bench,
            p,
            covariates[key],
            {**predictions, **method_predictions, **transductive_predictions},
            tuple(transductive_predictions),
            settings,
            seed,
        )
        details[key] = {
            "scan": benchmarks[key].scan.summary(),
            "n_items": len(bench.n),
            "n_images": len(np.unique(bench.image_ids)),
            "p1": p1_detail,
            "p2": p2_detail,
        }
        if key not in phase3_decision.DECISION_BENCHMARKS:
            continue
        p1[key] = dataclasses.asdict(p1_result)
        for rung, value in p2_results.items():
            p2[rung][key] = dataclasses.asdict(value)
        for half, direction in (("w_AA", split.w_aa), ("w_BB", split.w_bb)):
            halves[half][key] = _ranking(
                direction,
                text.objects.subset(text.halves[half]),
                bench,
                settings,
                seed,
            )
    p3 = phase3_decision.P3Result(
        halves=halves,
        held_out_rho=(split.reading_bb_on_aa, split.reading_aa_on_bb),
        seed_rho_t=tuple(
            aggregation.rho_by_seed[value] for value in phase3_decision.SEEDS
        ),
        seed_k3=tuple(
            aggregation.k3_by_seed[value] for value in phase3_decision.SEEDS
        ),
    )
    return {
        "seed": seed,
        "settings": settings.recorded(),
        "logit_scale": data[POOL].logit_scale,
        "direction": {
            "n_captions": len(text.objects.n),
            "n_aa": split.n_aa,
            "n_bb": split.n_bb,
            "cos_aa_bb": split.cos_aa_bb,
            "cos_aa_w": split.cos_aa_w,
            "cos_bb_w": split.cos_bb_w,
            "reading_bb_on_aa": split.reading_bb_on_aa,
            "reading_aa_on_bb": split.reading_aa_on_bb,
        },
        "calibrations": {
            **{
                rung: dataclasses.asdict(value)
                for rung, value in calibrations.items()
            },
            "R3": {
                "k": phase3_decision.KSHOT,
                "slopes": [item.slope for item in kshot],
                "intercepts": [item.intercept for item in kshot],
                "sigmas": [item.sigma for item in kshot],
            },
        },
        "synthetic": {
            "seeds": synthetic,
            "aggregation": dataclasses.asdict(aggregation),
        },
        "benchmarks": details,
        "methods": {
            "context": phase3_methods.PAISS_CONTEXT,
            "benchmarks": methods,
        },
        "pool_scan": benchmarks[POOL].scan.summary(),
        "transductive": transductive,
        "countbench_robustness": _countbench_robustness(
            encoder, benchmarks["countbench"], text, settings, seed
        ),
        "decision_inputs": {
            "p1": p1,
            "p2": p2,
            "p3": dataclasses.asdict(p3),
        },
        "confounds": confound_blocks,
        "scale": _scale(encoder, split.w, stimuli, settings, seed),
    }


@dataclasses.dataclass(frozen=True)
class CountBenchRows:
    """Every CountBenchQA row with its Paiss swap captions (memo 3.3).

    Attributes:
        image_x: Unit image embeddings in shard row order, (M, D).
        candidate_x: Unit swap caption embeddings, (M, |K|, D).
        image_n: True count of every row, (M,).
        logit_scale: The checkpoint's logit scale, from the image cache.
    """

    image_x: _arrays.FloatArray
    candidate_x: _arrays.FloatArray
    image_n: npt.NDArray[np.int64]
    logit_scale: float


_PAISS_COLUMN = "text"


def countbench_rows(encoder: Encoder, benchmark: Benchmark) -> CountBenchRows:
    """Embeds every CountBenchQA row as the `countbench` command does.

    The image cache key ("countbench-images" over the shard SHA-256 digests)
    and the caption cache key (the unique swap captions in first-occurrence
    order) are those of the `countbench` command, so a run with its caches
    needs no new inference.

    Args:
        encoder: The checkpoint's towers behind its caches.
        benchmark: The countbench benchmark; every shard row is used, not
            only the items that pass the noun-phrase rule.

    Returns:
        The rows in shard order.

    Raises:
        ValueError: A shard has no Paiss caption column, so the swap
            captions cannot be built.
    """
    for path in benchmark.paths:
        if _PAISS_COLUMN not in parquet.read_schema(path).names:
            raise ValueError(
                f"the countbench shard {path.name} has no Paiss caption "
                f"column {_PAISS_COLUMN!r}"
            )
    meta = [
        item
        for path in benchmark.paths
        for item in countbench_data.read_countbench_metadata(path)
    ]
    grid = [countbench_data.candidate_captions(t, c) for t, c in meta]
    texts = tuple(dict.fromkeys(text for row in grid for text in row))
    position = {text: index for index, text in enumerate(texts)}
    raw, _ = encoder.captions(texts)
    unit = _arrays.unit_rows(np.asarray(raw, dtype=np.float64))

    def build() -> dict[str, npt.NDArray[Any]]:
        def images() -> Iterator[Image.Image]:
            for path in benchmark.paths:
                for row in countbench_data.iter_countbench_rows(path):
                    yield row.image

        return {
            "raw": np.asarray(encoder.embed_images(images())),
            "logit_scale": np.asarray(encoder.logit_scale()),
        }

    digests = [
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in benchmark.paths
    ]
    images = encoder.cached("countbench-images", (digests,), build)
    return CountBenchRows(
        image_x=_arrays.unit_rows(np.asarray(images["raw"], dtype=np.float64)),
        candidate_x=unit[[[position[text] for text in row] for row in grid]],
        image_n=np.array([count for _, count in meta], dtype=np.int64),
        logit_scale=float(images["logit_scale"]),
    )


def _countbench_robustness(
    encoder: Encoder,
    benchmark: Benchmark,
    text: _TextSide,
    settings: Settings,
    seed: int,
) -> dict[str, object]:
    rows = countbench_rows(encoder, benchmark)
    return phase3_transductive.countbench_robustness(
        text.objects,
        text.plural,
        rows.image_x,
        rows.candidate_x,
        rows.image_n,
        rows.logit_scale,
        n_samples=settings.null_samples,
        seed=seed,
    )


def _transductive(
    data: _Data, direction: _arrays.FloatArray, settings: Settings, seed: int
) -> tuple[dict[str, object], dict[str, npt.NDArray[np.int64]]]:
    return phase3_transductive.transductive_block(
        data.ensemble,
        data.x @ direction,
        data.n,
        data.counts,
        data.image_ids,
        data.logit_scale,
        own_distribution=phase3_transductive.OWN_DISTRIBUTIONS.get(data.key),
        n_subsamples=settings.thinning_subsamples,
        n_resamples=settings.bootstrap,
        seed=seed,
    )


def read_covariates(results_dir: Path) -> dict[str, Any]:
    """Reads the covariates command's metrics of every evaluated benchmark.

    Args:
        results_dir: Root directory of the results.

    Returns:
        The metrics per EVAL_BENCHMARKS key.

    Raises:
        ValueError: A benchmark has no covariates file.
    """
    found = {}
    for key in EVAL_BENCHMARKS:
        path = results_dir / COVARIATES_RUN / f"{key}.json"
        if not path.is_file():
            raise ValueError(
                f"no covariates at {path}; run clipfam covariates first"
            )
        found[key] = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    return found


_DECISION_STEP = "decision"

_SECONDARY_STEP = "secondary"


def _decision_inputs(
    metrics: Mapping[str, Mapping[str, Any]],
) -> tuple[
    dict[str, dict[str, phase3_decision.P1Result]],
    dict[str, dict[str, dict[str, phase3_decision.P2Result]]],
    dict[str, phase3_decision.P3Result],
]:
    p1: dict[str, dict[str, phase3_decision.P1Result]] = {}
    p2: dict[str, dict[str, dict[str, phase3_decision.P2Result]]] = {}
    p3: dict[str, phase3_decision.P3Result] = {}
    for name, values in metrics.items():
        inputs = values["decision_inputs"]
        for bench, result in inputs["p1"].items():
            p1.setdefault(bench, {})[name] = phase3_decision.P1Result(**result)
        for rung, by_bench in inputs["p2"].items():
            for bench, result in by_bench.items():
                p2.setdefault(rung, {}).setdefault(bench, {})[name] = (
                    phase3_decision.P2Result(**result)
                )
        found = inputs["p3"]
        p3[name] = phase3_decision.P3Result(
            halves={
                half: {
                    bench: phase3_decision.Ranking(**ranking)
                    for bench, ranking in by_bench.items()
                }
                for half, by_bench in found["halves"].items()
            },
            held_out_rho=tuple(found["held_out_rho"]),
            seed_rho_t=tuple(found["seed_rho_t"]),
            seed_k3=tuple(found["seed_k3"]),
        )
    return p1, p2, p3


def _summary(results_dir: Path, run: str, verdict: str) -> None:
    path = results_dir / run / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Run: {run}\n\n{verdict}", encoding="utf-8")
    report.write_summary(results_dir, run)


def _other_covariates(
    found: Mapping[str, Any], covariates: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """Returns the first decision benchmark whose instrument record differs."""
    for bench in phase3_decision.DECISION_BENCHMARKS:
        stored = found.get("benchmarks", {}).get(bench, {}).get("p1", {})
        if stored.get("instrument") != covariates[bench]["instrument"]:
            return bench
    return None


def _context_metrics(
    folder: Path,
    settings: Mapping[str, Any],
    covariates: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any] | None]:
    """Reads the context checkpoints that compare with the decision ones.

    A context checkpoint compares when it was measured at seed 0 with the
    decision's settings and covariates; otherwise it is None, which makes
    the CounterCurate pair `missing` until it is rerun. A `load_failed`
    record at seed 0 passes through, and `secondary_labels` reports it.
    """
    found: dict[str, dict[str, Any] | None] = {}
    for name in CONTEXT_MODELS:
        path = folder / f"{name}.json"
        metrics = (
            json.loads(path.read_text(encoding="utf-8"))["metrics"]
            if path.is_file()
            else None
        )
        compares = (
            metrics is not None
            and metrics.get("seed") == 0
            and (
                "load_failed" in metrics
                or (
                    metrics.get("settings") == settings
                    and _other_covariates(metrics, covariates) is None
                )
            )
        )
        found[name] = metrics if compares else None
    return found


def update_decision(
    results_dir: Path, run: str, covariates: Mapping[str, Mapping[str, Any]]
) -> phase3_decision.Phase3Decision | None:
    """Applies the pre-registered decision once all 18 ran at seed 0.

    Reads `<run>/<model>.json` of every DECISION_MODELS checkpoint. When one
    is missing or was measured at a seed other than 0, no decision exists:
    a decision.json or secondary.json left from an earlier state is removed
    and both leave summary.md. Otherwise decision.json holds the decision,
    secondary.json the secondary labels (`phase3_secondary`, with the
    CounterCurate pair of CONTEXT_MODELS when both compare), and summary.md
    the decision text (`summary_text`), with the instrument cause of T4
    named apart from axis failures (A2 item 5), followed by the "Secondary
    (no gate)" section. Both are computed before either file is written.
    A `load_failure` record
    counts as present; it gives no decision inputs, so the checkpoint fails
    every condition (memo section 6), and decision.json lists it under
    `inputs.load_failed`. Each measured checkpoint must have read the same
    instrument record per decision benchmark as `covariates` holds now.

    Args:
        results_dir: Root directory of the results.
        run: Run directory of the per-checkpoint JSON.
        covariates: Metrics of the covariates command per benchmark; the
            instrument Spearman of each decision benchmark is read here.

    Returns:
        The decision, or None while it cannot be made.

    Raises:
        ValueError: The checkpoints were measured with settings other than
            the pre-registered ones, or a checkpoint was measured with other
            covariates than `covariates`.
    """
    folder = results_dir / run
    metrics: dict[str, dict[str, Any]] = {}
    for name in DECISION_MODELS:
        path = folder / f"{name}.json"
        if not path.is_file():
            break
        found = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        if found.get("seed") != 0:
            break
        metrics[name] = found
    if len(metrics) < len(DECISION_MODELS):
        stale = [
            path
            for step in (_DECISION_STEP, _SECONDARY_STEP)
            if (path := folder / f"{step}.json").is_file()
        ]
        for path in stale:
            path.unlink()
        if stale:
            _summary(results_dir, run, "")
        return None
    failed = [name for name, found in metrics.items() if "load_failed" in found]
    measured = {
        name: found for name, found in metrics.items() if name not in failed
    }
    recorded = [dict(found["settings"]) for found in measured.values()]
    settings = recorded[0] if recorded else Settings().recorded()
    if any(found != settings for found in recorded):
        raise ValueError(f"the checkpoints of {run} differ in their settings")
    for name, found in measured.items():
        bench = _other_covariates(found, covariates)
        if bench is not None:
            raise ValueError(
                f"{name} was measured with other covariates on {bench}; "
                "rerun it"
            )
    instrument_rho = {
        bench: covariates[bench]["instrument"]["spearman"]
        for bench in phase3_decision.DECISION_BENCHMARKS
    }
    p1, p2, p3 = _decision_inputs(measured)
    decision = phase3_decision.decide_phase3(
        p1, p2, p3, instrument_rho, settings=settings
    )
    secondary = phase3_secondary.secondary_labels(
        metrics,
        _context_metrics(folder, settings, covariates),
        benchmarks=EVAL_BENCHMARKS,
    )
    summary = (
        phase3_decision.summary_text(decision)
        + "\n"
        + phase3_secondary.summary_text(secondary, decision.strong_share)
    )
    report.write_step(
        results_dir,
        run,
        _DECISION_STEP,
        decision,
        inputs={
            "models": list(DECISION_MODELS),
            "covariates_run": COVARIATES_RUN,
            "instrument_rho": instrument_rho,
            "load_failed": failed,
        },
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )
    report.write_step(
        results_dir,
        run,
        _SECONDARY_STEP,
        secondary,
        inputs={
            "models": list(DECISION_MODELS),
            "context_models": list(CONTEXT_MODELS),
            "load_failed": failed,
        },
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )
    _summary(results_dir, run, summary)
    return decision
