"""Phase 3 orchestration behind the fetch, covariates and phase3 commands.

The integrity gates of amendment A7 run before any embedding: every PixMo
mirror row must match the official table on hash, count and label (read by
column projection), and the TallyQA scan must consider exactly the rows the
design read with the documented retention. The commands in `cli` only parse
arguments and call the functions here.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import io
import math
from pathlib import Path
from typing import Protocol

from PIL import Image
from pyarrow import parquet

from clipfam import covariates
from clipfam import fetch
from clipfam import phase3_registry
from clipfam import realbench
from clipfam.analysis import confounds
from clipfam.analysis import phase3_decision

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
    unmatched = [row for row in rows if row not in set(official)]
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
        integrity: The gate result: the PixMo row check, or the scan
            summary for CountBenchQA and TallyQA.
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
        integrity: dict[str, object] = (
            dict(scan.summary()) if gate is None else gate
        )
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
