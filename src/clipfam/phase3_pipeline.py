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
from pathlib import Path

from pyarrow import parquet

from clipfam import fetch
from clipfam import phase3_registry
from clipfam import realbench

PIXMO_EXPECTED_ROWS: Mapping[str, int] = {"pixmo-test": 464, "pixmo-val": 501}
"""Mirror rows per PixMo split that must match the official table (L4)."""
BENCHMARKS = ("countbench", "pixmo-test", "pixmo-val", "tallyqa-simple")
"""Every benchmark the study reads, in scan order."""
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
