"""Read-only access to the result files that git tracks under results/.

Every paper table and figure reads its numbers through `Results`, which
refuses any path that `git ls-files results` does not list. Nothing here
writes a file.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
import dataclasses
import json
import math
import pathlib
import statistics
import subprocess
from typing import Any

from clipfam import phase4_registry

PHASE4 = "results/phase4"
PHASE4_DECISION = f"{PHASE4}/decision.json"


def tracked_results(root: pathlib.Path) -> frozenset[str]:
    """Lists the files that git tracks under results/.

    Args:
        root: The repository root.

    Returns:
        The tracked paths, relative to the root, with forward slashes.

    Raises:
        subprocess.CalledProcessError: If git cannot list the files.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z", "results"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8")
    return frozenset(path for path in listed.split("\0") if path)


class Results:
    """Reads tracked result files and nothing else.

    Attributes:
        root: The repository root.
        tracked: The paths that `git ls-files results` lists.
    """

    def __init__(self, root: pathlib.Path) -> None:
        """Lists the tracked result files once.

        Args:
            root: The repository root.
        """
        self.root = root
        self.tracked = tracked_results(root)
        self._cache: dict[str, Any] = {}

    def _path(self, relative: str) -> pathlib.Path:
        if relative not in self.tracked:
            raise ValueError(f"{relative} is not tracked under results/")
        return self.root / relative

    def text(self, relative: str) -> str:
        """Returns the text of a tracked result file.

        Args:
            relative: The path relative to the root, with forward slashes.

        Returns:
            The file content.

        Raises:
            ValueError: If git does not track the path under results/.
        """
        return self._path(relative).read_text("utf-8")

    def json(self, relative: str) -> Any:
        """Returns the parsed content of a tracked JSON result file.

        Args:
            relative: The path relative to the root, with forward slashes.

        Returns:
            The parsed JSON value.

        Raises:
            ValueError: If git does not track the path under results/.
        """
        if relative not in self._cache:
            self._cache[relative] = json.loads(self.text(relative))
        return self._cache[relative]

    def run_files(self, run: str) -> list[str]:
        """Lists the tracked per-model JSON files of a run.

        Args:
            run: The run directory name under results/.

        Returns:
            The sorted paths, without the decision and secondary files.
        """
        prefix = f"results/{run}/"
        return sorted(
            path
            for path in self.tracked
            if path.startswith(prefix)
            and path.endswith(".json")
            and "/" not in path[len(prefix) :]
            and path[len(prefix) :] not in {"decision.json", "secondary.json"}
        )

    def decision_line(self, run: str) -> str | None:
        """Returns the decision stated in line 3 of a run summary.

        Args:
            run: The run directory name under results/.

        Returns:
            The decision text between the bold markers, or None when the
            summary states no decision.
        """
        lines = self.text(f"results/{run}/summary.md").splitlines()
        if len(lines) < 3 or not lines[2].startswith("Decision: **"):
            return None
        return lines[2].removeprefix("Decision: **").removesuffix("**")


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """One Phase 4 checkpoint record.

    Attributes:
        name: The checkpoint name.
        lineage: The lineage that the decision groups it under.
        record: The parsed result file.
    """

    name: str
    lineage: str
    record: Mapping[str, Any]

    def set(self, benchmark: str) -> Mapping[str, Any]:
        """Returns the record of one benchmark set.

        Args:
            benchmark: The set name.

        Returns:
            The `sets.<benchmark>` mapping.
        """
        value: Mapping[str, Any] = self.record["sets"][benchmark]
        return value


def phase4_checkpoints(results: Results) -> list[Checkpoint]:
    """Loads the 18 Phase 4 checkpoint records, grouped by lineage.

    Args:
        results: The tracked result reader.

    Returns:
        The checkpoints sorted by lineage, then by name.
    """
    checkpoints = []
    for path in results.run_files("phase4"):
        record = results.json(path)
        checkpoints.append(
            Checkpoint(record["checkpoint"], record["lineage"], record)
        )
    return sorted(checkpoints, key=lambda c: (c.lineage, c.name))


def phase4_sets() -> tuple[str, ...]:
    """Returns the four Phase 4 sets in the order of the design."""
    return phase4_registry.SET_ORDER


def values(
    checkpoints: Iterable[Checkpoint],
    benchmark: str,
    read: Callable[[Mapping[str, Any]], float],
) -> list[float]:
    """Reads one number per checkpoint from a benchmark set.

    Args:
        checkpoints: The checkpoints.
        benchmark: The set name.
        read: Returns the number from `sets.<benchmark>`.

    Returns:
        The numbers in checkpoint order.
    """
    return [float(read(c.set(benchmark))) for c in checkpoints]


def median(numbers: Iterable[float]) -> float:
    """Returns the median of finite numbers.

    Args:
        numbers: The numbers.

    Returns:
        The median.

    Raises:
        ValueError: If a number is not finite or there are none.
    """
    listed = list(numbers)
    if not listed or not all(math.isfinite(x) for x in listed):
        raise ValueError("median needs finite numbers")
    return float(statistics.median(listed))


def largest_null(direction: Mapping[str, Any]) -> float:
    """Returns the largest of the three null q95 of a direction.

    Args:
        direction: A `directions.<name>` mapping.

    Returns:
        The largest q95 over the random, permuted-text and
        covariance-matched bands.
    """
    return max(float(v) for v in direction["null_q95"].values())


def passes_t1_t2(direction: Mapping[str, Any]) -> bool:
    """Returns whether a direction passes both T1 and T2.

    Args:
        direction: A `directions.<name>` mapping.

    Returns:
        True when the committed `t1` and `t2` are both true.
    """
    return bool(direction["t1"]) and bool(direction["t2"])
