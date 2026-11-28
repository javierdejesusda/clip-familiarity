"""Builds concept tables and aligns Let It Wag labels with count keys."""

from collections import defaultdict
from collections.abc import Iterable
import json
import math
import pathlib
from typing import TypedDict

import pandas as pd

from clipfam import fetch

_CATEGORY_SUFFIXES = ("_bird", "_aircraft", "_flowers", "_texture")


class CountReport(TypedDict):
    """Datasets sharing concepts and their inconsistent raw counts."""

    duplicates: dict[str, list[str]]
    count_conflicts: dict[str, dict[str, int]]


class LabelReport(TypedDict):
    """Labels that could not be mapped unambiguously."""

    unmatched: list[str]


def _normalize(name: str) -> str:
    return name.replace("_", " ").strip()


def load_counts(
    counts_dir: str | pathlib.Path, kind: str
) -> tuple[pd.DataFrame, CountReport]:
    """Loads one count kind and collapses duplicates into one row per concept.

    Args:
        counts_dir: Directory created by fetch.fetch_counts.
        kind: One of fetch.COUNT_KINDS.

    Returns:
        A concept table sorted by normalized key, and a count report. The
        smallest dataset supplies the group and original name, with alphabetical
        dataset order breaking ties. The count is the cross-dataset maximum.

    Raises:
        ValueError: Unsupported kind or invalid file contents.
        FileNotFoundError: No count files for the requested kind.
    """
    if kind not in fetch.COUNT_KINDS:
        raise ValueError(f"Unknown count kind: {kind}")
    suffix = f"_laion400m_{kind}_search_counts.json"
    paths = sorted(pathlib.Path(counts_dir).glob(f"*{suffix}"))
    if not paths:
        raise FileNotFoundError(f"No {kind} count files in {counts_dir}")
    entries: dict[str, list[tuple[int, str, str, int]]] = defaultdict(list)
    for path in paths:
        group = path.name.removesuffix(suffix)
        counts = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(counts, dict):
            raise ValueError(f"Expected a count object in {path}")
        for name, count in counts.items():
            concept = _normalize(name)
            if not concept or type(count) is not int or count < 0:
                raise ValueError(f"Invalid count entry in {path}: {name!r}")
            entries[concept].append((len(counts), group, name, count))

    rows = []
    report: CountReport = {"duplicates": {}, "count_conflicts": {}}
    for concept, occurrences in sorted(entries.items()):
        _, group, name, _ = min(occurrences)
        count = max(item[3] for item in occurrences)
        groups = sorted({item[1] for item in occurrences})
        if len(occurrences) > 1:
            report["duplicates"][concept] = groups
        if len({item[3] for item in occurrences}) > 1:
            report["count_conflicts"][concept] = {
                (
                    dataset
                    if len(groups) == len(occurrences)
                    else f"{dataset}:{original}"
                ): value
                for _, dataset, original, value in occurrences
            }
        rows.append((concept, name, group, count, math.log1p(count)))
    return pd.DataFrame(
        rows, columns=["concept", "name", "group", "count", "log_count"]
    ), report


def read_class_list(path: str | pathlib.Path) -> tuple[str, ...]:
    """Reads the ordered, quoted class names in the upstream text list."""
    return tuple(
        json.loads(line)
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def map_let_it_wag_labels(
    labels: Iterable[str], concept_table: pd.DataFrame
) -> tuple[dict[str, str], LabelReport]:
    """Maps raw Let It Wag labels, reporting absent or ambiguous matches.

    Args:
        labels: Raw label names from the shard's class metadata.
        concept_table: A table returned by load_counts for a single count kind.

    Returns:
        Label-to-normalized-concept mappings and unmatched labels. Exact keys
        take precedence over unique case-insensitive matches for each candidate.
    """
    names: set[str] = set(concept_table["concept"])
    folded: dict[str, list[str]] = defaultdict(list)
    for name in names:
        folded[name.casefold()].append(name)

    mapping = {}
    report: LabelReport = {"unmatched": []}
    for label in dict.fromkeys(labels):
        base = label.strip()
        candidates = [_normalize(base)]
        for suffix in _CATEGORY_SUFFIXES:
            if base.casefold().endswith(suffix):
                candidates.insert(0, _normalize(base[: -len(suffix)]))
                break
        for candidate in candidates:
            if candidate in names:
                mapping[label] = candidate
                break
            matches = folded.get(candidate.casefold(), [])
            if len(matches) == 1:
                mapping[label] = matches[0]
                break
        else:
            report["unmatched"].append(label)
    return mapping, report
