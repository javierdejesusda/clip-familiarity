"""Command-line entry points for the seen versus known experiments."""

import argparse
from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
from functools import cached_property
import hashlib
from importlib import metadata
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any
from typing import TypedDict

import numpy as np
from numpy import typing as npt
import pandas as pd
from PIL import Image
import torch

from clipfam import captions
from clipfam import concepts
from clipfam import countbench as countbench_data
from clipfam import covariates
from clipfam import dotarrays
from clipfam import embed
from clipfam import features
from clipfam import fetch
from clipfam import figures
from clipfam import letitwag
from clipfam import models
from clipfam import phase3_pipeline
from clipfam import phase3_registry
from clipfam import phase4_benchmarks
from clipfam import phase4_pipeline
from clipfam import phase4_registry
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_run
from clipfam import phase5_step_b_run
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import controls
from clipfam.analysis import countbench as countbench_analysis
from clipfam.analysis import diagnostics
from clipfam.analysis import gates
from clipfam.analysis import known
from clipfam.analysis import number
from clipfam.analysis import seen

_LOG = logging.getLogger(__name__)
_PRIMARY_MODEL = "b32-laion400m-e32"
_TEXT_KIND = "integrated_tlemmatized_i0.7"
_IMAGE_KIND = "rampp0.7"
_TEMPLATES = ("photo", "raw", "ensemble")
_DATASETS = ("let-it-wag", "cifar100")
_GATE_MODELS = (*models.GATE_MODEL_SPECS, _PRIMARY_MODEL)
"""Gate B models, in the order of fetch.GATE_CORPORA."""
_GROUP_CORPUS = "laion400m"
_COUNTS_DIR = Path("data/counts")
_RESULTS_DIR = Path("results")
_CACHE_DIR = Path("cache")
_STIMULI_DIR = Path("data/stimuli")
_MANIFEST = "manifest.jsonl"
_NUMBER_DECISION_MODELS = (_PRIMARY_MODEL, "b32-openai")
"""S6 scope: the decision model and the openai checkpoint for C4."""
_NUMBER_DECISION_SEED = 0
_NUMBER_MODELS = (
    _PRIMARY_MODEL,
    *models.NUMBER_MODEL_SPECS,
    *(name for name in models.MODEL_SPECS if name != _PRIMARY_MODEL),
)
"""Models measured by number --model all, the S6 scope first."""
_REPLICATION_MODELS = tuple(models.REPLICATION_MODEL_SPECS)
"""Models measured by number-replication --model all."""
_ALL_NUMBER_MODELS = (*_NUMBER_MODELS, *_REPLICATION_MODELS)
"""All ten checkpoints spanning b32, b16, l14 and siglip."""
_ALL_NUMBER_FAMILIES: dict[str, str] = {
    **dict.fromkeys(_NUMBER_MODELS, "b32"),
    **models.REPLICATION_FAMILIES,
}
_FIGURES_DIR = Path("reports/figures")
_PRIMARY_MAX_N = max(dotarrays.PRIMARY_N_VALUES)
_CACHE_VERSION = 2
"""Bump whenever embed or models.load_model changes embedding computation."""
_DETECTOR_BATCH = 4
"""OWLv2 images per forward pass, about 4 GB of GPU memory (memo 8)."""
_PHASE4_DATA = Path("data/phase4")
"""Image bytes and fetch records of the Phase 4 walk."""
_PHASE4_TABLES = _PHASE4_DATA / "reference"
"""The reference files of Phase 4 memo section 2.1."""
_PHASE4_FETCH = "clipfam fetch --phase4 [--replay]"


def _run_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value.endswith(
        "."
    ):
        raise argparse.ArgumentTypeError("Expected a single run directory name")
    return value


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _seed(value: str) -> int:
    number = int(value)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError("Expected a seed in [0, 2**32)")
    return number


def _results_root() -> Path:
    """Returns the results root: CLIPFAM_RESULTS_DIR, else `results`."""
    return Path(os.environ.get("CLIPFAM_RESULTS_DIR", _RESULTS_DIR))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipfam",
        description="Run the CLIP exposure and correctness pilot.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "fetch": "Download pinned input files without running inference.",
        "embed-text": "Cache projected embeddings for counted concepts.",
        "embed-images": "Cache image embeddings and zero-shot class texts.",
        "seen": "Run the held-out text exposure analysis.",
        "known": "Run class-held-out correctness and cross-modal analyses.",
        "ladder": "Compare text exposure across all four checkpoints.",
        "pilot": "Run both full analyses and apply the pilot decision.",
        "smoke": "Run the pipeline on a small real-data subset.",
        "gates": "Run the word frequency and data specificity gates.",
        "number": "Measure the number axis and apply the pre-registered rule.",
        "number-replication": (
            "Replicate the number axis across unseen model families."
        ),
        "countbench": (
            "Evaluate real-photograph transfer and AxisCount on CountBenchQA."
        ),
        "diagnostics": (
            "Run mechanistic diagnostics on cached number-axis embeddings."
        ),
    }
    for command, description in descriptions.items():
        step = commands.add_parser(
            command, help=description, description=description
        )
        step.add_argument(
            "--run",
            type=_run_name,
            default=command,
            help="Result directory name (default: %(default)s).",
        )
        step.add_argument(
            "--device",
            default="cpu",
            help="Torch device, for example cpu, cuda or cuda:0.",
        )
        step.add_argument(
            "--seed",
            type=_seed,
            default=0,
            help="Seed for sampling, splits and nulls.",
        )
        if command == "gates":
            step.set_defaults(grouping="dataset")
        elif command != "ladder":
            if command == "number-replication":
                model_choices = [*models.REPLICATION_MODEL_SPECS, "all"]
                default_model = "all"
            elif command in {"countbench", "diagnostics"}:
                model_choices = [*_ALL_NUMBER_MODELS, "all"]
                default_model = "all"
            else:
                model_choices = list(models.MODEL_SPECS)
                if command == "number":
                    model_choices.extend(models.NUMBER_MODEL_SPECS)
                if command in {"fetch", "number"}:
                    model_choices.append("all")
                default_model = "all" if command == "number" else _PRIMARY_MODEL
            step.add_argument(
                "--model",
                choices=model_choices,
                default=default_model,
                help="Checkpoint identifier (default: %(default)s).",
            )
        if command != "fetch":
            step.add_argument(
                "--batch-size",
                type=_positive_int,
                help="Override the encoder batch size (text: 256; images: 64).",
            )
        if command in {"embed-text", "seen"}:
            step.add_argument(
                "--count-kind",
                choices=(*fetch.COUNT_KINDS, "all"),
                default="all",
                help="Text count source (default: all).",
            )
            step.add_argument(
                "--template",
                choices=(*_TEMPLATES, "all"),
                default="all",
                help="Text prompt style (default: all).",
            )
        if command in {"seen", "known", "pilot", "ladder", "smoke"}:
            step.add_argument(
                "--grouping",
                choices=("dataset", "supersense"),
                default="dataset",
                help=(
                    "Grouping for held-out text analyses and nulls. Unknown "
                    "supersenses do not contribute to within-group means."
                ),
            )
        if command in {"embed-images", "known"}:
            step.add_argument(
                "--dataset",
                choices=(*_DATASETS, "all"),
                default="all",
                help="Image dataset (default: all).",
            )
        if command in {"number", "number-replication", "diagnostics"}:
            step.add_argument(
                "--stimuli",
                type=Path,
                default=_STIMULI_DIR,
                help="Directory written by clipfam stimuli (default: "
                "%(default)s).",
            )
        if command == "fetch":
            step.add_argument(
                "--counts",
                action="store_true",
                help="Fetch counts and class list (default input).",
            )
            step.add_argument(
                "--weights",
                action="store_true",
                help="Fetch checkpoint weights selected by --model.",
            )
            step.add_argument(
                "--let-it-wag",
                action="store_true",
                help="Fetch all Let It Wag shards.",
            )
            step.add_argument(
                "--cifar100",
                action="store_true",
                help="Fetch the CIFAR-100 test shard.",
            )
            step.add_argument(
                "--all",
                action="store_true",
                help="Fetch counts, all four weights and both image datasets.",
            )
            step.add_argument(
                "--gates",
                action="store_true",
                help="Fetch the gate count files and both RN50 checkpoints.",
            )
            step.add_argument(
                "--number",
                action="store_true",
                help="Fetch the openai B/32 checkpoint for the number axis.",
            )
            step.add_argument(
                "--replication",
                action="store_true",
                help=(
                    "Fetch the replication checkpoints and tokenizer assets."
                ),
            )
            step.add_argument(
                "--countbench",
                action="store_true",
                help="Fetch the pinned CountBenchQA parquet shard.",
            )
            step.add_argument(
                "--phase3",
                action="store_true",
                help=(
                    "Fetch the Phase 3 checkpoints, detector and benchmarks, "
                    "then run their integrity gates."
                ),
            )
            step.add_argument(
                "--phase4", action="store_true", help=argparse.SUPPRESS
            )
            step.add_argument(
                "--replay", action="store_true", help=argparse.SUPPRESS
            )
    description = "Write the number axis image stimuli and their manifest."
    step = commands.add_parser(
        "stimuli", help=description, description=description
    )
    step.add_argument(
        "--seed",
        type=_seed,
        default=0,
        help="Global seed of the stimulus set (default: %(default)s).",
    )
    step.add_argument(
        "--out",
        type=Path,
        default=_STIMULI_DIR,
        help="Output directory for PNGs and manifest (default: %(default)s).",
    )
    fig_desc = "Generate publication figures from committed result JSONs."
    fig_step = commands.add_parser(
        "figures", help=fig_desc, description=fig_desc
    )
    fig_step.add_argument(
        "--results",
        type=Path,
        default=None,
        help=(
            "Root results directory (default: CLIPFAM_RESULTS_DIR or results)."
        ),
    )
    fig_step.add_argument(
        "--out",
        type=Path,
        default=_FIGURES_DIR,
        help="Output directory for PNG and PDF figures (default: %(default)s).",
    )
    description = (
        "Compute the OWLv2 detector covariates and image statistics of the "
        "Phase 3 benchmarks."
    )
    step = commands.add_parser(
        "covariates", help=description, description=description
    )
    step.add_argument(
        "--run",
        type=_run_name,
        default=phase3_pipeline.COVARIATES_RUN,
        help="Result directory name (default: %(default)s).",
    )
    step.add_argument(
        "--device",
        default="cpu",
        help="Torch device, for example cpu, cuda or cuda:0.",
    )
    step.add_argument(
        "--batch-size",
        type=_positive_int,
        help=f"Override the detector batch size (default: {_DETECTOR_BATCH}).",
    )

    description = (
        "Measure Phase 3 checkpoints on the real-image benchmarks; once all "
        "18 decision checkpoints have run at seed 0, apply the "
        "pre-registered decision."
    )
    step = commands.add_parser(
        "phase3", help=description, description=description
    )
    step.add_argument(
        "--model",
        choices=(*phase3_pipeline.PHASE3_MODELS, "all"),
        default="all",
        metavar="MODEL",
        help=(
            "One of the 18 decision checkpoints or the two context "
            "checkpoints, or all of them (default: %(default)s)."
        ),
    )
    step.add_argument(
        "--device",
        default="cpu",
        help="Torch device, for example cpu, cuda or cuda:0.",
    )
    step.add_argument(
        "--seed",
        type=_seed,
        default=0,
        help=(
            "Run seed of every random stream; only seed 0 feeds the "
            "decision (default: %(default)s)."
        ),
    )
    step.add_argument(
        "--run",
        type=_run_name,
        default=phase3_pipeline.RUN,
        help="Result directory name (default: %(default)s).",
    )
    step.add_argument(
        "--batch-size",
        type=_positive_int,
        help="Override the text and image embedding batch size.",
    )
    step.add_argument(
        "--stimuli-root",
        type=Path,
        default=Path("data"),
        help=(
            "Folder that holds stimuli, stimuli-s1 and stimuli-s2 "
            "(default: %(default)s)."
        ),
    )

    description = (
        "Export the frozen Phase 4 reference directions of the 18 decision "
        f"checkpoints (run sequence step 1); {_PHASE4_FETCH} then fetches "
        "and replays the Phase 4 benchmarks."
    )
    step = commands.add_parser(
        "phase4-reference", help=description, description=description
    )
    step.add_argument(
        "--device",
        default="cpu",
        help="Torch device, for example cpu, cuda or cuda:0.",
    )
    step.add_argument(
        "--batch-size",
        type=_positive_int,
        help="Override the caption embedding batch size.",
    )
    step.set_defaults(seed=0)

    description = (
        "Measure Phase 4 checkpoints on the manifests that "
        f"{_PHASE4_FETCH} wrote and checked; once all 18 decision "
        "checkpoints have run, apply the pre-registered decision."
    )
    step = commands.add_parser(
        "phase4", help=description, description=description
    )
    step.add_argument(
        "--model",
        choices=(*phase4_pipeline.CHECKPOINTS, "all"),
        default="all",
        metavar="MODEL",
        help=(
            "One of the 18 decision checkpoints, or all of them (default: "
            "%(default)s)."
        ),
    )
    step.add_argument(
        "--device",
        default="cpu",
        help="Torch device, for example cpu, cuda or cuda:0.",
    )
    step.add_argument(
        "--run",
        type=_run_name,
        default=phase4_run.RUN,
        help="Result directory name (default: %(default)s).",
    )
    step.add_argument(
        "--batch-size",
        type=_positive_int,
        help="Override the text and image embedding batch size.",
    )
    step.set_defaults(seed=0)
    phase5_root = _results_root()
    description = (
        "Build the Phase 5 exclusion and dev closures, the dev split and the "
        "S2 fitting set, and save the images that the scoring stages read."
    )
    step = commands.add_parser(
        "phase5-split", help=description, description=description
    )
    phase5_data.configure_parser(step)
    step.set_defaults(results_dir=phase5_root)
    description = (
        "Run a Phase 5 stage: the throughput smoke and projection, step A, "
        "the decision (parity loop, kill rule, C* and base) or gate S2."
    )
    step = commands.add_parser(
        "phase5", help=description, description=description
    )
    phase5_run.configure_parser(step)
    step.set_defaults(results_dir=phase5_root)
    description = (
        "Run a Phase 5 step-B stage under the L4-hour cap: the replay pool, "
        "the smoke run, B0, the B4a and B4b grids, the evaluation and "
        "decision, or CD and DM (only when an arm passes)."
    )
    step = commands.add_parser(
        "phase5-step-b", help=description, description=description
    )
    phase5_step_b_run.configure_parser(step)
    step.set_defaults(results_dir=phase5_root)
    return parser


class _FetchedFile(TypedDict):
    path: str
    bytes: int


def _files(paths: Iterable[Path]) -> list[_FetchedFile]:
    return [{"path": str(path), "bytes": path.stat().st_size} for path in paths]


def _write(
    args: argparse.Namespace,
    step: str,
    metrics: Mapping[str, object],
    inputs: Mapping[str, object],
    spec: models.ModelSpec | Sequence[models.ModelSpec] | None = None,
    count_kind: str | None = None,
) -> None:
    if isinstance(spec, models.ModelSpec):
        model_spec: dict[str, object] | None = dataclasses.asdict(spec)
    elif spec is not None:
        model_spec = {item.name: dataclasses.asdict(item) for item in spec}
    else:
        model_spec = None
    path = report.write_step(
        args.results_dir,
        args.run,
        step,
        metrics,
        inputs={"device": args.device, **inputs},
        model_spec=model_spec,
        count_kind=count_kind,
        seeds={"seed": args.seed},
    )
    _LOG.info("Wrote %s", path)


def _fetch_inputs(args: argparse.Namespace) -> None:
    result: dict[str, list[_FetchedFile]] = {}
    if (
        args.all
        or args.counts
        or not (
            args.weights
            or args.let_it_wag
            or args.cifar100
            or args.gates
            or args.number
            or args.replication
            or args.countbench
            or args.phase3
        )
    ):
        _LOG.info("Fetching pinned counts")
        result["counts"] = _files(fetch.fetch_counts(_COUNTS_DIR))
    if args.all or args.weights:
        specs = (
            tuple(models.MODEL_SPECS)
            if args.all or args.model == "all"
            else (args.model,)
        )
        for name in specs:
            _LOG.info("Fetching weights for %s", name)
            result[name] = _files(
                (models.fetch_model(models.MODEL_SPECS[name]),)
            )
    if args.gates:
        _LOG.info("Fetching gate counts")
        result["gate_counts"] = _files(fetch.fetch_gate_counts(_COUNTS_DIR))
        for name, spec in models.GATE_MODEL_SPECS.items():
            _LOG.info("Fetching weights for %s", name)
            result[name] = _files((models.fetch_model(spec),))
    if args.number:
        for name, spec in models.NUMBER_MODEL_SPECS.items():
            _LOG.info("Fetching weights for %s", name)
            result[name] = _files((models.fetch_model(spec),))
    if args.replication:
        for name, spec in models.REPLICATION_MODEL_SPECS.items():
            _LOG.info("Fetching assets for %s", name)
            result[name] = _files(models.fetch_model_assets(spec))
    if args.countbench:
        _LOG.info("Fetching countbench")
        result["countbench"] = _files(fetch.fetch_image_shards("countbench"))
    for dataset, enabled in (
        ("let-it-wag", args.let_it_wag),
        ("cifar100", args.cifar100),
    ):
        if args.all or enabled:
            _LOG.info("Fetching %s", dataset)
            result[dataset] = _files(fetch.fetch_image_shards(dataset))
    metrics: dict[str, object] = {}
    if args.phase3:
        _LOG.info("Fetching the Phase 3 inputs and running their gates")
        phase3 = phase3_pipeline.fetch_phase3()
        result.update(
            (name, _files(paths)) for name, paths in phase3.assets.items()
        )
        metrics["phase3_integrity"] = phase3.integrity
    _write(
        args,
        "fetch",
        {
            "assets": result,
            "total_bytes": sum(
                file["bytes"] for files in result.values() for file in files
            ),
            **metrics,
        },
        {"counts_revision": fetch.COUNTS_REVISION, "selected": list(result)},
    )


_SMOKE_CONCEPTS = 300
_SMOKE_WAG_CLASSES = 10
_SMOKE_WAG_PER_CLASS = 20
_SMOKE_CIFAR_PER_CLASS = 4
_NORM_CONTROL = "norm"
_ENSEMBLE_REPRESENTATION = "normalized_ensemble"
_CONTROL_NAMES = (
    _NORM_CONTROL,
    "token_count",
    "wordnet_depth",
    "polysemy",
    "has_synset",
    "has_head_synset",
    "centroid_proximity",
)

type _Arrays = dict[str, npt.NDArray[Any]]
type _TextData = tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.str_],
    npt.NDArray[np.str_],
]


def _key(prefix: str, *parts: object) -> str:
    payload = json.dumps((_CACHE_VERSION, parts))
    signature = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}-{signature[:20]}"


def _selected(value: str, choices: tuple[str, ...]) -> tuple[str, ...]:
    return choices if value == "all" else (value,)


def _smoke_concepts(table: pd.DataFrame, seed: int) -> pd.DataFrame:
    if len(table) <= _SMOKE_CONCEPTS:
        return table
    groups = table.groupby("group", sort=True).indices
    largest = sorted(
        groups, key=lambda label: (len(groups[label]), label), reverse=True
    )[:10]
    rng = np.random.default_rng(seed)
    quota = _SMOKE_CONCEPTS // len(largest)
    rows = np.concatenate(
        [
            rng.choice(
                groups[label],
                size=min(quota, len(groups[label])),
                replace=False,
            )
            for label in largest
        ]
    )
    return table.iloc[np.sort(rows)]


def _sample_wag(
    rows: Iterator[letitwag.ImageRow],
) -> Iterator[letitwag.ImageRow]:
    selected: Counter[int] = Counter()
    remaining = _SMOKE_WAG_CLASSES * _SMOKE_WAG_PER_CLASS
    for row in rows:
        if row.label not in selected and len(selected) == _SMOKE_WAG_CLASSES:
            continue
        if selected[row.label] >= _SMOKE_WAG_PER_CLASS:
            continue
        selected[row.label] += 1
        remaining -= 1
        yield row
        if remaining == 0:
            break


@dataclasses.dataclass(frozen=True)
class _ImageInputs:
    paths: tuple[Path, ...]
    class_names: tuple[str, ...]
    class_counts: Mapping[str, float]
    mapping: Mapping[str, str]
    missing: list[str]
    cap: int | None


@dataclasses.dataclass(frozen=True)
class _Cached:
    path: Path
    arrays: _Arrays


class _Run:
    """Holds a single checkpoint and the settings shared by pipeline steps."""

    def __init__(
        self, args: argparse.Namespace, spec: models.ModelSpec
    ) -> None:
        self.args = args
        self.spec = spec
        self.small = args.command == "smoke"
        self.text_batch = args.batch_size or 256
        self.image_batch = args.batch_size or 64
        self.n_directions = 20 if self.small else 100
        self.n_cosines = 20 if self.small else 10_000
        self.n_covariance = 20 if self.small else 100
        self.n_permutations = 10 if self.small else 100
        self._counts: dict[str, tuple[pd.DataFrame, concepts.CountReport]] = {}
        self._lexical: dict[tuple[str, ...], pd.DataFrame] = {}
        self.open_clip_version = metadata.version("open-clip-torch")

    @cached_property
    def _handle(self) -> models.ModelHandle:
        torch.manual_seed(self.args.seed)
        _LOG.info("Loading %s on %s", self.spec.name, self.args.device)
        return models.load_model(self.spec, self.args.device)

    def _cached(
        self, key: str, template: str | None, build: Callable[[], _Arrays]
    ) -> _Cached:
        try:
            arrays, sidecar = embed.load_embedding_cache(
                self.spec, key, _CACHE_DIR
            )
        except FileNotFoundError:
            pass
        else:
            if sidecar.get("open_clip_version") == self.open_clip_version:
                _LOG.info("Using cached %s/%s", self.spec.name, key)
                return _Cached(
                    _CACHE_DIR / self.spec.name / f"{key}.npz", arrays
                )
        arrays = build()
        path = embed.save_embedding_cache(
            self.spec, key, arrays, template, _CACHE_DIR
        )
        return _Cached(path, arrays)

    def _count_table(
        self, kind: str
    ) -> tuple[pd.DataFrame, concepts.CountReport]:
        if kind not in self._counts:
            self._counts[kind] = concepts.load_counts(_COUNTS_DIR, kind)
        return self._counts[kind]

    def _text_inputs(
        self, kind: str
    ) -> tuple[pd.DataFrame, concepts.CountReport]:
        table, count_report = self._count_table(kind)
        if self.small:
            table = _smoke_concepts(table, self.args.seed)
        return table, count_report

    def _text_embeddings(
        self, texts: tuple[str, ...], template: str
    ) -> _Cached:
        field = "normalized" if template == "ensemble" else "raw"

        def build() -> _Arrays:
            return {
                field: embed.embed_texts(
                    self._handle, texts, template, self.text_batch
                ),
                "token_counts": embed.token_counts(self._handle, texts),
                "concepts": np.asarray(texts, dtype=np.str_),
            }

        key = (
            _key(f"concepts-{template}", texts, _ENSEMBLE_REPRESENTATION)
            if template == "ensemble"
            else _key(f"concepts-{template}", texts)
        )
        return self._cached(key, template, build)

    def _text_data(
        self, table: pd.DataFrame, cache: _Cached
    ) -> tuple[_TextData, npt.NDArray[np.float64]]:
        texts = tuple(table["concept"])
        if texts not in self._lexical:
            self._lexical[texts] = features.wordnet_features(texts)
        words = self._lexical[texts]
        groups = (
            table["group"]
            if self.args.grouping == "dataset"
            else words["supersense"].fillna(seen.UNKNOWN_SUPERSENSE)
        )
        if "normalized" in cache.arrays:
            normalized = np.asarray(
                cache.arrays["normalized"], dtype=np.float64
            )
            raw = self._text_embeddings(texts, "photo").arrays["raw"]
        else:
            raw = cache.arrays["raw"]
            normalized = _arrays.unit_rows(np.asarray(raw, dtype=np.float64))
        covariates = np.column_stack(
            (
                controls.embedding_norm(raw),
                cache.arrays["token_counts"],
                words["depth"].to_numpy(dtype=np.float64),
                words["polysemy"].to_numpy(dtype=np.float64),
                words["has_synset"].to_numpy(dtype=np.float64),
                words["has_head_synset"].to_numpy(dtype=np.float64),
                controls.centroid_proximity(normalized),
            )
        )
        return (
            normalized,
            table["log_count"].to_numpy(dtype=np.float64),
            np.asarray(groups, dtype=np.str_),
            np.asarray(texts, dtype=np.str_),
        ), covariates

    def _analyze_seen(
        self, data: _TextData, covariates: npt.NDArray[np.float64]
    ) -> seen.SeenResult:
        return seen.run_seen(
            *data[:3],
            covariates,
            _CONTROL_NAMES,
            n_directions=self.n_directions,
            n_permutations=self.n_permutations,
            seed=self.args.seed,
        )

    def _text_steps(
        self,
        kinds: tuple[str, ...],
        templates: tuple[str, ...],
        *,
        write_embeddings: bool,
        analyze: bool,
    ) -> tuple[seen.SeenResult, _TextData] | None:
        embeddings: dict[str, dict[str, object]] = {}
        analyses: dict[str, dict[str, object]] = {}
        primary = None
        for kind in kinds:
            table, count_report = self._text_inputs(kind)
            texts = tuple(table["concept"])
            embeddings[kind] = {}
            analyses[kind] = {}
            for template in templates:
                cache = self._text_embeddings(texts, template)
                embeddings[kind][template] = {
                    "cache": cache.path,
                    "concepts": len(texts),
                    "count_conflicts": count_report["count_conflicts"],
                    "representation": (
                        _ENSEMBLE_REPRESENTATION
                        if template == "ensemble"
                        else "raw_single_template"
                    ),
                }
                if analyze:
                    _LOG.info(
                        "Analyzing %s / %s / %s", self.spec.name, kind, template
                    )
                    text_data, covariates = self._text_data(table, cache)
                    result = self._analyze_seen(text_data, covariates)
                    analyses[kind][template] = result.to_dict()
                    if (kind, template) == (_TEXT_KIND, "photo"):
                        primary = (result, text_data)

        inputs = {
            "counts_revision": fetch.COUNTS_REVISION,
            "counts_dir": _COUNTS_DIR,
            "count_kinds": kinds,
            "templates": templates,
            "smoke": self.small,
        }
        count_kind = kinds[0] if len(kinds) == 1 else _TEXT_KIND
        if write_embeddings:
            _write(
                self.args,
                "embed-text",
                embeddings,
                inputs,
                self.spec,
                count_kind,
            )
        if analyze:
            _write(
                self.args,
                "seen",
                analyses,
                {
                    **inputs,
                    "embedding_caches": embeddings,
                    "grouping": self.args.grouping,
                    "random_directions": self.n_directions,
                    "permutations": self.n_permutations,
                },
                self.spec,
                count_kind,
            )
        return primary

    def _image_inputs(self, dataset: str) -> _ImageInputs:
        shard_indices = (0,) if self.small and dataset == "let-it-wag" else None
        paths = fetch.fetch_image_shards(dataset, shard_indices)
        class_names = letitwag.shard_class_names(paths[0])
        table, _ = self._count_table(_IMAGE_KIND)
        mapping, label_report = concepts.map_let_it_wag_labels(
            class_names, table
        )
        counts = dict(zip(table["concept"], table["log_count"], strict=True))
        cap = None
        if self.small:
            cap = (
                _SMOKE_WAG_PER_CLASS
                if dataset == "let-it-wag"
                else _SMOKE_CIFAR_PER_CLASS
            )
        return _ImageInputs(
            paths, class_names, counts, mapping, label_report["unmatched"], cap
        )

    def _image_embeddings(self, dataset: str, source: _ImageInputs) -> _Cached:
        class_limit = (
            _SMOKE_WAG_CLASSES
            if self.small and dataset == "let-it-wag"
            else None
        )
        key = _key(
            f"images-{dataset}",
            tuple(str(path) for path in source.paths),
            source.cap,
            class_limit,
        )

        def build() -> _Arrays:
            labels: list[int] = []
            rows = letitwag.iter_image_rows(
                source.paths, per_class_cap=source.cap
            )
            if class_limit is not None:
                rows = _sample_wag(rows)

            def images() -> Iterator[Image.Image]:
                for row in rows:
                    labels.append(row.label)
                    yield row.image

            _LOG.info("Embedding %s images", dataset)
            raw = embed.embed_images(self._handle, images(), self.image_batch)
            return {
                "raw": raw,
                "normalized": _arrays.unit_rows(
                    np.asarray(raw, dtype=np.float64)
                ).astype(np.float32),
                "labels": np.asarray(labels, dtype=np.intp),
            }

        return self._cached(key, None, build)

    def _class_embeddings(self, dataset: str, source: _ImageInputs) -> _Cached:
        if dataset == "let-it-wag":
            prompts = tuple(
                name.replace("_", " ") for name in source.class_names
            )
        else:
            prompts = tuple(
                source.mapping.get(name, name.replace("_", " "))
                for name in source.class_names
            )

        def build() -> _Arrays:
            return {
                "normalized": embed.embed_texts(
                    self._handle, prompts, "ensemble", self.text_batch
                ),
                "classes": np.asarray(source.class_names, dtype=np.str_),
                "logit_scale": np.asarray(
                    self._handle.logit_scale, dtype=np.float64
                ),
            }

        key = _key(
            f"classes-{dataset}",
            source.class_names,
            prompts,
            _ENSEMBLE_REPRESENTATION,
        )
        return self._cached(key, "ensemble", build)

    def _known(
        self,
        source: _ImageInputs,
        image_cache: _Cached,
        class_cache: _Cached,
        text_direction: npt.NDArray[np.float64],
        text_data: _TextData,
    ) -> tuple[known.KnownResult, dict[str, object]]:
        arrays = image_cache.arrays
        labels = arrays["labels"]
        if not len(labels):
            raise ValueError("No images selected")
        zero = known.zero_shot(
            arrays["normalized"],
            class_cache.arrays["normalized"],
            float(class_cache.arrays["logit_scale"]),
            labels=labels,
        )
        assert zero.correct is not None
        norm = controls.embedding_norm(arrays["raw"])
        class_counts = {
            index: source.class_counts[source.mapping[label]]
            for index, label in enumerate(source.class_names)
            if label in source.mapping
        }
        matched = np.isin(labels, list(class_counts))
        matched_labels = labels[matched]
        matched_concepts = np.asarray(
            [
                source.mapping[source.class_names[label]]
                for label in matched_labels
            ]
        )
        y = np.asarray(
            [class_counts[label] for label in matched_labels], dtype=np.float64
        )
        refit_inputs: dict[str, object] = {}
        if self.small and not np.isin(matched_concepts, text_data[3]).all():
            # Keep the text-only smoke sample unchanged, but include all
            # observed, counted image classes in the corpus for text refits.
            full_table, _ = self._count_table(_TEXT_KIND)
            refit_table = full_table[
                full_table["concept"].isin(
                    np.union1d(text_data[3], matched_concepts)
                )
            ]
            refit_cache = self._text_embeddings(
                tuple(refit_table["concept"]), "photo"
            )
            text_data, _ = self._text_data(refit_table, refit_cache)
            text_direction = seen.fit_direction(*text_data[:2], method="ridge")
            refit_inputs["text_refit"] = {
                "concepts": len(refit_table),
                "embedding_cache": refit_cache.path,
            }
        result = known.run_known(
            arrays["normalized"][matched],
            zero.correct[matched],
            matched_labels,
            y,
            text_direction,
            zero.mcm[matched],
            norm[matched],
            msp=zero.msp[matched],
            seen_text_data=text_data[:3],
            seen_text_concepts=text_data[3],
            image_concepts=matched_concepts,
            n_random=self.n_cosines,
            n_covariance=self.n_covariance,
            n_permutations=self.n_permutations,
            seed=self.args.seed,
        )
        return result, {
            "zero_shot_accuracy": float(np.mean(zero.correct)),
            "zero_shot": zero.to_dict(),
            "norm": norm,
            "labels": labels,
            "class_log_counts": class_counts,
            "analysis_indices": np.flatnonzero(matched),
            "unmatched_labels": source.missing,
            "images_without_counts": int((~matched).sum()),
            **refit_inputs,
            **result.to_dict(),
        }

    def _image_steps(
        self,
        datasets: tuple[str, ...],
        *,
        write_embeddings: bool,
        text: tuple[npt.NDArray[np.float64], _TextData] | None = None,
    ) -> known.KnownResult | None:
        embeddings: dict[str, dict[str, object]] = {}
        analyses: dict[str, dict[str, object]] = {}
        primary = None
        for dataset in datasets:
            source = self._image_inputs(dataset)
            images = self._image_embeddings(dataset, source)
            classes = self._class_embeddings(dataset, source)
            labels = images.arrays["labels"]
            embeddings[dataset] = {
                "cache": images.path,
                "class_text_cache": classes.path,
                "shards": tuple(path.name for path in source.paths),
                "class_names": source.class_names,
                "observed_classes": len(np.unique(labels)),
                "images": len(labels),
                "per_class_cap": source.cap,
                "unmatched_labels": source.missing,
            }
            if text is not None:
                _LOG.info("Analyzing %s / %s", self.spec.name, dataset)
                result, analyses[dataset] = self._known(
                    source, images, classes, *text
                )
                if dataset == "let-it-wag":
                    primary = result

        inputs = {
            "datasets": datasets,
            "class_template": "ensemble",
            "class_text_representation": _ENSEMBLE_REPRESENTATION,
            "counts_revision": fetch.COUNTS_REVISION,
            "counts_dir": _COUNTS_DIR,
            "smoke": self.small,
        }
        if write_embeddings:
            _write(
                self.args,
                "embed-images",
                embeddings,
                inputs,
                self.spec,
                _IMAGE_KIND,
            )
        if text is not None:
            _write(
                self.args,
                "known",
                analyses,
                {
                    **inputs,
                    "embedding_caches": embeddings,
                    "text_count_kind": _TEXT_KIND,
                    "text_template": "photo",
                    "text_grouping": self.args.grouping,
                    "isotropic_cosines": self.n_cosines,
                    "covariance_refits": self.n_covariance,
                    "permutations": self.n_permutations,
                },
                self.spec,
                _IMAGE_KIND,
            )
        return primary

    def run(self) -> report.PilotDecision | None:
        """Dispatches checkpoint-specific commands."""
        command = self.args.command
        if command in {"embed-text", "seen"}:
            self._text_steps(
                _selected(self.args.count_kind, fetch.COUNT_KINDS),
                _selected(self.args.template, _TEMPLATES),
                write_embeddings=command == "embed-text",
                analyze=command == "seen",
            )
        elif command == "embed-images":
            self._image_steps(
                _selected(self.args.dataset, _DATASETS), write_embeddings=True
            )
        elif command == "known":
            table, _ = self._text_inputs(_TEXT_KIND)
            cache = self._text_embeddings(tuple(table["concept"]), "photo")
            text_data, _ = self._text_data(table, cache)
            direction = seen.fit_direction(*text_data[:2], method="ridge")
            self._image_steps(
                _selected(self.args.dataset, _DATASETS),
                write_embeddings=False,
                text=(direction, text_data),
            )
        else:
            if self.small:
                fetch.fetch_counts(_COUNTS_DIR)
            primary = self._text_steps(
                fetch.COUNT_KINDS,
                _TEMPLATES,
                write_embeddings=True,
                analyze=True,
            )
            assert primary is not None
            text_result, text_data = primary
            direction = text_result.methods["ridge"].direction
            image_result = self._image_steps(
                _DATASETS,
                write_embeddings=True,
                text=(direction, text_data),
            )
            decision = report.decide_pilot(
                text_result, image_result, norm_key=_NORM_CONTROL
            )
            _write(
                self.args,
                command,
                decision.to_dict(),
                {
                    "seen": "seen.json",
                    "known": "known.json",
                    "seen_template": "photo",
                    "known_dataset": "let-it-wag",
                    "image_count_kind": _IMAGE_KIND,
                    "smoke": self.small,
                },
                self.spec,
                _TEXT_KIND,
            )
            return decision
        return None

    def ladder_entry(self) -> dict[str, object]:
        """Returns the primary text exposure metrics for this checkpoint."""
        table, _ = self._text_inputs(_TEXT_KIND)
        cache = self._text_embeddings(tuple(table["concept"]), "photo")
        text_data, covariates = self._text_data(table, cache)
        result = self._analyze_seen(text_data, covariates)
        logo = result.methods["ridge"].schemes["logo"]
        return {
            "model_spec": dataclasses.asdict(self.spec),
            "samples_seen": self.spec.samples_seen,
            "embedding_cache": cache.path,
            "held_out_spearman": logo.overall,
            "within_group_spearman": logo.within_group.mean,
            "seen": result.to_dict(),
        }


def _ladder(args: argparse.Namespace) -> None:
    specs = sorted(
        models.MODEL_SPECS.values(), key=lambda spec: spec.samples_seen
    )
    entries = []
    for spec in specs:
        _LOG.info("Analyzing exposure for %s", spec.name)
        entries.append(_Run(args, spec).ladder_entry())
    _write(
        args,
        "ladder",
        {"checkpoints": entries},
        {
            "counts_revision": fetch.COUNTS_REVISION,
            "counts_dir": _COUNTS_DIR,
            "template": "photo",
            "grouping": args.grouping,
        },
        count_kind=_TEXT_KIND,
    )


def _word_frequency_gate(
    args: argparse.Namespace, run: _Run
) -> gates.WordFrequencyGate:
    table, count_report = run._text_inputs(_TEXT_KIND)
    cache = run._text_embeddings(tuple(table["concept"]), "photo")
    (x, y, groups, texts), covariates = run._text_data(table, cache)
    _LOG.info("Evaluating the word frequency gate")
    scores = seen.out_of_fold_scores(
        x, y, groups, "ridge", "logo", seed=args.seed
    )
    frequency = features.word_frequency(texts)
    result = gates.word_frequency_gate(
        scores,
        y,
        groups,
        covariates,
        _CONTROL_NAMES,
        frequency["word_frequency"],
        frequency["has_word_frequency"],
    )
    _write(
        args,
        "wordfreq",
        result.to_dict(),
        {
            "counts_revision": fetch.COUNTS_REVISION,
            "counts_dir": _COUNTS_DIR,
            "template": "photo",
            "method": "ridge",
            "scheme": "logo",
            "grouping": args.grouping,
            "wordfreq_version": metadata.version("wordfreq"),
            "concepts": len(texts),
            "embedding_cache": cache.path,
            "count_conflicts": count_report["count_conflicts"],
        },
        run.spec,
        _TEXT_KIND,
    )
    return result


def _gate_specs() -> list[models.ModelSpec]:
    return [
        models.GATE_MODEL_SPECS.get(name) or models.MODEL_SPECS[name]
        for name in _GATE_MODELS
    ]


def _specificity_gate(
    args: argparse.Namespace, primary: _Run
) -> gates.SpecificityGate:
    table, count_report = concepts.load_shared_counts(
        _COUNTS_DIR,
        fetch.GATE_COUNT_KIND,
        corpora=fetch.GATE_CORPORA,
        datasets=fetch.GATE_DATASETS,
        group_corpus=_GROUP_CORPUS,
    )
    texts = tuple(table["concept"])
    specs = _gate_specs()
    embeddings = []
    caches = {}
    for spec in specs:
        run = primary if spec.name == _PRIMARY_MODEL else _Run(args, spec)
        cache = run._text_embeddings(texts, "photo")
        raw = np.asarray(cache.arrays["raw"], dtype=np.float64)
        embeddings.append(_arrays.unit_rows(raw))
        caches[spec.name] = cache.path
    _LOG.info("Evaluating the data specificity gate")
    result = gates.specificity_gate(
        embeddings,
        np.stack(
            [
                table[f"log_count_{corpus}"].to_numpy(dtype=np.float64)
                for corpus in fetch.GATE_CORPORA
            ]
        ),
        table["group"].to_numpy(dtype=np.str_),
        models=_GATE_MODELS,
        corpora=fetch.GATE_CORPORA,
        n_resamples=gates.BOOTSTRAP_RESAMPLES,
        seed=args.seed,
    )
    _write(
        args,
        "specificity",
        result.to_dict(),
        {
            "counts_revision": fetch.COUNTS_REVISION,
            "counts_dir": _COUNTS_DIR,
            "corpora": fetch.GATE_CORPORA,
            "datasets": fetch.GATE_DATASETS,
            "group_corpus": _GROUP_CORPUS,
            "template": "photo",
            "method": "ridge",
            "scheme": "logo",
            "concepts": len(texts),
            "group_sizes": table["group"].value_counts().sort_index().to_dict(),
            "count_report": count_report,
            "embedding_caches": caches,
        },
        specs,
        fetch.GATE_COUNT_KIND,
    )
    return result


def _gates(args: argparse.Namespace) -> gates.GatesDecision:
    primary = _Run(args, models.MODEL_SPECS[_PRIMARY_MODEL])
    decision = gates.decide_gates(
        _word_frequency_gate(args, primary), _specificity_gate(args, primary)
    )
    _write(
        args,
        "gates",
        decision.to_dict(),
        {
            "wordfreq": "wordfreq.json",
            "specificity": "specificity.json",
            "count_kinds": {
                "wordfreq": _TEXT_KIND,
                "specificity": fetch.GATE_COUNT_KIND,
            },
            "thresholds": {
                "min_partial_spearman": gates.MIN_PARTIAL_SPEARMAN,
                "interval_level": gates.INTERVAL_LEVEL,
                "bootstrap_resamples": gates.BOOTSTRAP_RESAMPLES,
                "min_group_size": gates.MIN_GROUP_SIZE,
            },
        },
        _gate_specs(),
    )
    return decision


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _number_spec(name: str) -> models.ModelSpec:
    return models.MODEL_SPECS.get(name) or models.NUMBER_MODEL_SPECS[name]


def _any_number_spec(name: str) -> models.ModelSpec:
    return (
        models.MODEL_SPECS.get(name)
        or models.NUMBER_MODEL_SPECS.get(name)
        or models.REPLICATION_MODEL_SPECS[name]
    )


def _load_stimuli(folder: Path) -> list[dict[str, Any]]:
    manifest = folder / _MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(
            f"No stimulus manifest at {manifest}; run clipfam stimuli first"
        )
    records = _read_jsonl(manifest)
    if not records:
        raise ValueError(f"The stimulus manifest {manifest} is empty")
    return records


def _verify_stimuli(
    folder: Path, records: Sequence[Mapping[str, Any]]
) -> list[bytes]:
    """Checks every PNG against the manifest before any model runs.

    The image embedding cache is keyed by the manifest hashes, so a cache hit
    alone would not notice a changed or deleted PNG. The checked bytes are
    returned so every model decodes the same files without reading them
    again.
    """
    pngs = []
    for record in records:
        path = folder / record["file"]
        if not path.is_file():
            raise FileNotFoundError(
                f"{record['file']} is missing from {folder}; rerun clipfam "
                "stimuli"
            )
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(
                f"{record['file']} does not match its manifest hash; rerun "
                "clipfam stimuli"
            )
        pngs.append(data)
    if not {record["shape"] for record in records} & set(captions.SHAPE_NOUNS):
        raise ValueError(
            f"No stimulus shape in {folder} is a caption shape noun, so "
            "zero-shot counting has no class texts"
        )
    return pngs


def _number_images(
    records: Sequence[Mapping[str, Any]], x: _arrays.FloatArray
) -> number.Images:
    return number.Images(
        x=x,
        n=np.array([record["n"] for record in records]),
        shapes=np.array([record["shape"] for record in records]),
        cells=np.array(
            [
                f"sz{record['size_level']}-sp{record['spacing_level']}"
                for record in records
            ]
        ),
        log_size=np.log2([float(record["size"]) for record in records]),
        log_spacing=np.log2([float(record["spacing"]) for record in records]),
    )


def _number_image_embeddings(
    run: _Run, records: Sequence[Mapping[str, Any]], pngs: Sequence[bytes]
) -> _Cached:
    def images() -> Iterator[Image.Image]:
        for data in pngs:
            with Image.open(io.BytesIO(data)) as image:
                yield image.convert("RGB")

    def build() -> _Arrays:
        _LOG.info("Embedding %d stimuli", len(records))
        raw = embed.embed_images(run._handle, images(), run.image_batch)
        return {
            "raw": raw,
            "logit_scale": np.asarray(run._handle.logit_scale),
        }

    key = _key("number-images", [record["sha256"] for record in records])
    return run._cached(key, None, build)


@dataclasses.dataclass(frozen=True)
class _NumberResult:
    metrics: dict[str, object]
    inputs: dict[str, object]
    reader: number.ImageReader
    text: number.TextReader
    shared: number.SharedAxis
    transfer: number.Transfer


def _measure_number(
    run: _Run,
    folder: Path,
    records: Sequence[Mapping[str, Any]],
    pngs: Sequence[bytes],
) -> _NumberResult:
    seed = run.args.seed
    nulls = number.NULL_SAMPLES
    items = (
        *captions.count_captions(),
        *captions.readout_captions(),
        *captions.plural_captions(),
        *captions.label_captions(),
    )
    image_cache = _number_image_embeddings(run, records, pngs)
    text_cache = run._text_embeddings(tuple(item.text for item in items), "raw")
    raw_text = np.asarray(text_cache.arrays["raw"], dtype=np.float64)
    unit_text = _arrays.unit_rows(raw_text)
    kinds = np.array([item.kind for item in items])

    count_rows = np.flatnonzero(kinds == "count")
    count_items = [items[i] for i in count_rows]
    counts = number.Captions(
        x=unit_text[count_rows],
        n=np.array([item.n for item in count_items]),
        groups=np.array([f"{item.noun}|{item.format}" for item in count_items]),
        nouns=np.array([item.noun for item in count_items]),
    )
    images = _number_images(
        records,
        _arrays.unit_rows(
            np.asarray(image_cache.arrays["raw"], dtype=np.float64)
        ),
    )
    images_p = images.subset(images.n <= _PRIMARY_MAX_N)
    primary_counts = counts.n <= _PRIMARY_MAX_N
    counts_p = counts.subset(primary_counts)
    objects_p = counts.subset(
        primary_counts & np.isin(counts.nouns, captions.OBJECT_NOUNS)
    )

    control_names = ("token_count", "numeral_zipf", "norm")
    zipf = features.word_frequency(
        captions.numeral(n, item.format)
        for n, item in zip(counts.n.tolist(), count_items, strict=True)
    )
    covariates = np.column_stack(
        [
            np.asarray(text_cache.arrays["token_counts"])[count_rows],
            zipf["word_frequency"].to_numpy(dtype=np.float64),
            np.linalg.norm(raw_text[count_rows], axis=1),
        ]
    )
    reader = number.image_reader(
        images_p,
        n_directions=nulls,
        n_permutations=nulls,
        n_resamples=number.AXIS_RESAMPLES,
        seed=seed,
    )
    text = number.text_reader(
        counts_p,
        covariates[primary_counts],
        control_names,
        n_directions=nulls,
        n_permutations=nulls,
        seed=seed,
    )

    plural_items = np.flatnonzero(kinds == "plural")
    singular = np.array([items[i].format == "singular" for i in plural_items])
    plural = number.plural_direction(
        unit_text[plural_items[singular]], unit_text[plural_items[~singular]]
    )
    label_rows = np.flatnonzero(kinds == "label")
    labels = number.Captions(
        x=unit_text[label_rows],
        n=np.array([items[i].n for i in label_rows]),
        groups=np.array([items[i].format for i in label_rows]),
        nouns=np.array([items[i].template for i in label_rows]),
    )
    labels = labels.subset(labels.n <= _PRIMARY_MAX_N)
    shared = {}
    transfers = {}
    for method in ("difference_of_means", "ridge"):
        text_nulls = number.refit_nulls(
            objects_p,
            objects_p.groups,
            method,
            n_permutations=nulls,
            n_covariance=nulls,
            seed=seed,
        )
        shared[method] = number.shared_axis(
            objects_p,
            images_p,
            {
                "plural": plural,
                "label": number.count_direction(labels, method),
            },
            method=method,
            n_random=number.ISOTROPIC_PAIRS,
            n_permutations=nulls,
            n_covariance=nulls,
            seed=seed,
            text_nulls=text_nulls,
        )
        transfers[method] = number.transfer(
            objects_p,
            images_p,
            reader,
            plural,
            method=method,
            n_resamples=number.AXIS_RESAMPLES,
            seed=seed,
            text_nulls=text_nulls,
        )

    resamples = number.SCALE_RESAMPLES
    scales = {
        "image": {
            "primary": number.scale(
                images_p.x,
                images_p.n,
                images_p.shapes,
                n_resamples=resamples,
                seed=seed,
            ),
            "wide": number.scale(
                images.x,
                images.n,
                images.shapes,
                n_resamples=resamples,
                seed=seed,
            ),
        },
        "text": {
            "primary": number.scale(
                counts_p.x,
                counts_p.n,
                counts_p.nouns,
                n_resamples=resamples,
                seed=seed,
            ),
            "wide": number.scale(
                counts.x,
                counts.n,
                counts.nouns,
                n_resamples=resamples,
                seed=seed,
            ),
        },
    }

    logit_scale = float(image_cache.arrays["logit_scale"])
    zero_shot = number.pooled_zero_shot(
        images_p,
        counts,
        logit_scale,
        n_resamples=number.AXIS_RESAMPLES,
        seed=seed,
    )
    readout_rows = np.flatnonzero(kinds == "readout")
    readout = number.readout(
        objects_p.x,
        unit_text[readout_rows],
        np.array([items[i].label for i in readout_rows]),
        images_p,
        shared["difference_of_means"].text_direction,
        n_resamples=resamples,
        seed=seed,
    )

    dom = transfers["difference_of_means"]
    metrics: dict[str, object] = {
        "primary": {
            "rho_I": reader.rho,
            "rho_X": text.rho,
            "rho_T": dom.rho,
            "tau": dom.tau,
            "c": shared["difference_of_means"].cosine,
        },
        "image_reader": reader.to_dict(),
        "text_reader": text.to_dict(),
        "shared_axis": {name: item.to_dict() for name, item in shared.items()},
        "transfer": {name: item.to_dict() for name, item in transfers.items()},
        "scale": {
            tower: {span: item.to_dict() for span, item in fits.items()}
            for tower, fits in scales.items()
        },
        "zero_shot": zero_shot,
        "readout": {"direction": "difference_of_means", "arms": readout},
    }
    inputs: dict[str, object] = {
        "stimuli": folder,
        "manifest_sha256": _file_sha256(folder / _MANIFEST),
        "stimulus_seeds": sorted({int(record["seed"]) for record in records}),
        "images": len(records),
        "primary_images": len(images_p.n),
        "count_captions": len(counts.n),
        "primary_count_captions": len(counts_p.n),
        "object_captions": len(objects_p.n),
        "primary_max_n": _PRIMARY_MAX_N,
        "controls": control_names,
        "random_directions": nulls,
        "permutations": nulls,
        "covariance_refits": nulls,
        "isotropic_pairs": number.ISOTROPIC_PAIRS,
        "axis_resamples": number.AXIS_RESAMPLES,
        "scale_resamples": resamples,
        "logit_scale": logit_scale,
        "embedding_caches": {
            "images": image_cache.path,
            "texts": text_cache.path,
        },
    }
    return _NumberResult(
        metrics,
        inputs,
        reader,
        text,
        shared["difference_of_means"],
        dom,
    )


def _measure_models(
    args: argparse.Namespace,
    selected: tuple[str, ...],
    lookup: Callable[[str], models.ModelSpec],
) -> tuple[dict[str, _NumberResult], set[int]]:
    records = _load_stimuli(args.stimuli)
    pngs = _verify_stimuli(args.stimuli, records)
    results = {}
    for name in selected:
        spec = lookup(name)
        _LOG.info("Measuring the number axis on %s", name)
        result = _measure_number(_Run(args, spec), args.stimuli, records, pngs)
        _write(args, name, result.metrics, result.inputs, spec)
        results[name] = result
    return results, {int(record["seed"]) for record in records}


def _number(args: argparse.Namespace) -> number.NumberDecision | None:
    results, seeds = _measure_models(
        args, _selected(args.model, _NUMBER_MODELS), _number_spec
    )
    if not (
        set(_NUMBER_DECISION_MODELS) <= results.keys()
        and args.seed == _NUMBER_DECISION_SEED
        and seeds == {_NUMBER_DECISION_SEED}
    ):
        _LOG.info(
            "No decision: it needs %s at run and stimulus seed %d",
            " and ".join(_NUMBER_DECISION_MODELS),
            _NUMBER_DECISION_SEED,
        )
        return None
    primary, openai = (results[name] for name in _NUMBER_DECISION_MODELS)
    decision = number.decide_number(
        primary.reader,
        primary.text,
        primary.shared,
        primary.transfer,
        openai.shared,
        openai.transfer,
    )
    _write(
        args,
        "decision",
        decision.to_dict(),
        {
            "models": _NUMBER_DECISION_MODELS,
            "steps": [f"{name}.json" for name in _NUMBER_DECISION_MODELS],
            "primary_max_n": _PRIMARY_MAX_N,
            "method": "difference_of_means",
            "thresholds": {
                "kill_rho": number.KILL_RHO,
                "continue_rho": number.CONTINUE_RHO,
                "continue_tau": number.CONTINUE_TAU,
                "axis_min_fraction": number.AXIS_MIN_FRACTION,
            },
        },
        [_number_spec(name) for name in _NUMBER_DECISION_MODELS],
    )
    return decision


def _number_replication(
    args: argparse.Namespace,
) -> number.ReplicationDecision | None:
    results, seeds = _measure_models(
        args,
        _selected(args.model, _REPLICATION_MODELS),
        lambda name: models.REPLICATION_MODEL_SPECS[name],
    )
    if not (
        set(_REPLICATION_MODELS) <= results.keys()
        and args.seed == _NUMBER_DECISION_SEED
        and seeds == {_NUMBER_DECISION_SEED}
    ):
        _LOG.info(
            "No decision: it needs all %d replication models at run and "
            "stimulus seed %d",
            len(_REPLICATION_MODELS),
            _NUMBER_DECISION_SEED,
        )
        return None
    model_decisions = {
        name: number.decide_number_model(
            results[name].reader,
            results[name].text,
            results[name].shared,
            results[name].transfer,
        )
        for name in _REPLICATION_MODELS
    }
    decision = number.decide_number_replication(
        model_decisions, models.REPLICATION_FAMILIES
    )
    _write(
        args,
        "decision",
        decision.to_dict(),
        {
            "models": _REPLICATION_MODELS,
            "families": dict(models.REPLICATION_FAMILIES),
            "steps": [f"{name}.json" for name in _REPLICATION_MODELS],
            "primary_max_n": _PRIMARY_MAX_N,
            "method": "difference_of_means",
            "thresholds": {
                "kill_rho": number.KILL_RHO,
                "continue_rho": number.CONTINUE_RHO,
                "continue_tau": number.CONTINUE_TAU,
                "axis_min_fraction": number.AXIS_MIN_FRACTION,
                "min_passing_models": number.REPLICATION_MIN_PASSING_MODELS,
                "min_passing_families": number.REPLICATION_MIN_PASSING_FAMILIES,
            },
        },
        [models.REPLICATION_MODEL_SPECS[name] for name in _REPLICATION_MODELS],
    )
    return decision


def _countbench_image_embeddings(
    run: _Run,
    shards: Sequence[Path],
    shard_hashes: Sequence[str],
    n_images: int,
) -> _Cached:
    def images() -> Iterator[Image.Image]:
        for shard in shards:
            for row in countbench_data.iter_countbench_rows(shard):
                yield row.image

    def build() -> _Arrays:
        _LOG.info("Embedding %d CountBenchQA images", n_images)
        raw = embed.embed_images(run._handle, images(), run.image_batch)
        return {
            "raw": raw,
            "logit_scale": np.asarray(run._handle.logit_scale),
        }

    key = _key("countbench-images", list(shard_hashes))
    return run._cached(key, None, build)


def _synthetic_number_pack(
    run: _Run,
) -> tuple[
    _Cached,
    number.Captions,
    npt.NDArray[np.str_],
    number.Captions,
    _arrays.FloatArray,
]:
    """Loads cached synthetic number captions, formats, object set, plural."""
    items = (
        *captions.count_captions(),
        *captions.readout_captions(),
        *captions.plural_captions(),
        *captions.label_captions(),
    )
    text_cache = run._text_embeddings(tuple(item.text for item in items), "raw")
    raw_text = np.asarray(text_cache.arrays["raw"], dtype=np.float64)
    unit_text = _arrays.unit_rows(raw_text)
    kinds = np.array([item.kind for item in items])

    count_rows = np.flatnonzero(kinds == "count")
    count_items = [items[i] for i in count_rows]
    counts = number.Captions(
        x=unit_text[count_rows],
        n=np.array([item.n for item in count_items]),
        groups=np.array([f"{item.noun}|{item.format}" for item in count_items]),
        nouns=np.array([item.noun for item in count_items]),
    )
    formats = np.array([item.format for item in count_items], dtype=np.str_)
    primary_counts = counts.n <= _PRIMARY_MAX_N
    objects_p = counts.subset(
        primary_counts & np.isin(counts.nouns, captions.OBJECT_NOUNS)
    )
    plural_items = np.flatnonzero(kinds == "plural")
    singular = np.array([items[i].format == "singular" for i in plural_items])
    plural = number.plural_direction(
        unit_text[plural_items[singular]], unit_text[plural_items[~singular]]
    )
    return text_cache, counts, formats, objects_p, plural


def _countbench(
    args: argparse.Namespace,
) -> countbench_analysis.CountBenchDecision | None:
    shards = fetch.fetch_image_shards("countbench")
    shard_hashes = [_file_sha256(shard) for shard in shards]
    meta = [
        item
        for shard in shards
        for item in countbench_data.read_countbench_metadata(shard)
    ]
    if not meta:
        raise ValueError("CountBenchQA shard yielded zero rows")
    image_n = np.array([count for _, count in meta], dtype=np.int64)
    cand_grid = [
        countbench_data.candidate_captions(text, count) for text, count in meta
    ]
    unique_cands: list[str] = []
    cand_index: dict[str, int] = {}
    grid_indices = np.empty(
        (len(meta), len(countbench_data.COUNTBENCH_COUNTS)), dtype=np.int64
    )
    for row_idx, row_cands in enumerate(cand_grid):
        for col_idx, text in enumerate(row_cands):
            idx = cand_index.get(text)
            if idx is None:
                idx = len(unique_cands)
                cand_index[text] = idx
                unique_cands.append(text)
            grid_indices[row_idx, col_idx] = idx
    unique_tuple = tuple(unique_cands)

    selected = _selected(args.model, _ALL_NUMBER_MODELS)
    nulls = number.NULL_SAMPLES
    resamples = countbench_analysis.BOOTSTRAP_RESAMPLES
    seed = args.seed
    model_results: dict[
        str,
        tuple[
            countbench_analysis.RealTransfer,
            countbench_analysis.CountingEval,
        ],
    ] = {}
    for name in selected:
        spec = _any_number_spec(name)
        _LOG.info("Evaluating CountBenchQA on %s", name)
        run = _Run(args, spec)
        text_cache, _, _, objects_p, plural = _synthetic_number_pack(run)
        img_cache = _countbench_image_embeddings(
            run, shards, shard_hashes, len(meta)
        )
        cand_cache = run._text_embeddings(unique_tuple, "raw")

        image_x = _arrays.unit_rows(
            np.asarray(img_cache.arrays["raw"], dtype=np.float64)
        )
        cand_unit = _arrays.unit_rows(
            np.asarray(cand_cache.arrays["raw"], dtype=np.float64)
        )
        cand_x = cand_unit[grid_indices]
        logit_scale = float(img_cache.arrays["logit_scale"])

        transfers: dict[str, countbench_analysis.RealTransfer] = {}
        for method in ("difference_of_means", "ridge"):
            transfers[method] = countbench_analysis.real_image_transfer(
                objects_p,
                image_x,
                image_n,
                plural,
                method=method,
                n_directions=nulls,
                n_permutations=nulls,
                n_covariance=nulls,
                seed=seed,
            )
        w_txt = number.count_direction(objects_p, "difference_of_means")
        counting = countbench_analysis.axis_counting_eval(
            image_x,
            cand_x,
            image_n,
            w_txt,
            logit_scale,
            n_random=nulls,
            n_resamples=resamples,
            seed=seed,
        )
        _write(
            args,
            name,
            {
                "transfer": {
                    method: item.to_dict() for method, item in transfers.items()
                },
                "counting": counting.to_dict(),
            },
            {
                "shards": [path.name for path in shards],
                "shard_sha256": shard_hashes,
                "n_images": len(meta),
                "counts": list(countbench_data.COUNTBENCH_COUNTS),
                "object_captions": len(objects_p.n),
                "primary_alpha": countbench_analysis.PRIMARY_ALPHA,
                "alpha_grid": list(countbench_analysis.ALPHA_GRID),
                "null_samples": nulls,
                "bootstrap_resamples": resamples,
                "logit_scale": logit_scale,
                "embedding_caches": {
                    "images": img_cache.path,
                    "candidate_texts": cand_cache.path,
                    "synthetic_texts": text_cache.path,
                },
            },
            spec,
        )
        model_results[name] = (transfers["difference_of_means"], counting)

    if not (
        set(_ALL_NUMBER_MODELS) <= model_results.keys()
        and args.seed == _NUMBER_DECISION_SEED
    ):
        _LOG.info(
            "No decision: CountBenchQA needs all %d checkpoints at seed %d",
            len(_ALL_NUMBER_MODELS),
            _NUMBER_DECISION_SEED,
        )
        return None
    decision = countbench_analysis.decide_countbench(
        model_results, _ALL_NUMBER_FAMILIES
    )
    _write(
        args,
        "decision",
        decision.to_dict(),
        {
            "models": _ALL_NUMBER_MODELS,
            "families": dict(_ALL_NUMBER_FAMILIES),
            "steps": [f"{name}.json" for name in _ALL_NUMBER_MODELS],
            "method": "difference_of_means",
            "primary_alpha": countbench_analysis.PRIMARY_ALPHA,
            "thresholds": {
                "min_transfer_rho": countbench_analysis.MIN_TRANSFER_RHO,
                "min_passing_models": countbench_analysis.MIN_PASSING_MODELS,
                "min_passing_families": (
                    countbench_analysis.MIN_PASSING_FAMILIES
                ),
            },
        },
        [_any_number_spec(name) for name in _ALL_NUMBER_MODELS],
    )
    return decision


def _diagnostics(args: argparse.Namespace) -> None:
    records = _load_stimuli(args.stimuli)
    pngs = _verify_stimuli(args.stimuli, records)
    selected = _selected(args.model, _ALL_NUMBER_MODELS)
    seed = args.seed
    resamples = number.SCALE_RESAMPLES
    manifest_hash = _file_sha256(args.stimuli / _MANIFEST)
    for name in selected:
        spec = _any_number_spec(name)
        _LOG.info("Running mechanistic diagnostics on %s", name)
        run = _Run(args, spec)
        text_cache, counts, formats, objects_p, _ = _synthetic_number_pack(run)
        img_cache = _number_image_embeddings(run, records, pngs)
        images = _number_images(
            records,
            _arrays.unit_rows(
                np.asarray(img_cache.arrays["raw"], dtype=np.float64)
            ),
        )
        images_p = images.subset(images.n <= _PRIMARY_MAX_N)
        primary_mask = counts.n <= _PRIMARY_MAX_N
        counts_p = counts.subset(primary_mask)

        fmt_scale = diagnostics.format_scale_decomposition(
            counts,
            formats,
            primary_max_n=_PRIMARY_MAX_N,
            n_resamples=resamples,
            seed=seed,
        )
        geom = diagnostics.method_geometry(objects_p, images_p)
        reader_diag = diagnostics.text_reader_diagnostics(
            counts_p, formats[primary_mask], seed=seed
        )
        _write(
            args,
            name,
            {
                "format_scale": fmt_scale.to_dict(),
                "method_geometry": geom.to_dict(),
                "text_reader": reader_diag.to_dict(),
            },
            {
                "stimuli": args.stimuli,
                "manifest_sha256": manifest_hash,
                "primary_max_n": _PRIMARY_MAX_N,
                "scale_resamples": resamples,
                "embedding_caches": {
                    "images": img_cache.path,
                    "texts": text_cache.path,
                },
            },
            spec,
        )


def _stimulus_file(params: dotarrays.StimulusParams) -> str:
    return (
        f"n{params.n:03d}_sz{params.size_level}_sp{params.spacing_level}"
        f"_{params.shape}_r{params.replicate}.png"
    )


def _reusable(
    record: Mapping[str, Any], params: dotarrays.StimulusParams, path: Path
) -> bool:
    identity = dotarrays.manifest_identity(params)
    return (
        all(record.get(key) == value for key, value in identity.items())
        and path.is_file()
        and _file_sha256(path) == record.get("sha256")
    )


def _covariates(args: argparse.Namespace) -> None:
    benchmarks = phase3_pipeline.load_benchmarks()
    detector = covariates.OwlDetector(args.device)
    batch_size = args.batch_size or _DETECTOR_BATCH
    pin = phase3_registry.DETECTOR_FILES[0]
    for key in phase3_pipeline.COVARIATE_BENCHMARKS:
        benchmark = benchmarks[key]
        _LOG.info("Computing covariates of %s", key)
        metrics = phase3_pipeline.compute_covariates(
            benchmark, detector, batch_size=batch_size
        )
        path = report.write_step(
            args.results_dir,
            args.run,
            key,
            metrics,
            inputs={
                "device": args.device,
                "batch_size": batch_size,
                "detector": {"repo_id": pin.repo_id, "revision": pin.revision},
                "shards": [path.name for path in benchmark.paths],
            },
            model_spec=None,
            count_kind=None,
            seeds={},
        )
        _LOG.info("Wrote %s", path)


class _Phase3Encoder:
    """Serves one checkpoint to phase3_pipeline through the shared caches.

    Loading and embedding failures surface as
    `phase3_pipeline.CheckpointError`; errors of the data stay as they are.
    """

    def __init__(self, run: _Run, stimuli_root: Path) -> None:
        self._run = run
        self._root = stimuli_root

    def captions(
        self, texts: tuple[str, ...]
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        with phase3_pipeline.checkpoint_errors():
            cache = self._run._text_embeddings(texts, "raw")
        return cache.arrays["raw"], cache.arrays["token_counts"]

    def stimuli(self, seed: int) -> number.Images:
        folder = self._root / ("stimuli" if seed == 0 else f"stimuli-s{seed}")
        records = _load_stimuli(folder)
        found = sorted({record["seed"] for record in records})
        if found != [seed]:
            raise ValueError(
                f"{folder} holds stimuli of seed "
                f"{', '.join(map(str, found))}, expected {seed}"
            )
        pngs = _verify_stimuli(folder, records)
        with phase3_pipeline.checkpoint_errors():
            cache = _number_image_embeddings(self._run, records, pngs)
        return _number_images(
            records,
            _arrays.unit_rows(
                np.asarray(cache.arrays["raw"], dtype=np.float64)
            ),
        )

    def cached(
        self,
        prefix: str,
        parts: tuple[object, ...],
        build: Callable[[], _Arrays],
    ) -> _Arrays:
        return self._run._cached(_key(prefix, *parts), None, build).arrays

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        with phase3_pipeline.checkpoint_errors():
            return embed.embed_texts(
                self._run._handle, texts, "raw", self._run.text_batch
            )

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        with phase3_pipeline.checkpoint_errors():
            return embed.embed_images(
                self._run._handle,
                phase3_pipeline.checkpoint_inputs(images),
                self._run.image_batch,
            )

    def logit_scale(self) -> float:
        with phase3_pipeline.checkpoint_errors():
            return float(self._run._handle.logit_scale)


def _check_device(device: str) -> None:
    try:
        torch.empty(1, device=device)
    except Exception as error:
        raise ValueError(
            f"device {device} is not usable: {type(error).__name__}: {error}"
        ) from error


def _phase3(args: argparse.Namespace) -> None:
    if args.seed != 0 and args.run == phase3_pipeline.RUN:
        raise ValueError(
            f"--seed {args.seed} would overwrite the seed 0 results of "
            f"--run {phase3_pipeline.RUN}; pass another --run for seed "
            f"{args.seed}"
        )
    _check_device(args.device)
    names = (
        phase3_pipeline.PHASE3_MODELS if args.model == "all" else (args.model,)
    )
    found = phase3_pipeline.read_covariates(args.results_dir)
    benchmarks = phase3_pipeline.load_benchmarks()
    new = {
        **phase3_registry.PHASE3_MODEL_SPECS,
        **phase3_registry.PHASE3_CONTEXT_SPECS,
    }
    failed: list[str] = []
    for name in names:
        if name in new:
            spec = new[name]
            phase3_registry.fetch_model_files(spec)
        else:
            spec = _any_number_spec(name)
        _LOG.info("Measuring %s", name)
        try:
            metrics = phase3_pipeline.measure_model(
                _Phase3Encoder(_Run(args, spec), args.stimuli_root),
                benchmarks,
                found,
                seed=args.seed,
                settings=phase3_pipeline.Settings(),
            )
        except phase3_pipeline.CheckpointError as error:
            if phase3_pipeline.was_measured(
                args.results_dir, args.run, name, args.seed
            ):
                raise (error.__cause__ or error) from None
            _LOG.error("%s could not be loaded or embedded: %s", name, error)
            metrics = phase3_pipeline.load_failure(name, args.seed, error)
            failed.append(name)
        _write(
            args,
            name,
            metrics,
            {
                "batch_size": args.batch_size,
                "stimuli_root": args.stimuli_root,
                "covariates_run": phase3_pipeline.COVARIATES_RUN,
                "shards": {
                    key: [path.name for path in benchmark.paths]
                    for key, benchmark in benchmarks.items()
                },
            },
            spec,
        )
    decision = phase3_pipeline.update_decision(
        args.results_dir, args.run, found
    )
    if decision is not None:
        _LOG.info("Phase 3 decision: %s", decision.decision)
    if failed:
        report.write_summary(args.results_dir, args.run, None)
        noun = "checkpoint" if len(failed) == 1 else "checkpoints"
        raise ValueError(
            f"{len(failed)} {noun} could not be loaded or embedded: "
            f"{', '.join(failed)} (see their JSON; a rerun replaces it)"
        )


def _phase4_spec(name: str) -> models.ModelSpec:
    spec = phase3_registry.PHASE3_MODEL_SPECS.get(name)
    if spec is None:
        return _any_number_spec(name)
    phase3_registry.fetch_model_files(spec)
    return spec


def _phase4_reference(args: argparse.Namespace) -> None:
    _check_device(args.device)

    def embedder(
        name: str,
    ) -> Callable[[tuple[str, ...]], npt.NDArray[Any]]:
        run = _Run(args, _phase4_spec(name))
        return _Phase3Encoder(run, Path("data")).embed_texts

    out_dir = args.results_dir / phase4_run.REFERENCE_RUN
    try:
        references = phase4_run.export_references(
            results_dir=args.results_dir,
            cache_dir=_CACHE_DIR,
            out_dir=out_dir,
            embedder=embedder,
        )
    except phase3_pipeline.CheckpointError as error:
        raise ValueError(
            f"a checkpoint could not be loaded or embedded: {error}"
        ) from error
    routes = Counter(reference.route for reference in references.values())
    _LOG.info("Wrote the reference directions to %s: %s", out_dir, routes)


def _phase4_fetch(args: argparse.Namespace) -> None:
    fetch_dir = args.results_dir / phase4_run.FETCH_RUN
    prepared = phase4_run.prepare(phase4_run.load_pinned_tables(_PHASE4_TABLES))
    coverage = phase4_run.load_coverage(args.results_dir)
    if args.replay:
        phase4_run.replay_fetch(
            prepared, coverage=coverage, fetch_dir=fetch_dir
        )
        _LOG.info(
            "Gates G1 and G4 passed; wrote %s", fetch_dir / phase4_run.FRESHNESS
        )
        return
    inventory = phase4_benchmarks.build_inventory(phase4_run.phase3_images())
    obtain = phase4_run.obtainer(
        prepared,
        phase4_run.ImageStore(_PHASE4_DATA),
        read_coco=phase4_run.coco_reader(prepared),
        fetch_pixmo_many=phase4_registry.fetch_images,
    )
    selection = phase4_run.fetch(
        prepared,
        inventory=inventory,
        coverage=coverage,
        obtain=obtain,
        out_dir=fetch_dir,
    )
    _LOG.info("Wrote %s: %s", fetch_dir, selection.status)


def _phase4(args: argparse.Namespace) -> phase4_run.Summary | None:
    """Measures the checkpoints, then decides once all 18 have a record.

    The earlier decision and summary are removed before the first record is
    written, so a stopped run leaves neither next to changed records.

    Returns:
        The verdict block of `summary.md`, or None while a checkpoint has
        no record.
    """
    _check_device(args.device)
    fetch_dir = args.results_dir / phase4_run.FETCH_RUN
    manifests = phase4_pipeline.load_manifests(fetch_dir)
    phase4_run.check_freshness(fetch_dir, manifests)
    references = phase4_pipeline.load_references(
        args.results_dir / phase4_run.REFERENCE_RUN
    )
    store = phase4_run.ImageStore(_PHASE4_DATA)
    run_dir = args.results_dir / args.run
    names = (
        phase4_pipeline.CHECKPOINTS if args.model == "all" else (args.model,)
    )
    (run_dir / phase4_run.DECISION).unlink(missing_ok=True)
    (run_dir / "summary.md").unlink(missing_ok=True)
    for name in names:
        committed = phase4_pipeline.committed_scalars(
            json.loads(
                (
                    args.results_dir / phase3_pipeline.RUN / f"{name}.json"
                ).read_text(encoding="utf-8")
            )
        )
        spec = _phase4_spec(name)
        run = _Run(args, spec)
        _LOG.info("Measuring %s", name)
        try:
            metrics = phase4_run.run_checkpoint(
                _Phase3Encoder(run, Path("data")),
                checkpoint=name,
                references=references,
                manifests=manifests,
                committed=committed,
                read_image=store.read,
                cache_dir=_CACHE_DIR / name,
                checkpoint_pin=phase4_run.checkpoint_pin(spec),
                preprocess=phase4_run.preprocess_id(run.open_clip_version),
            )
        except phase3_pipeline.CheckpointError as error:
            raise ValueError(
                f"{name} could not be loaded or embedded: {error}"
            ) from error
        run_dir.mkdir(parents=True, exist_ok=True)
        staging = run_dir / f"{name}.json.tmp"
        staging.write_bytes(phase4_pipeline.metrics_json(metrics).encode())
        staging.replace(run_dir / f"{name}.json")
        _LOG.info("Wrote %s", run_dir / f"{name}.json")
    decided = phase4_run.update_decision(run_dir, manifests)
    if decided is None:
        return None
    _LOG.info("Wrote %s", run_dir / phase4_run.DECISION)
    return phase4_run.summary(decided, references)


def _write_stimuli(args: argparse.Namespace) -> None:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / _MANIFEST
    prior: dict[str, dict[str, Any]] = {}
    if manifest.is_file():
        prior = {record["file"]: record for record in _read_jsonl(manifest)}
    records = []
    written = 0
    for params in dotarrays.grid_params(args.seed):
        name = _stimulus_file(params)
        path = out / name
        record = prior.get(name)
        if record is None or not _reusable(record, params, path):
            image = dotarrays.render(params)
            encoded = dotarrays.png_bytes(image)
            path.write_bytes(encoded)
            record = {
                "file": name,
                **dotarrays.manifest_record(params, image, encoded),
            }
            written += 1
        records.append(record)
    staging = out / f"{_MANIFEST}.tmp"
    staging.write_text(
        "".join(json.dumps(item, allow_nan=False) + "\n" for item in records),
        encoding="utf-8",
    )
    staging.replace(manifest)
    _LOG.info("Wrote %d of %d stimuli to %s", written, len(records), out)


def _phase5(args: argparse.Namespace) -> int:
    """Runs a Phase 5 command, which takes its directories from its flags.

    The results root defaults to CLIPFAM_RESULTS_DIR, else `results`.

    Args:
        args: Parsed flags of `phase5-split`, `phase5` or `phase5-step-b`.

    Returns:
        The command's exit status, or 1 when it fails with an input,
        integrity or file error.
    """
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("clipfam").setLevel(logging.INFO)
    try:
        if args.command == "phase5-split":
            return phase5_data.run(args)
        if args.command == "phase5-step-b":
            return phase5_step_b_run.run(args)
        return phase5_run.run(args)
    except (OSError, ValueError, phase4_registry.IntegrityError) as error:
        print(f"clipfam {args.command}: {error}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Runs a command and returns its process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "fetch" and args.replay and not args.phase4:
        parser.error("--replay requires --phase4")
    if args.command == "fetch" and args.phase4:
        alone = ["fetch", "--phase4", *(["--replay"] if args.replay else [])]
        if vars(args) != vars(parser.parse_args(alone)):
            parser.error("--phase4 takes no other option")
    if args.command in ("phase5-split", "phase5", "phase5-step-b"):
        return _phase5(args)
    args.results_dir = _results_root()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    _LOG.setLevel(logging.INFO)
    try:
        decision: report.Verdict | None = None
        if args.command == "stimuli":
            _write_stimuli(args)
            return 0
        if args.command == "figures":
            results_root = args.results or args.results_dir
            written = figures.generate_figures(results_root, args.out)
            _LOG.info("Wrote %d figure files to %s", len(written), args.out)
            return 0
        if args.command == "phase4-reference":
            _phase4_reference(args)
            return 0
        if args.command == "fetch" and args.phase4:
            _phase4_fetch(args)
            return 0
        if args.command == "fetch":
            _fetch_inputs(args)
        elif args.command == "ladder":
            _ladder(args)
        elif args.command == "gates":
            decision = _gates(args)
        elif args.command == "number":
            decision = _number(args)
        elif args.command == "number-replication":
            decision = _number_replication(args)
        elif args.command == "countbench":
            decision = _countbench(args)
        elif args.command == "diagnostics":
            _diagnostics(args)
        elif args.command == "covariates":
            _covariates(args)
        elif args.command == "phase3":
            _phase3(args)
        elif args.command == "phase4":
            decision = _phase4(args)
        else:
            decision = _Run(args, models.MODEL_SPECS[args.model]).run()
        report.write_summary(args.results_dir, args.run, decision)
    except (OSError, ValueError, phase4_registry.IntegrityError) as error:
        print(f"clipfam {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
