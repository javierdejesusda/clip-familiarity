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

from clipfam import concepts
from clipfam import dotarrays
from clipfam import embed
from clipfam import features
from clipfam import fetch
from clipfam import letitwag
from clipfam import models
from clipfam import report
from clipfam.analysis import _arrays
from clipfam.analysis import controls
from clipfam.analysis import gates
from clipfam.analysis import known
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
_CACHE_VERSION = 2
"""Bump whenever embed or models.load_model changes embedding computation."""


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
            model_choices = list(models.MODEL_SPECS)
            if command == "fetch":
                model_choices.append("all")
            step.add_argument(
                "--model",
                choices=model_choices,
                default=_PRIMARY_MODEL,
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
    for dataset, enabled in (
        ("let-it-wag", args.let_it_wag),
        ("cifar100", args.cifar100),
    ):
        if args.all or enabled:
            _LOG.info("Fetching %s", dataset)
            result[dataset] = _files(fetch.fetch_image_shards(dataset))
    _write(
        args,
        "fetch",
        {
            "assets": result,
            "total_bytes": sum(
                file["bytes"] for files in result.values() for file in files
            ),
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


def _stimulus_file(params: dotarrays.StimulusParams) -> str:
    return (
        f"n{params.n:03d}_sz{params.size_level}_sp{params.spacing_level}"
        f"_{params.shape}_r{params.replicate}.png"
    )


def _reusable(
    record: Mapping[str, Any], params: dotarrays.StimulusParams, path: Path
) -> bool:
    identity = {**dataclasses.asdict(params), "color": list(params.color)}
    return (
        all(record.get(key) == value for key, value in identity.items())
        and path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest()
        == record.get("sha256")
    )


def _write_stimuli(args: argparse.Namespace) -> None:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / _MANIFEST
    prior: dict[str, dict[str, Any]] = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            prior[record["file"]] = record
    records = []
    written = 0
    for params in dotarrays.grid_params(args.seed):
        name = _stimulus_file(params)
        path = out / name
        record = prior.get(name)
        if record is None or not _reusable(record, params, path):
            image = dotarrays.render(params)
            path.write_bytes(dotarrays.png_bytes(image))
            record = {"file": name, **dotarrays.manifest_record(params, image)}
            written += 1
        records.append(record)
    staging = out / f"{_MANIFEST}.tmp"
    staging.write_text(
        "".join(json.dumps(item, allow_nan=False) + "\n" for item in records),
        encoding="utf-8",
    )
    staging.replace(manifest)
    _LOG.info("Wrote %d of %d stimuli to %s", written, len(records), out)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs a command and returns its process exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    args.results_dir = Path(os.environ.get("CLIPFAM_RESULTS_DIR", _RESULTS_DIR))
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    _LOG.setLevel(logging.INFO)
    try:
        decision: report.Verdict | None = None
        if args.command == "stimuli":
            _write_stimuli(args)
            return 0
        if args.command == "fetch":
            _fetch_inputs(args)
        elif args.command == "ladder":
            _ladder(args)
        elif args.command == "gates":
            decision = _gates(args)
        else:
            decision = _Run(args, models.MODEL_SPECS[args.model]).run()
        report.write_summary(args.results_dir, args.run, decision)
    except (OSError, ValueError) as error:
        print(f"clipfam {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
