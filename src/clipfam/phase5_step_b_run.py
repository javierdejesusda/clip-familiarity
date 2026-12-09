"""Runs Phase 5 step B: replay, smoke, B0, the LoRA arms, endpoints, CD, DM.

Protocol sections 1, 5 and 6 as six stages of `clipfam phase5-step-b`:
`replay` (the CC3M replay pool after the E and D closures, cut at 200,000,
and the COCO training images the counting sampler draws), `smoke` (the
5-minute run that measures r, optimizer steps per hour, per arm, and the
time of a D_a evaluation), `b0` (the frozen base: readout s, the Paiss
caption swap on T2 and the B0 probe H_lin), `train` (B4a and B4b over the
four-configuration grid with the futility rule), `eval` (family F, the
test endpoints, both guards for B0 and every arm in F, and the step-B
decision) and `cd-dm` (the CD and DM runs, only when an arm passes).

Every stage resumes: results already written from the same inputs are kept,
results written from other inputs are refused, the replay pool resumes per
shard and training per configuration. Every file is written atomically.
Each stage's measured wall hours are recorded in `budget.json`, and a stage
whose projected hours would take the spend past the cap is refused.
"""

import argparse
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import io
import itertools
import json
import logging
import os
import pathlib
import queue
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from typing import BinaryIO
from typing import Protocol
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch import nn

from clipfam import fetch
from clipfam import models
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_devsplit as devsplit
from clipfam import phase5_guards as guards
from clipfam import phase5_lora as lora
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as reg
from clipfam import phase5_replay as replay
from clipfam import phase5_run
from clipfam import phase5_s2
from clipfam import phase5_sampler as sampler
from clipfam import phase5_train as pt
from clipfam.analysis import _arrays
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_decision as p5_decision
from clipfam.analysis import phase5_metrics as pm
from clipfam.analysis import phase5_step_b_decision as decision

type FloatArray = npt.NDArray[np.float64]

_LOG = logging.getLogger(__name__)

STEP_B_RUN = "phase5-step-b"
"""Results directory of step B."""
WORK_DIR = "step-b"
"""Directory of the step-B caches and checkpoints under the cache root."""
STAGES = ("replay", "smoke", "b0", "train", "eval", "cd-dm")
CAP_HOURS = 22.0
"""Owner cap for step B in L4 hours: B4a 8, B4b 8, guards 2, CD 2, DM 2."""
COUNT_CELLS = sampler.BLOCKS * sampler.BLOCK_SIZE
"""Counting cells of a step: 4 blocks of 16 (protocol line 76)."""
REPLAY_PAIRS = 192
"""Replay pairs of a step; with the cells, an effective batch of 256."""
QUEUE_DEPTH = 2
"""Batches the background producer builds ahead of the trainer."""
DECODE_WORKERS = 4
"""Threads that read and decode images ahead of their consumer, in order."""
GUARD_AHEAD = 64
"""Decoded guard images held ahead of the encoder, one forward batch."""
IMAGENET_DOWNLOADS = 4
"""ImageNet-1k shards downloaded into the local cache at once."""
BUDGET_FILE = "budget.json"
REPLAY_FILE = "replay.json"
SMOKE_FILE = "smoke.json"
B0_FILE = "b0.json"
EMBEDDINGS_DIR = "embeddings"
CHECKPOINTS_DIR = "checkpoints"
LORA_DIR = "lora"
ARMS = lora.ARMS
"""The trained arms: B1 and B2 are dropped (S2 failed), B3 is not run."""
ARM_BUDGET_HOURS = 8.0
"""L4 hours of each LoRA arm (protocol line 97)."""
GUARDS_HOURS = 2.0
"""L4 hours of both guards for B0 and every arm in F (protocol line 97)."""
SMOKE_SECONDS = 300.0
"""The 5-minute smoke run of protocol line 85, shared equally by the arms."""
T3_ITEMS = decision.T3_SCORED_ITEMS
"""T3 items scored: 1,728, after the 17 pinned unavailable images."""
B0 = "B0"
D_A, D_B = devsplit.HALVES
T1_SET = phase5_run.T1_SET
T3_SET = phase5_run.T3_SET
FIT_SET = "fit"
CUDA_TEST = (
    "tests/test_phase5_train.py::test_gradient_caching_runs_under_bf16_on_cuda"
)
"""The slow bf16 CUDA trainer test, run on the runtime before training."""
REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[2]
"""The checkout the CUDA test command runs in (its path is relative)."""
CUDA_TEST_COMMAND = (
    "uv",
    "run",
    "python",
    "-m",
    "pytest",
    "-q",
    "-p",
    "no:cacheprovider",
    "-m",
    "slow",
    CUDA_TEST,
)
SMOKE_METHOD = (
    "Per arm, a fresh base gets the arm's LoRA adapters; after one untimed "
    "warm-up step, optimizer steps at the effective batch (gradient caching, "
    "the recipe's AdamW at the first grid configuration) run until the arm's "
    "equal share of the 300-second smoke run has elapsed, with the device "
    "synchronized after each step; r = steps x 3600 / seconds. The D_a "
    "images are then decoded and preprocessed once, untimed, and one D_a "
    "evaluation (readout s rho_wc) of those cached pixels is timed; the "
    "evaluation hours of a configuration are 10 times that time."
)
PROBE_DISCLOSURE = (
    "The B0 probe is fit on the S2 fitting set while the trained arms see "
    "every training cell; a probe fit on fewer cells is, if anything, "
    "weaker, which favors the arm in delta_p (protocol line 90)."
)
INPUTS_FILE = "inputs.json"
"""The run identity a checkpoint directory is bound to."""
FAMILY_FILE = "family.json"
"""Family F, written before any test is read."""
DECISION_FILE = "decision.json"
CD_DM_FILE = "cd-dm.json"
GUARDS_SUFFIX = "-guards.json"
ENDPOINTS_SUFFIX = "-endpoints.json"
REPLAY_DIR = "replay"
IMAGENET_DIR = "imagenet"
CD, DM = "CD", "DM"
CD_RUNS = (CD, DM)
REPLAY_HOURS = 1.0
"""Projected hours of the replay stage (a fixed estimate, not a GPU run)."""
SMOKE_HOURS = 0.25
"""Projected hours of the smoke stage: the 5-minute run, the CUDA test and
two base loads."""
DISCLOSURES = (
    PROBE_DISCLOSURE,
    "T3 is scored on its 1,728 items after the 17 pinned unavailable "
    "images; no image is substituted.",
    "An arm reaches family F when futility did not stop it and a "
    "configuration was chosen on D_a.",
)
CD_DISCLOSURES = (
    "Test-category objects can appear unlabeled in CD training images "
    "(protocol line 116).",
    "DM's lower N = 10 share of sampler draws can bias CD minus DM upward, "
    "toward understating what removing the test categories costs; CD minus "
    "DM is descriptive (protocol line 95).",
)
_COPY_BYTES = 16 << 20
_SUMMARY_DROPS = ("removals",)
"""Audit entries left out of the replay summary (kept in the audit)."""
_TOLERANCE = 1e-9
_CPU = torch.device("cpu")


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(phase4_run._read(path))
    return loaded


def _fingerprint(content: Any) -> str:
    return hashlib.sha256(phase4_run._canonical(content).encode()).hexdigest()


class BudgetExceededError(ValueError):
    """A stage would take the step-B spend past the cap."""


class Budget:
    """The measured wall hours of every stage run, against the cap.

    The record lists every stage run with its measured and projected hours
    and the cap it ran under, and sums the hours per stage.
    """

    def __init__(
        self,
        path: pathlib.Path,
        cap_hours: float = CAP_HOURS,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Opens the record at `path`; a missing file is an empty record.

        Args:
            path: `results/phase5-step-b/budget.json`.
            cap_hours: The cap of this run, in L4 hours.
            clock: Monotonic clock in seconds.
        """
        self.path = path
        self.cap_hours = cap_hours
        self._clock = clock
        self._runs: list[dict[str, Any]] = (
            list(_read_json(path)["runs"]) if path.is_file() else []
        )

    @property
    def spent(self) -> float:
        """Measured hours of every recorded stage run."""
        return float(sum(run["hours"] for run in self._runs))

    @property
    def remaining(self) -> float:
        """Hours left under the cap."""
        return self.cap_hours - self.spent

    def check(self, stage: str, projected: float) -> None:
        """Refuses a stage whose projected hours exceed the remaining cap.

        Args:
            stage: Stage name, for the message.
            projected: Its projected L4 hours.

        Raises:
            BudgetExceededError: The projection exceeds the remaining hours.
        """
        if projected > self.remaining + _TOLERANCE:
            raise BudgetExceededError(
                f"{stage} projects {projected:.2f} L4 h but only "
                f"{self.remaining:.2f} of the {self.cap_hours:g} h cap remain "
                f"({self.spent:.2f} h spent); raise --cap-hours only with "
                "the owner's go"
            )

    def record(self, stage: str, hours: float, *, projected: float) -> None:
        """Appends one stage run and writes the record atomically.

        Args:
            stage: Stage name.
            hours: Its measured wall hours.
            projected: Its projected hours.
        """
        self._runs.append(
            {
                "stage": stage,
                "hours": hours,
                "projected_hours": projected,
                "cap_hours": self.cap_hours,
            }
        )
        stages: dict[str, float] = {}
        for run in self._runs:
            stages[run["stage"]] = stages.get(run["stage"], 0.0) + run["hours"]
        _write_json(
            self.path,
            {
                "runs": self._runs,
                "stages": stages,
                "spent_hours": self.spent,
                "cap_hours": self.cap_hours,
            },
        )

    @contextlib.contextmanager
    def stage(self, name: str, projected: float) -> Iterator[None]:
        """Checks a stage against the cap, then records its wall hours.

        The hours are recorded even when the stage fails or is stopped.

        Args:
            name: Stage name.
            projected: Its projected L4 hours.

        Yields:
            Nothing; the stage runs in the block.

        Raises:
            BudgetExceededError: The projection exceeds the remaining hours.
        """
        self.check(name, projected)
        start = self._clock()
        try:
            yield
        finally:
            hours = (self._clock() - start) / 3600.0
            self.record(name, hours, projected=projected)


class PrefetchOpener:
    """Opens replay shards whole, reading the next one in the background.

    When a shard is opened, the shard after it in `shards` starts to be read
    in one background thread, so the stream of the next shard overlaps the
    closures of the current one. The bytes and their order are those of the
    plain opener, so the build is unchanged.
    """

    def __init__(
        self, open_shard: replay.ShardOpener, shards: Sequence[str]
    ) -> None:
        """Wraps an opener.

        Args:
            open_shard: Opens a shard by name.
            shards: The shard names in build order.
        """
        self._open = open_shard
        self._following = dict(itertools.pairwise(shards))
        self._pool = concurrent.futures.ThreadPoolExecutor(1)
        self._pending: dict[str, concurrent.futures.Future[bytes]] = {}

    def _read(self, name: str) -> bytes:
        with self._open(name) as stream:
            return stream.read()

    def __call__(self, name: str) -> BinaryIO:
        """Returns the shard's bytes and starts reading the next shard.

        Args:
            name: Shard name.

        Returns:
            An in-memory stream of the whole shard.
        """
        pending = self._pending.pop(name, None)
        data = self._read(name) if pending is None else pending.result()
        following = self._following.get(name)
        if following is not None and following not in self._pending:
            self._pending[following] = self._pool.submit(self._read, following)
        return io.BytesIO(data)

    def wait(self) -> None:
        """Waits for the background reads started so far."""
        concurrent.futures.wait(list(self._pending.values()))

    def close(self) -> None:
        """Drops unread shards and stops the background thread.

        A read of the next shard that has already started is not cancelled:
        at the cut, closing waits for that one extra shard (about 10 to 20
        seconds on the Hub) and discards it.
        """
        self._pending.clear()
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "PrefetchOpener":
        """Returns the opener."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Closes the opener."""
        self.close()


def run_replay(
    *,
    references: replay.References,
    replay_dir: pathlib.Path,
    out_dir: pathlib.Path,
    shards: Callable[[], Sequence[str]],
    open_shard: replay.ShardOpener,
    workers: int,
    save_training_images: Callable[[], int],
    size: int = replay.REPLAY_SIZE,
    pin: phase3_registry.RepoPin = replay.DEFAULT_PIN,
) -> dict[str, Any]:
    """Builds the replay pool and saves the training images (stage replay).

    The pool is `phase5_replay.build_replay` with the images hashed by a
    thread pool and the next shard read ahead; it resumes per shard. A
    finished pool is only checked against its audit inputs (source pin,
    references, cut), which `build_replay` does without the shard list, so
    the shards are not listed again. The COCO training images are saved in
    one background thread while the pool streams. The summary keeps every
    audit entry but the removal list.

    Args:
        references: The E and D reference hashes.
        replay_dir: Directory of the pool, under the cache root.
        out_dir: `results/phase5-step-b/`, for the summary.
        shards: Lists the shard names in ascending order.
        open_shard: Opens a shard by name.
        workers: Hashing threads.
        save_training_images: Saves the COCO images the counting sampler
            draws and returns how many it covers.
        size: The cut.
        pin: The pinned replay source.

    Returns:
        The summary written to `REPLAY_FILE`.

    Raises:
        IntegrityError: As `phase5_replay.build_replay`.
    """
    with concurrent.futures.ThreadPoolExecutor(1) as saver:
        saved = saver.submit(save_training_images)
        names = () if (replay_dir / replay.AUDIT_FILE).is_file() else shards()
        with (
            concurrent.futures.ThreadPoolExecutor(workers) as pool,
            PrefetchOpener(open_shard, names) as opener,
        ):
            audit = replay.build_replay(
                replay_dir,
                references,
                names,
                opener,
                size=size,
                pin=pin,
                pool=pool,
            )
        training_images = saved.result()
    summary = {k: v for k, v in audit.items() if k not in _SUMMARY_DROPS}
    summary["training_images"] = training_images
    _write_json(out_dir / REPLAY_FILE, summary)
    return summary


class ReplayPool:
    """The kept replay samples in key order, read shard by shard.

    Attributes:
        removed: Samples the caption filter removed.
        fingerprint: Identity of the kept keys and the filter.
    """

    _SHARDS_HELD = 2

    def __init__(
        self, replay_dir: pathlib.Path, exclude: Iterable[str] = ()
    ) -> None:
        """Indexes a complete pool, removing captions naming `exclude`.

        Args:
            replay_dir: Directory of a pool `build_replay` completed.
            exclude: Categories whose names or plurals a kept caption must
                not contain (`phase5_replay.caption_matcher`, line 94).

        Raises:
            IntegrityError: The pool has no audit record, or its store does
                not hold the audited samples.
            ValueError: The filter removes every sample.
        """
        audit_path = replay_dir / replay.AUDIT_FILE
        if not audit_path.is_file():
            raise p4.IntegrityError(f"No complete replay pool at {replay_dir}")
        audit = _read_json(audit_path)
        excluded = sorted(set(exclude))
        names = replay.caption_matcher(excluded)
        self._paths = [
            replay._store_path(replay_dir, shard)
            for shard in audit["shards_read"]
        ]
        index: list[tuple[int, int]] = []
        stored = 0
        for shard, path in enumerate(self._paths):
            captions = pq.read_table(path, columns=["caption"])
            texts = captions.column("caption").to_pylist()
            stored += len(texts)
            index.extend(
                (shard, row)
                for row, text in enumerate(texts)
                if not names(text)
            )
        if stored != audit["kept"]:
            raise p4.IntegrityError(
                f"{replay_dir} stores {stored} samples, its audit "
                f"{audit['kept']}"
            )
        if not index:
            raise ValueError("The caption filter removes every replay sample")
        self._index = index
        self.removed = stored - len(index)
        self.fingerprint = _fingerprint(
            {"kept": audit["kept_keys_sha256"], "exclude": excluded}
        )
        self._held: dict[int, list[replay.Sample]] = {}

    def __len__(self) -> int:
        """Returns the number of samples after the filter."""
        return len(self._index)

    def _shard(self, shard: int) -> list[replay.Sample]:
        if shard not in self._held:
            if len(self._held) == self._SHARDS_HELD:
                del self._held[next(iter(self._held))]
            self._held[shard] = list(replay._read_store(self._paths[shard]))
        return self._held[shard]

    def pairs(self, start: int, n: int) -> list[replay.Sample]:
        """Returns `n` samples from position `start`, wrapping at the end.

        Args:
            start: Position in the filtered key order; any nonnegative value.
            n: Number of samples.

        Returns:
            The samples at positions start, start + 1, ... modulo the size.
        """
        size = len(self._index)
        return [
            self._shard(shard)[row]
            for shard, row in (
                self._index[(start + i) % size] for i in range(n)
            )
        ]


@dataclasses.dataclass(frozen=True)
class BatchSource:
    """What a step-B batch is built from.

    Attributes:
        training: The training cells the counting sampler draws from.
        replay: The replay pool.
        read_coco: Bytes of a COCO image by id.
        preprocess: The base's image transform.
        tokenize: The base's tokenizer.
        replay_pairs: Replay pairs per step.
        seed: Seed of the counting sampler.
    """

    training: Mapping[tuple[str, int], Sequence[int]]
    replay: ReplayPool
    read_coco: Callable[[int], bytes]
    preprocess: Callable[[Image.Image], torch.Tensor]
    tokenize: Callable[[list[str]], torch.Tensor]
    replay_pairs: int = REPLAY_PAIRS
    seed: int = sampler.DEFAULT_SEED


class SourceMaker(Protocol):
    """Builds the batch source of a loaded handle."""

    def __call__(
        self, handle: models.ModelHandle, replay: ReplayPool | None = None
    ) -> BatchSource:
        """Returns the source; `replay` replaces the stage's full pool."""
        ...


def count_batches(
    training: Mapping[tuple[str, int], Sequence[int]],
    start: int,
    seed: int = sampler.DEFAULT_SEED,
) -> Iterator[sampler.CountBatch]:
    """Yields the counting cells of every step from `start` on.

    The sampler is seeded afresh and its first `start` draws are skipped,
    so the cells of a step depend on the step only.

    Args:
        training: The training cells.
        start: The first step to yield.
        seed: Seed of the counting sampler.

    Yields:
        The counting batch of step start, start + 1, ...
    """
    drawer = sampler.CountingSampler(training, seed=seed)
    for _ in range(start):
        drawer.draw()
    while True:
        yield drawer.draw()


def _decoded[K](read: Callable[[K], bytes], key: K) -> Image.Image:
    return p4.decode_rgb(read(key))


def _preprocessed[K](
    preprocess: Callable[[Image.Image], torch.Tensor],
    read: Callable[[K], bytes],
    key: K,
) -> torch.Tensor:
    return preprocess(_decoded(read, key))


def _same(data: bytes) -> bytes:
    return data


def preprocessed_images[K](
    preprocess: Callable[[Image.Image], torch.Tensor],
    read: Callable[[K], bytes],
    keys: Iterable[K],
) -> list[torch.Tensor]:
    """Reads, decodes and preprocesses images ahead in worker threads.

    The images run in DECODE_WORKERS threads (`phase5_data.read_ahead`)
    and come back in the order of `keys`, equal to a sequential loop's.

    Args:
        preprocess: The base's image transform.
        read: Bytes of an image by key; called from the worker threads.
        keys: The images, in order.

    Returns:
        One preprocessed image per key, in order.
    """
    return list(
        phase5_data.read_ahead(
            (
                functools.partial(_preprocessed, preprocess, read, key)
                for key in keys
            ),
            DECODE_WORKERS,
        )
    )


def train_batch(
    source: BatchSource, counts: sampler.CountBatch
) -> pt.TrainBatch:
    """Builds one step's batch: its counting cells and its replay pairs.

    The replay pairs of step k are the pool positions k x pairs onward, in
    key order, wrapping at the end of the pool. The images are decoded
    ahead in DECODE_WORKERS threads (`preprocessed_images`).

    Args:
        source: What batches are built from.
        counts: The step's counting cells.

    Returns:
        The trainer's batch on the CPU.
    """
    cells = counts.cells
    captions = len(cells[0].captions)
    pairs = source.replay.pairs(
        counts.step * source.replay_pairs, source.replay_pairs
    )
    return pt.TrainBatch(
        count_images=torch.stack(
            preprocessed_images(
                source.preprocess,
                source.read_coco,
                [c.image_id for c in cells],
            )
        ),
        count_tokens=source.tokenize(
            [t for c in cells for t in c.captions]
        ).reshape(len(cells), captions, -1),
        count_target=torch.tensor([c.target for c in cells]),
        readout_tokens=source.tokenize(
            [t for c in cells for t in c.readout]
        ).reshape(len(cells), captions, -1),
        counts=torch.tensor([c.count for c in cells]),
        blocks=torch.arange(len(cells)) // sampler.BLOCK_SIZE,
        replay_images=torch.stack(
            preprocessed_images(
                source.preprocess, _same, [s.image for s in pairs]
            )
        ),
        replay_tokens=source.tokenize([s.caption for s in pairs]),
    )


def _map_batch(
    batch: pt.TrainBatch, move: Callable[[torch.Tensor], torch.Tensor]
) -> pt.TrainBatch:
    return pt.TrainBatch(
        **{
            field.name: move(getattr(batch, field.name))
            for field in dataclasses.fields(batch)
        }
    )


def prefetched[T](
    make: Callable[[], Iterator[T]], depth: int = QUEUE_DEPTH
) -> Generator[T]:
    """Yields the items of `make()`, produced in one background thread.

    The producer runs at most `depth` items ahead; the order is that of
    `make()`. An exception in the producer is raised at the item it
    replaced. Closing the iterator stops the producer.

    Args:
        make: Returns the item iterator; it runs in the producer thread.
        depth: Bound of the queue between producer and consumer.

    Yields:
        The items in order.
    """
    items: queue.Queue[tuple[str, Any]] = queue.Queue(depth)
    stop = threading.Event()

    def put(entry: tuple[str, Any]) -> bool:
        while not stop.is_set():
            try:
                items.put(entry, timeout=0.05)
            except queue.Full:
                continue
            return True
        return False

    def produce() -> None:
        try:
            for item in make():
                if not put(("item", item)):
                    return
        except BaseException as error:
            put(("error", error))
            return
        put(("end", None))

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while True:
            kind, value = items.get()
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        stop.set()
        thread.join()


def batch_stream(
    source: BatchSource,
    start: int,
    *,
    device: torch.device = _CPU,
    threaded: bool = True,
) -> Generator[pt.TrainBatch]:
    """Yields the batches of every step from `start` on (`batch_stream`).

    The batches depend only on their step. They are built in one background
    thread (QUEUE_DEPTH ahead) into pinned memory when the device is CUDA,
    then copied with non-blocking transfers; the serial build gives the same
    batches.

    Args:
        source: What batches are built from.
        start: The first step.
        device: Training device.
        threaded: Whether to build in the background thread.

    Yields:
        The batch of step start, start + 1, ... on `device`.
    """
    pin = device.type == "cuda"

    def build() -> Generator[pt.TrainBatch]:
        for counts in count_batches(source.training, start, source.seed):
            batch = train_batch(source, counts)
            yield _map_batch(batch, torch.Tensor.pin_memory) if pin else batch

    with contextlib.closing(
        prefetched(build) if threaded else build()
    ) as batches:
        for batch in batches:
            if device.type == "cpu":
                yield batch
            else:
                yield _map_batch(
                    batch, lambda t: t.to(device, non_blocking=True)
                )


type BaseLoader = Callable[[], phase5_run.LoadedEncoder]
"""Loads a fresh copy of the frozen base on its device."""


@dataclasses.dataclass(frozen=True)
class StepBData:
    """Everything the step-B stages read besides the encoder and replay.

    Attributes:
        base: The base chosen in step A.
        dev: The dev set D with its halves.
        fitting: The S2 fitting set, the B0 probe's training cells.
        training: Returns the training cells (rebuilt once, on demand).
        t1: The `coco-fresh` manifest, ranking items only.
        t3: The `pixmo-points` manifest, ranking items only, without the 17
            pinned unavailable images.
        read_phase4: Bytes of a Phase 4 image by set name and identifier.
        read_coco: Bytes of a COCO image by id.
        countbench: Returns the T2 rows (read once, on demand).
        step_a: The step-A `decision.json` record.
        step_a_record: The step-A record of an encoder by name.
    """

    base: reg.Phase5Encoder
    dev: devsplit.DevSplit
    fitting: tuple[devsplit.CellItem, ...]
    training: Callable[[], Mapping[tuple[str, int], Sequence[int]]]
    t1: pipe.Manifest
    t3: pipe.Manifest
    read_phase4: Callable[[str, str], bytes]
    read_coco: Callable[[int], bytes]
    countbench: Callable[[], phase5_run.CountBenchData]
    step_a: Mapping[str, Any]
    step_a_record: Callable[[str], Mapping[str, Any]]


def _kept(
    path: pathlib.Path, inputs: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Returns a result written from the same inputs, None when absent.

    Raises:
        IntegrityError: The result was written from other inputs.
    """
    if not path.is_file():
        return None
    record = _read_json(path)
    if record.get("inputs") != json.loads(json.dumps(inputs)):
        raise p4.IntegrityError(
            f"{path} was written from other inputs; remove it to run the "
            "stage again"
        )
    _LOG.info("Keeping %s", path)
    return record


def _kept_or_write(
    path: pathlib.Path,
    inputs: Mapping[str, Any],
    compute: Callable[[], Mapping[str, Any]],
) -> dict[str, Any]:
    """Returns the record written from `inputs`, computing it when absent.

    A record at `path` written from the same inputs is kept; otherwise
    `compute` runs and its record, with `inputs`, is written atomically.

    Args:
        path: The record file.
        inputs: The identity of the record's inputs.
        compute: Returns the record without its inputs.

    Returns:
        The record as read back from `path`.

    Raises:
        IntegrityError: The record at `path` was written from other inputs.
    """
    kept = _kept(path, inputs)
    if kept is not None:
        return kept
    _write_json(path, {**compute(), "inputs": dict(inputs)})
    return _read_json(path)


@contextlib.contextmanager
def encoder_scope[T](load: Callable[[], T]) -> Iterator[Callable[[], T]]:
    """Lends an encoder loaded on demand and frees its memory afterwards.

    The yielded getter loads the encoder on its first call and returns the
    same one after. On exit the scope drops it, collects garbage and, when
    CUDA is available, empties the CUDA cache, so the next load starts from
    free device memory. Callers pass the encoder straight to the code that
    uses it, so no other reference outlives the scope.

    Args:
        load: Loads the encoder.

    Yields:
        The getter; the encoder is not loaded until it is called.
    """
    held: list[T] = []

    def get() -> T:
        if not held:
            held.append(load())
        return held[0]

    try:
        yield get
    finally:
        held.clear()
        phase5_run._free_memory()


@dataclasses.dataclass(frozen=True)
class ScoringSet:
    """The items of one named set, with their images and readout captions.

    Attributes:
        name: "D_a", "D_b", "fit", "T1" or "T3".
        category: Category of each item.
        count: True count N of each item.
        image: Image identifier of each item.
        image_ids: The distinct images, ascending, in embedding order.
        image_sha256: Byte SHA-256 of each image of `image_ids`.
        read: Verified bytes of an image by identifier.
        plurals: The plural table of the readout captions.
        quotas: The set's quota map (empty for the fitting set).
        controls: The `partial_wc` control columns of each item, or None.
    """

    name: str
    category: tuple[str, ...]
    count: tuple[int, ...]
    image: tuple[Any, ...]
    image_ids: tuple[Any, ...]
    image_sha256: tuple[str, ...]
    read: Callable[[Any], bytes]
    plurals: Mapping[str, str]
    quotas: Mapping[str, int]
    controls: tuple[tuple[float, ...], ...] | None = None

    def images(self) -> Generator[Image.Image]:
        """Yields the decoded images in `image_ids` order.

        The images are read and decoded ahead in DECODE_WORKERS threads;
        closing the generator stops them.
        """
        yield from phase5_data.read_ahead(
            (functools.partial(_decoded, self.read, i) for i in self.image_ids),
            DECODE_WORKERS,
        )

    def cells(self) -> phase5_s2.CellTable:
        """Returns the items as the probe's cell table."""
        return phase5_s2.CellTable(
            category=np.array(self.category, dtype=np.str_),
            count=np.array(self.count, dtype=np.int64),
            image_id=np.asarray(self.image),
        )


def _items(scoring: ScoringSet, scores: npt.ArrayLike) -> ps.Items:
    """Returns a set's items with their scores, from its cell table."""
    cells = scoring.cells()
    return ps.Items(
        score=np.asarray(scores, dtype=np.float64),
        count=cells.count,
        category=cells.category,
        image=cells.image_id,
        controls=None
        if scoring.controls is None
        else np.asarray(scoring.controls),
    )


class _CellLike(Protocol):
    @property
    def category(self) -> str: ...

    @property
    def count(self) -> int: ...

    @property
    def image_id(self) -> int: ...


def _coco_set(
    name: str,
    rows: Sequence[_CellLike],
    read_coco: Callable[[int], bytes],
    quotas: Mapping[str, int],
) -> ScoringSet:
    ids = tuple(sorted({row.image_id for row in rows}))
    return ScoringSet(
        name=name,
        category=tuple(row.category for row in rows),
        count=tuple(row.count for row in rows),
        image=tuple(row.image_id for row in rows),
        image_ids=ids,
        image_sha256=tuple(
            hashlib.sha256(read_coco(i)).hexdigest() for i in ids
        ),
        read=read_coco,
        plurals=reg.PLURALS,
        quotas=quotas,
    )


def dev_set(
    dev: devsplit.DevSplit, half: str, read_coco: Callable[[int], bytes]
) -> ScoringSet:
    """Returns one half of D with its quota map (protocol line 26).

    Args:
        dev: The dev set D.
        half: "D_a" or "D_b".
        read_coco: Bytes of a COCO image by id.
    """
    return _coco_set(
        half, dev.half(half), read_coco, pm.quota_map(half, dev.quotas)
    )


def fit_set(
    fitting: Sequence[devsplit.CellItem], read_coco: Callable[[int], bytes]
) -> ScoringSet:
    """Returns the S2 fitting set, the B0 probe's training cells.

    Args:
        fitting: The fitting cells.
        read_coco: Bytes of a COCO image by id.
    """
    return _coco_set(FIT_SET, fitting, read_coco, {})


def manifest_set(
    name: str,
    manifest: pipe.Manifest,
    read_phase4: Callable[[str, str], bytes],
    *,
    controls: bool = False,
) -> ScoringSet:
    """Returns T1 or T3 from its manifest, every image checked on read.

    Args:
        name: "T1" or "T3"; T3 reads the T3 plural table.
        manifest: The manifest, ranking items only.
        read_phase4: Bytes of a Phase 4 image by set name and identifier.
        controls: Whether to attach the `partial_wc` control columns.

    Returns:
        The set; reading an image whose bytes differ from its manifest
        entry raises IntegrityError (gate G2).
    """
    ids, hashes, sizes = pipe.manifest_images(manifest)
    records = dict(
        zip(ids.tolist(), zip(hashes, sizes, strict=True), strict=True)
    )

    def read(image_id: Any) -> bytes:
        sha256, size = records[image_id]
        return pipe._verified(
            manifest,
            functools.partial(read_phase4, manifest.set_name),
            image_id,
            sha256,
            size,
        )

    items = manifest.items
    columns = pipe._CONTROLS[manifest.set_name]
    return ScoringSet(
        name=name,
        category=tuple(str(item["category"]) for item in items),
        count=tuple(int(item["count"]) for item in items),
        image=tuple(item["image_id"] for item in items),
        image_ids=tuple(ids.tolist()),
        image_sha256=hashes,
        read=read,
        plurals=reg.T3_PLURALS if name == T3_SET else reg.PLURALS,
        quotas=pm.quota_map(name, manifest.quotas),
        controls=tuple(
            tuple(float(item[column]) for column in columns) for item in items
        )
        if controls
        else None,
    )


def embed_set(
    towers: pipe.Encoder,
    scoring: ScoringSet,
    *,
    cache: pathlib.Path,
    checkpoint_pin: str,
    preprocess: str,
) -> FloatArray:
    """Embeds the images of a set through a validated cache.

    Args:
        towers: The encoder.
        scoring: The set.
        cache: Cache file; its key binds the set name, the image bytes, the
            checkpoint pin and the preprocessing (`embedding_key`).
        checkpoint_pin: The model identity bound into the cache key.
        preprocess: The preprocessing identity bound into the cache key.

    Returns:
        Unit embeddings in `image_ids` order.

    Raises:
        IntegrityError: The cache was built for other inputs, or the
            embeddings are not one finite row per image.
    """
    with contextlib.ExitStack() as opened:
        return phase5_run.cached_images(
            towers,
            lambda: opened.enter_context(contextlib.closing(scoring.images())),
            count=len(scoring.image_ids),
            path=cache,
            key=phase5_run.embedding_key(
                scoring.name, scoring.image_sha256, checkpoint_pin, preprocess
            ),
        )


@dataclasses.dataclass(frozen=True)
class Readout:
    """Readout s of one set.

    Attributes:
        items: The items with their readout s scores (and controls).
        similarity: Cosine of each item to its category's 9 readout
            captions, N = 2..10, for the count-aware retrieval MRR.
    """

    items: ps.Items
    similarity: FloatArray


def readout(
    towers: pipe.Encoder, scoring: ScoringSet, image_x: FloatArray
) -> Readout:
    """Scores readout s, expected log2 N over the 9 readout captions.

    Args:
        towers: The encoder, for the captions and the logit scale.
        scoring: The set.
        image_x: Unit image embeddings in `image_ids` order.

    Returns:
        The items and their caption cosines.
    """
    row = {image: i for i, image in enumerate(scoring.image_ids)}
    x = image_x[[row[image] for image in scoring.image]]
    names = sorted(set(scoring.category))
    text = phase5_run._unit_texts(
        towers,
        [c for n in names for c in pm.readout_captions(scoring.plurals[n])],
    ).reshape(len(names), len(ps.RANKING_COUNTS), -1)
    by_name = dict(zip(names, text, strict=True))
    caption_x = np.stack([by_name[c] for c in scoring.category])
    return Readout(
        items=_items(scoring, pm.readout_s(x, caption_x, towers.logit_scale())),
        similarity=np.einsum("id,icd->ic", x, caption_x),
    )


def _handle(loaded: phase5_run.LoadedEncoder) -> models.ModelHandle:
    if loaded.handle is None:
        raise ValueError("Step B needs the loaded model, not a stub")
    return loaded.handle


def d_a_evaluator(
    handle: models.ModelHandle, d_a: ScoringSet, batch_size: int
) -> pt.DaCallback:
    """Returns the trainer's D_a callback: `rho_wc` of readout s on D_a.

    The D_a images are read, decoded and preprocessed once, here, and kept
    on the CPU; every evaluation embeds those same pixels in the same
    batches, so its score equals that of an evaluation from the image
    files, and timing an evaluation never includes the decoding.

    Args:
        handle: The base's handle, for its transforms and device.
        d_a: The D_a set.
        batch_size: Images per forward pass.

    Returns:
        Scores the model it is given; reads only D_a.
    """
    images = cast(
        list[Image.Image],
        preprocessed_images(handle.preprocess, d_a.read, d_a.image_ids),
    )

    def evaluate(model: nn.Module) -> float | None:
        towers = phase5_run.HandleEncoder(
            dataclasses.replace(
                handle,
                model=cast(models.ClipTower, model),
                preprocess=_already_preprocessed,
            ),
            batch_size,
            phase5_run.TEXT_BATCH,
        )
        raw = np.asarray(towers.embed_images(images), np.float64)
        pipe._check_raw(d_a.name, raw, len(d_a.image_ids))
        result = readout(towers, d_a, _arrays.unit_rows(raw))
        return ps.rho_wc(result.items, d_a.quotas)

    return evaluate


def _already_preprocessed(image: Image.Image) -> torch.Tensor:
    """The identity transform of images the evaluator preprocessed."""
    return cast(torch.Tensor, image)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def settings_record(settings: pt.TrainSettings) -> dict[str, Any]:
    """Returns the trainer settings with JSON types only.

    Args:
        settings: The trainer settings.
    """
    return {
        "form": settings.form,
        "micro_blocks": settings.micro_blocks,
        "micro_replay": settings.micro_replay,
        "device": settings.device.type,
        "grad_checkpointing": settings.grad_checkpointing,
    }


class LockedTokenizer:
    """A tokenizer whose calls are serialized by one lock.

    The batch producer thread and the D_a evaluator share the base's
    tokenizer during training; a fast tokenizer can fail when two threads
    use it at once, so both go through this wrapper. The tokens are those
    of the wrapped tokenizer.
    """

    def __init__(self, tokenizer: models.ClipTokenizer) -> None:
        """Wraps a tokenizer.

        Args:
            tokenizer: The base's tokenizer.
        """
        self._tokenizer = tokenizer
        self._lock = threading.Lock()

    def __call__(self, texts: list[str]) -> torch.Tensor:
        """Makes a padded batch of tokens under the lock."""
        with self._lock:
            return self._tokenizer(texts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encodes a string under the lock."""
        with self._lock:
            return self._tokenizer.encode(text, add_special_tokens)


type Adapted = tuple[phase5_run.LoadedEncoder, nn.Module, lora.AdapterCounts]
"""A fresh base with an arm's adapters (`_adapted`)."""


def _adapted(load: BaseLoader, arm: str, device: torch.device) -> Adapted:
    """Loads a fresh base with an arm's adapters for training.

    The returned encoder's handle shares one `LockedTokenizer` between the
    batch producer and the D_a evaluator.
    """
    loaded = load()
    handle = _handle(loaded)
    model = cast(nn.Module, handle.model)
    counts = lora.apply_lora(model, arm)
    model.to(device)
    locked = dataclasses.replace(
        handle, tokenizer=LockedTokenizer(handle.tokenizer)
    )
    return dataclasses.replace(loaded, handle=locked), model, counts


def _measure_arm(
    adapted: Adapted,
    *,
    make_source: SourceMaker,
    d_a: ScoringSet,
    settings: pt.TrainSettings,
    batch_size: int,
    seconds: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    loaded, model, counts = adapted
    handle = _handle(loaded)
    learning_rate, lambda_ord = pt.GRID[0]
    optimizer = pt.make_optimizer(
        lora.trainable_parameters(model), learning_rate
    )
    cast(Any, model).set_grad_checkpointing(settings.grad_checkpointing)
    model.train()
    source = make_source(handle)
    done, start, elapsed = -1, 0.0, 0.0
    with contextlib.closing(
        batch_stream(source, 0, device=settings.device)
    ) as batches:
        while elapsed < seconds:
            optimizer.zero_grad(set_to_none=True)
            pt.gradient_cache_backward(
                model, next(batches), settings, lambda_ord
            )
            optimizer.step()
            _synchronize(settings.device)
            if done < 0:
                done, start = 0, clock()
                continue
            done += 1
            elapsed = clock() - start
    model.eval()
    evaluate = d_a_evaluator(handle, d_a, batch_size)
    start = clock()
    with torch.no_grad():
        evaluate(model)
    d_a_seconds = clock() - start
    rate = pt.steps_per_hour(done, elapsed)
    evaluation_hours = pt.EVALUATIONS * d_a_seconds / 3600.0
    return {
        "adapters": dataclasses.asdict(counts),
        "steps": done,
        "seconds": elapsed,
        "steps_per_hour": rate,
        "d_a_seconds": d_a_seconds,
        "evaluation_hours": evaluation_hours,
        "arm_budget_hours": ARM_BUDGET_HOURS,
        "steps_per_configuration": pt.steps_per_configuration(
            ARM_BUDGET_HOURS, evaluation_hours, rate
        ),
    }


def run_cuda_test(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Runs the slow bf16 CUDA trainer test on this runtime.

    The command runs in REPOSITORY_ROOT, so the stage works from any
    directory.

    Args:
        runner: Runs a command (`subprocess.run`).

    Returns:
        The command, its exit code, the tail of its output and whether it
        reported exactly one passed test (a skip does not pass).
    """
    result = runner(
        list(CUDA_TEST_COMMAND),
        capture_output=True,
        text=True,
        check=False,
        cwd=REPOSITORY_ROOT,
    )
    output = result.stdout or ""
    passed = (
        result.returncode == 0
        and re.search(r"\b1 passed\b", output) is not None
        and "skipped" not in output
    )
    return {
        "ran": True,
        "command": " ".join(CUDA_TEST_COMMAND),
        "returncode": result.returncode,
        "passed": passed,
        "output": output[-2000:],
    }


def run_smoke(
    *,
    load: BaseLoader,
    make_source: SourceMaker,
    d_a: ScoringSet,
    settings: pt.TrainSettings,
    batch_size: int,
    out_dir: pathlib.Path,
    inputs: Mapping[str, Any],
    seconds: float = SMOKE_SECONDS,
    clock: Callable[[], float] = time.perf_counter,
    cuda_test: Callable[[], dict[str, Any]] = run_cuda_test,
) -> dict[str, Any]:
    """Measures r and the D_a evaluation time of each arm (stage smoke).

    On a CUDA device the slow bf16 trainer test runs first and must pass.

    Args:
        load: Loads a fresh base.
        make_source: Builds the batch source for a loaded handle.
        d_a: The D_a set.
        settings: The trainer settings of the arms.
        batch_size: Images per evaluation forward pass.
        out_dir: `results/phase5-step-b/`.
        inputs: The identity of the inputs, recorded and checked on reuse.
        seconds: Length of the smoke run, shared equally by the arms.
        clock: Monotonic clock in seconds.
        cuda_test: Runs the bf16 CUDA trainer test.

    Returns:
        The smoke record, with each arm's r and steps per configuration.

    Raises:
        IntegrityError: An existing record was written from other inputs.
        ValueError: The bf16 CUDA trainer test did not pass.
    """

    def measure() -> dict[str, Any]:
        if settings.device.type == "cuda":
            test = cuda_test()
            if not test["passed"]:
                raise ValueError(
                    "The bf16 CUDA trainer test did not pass; run "
                    f"{test['command']} and fix it before training"
                )
        else:
            test = {
                "ran": False,
                "command": " ".join(CUDA_TEST_COMMAND),
                "passed": None,
                "reason": "the test needs CUDA; it runs in the smoke stage "
                "on the training runtime",
            }
        share = seconds / len(ARMS)
        arms = {}
        for arm in ARMS:
            with encoder_scope(
                functools.partial(_adapted, load, arm, settings.device)
            ) as adapted:
                arms[arm] = _measure_arm(
                    adapted(),
                    make_source=make_source,
                    d_a=d_a,
                    settings=settings,
                    batch_size=batch_size,
                    seconds=share,
                    clock=clock,
                )
        return {
            "method": SMOKE_METHOD,
            "seconds": seconds,
            "seconds_per_arm": share,
            "settings": settings_record(settings),
            "arms": arms,
            "images_per_second": min(
                len(d_a.image_ids) / arm["d_a_seconds"] for arm in arms.values()
            ),
            "cuda_test": test,
        }

    return _kept_or_write(out_dir / SMOKE_FILE, inputs, measure)


def _features(scoring: ScoringSet, x: FloatArray) -> phase5_s2.CellSet:
    """Wraps final embeddings as probe features (H_lin reads only those)."""
    n = len(scoring.image_ids)
    features = phase5_s2.Features(
        tokens=np.zeros((n, phase5_s2.BLOCKS, 1, 1), dtype=np.float16),
        block_means=np.zeros((n, phase5_s2.BLOCKS, 1)),
        final=x,
        image_ids=np.asarray(scoring.image_ids),
    )
    return phase5_s2.CellSet(features, scoring.cells())


def _readout_record(
    result: Readout, quotas: Mapping[str, int]
) -> dict[str, Any]:
    rho = pm.rho_wc_report(result.items, quotas)
    return {
        "rho_wc": rho.weighted,
        "unweighted": rho.unweighted,
        "scores": result.items.score.tolist(),
    }


def t2_endpoint(
    loaded: phase5_run.LoadedEncoder,
    data: StepBData,
    cache: pathlib.Path,
) -> dict[str, Any]:
    """Scores the Paiss caption swap on T2 with per-item correctness.

    Args:
        loaded: The encoder, base or adapted.
        data: The step-B inputs.
        cache: Image embedding cache of the T2 rows.

    Returns:
        `phase5_run.t2_record` with `correct_items`, one flag per item.
    """
    rows = data.countbench()
    record = phase5_run.t2_record(data.base, loaded, rows, cache)
    record["correct_items"] = [
        int(p) == int(c)
        for p, c in zip(record["predictions"], rows.counts, strict=True)
    ]
    return record


def _secondary(
    t1: Readout, t3: Readout, sets: Mapping[str, ScoringSet]
) -> decision.Secondary:
    return decision.secondary_metrics(
        t1.items,
        t3.items,
        sets[T1_SET].quotas,
        sets[T3_SET].quotas,
        t1.similarity,
    )


def scoring_sets(data: StepBData) -> dict[str, ScoringSet]:
    """Returns D_a, D_b, T1 (with controls) and T3.

    Args:
        data: The step-B inputs.
    """
    return {
        D_A: dev_set(data.dev, D_A, data.read_coco),
        D_B: dev_set(data.dev, D_B, data.read_coco),
        T1_SET: manifest_set(T1_SET, data.t1, data.read_phase4, controls=True),
        T3_SET: manifest_set(T3_SET, data.t3, data.read_phase4),
    }


def run_b0(
    *,
    load: BaseLoader,
    data: StepBData,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Scores the frozen base B0 (stage b0, protocol line 90).

    Readout s on D_a, D_b, T1 and T3; the Paiss caption swap on T2; the B0
    probe, H_lin of section 4 (`phase5_s2.fit_ridge("lin")` on the final
    embeddings of the fitting set, alpha chosen by D_a `rho_wc`), scored on
    the same sets; and the D_a comparator of the futility rule.

    The base is loaded only when the record is missing.

    Args:
        load: Loads the frozen base.
        data: The step-B inputs.
        work_dir: Step-B cache directory.
        out_dir: `results/phase5-step-b/`.
        inputs: The identity of the inputs, recorded and checked on reuse.

    Returns:
        The B0 record.

    Raises:
        IntegrityError: The record or a cache was made from other inputs.
    """

    def score() -> dict[str, Any]:
        with encoder_scope(load) as base:
            return _b0_record(base(), data, work_dir)

    return _kept_or_write(out_dir / B0_FILE, inputs, score)


def _b0_record(
    loaded: phase5_run.LoadedEncoder, data: StepBData, work_dir: pathlib.Path
) -> dict[str, Any]:
    sets = scoring_sets(data)
    fit = fit_set(data.fitting, data.read_coco)
    cache = work_dir / EMBEDDINGS_DIR / B0
    x = {
        name: embed_set(
            loaded.towers,
            scoring,
            cache=cache / f"{name}.npz",
            checkpoint_pin=loaded.checkpoint_pin,
            preprocess=loaded.preprocess,
        )
        for name, scoring in {**sets, FIT_SET: fit}.items()
    }
    readouts = {
        name: readout(loaded.towers, scoring, x[name])
        for name, scoring in sets.items()
    }
    probe = phase5_s2.fit_ridge(
        "lin",
        _features(fit, x[FIT_SET]),
        _features(sets[D_A], x[D_A]),
        sets[D_A].quotas,
    )
    probe_scores = {
        name: probe.scores(_features(scoring, x[name]))
        for name, scoring in sets.items()
    }
    b0_d_a = ps.rho_wc(readouts[D_A].items, sets[D_A].quotas)
    return {
        "model": B0,
        "readout": {
            name: _readout_record(result, sets[name].quotas)
            for name, result in readouts.items()
        },
        "probe": {
            "kind": "lin",
            "alpha": probe.alpha,
            "curve": list(probe.curve),
            "d_a": probe.d_a,
            "rho_wc": {
                name: ps.rho_wc(
                    dataclasses.replace(readouts[name].items, score=scores),
                    sets[name].quotas,
                )
                for name, scores in probe_scores.items()
            },
            "scores": {
                name: scores.tolist() for name, scores in probe_scores.items()
            },
            "disclosure": PROBE_DISCLOSURE,
        },
        "t2": t2_endpoint(loaded, data, cache / "T2.npz"),
        "comparator": pt.d_a_comparator(b0_d_a, probe.d_a),
        "secondary": _secondary(
            readouts[T1_SET], readouts[T3_SET], sets
        ).as_dict(),
        "step_a_t2_correct": data.step_a_record(data.base.name)["t2"][
            "correct"
        ],
        "t3_excluded": list(phase5_run.T3_UNAVAILABLE_IMAGES),
    }


def _saved_step(path: pathlib.Path) -> int:
    """Returns the step of a saved training state, read on the CPU."""
    return int(torch.load(path, map_location="cpu", weights_only=True)["step"])


def train_projection(root: pathlib.Path, steps: int) -> float:
    """Projects the L4 hours an arm still needs from its checkpoints.

    Each configuration has a quarter of ARM_BUDGET_HOURS (its steps and its
    D_a evaluations) and counts for the share of its steps not yet taken.
    A futile arm stops earlier, so this is an upper bound.

    Args:
        root: The arm's checkpoint root.
        steps: Steps per configuration.

    Returns:
        The projected hours.
    """
    share = ARM_BUDGET_HOURS / len(pt.GRID)
    hours = 0.0
    for learning_rate, lambda_ord in pt.GRID:
        path = (
            pt.configuration_dir(root, learning_rate, lambda_ord)
            / pt.STATE_FILE
        )
        done = 0
        if path.is_file():
            done = _saved_step(path)
        hours += share * max(0, steps - done) / steps
    return hours


def save_lora(
    work_dir: pathlib.Path, name: str, state: Mapping[str, torch.Tensor]
) -> dict[str, str]:
    """Saves a LoRA state atomically and returns its path and SHA-256.

    Args:
        work_dir: Step-B cache directory.
        name: File stem, the arm or run name.
        state: Output of `phase5_lora.lora_state_dict`.

    Returns:
        The path relative to `work_dir` and the SHA-256 of the file.
    """
    buffer = io.BytesIO()
    torch.save(dict(state), buffer)
    content = buffer.getvalue()
    relative = f"{LORA_DIR}/{name}.pt"
    phase4_run._write_bytes(work_dir / relative, content)
    return {"path": relative, "sha256": hashlib.sha256(content).hexdigest()}


def load_lora(
    work_dir: pathlib.Path, record: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    """Reads the LoRA state a train record names, checking its SHA-256.

    Args:
        work_dir: Step-B cache directory.
        record: A train record with a `lora` entry.

    Returns:
        The LoRA state.

    Raises:
        IntegrityError: The record names no state, or the file's sha256
            differs from the record.
    """
    entry = record.get("lora")
    if entry is None:
        raise p4.IntegrityError(f"{record.get('arm')} has no chosen LoRA")
    path = work_dir / entry["path"]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise p4.IntegrityError(f"{path} sha256 differs from its train record")
    state: dict[str, torch.Tensor] = torch.load(
        io.BytesIO(content), map_location="cpu", weights_only=True
    )
    return state


def run_identity(
    arm: str,
    settings: pt.TrainSettings,
    pool: ReplayPool,
    checkpoint_pin: str,
) -> dict[str, Any]:
    """Returns what a training state depends on besides its configuration.

    Args:
        arm: The adapted arm.
        settings: The trainer settings.
        pool: The replay pool the batches read.
        checkpoint_pin: The base's checkpoint pin.
    """
    return {
        "arm": arm,
        "settings": settings_record(settings),
        "replay": pool.fingerprint,
        "checkpoint_pin": checkpoint_pin,
    }


def bind_checkpoints(root: pathlib.Path, identity: Mapping[str, Any]) -> None:
    """Binds a checkpoint directory to the run identity that writes it.

    Args:
        root: The checkpoint directory.
        identity: Output of `run_identity`.

    Raises:
        IntegrityError: The directory was bound to another run.
    """
    path = root / INPUTS_FILE
    if not path.is_file():
        _write_json(path, identity)
    elif _read_json(path) != json.loads(json.dumps(identity)):
        raise p4.IntegrityError(
            f"The checkpoints under {root} were made by another run "
            "(arm, settings, replay pool or base); remove them to train again"
        )


def _configuration_record(result: pt.ConfigurationResult) -> dict[str, Any]:
    return {
        "learning_rate": result.learning_rate,
        "lambda_ord": result.lambda_ord,
        "steps": result.steps,
        "curve": [list(point) for point in result.curve],
        "best_step": result.best_step,
        "best_d_a": result.best_d_a,
    }


def run_train(
    *,
    arm: str,
    load: BaseLoader,
    make_source: SourceMaker,
    d_a: ScoringSet,
    settings: pt.TrainSettings,
    batch_size: int,
    smoke: Mapping[str, Any],
    comparator: float,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Trains one LoRA arm over the grid with the futility rule.

    Steps per configuration are those the smoke run gave the arm; each
    configuration checkpoints under `<work_dir>/checkpoints/<arm>/` and
    resumes there, only when that directory's INPUTS_FILE names the same
    arm, settings, replay fingerprint and base checkpoint pin. The chosen
    configuration's best D_a LoRA state is saved to
    `<work_dir>/lora/<arm>.pt` with its SHA-256 in the record.

    Args:
        arm: B4a or B4b.
        load: Loads a fresh base.
        make_source: Builds the batch source for a loaded handle.
        d_a: The D_a set.
        settings: The trainer settings.
        batch_size: Images per D_a forward pass.
        smoke: The smoke record.
        comparator: The D_a comparator from the B0 record.
        work_dir: Step-B cache directory.
        out_dir: `results/phase5-step-b/`.
        inputs: The identity of the inputs, recorded and checked on reuse.

    Returns:
        The arm's record.

    Raises:
        IntegrityError: The record was written from other inputs, or the
            checkpoints were made by another run.
    """

    def train() -> dict[str, Any]:
        with encoder_scope(
            functools.partial(_adapted, load, arm, settings.device)
        ) as adapted:
            return _trained_arm(
                adapted(),
                arm=arm,
                steps=int(smoke["arms"][arm]["steps_per_configuration"]),
                make_source=make_source,
                d_a=d_a,
                settings=settings,
                batch_size=batch_size,
                comparator=comparator,
                work_dir=work_dir,
            )

    return _kept_or_write(out_dir / f"{arm}.json", inputs, train)


def _trained_arm(
    adapted: Adapted,
    *,
    arm: str,
    steps: int,
    make_source: SourceMaker,
    d_a: ScoringSet,
    settings: pt.TrainSettings,
    batch_size: int,
    comparator: float,
    work_dir: pathlib.Path,
) -> dict[str, Any]:
    loaded, model, counts = adapted
    handle = _handle(loaded)
    source = make_source(handle)
    root = work_dir / CHECKPOINTS_DIR / arm
    bind_checkpoints(
        root,
        run_identity(arm, settings, source.replay, loaded.checkpoint_pin),
    )
    result = pt.train_arm(
        model,
        steps=steps,
        comparator=comparator,
        batch_stream=lambda step: batch_stream(
            source, step, device=settings.device
        ),
        evaluate=d_a_evaluator(handle, d_a, batch_size),
        checkpoint_root=root,
        settings=settings,
    )
    chosen = result.chosen
    return {
        "arm": arm,
        "adapters": dataclasses.asdict(counts),
        "steps_per_configuration": steps,
        "comparator": result.comparator,
        "futile": result.futile,
        "chosen": chosen,
        "configurations": [
            _configuration_record(c) for c in result.configurations
        ],
        "lora": None
        if chosen is None
        else save_lora(work_dir, arm, result.configurations[chosen].best_state),
    }


type GuardScorer = Callable[[pipe.Encoder], guards.GuardScores]
"""Scores both guards of an encoder (ImageNet-1k and Flickr30k 1k)."""


def _reached(record: Mapping[str, Any]) -> bool:
    return not record["futile"] and record["chosen"] is not None


def record_family(
    arms: Mapping[str, Mapping[str, Any]], out_dir: pathlib.Path
) -> decision.Family:
    """Fixes family F from the train records and records it once.

    An arm reaches test evaluation when futility did not stop it and a
    configuration was chosen. F is written before any test is read; a
    later call must find the same F.

    Args:
        arms: The train record of each arm.
        out_dir: `results/phase5-step-b/`.

    Returns:
        Family F.

    Raises:
        IntegrityError: F differs from the one recorded.
    """
    family = decision.confirmatory_family(
        {arm: _reached(record) for arm, record in arms.items()}
    )
    path = out_dir / FAMILY_FILE
    record = family.as_dict()
    if not path.is_file():
        _write_json(path, record)
    elif _read_json(path) != json.loads(json.dumps(record)):
        raise p4.IntegrityError(
            f"{path} fixed family F before any test was read; the train "
            f"records now give {record['members']}"
        )
    return family


def _recorded_family(out_dir: pathlib.Path) -> decision.Family:
    record = _read_json(out_dir / FAMILY_FILE)
    return decision.Family(
        tuple(record["members"]), tuple(record["stopped_by_futility"])
    )


def _scores_record(scores: guards.GuardScores) -> dict[str, Any]:
    return {
        "imagenet": scores.imagenet.as_dict(),
        "flickr": scores.flickr.as_dict(),
    }


def _scores_of(record: Mapping[str, Any]) -> guards.GuardScores:
    imagenet, flickr = record["imagenet"], record["flickr"]
    return guards.GuardScores(
        guards.ImageNetScore(
            imagenet["n_correct"],
            imagenet["n_images"],
            imagenet["revision"],
            imagenet["template_rule"],
        ),
        guards.FlickrScore(
            flickr["n_hits"],
            flickr["n_captions"],
            flickr["n_images"],
            flickr["revision"],
        ),
    )


def _secondary_from(record: Mapping[str, Any]) -> decision.Secondary:
    transfer = record["transfer_t3"]
    return decision.Secondary(
        transfer_t3=pm.RhoWc(transfer["weighted"], transfer["unweighted"]),
        count_mrr_t1=record["count_mrr_t1"],
        partial_wc_t1=record["partial_wc_t1"],
        unweighted_t1=record["unweighted_t1"],
        unweighted_t3=record["unweighted_t3"],
    )


def _t2_correct(
    data: StepBData, rows: phase5_run.CountBenchData, name: str
) -> list[bool]:
    predictions = data.step_a_record(name)["t2"]["predictions"]
    return [
        int(p) == int(c) for p, c in zip(predictions, rows.counts, strict=True)
    ]


def arm_encoder(
    load: BaseLoader,
    work_dir: pathlib.Path,
    arm: str,
    record: Mapping[str, Any],
) -> phase5_run.LoadedEncoder:
    """Loads a fresh base with an arm's chosen LoRA, checked by SHA-256.

    Args:
        load: Loads a fresh base.
        work_dir: Step-B cache directory.
        arm: The arm.
        record: Its train record.

    Returns:
        The adapted encoder in eval mode; its checkpoint pin binds the arm
        and the LoRA file's SHA-256 into every cache key.

    Raises:
        IntegrityError: As `load_lora`.
    """
    state = load_lora(work_dir, record)
    loaded = load()
    handle = _handle(loaded)
    model = cast(nn.Module, handle.model)
    lora.apply_lora(model, arm)
    lora.load_lora_state_dict(model, state)
    model.to(torch.device(handle.device)).eval()
    return dataclasses.replace(
        loaded,
        checkpoint_pin=(
            f"{loaded.checkpoint_pin}:{arm}:{record['lora']['sha256']}"
        ),
    )


def arm_endpoints(
    loaded: phase5_run.LoadedEncoder,
    data: StepBData,
    sets: Mapping[str, ScoringSet],
    cache: pathlib.Path,
) -> dict[str, Any]:
    """Scores an arm: readout s on D_b, T1 and T3, and the T2 caption swap.

    Args:
        loaded: The adapted encoder.
        data: The step-B inputs.
        sets: Output of `scoring_sets`.
        cache: The arm's embedding cache directory.

    Returns:
        The readouts, the T2 record and the secondary metrics.
    """
    readouts = {
        name: readout(
            loaded.towers,
            sets[name],
            embed_set(
                loaded.towers,
                sets[name],
                cache=cache / f"{name}.npz",
                checkpoint_pin=loaded.checkpoint_pin,
                preprocess=loaded.preprocess,
            ),
        )
        for name in (D_B, T1_SET, T3_SET)
    }
    return {
        "readout": {
            name: _readout_record(result, sets[name].quotas)
            for name, result in readouts.items()
        },
        "t2": t2_endpoint(loaded, data, cache / "T2.npz"),
        "secondary": _secondary(
            readouts[T1_SET], readouts[T3_SET], sets
        ).as_dict(),
    }


def decide(
    *,
    data: StepBData,
    out_dir: pathlib.Path,
    family: decision.Family,
    replicates: int,
    cd: decision.CdResult | None = None,
) -> dict[str, Any]:
    """Runs H1 to H4 for every arm in F and returns the step-B decision.

    Args:
        data: The step-B inputs.
        out_dir: `results/phase5-step-b/`, with the B0 record, the guard
            and endpoint records of B0 and of every arm in F.
        family: Family F, recorded before this call.
        replicates: Bootstrap replicates of each named set.
        cd: The CD result, when CD ran.

    Returns:
        The decision record of `DECISION_FILE` without its inputs.
    """
    b0 = _read_json(out_dir / B0_FILE)
    context = decision.StepAContext.from_decision(data.step_a)
    secondary = {B0: _secondary_from(b0["secondary"])}
    results = []
    verdicts: dict[str, Any] = {}
    if family.m:
        t1 = manifest_set(T1_SET, data.t1, data.read_phase4, controls=True)
        t3 = manifest_set(T3_SET, data.t3, data.read_phase4)
        rows = data.countbench()
        labels = context.labels
        refs = decision.References(
            b0_t2=np.asarray(b0["t2"]["correct_items"], dtype=np.bool_),
            b0_t1=_items(t1, b0["readout"][T1_SET]["scores"]),
            b0_probe_t1=_items(t1, b0["probe"]["scores"][T1_SET]),
            b0_t3=_items(t3, b0["readout"][T3_SET]["scores"]),
            b0_probe_t3=_items(t3, b0["probe"]["scores"][T3_SET]),
            c_star_t2=np.asarray(
                _t2_correct(data, rows, labels.c_star), dtype=np.bool_
            ),
            parity_failed_t2={
                name: np.asarray(_t2_correct(data, rows, name), dtype=np.bool_)
                for name in labels.at_or_above_c_star
            },
            t1_quotas=t1.quotas,
            t3_quotas=t3.quotas,
            t1_draws=pm.set_draws(np.asarray(t1.image), replicates),
            t3_draws=pm.set_draws(np.asarray(t3.image), replicates),
            context=context,
        )
        b0_guards = _scores_of(_read_json(out_dir / f"{B0}{GUARDS_SUFFIX}"))
        for arm in family.members:
            endpoints = _read_json(out_dir / f"{arm}{ENDPOINTS_SUFFIX}")
            verdict = guards.guard_verdict(
                arm,
                b0_guards,
                _scores_of(_read_json(out_dir / f"{arm}{GUARDS_SUFFIX}")),
            )
            verdicts[arm] = verdict.as_dict()
            secondary[arm] = _secondary_from(endpoints["secondary"])
            readouts = endpoints["readout"]
            results.append(
                decision.evaluate_arm(
                    decision.ArmInputs(
                        name=arm,
                        t2_correct=np.asarray(
                            endpoints["t2"]["correct_items"], dtype=np.bool_
                        ),
                        t1=_items(t1, readouts[T1_SET]["scores"]),
                        t3=_items(t3, readouts[T3_SET]["scores"]),
                        d_b_rho_wc=readouts[D_B]["rho_wc"],
                        guards_passed=verdict.holds,
                    ),
                    refs,
                    family,
                )
            )
    decided = decision.step_b_decision(
        family, results, context, cd=cd, secondary=secondary
    )
    return {
        **decided.as_dict(),
        "guards": verdicts,
        "replicates": replicates,
        "t3_excluded": list(phase5_run.T3_UNAVAILABLE_IMAGES),
        "disclosures": list(DISCLOSURES),
    }


def run_eval(
    *,
    data: StepBData,
    load: BaseLoader,
    score_guards: GuardScorer,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    replicates: int = pm.PHASE5_RESAMPLES,
) -> dict[str, Any]:
    """Records F, scores B0 and every arm in F, then decides (stage eval).

    Family F is written before any test is read. With m = 0 no test is
    read and no guard is scored. Otherwise the guards run for B0 and each
    arm in F, each arm is scored on D_b, T1, T3 and T2, and the decision
    applies H1 to H4, pass, selection and the tiers.

    Args:
        data: The step-B inputs.
        load: Loads a fresh base.
        score_guards: Scores both guards of an encoder.
        work_dir: Step-B cache directory.
        out_dir: `results/phase5-step-b/`, with the B0 and train records.
        replicates: Bootstrap replicates of each named set.

    Returns:
        The decision record.

    Raises:
        IntegrityError: F changed after it was recorded, or a record or
            cache was made from other inputs.
    """
    b0 = _read_json(out_dir / B0_FILE)
    arms = {arm: _read_json(out_dir / f"{arm}.json") for arm in ARMS}
    family = record_family(arms, out_dir)
    inputs = {
        "b0": b0["inputs"],
        "family": family.as_dict(),
        "lora": {arm: arms[arm]["lora"] for arm in family.members},
        "replicates": replicates,
    }

    def evaluate() -> dict[str, Any]:
        if family.m:
            base = {"b0": b0["inputs"]}
            with encoder_scope(load) as b0_encoder:
                _kept_or_write(
                    out_dir / f"{B0}{GUARDS_SUFFIX}",
                    base,
                    lambda: _scores_record(score_guards(b0_encoder().towers)),
                )
            sets = scoring_sets(data)
            for arm in family.members:
                _score_arm(
                    arm,
                    arms[arm],
                    data=data,
                    sets=sets,
                    load=load,
                    score_guards=score_guards,
                    inputs={**base, "lora": arms[arm]["lora"]},
                    work_dir=work_dir,
                    out_dir=out_dir,
                )
        return decide(
            data=data, out_dir=out_dir, family=family, replicates=replicates
        )

    return _kept_or_write(out_dir / DECISION_FILE, inputs, evaluate)


def _score_arm(
    arm: str,
    record: Mapping[str, Any],
    *,
    data: StepBData,
    sets: Mapping[str, ScoringSet],
    load: BaseLoader,
    score_guards: GuardScorer,
    inputs: Mapping[str, Any],
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    """Writes an arm's endpoint and guard records, loading it if needed."""
    with encoder_scope(
        functools.partial(arm_encoder, load, work_dir, arm, record)
    ) as encoder:
        _kept_or_write(
            out_dir / f"{arm}{ENDPOINTS_SUFFIX}",
            inputs,
            lambda: {
                "arm": arm,
                **arm_endpoints(
                    encoder(), data, sets, work_dir / EMBEDDINGS_DIR / arm
                ),
            },
        )
        _kept_or_write(
            out_dir / f"{arm}{GUARDS_SUFFIX}",
            inputs,
            lambda: _scores_record(score_guards(encoder().towers)),
        )


def imagenet_opener(
    cache_dir: pathlib.Path,
    download: Callable[[str], BinaryIO] = parity.hub_shard,
) -> Callable[[str], BinaryIO]:
    """Returns an opener of the ImageNet-1k shards, cached locally once.

    A shard missing from `<cache_dir>/imagenet/<revision>/` is streamed
    whole from the pinned revision into a temporary file and renamed, so a
    cached shard is complete; later opens read the local file.

    Args:
        cache_dir: The step-B cache directory.
        download: Opens a shard of the pinned revision by repository path.

    Returns:
        Opens a shard by repository path.
    """
    folder = cache_dir / IMAGENET_DIR / parity.IMAGENET_REVISION

    def open_shard(name: str) -> BinaryIO:
        return cast(BinaryIO, _cached_shard(folder, download, name).open("rb"))

    return open_shard


def _cached_shard(
    folder: pathlib.Path, download: Callable[[str], BinaryIO], name: str
) -> pathlib.Path:
    path = folder / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.partial")
        try:
            with download(name) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, _COPY_BYTES)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        os.replace(partial, path)
    return path


def cache_imagenet_shards(
    cache_dir: pathlib.Path,
    download: Callable[[str], BinaryIO] = parity.hub_shard,
    names: Sequence[str] = parity.VALIDATION_FILES,
    *,
    workers: int = IMAGENET_DOWNLOADS,
) -> None:
    """Downloads the missing ImageNet-1k shards, `workers` at a time.

    Each shard is cached as `imagenet_opener` caches it, so the files do
    not depend on the order the downloads finish in. The first failure
    cancels the shards not yet started and is raised once the downloads
    already running finish; a failed download leaves no partial file.

    Args:
        cache_dir: The step-B cache directory.
        download: Opens a shard of the pinned revision by repository path.
        names: The shards to cache.
        workers: Downloads at once.

    Raises:
        OSError: A download failed.
    """
    folder = cache_dir / IMAGENET_DIR / parity.IMAGENET_REVISION
    pool = concurrent.futures.ThreadPoolExecutor(workers)
    try:
        futures = [
            pool.submit(_cached_shard, folder, download, name) for name in names
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class DecodeAhead:
    """An encoder that reads its image stream ahead in one thread.

    The guards decode their images inside the stream they hand to
    `embed_images`; this wrapper runs that stream GUARD_AHEAD images ahead
    of the encoder in one background thread (`prefetched`), so reading and
    decoding overlap the forward passes. The images and their order are
    unchanged, and the thread stops when the encoder returns or fails.
    """

    def __init__(self, towers: pipe.Encoder) -> None:
        """Wraps an encoder.

        Args:
            towers: The encoder.
        """
        self._towers = towers

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        """Returns the wrapped encoder's raw text embeddings."""
        return self._towers.embed_texts(texts)

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        """Returns raw embeddings of the images, read ahead, in order."""
        with contextlib.closing(
            prefetched(lambda: iter(images), GUARD_AHEAD)
        ) as ahead:
            return self._towers.embed_images(ahead)

    def logit_scale(self) -> float:
        """Returns the wrapped encoder's exponentiated logit scale."""
        return self._towers.logit_scale()


def guard_scorer(
    cache_dir: pathlib.Path,
    *,
    fetch: Callable[[phase3_registry.HubFile], pathlib.Path] = (
        phase3_registry.fetch_pinned
    ),
    download: Callable[[str], BinaryIO] = parity.hub_shard,
) -> GuardScorer:
    """Returns the guard scorer of protocol line 32.

    ImageNet-1k zero-shot top-1 on the 50,000 validation images (open_clip's
    80 templates), read through the local shard cache (the missing shards
    downloaded IMAGENET_DOWNLOADS at a time first), and Flickr30k 1k
    text-to-image R@1 from the pinned files; the images of both are
    decoded ahead of the encoder (`DecodeAhead`).

    Args:
        cache_dir: The step-B cache directory.
        fetch: Returns a verified local copy of a pinned file.
        download: Opens an ImageNet-1k shard of the pinned revision.

    Returns:
        Scores both guards of an encoder.
    """
    open_shard = imagenet_opener(cache_dir, download)

    def score(encoder: pipe.Encoder) -> guards.GuardScores:
        cache_imagenet_shards(cache_dir, download)
        images_zip, listing = (fetch(pin) for pin in phase5_data.FLICKR_FILES)
        ahead = DecodeAhead(encoder)
        return guards.GuardScores(
            guards.imagenet_top1(
                ahead, parity.iter_validation(open_shard=open_shard)
            ),
            guards.flickr_text_to_image_r1(ahead, images_zip, listing),
        )

    return score


def train_to_step(
    model: nn.Module,
    configuration: pt.Configuration,
    stop: int,
    *,
    batch_stream: pt.BatchStream,
    checkpoint_dir: pathlib.Path,
    settings: pt.TrainSettings,
    identity: Mapping[str, Any],
) -> None:
    """Trains a configuration on its original schedule up to `stop` steps.

    The initialization, seed, optimizer and cosine length are those of
    `phase5_train.train_configuration`; there is no early stopping and no
    D read. The state is saved at the configuration's evaluation steps and
    at `stop` with the run's identity, and a run resumes from it only when
    the identity is the same. The state is read on the CPU, so its RNG
    states stay CPU byte tensors; the adapters and the optimizer copy the
    rest to their device.

    Args:
        model: Model passed through phase5_lora.apply_lora, on the device.
        configuration: The chosen configuration with its total steps.
        stop: The recorded best-D_a step index.
        batch_stream: As in `train_configuration`.
        checkpoint_dir: Directory of this run's state.
        settings: Loss form, micro-batches and device.
        identity: What else the state depends on (the arm, the settings,
            the replay fingerprint and the base checkpoint pin).

    Raises:
        ValueError: `stop` is outside 1..steps.
        IntegrityError: The saved state belongs to another run.
    """
    if not 0 < stop <= configuration.steps:
        raise ValueError(
            f"stop {stop} is outside 1..{configuration.steps} steps"
        )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / pt.STATE_FILE
    optimizer = pt.make_optimizer(
        lora.trainable_parameters(model), configuration.learning_rate
    )
    scheduler = pt.make_scheduler(optimizer, configuration.steps)
    saved_identity = json.loads(
        json.dumps(
            {
                "configuration": dataclasses.asdict(configuration),
                "stop": stop,
                "run": dict(identity),
            }
        )
    )
    step = 0
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != saved_identity:
            raise p4.IntegrityError(
                f"{path} holds another run; remove it to train again"
            )
        lora.load_lora_state_dict(model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        pt.set_rng_state(settings.device, (state["rng"], state["cuda_rng"]))
        step = state["step"]
    else:
        lora.reset_lora(model)
        torch.manual_seed(pt.SEED)
    cast(Any, model).set_grad_checkpointing(settings.grad_checkpointing)
    marks = {*pt.evaluation_steps(configuration.steps), stop}
    model.train()
    if step < stop:
        with contextlib.closing(batch_stream(step)) as batches:
            while step < stop:
                optimizer.zero_grad(set_to_none=True)
                pt.gradient_cache_backward(
                    model,
                    next(batches).to(settings.device),
                    settings,
                    configuration.lambda_ord,
                )
                optimizer.step()
                scheduler.step()
                step += 1
                if step in marks:
                    rng, cuda_rng = pt.rng_state(settings.device)
                    pt.save(
                        path,
                        {
                            "identity": saved_identity,
                            "step": step,
                            "lora": lora.lora_state_dict(model),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "rng": rng,
                            "cuda_rng": cuda_rng,
                        },
                    )
    model.eval()


def _cells_record(cells: sampler.CellSet) -> dict[str, Any]:
    return {
        "categories": list(cells.categories),
        "sampled": list(cells.sampled),
        "cells_per_n": {str(n): v for n, v in cells.cells_per_n.items()},
        "eligible_per_n": {str(n): v for n, v in cells.eligible_per_n.items()},
        "count_share": {str(n): v for n, v in cells.count_share.items()},
    }


def _cd_run(
    name: str,
    cells: sampler.CellSet,
    pool: ReplayPool,
    adapted: Adapted,
    *,
    arm: str,
    configuration: pt.Configuration,
    stop: int,
    make_source: SourceMaker,
    t1: ScoringSet,
    settings: pt.TrainSettings,
    batch_size: int,
    work_dir: pathlib.Path,
) -> dict[str, Any]:
    loaded, model, _ = adapted
    handle = _handle(loaded)
    source = dataclasses.replace(
        make_source(handle, pool), training=cells.training
    )
    train_to_step(
        model,
        configuration,
        stop,
        batch_stream=lambda step: batch_stream(
            source, step, device=settings.device
        ),
        checkpoint_dir=work_dir / CHECKPOINTS_DIR / name,
        settings=settings,
        identity={
            "run": name,
            **run_identity(arm, settings, pool, loaded.checkpoint_pin),
        },
    )
    saved = save_lora(work_dir, name, lora.lora_state_dict(model))
    towers = phase5_run.HandleEncoder(handle, batch_size, phase5_run.TEXT_BATCH)
    image_x = embed_set(
        towers,
        t1,
        cache=work_dir / EMBEDDINGS_DIR / name / f"{T1_SET}.npz",
        checkpoint_pin=f"{loaded.checkpoint_pin}:{name}:{saved['sha256']}",
        preprocess=loaded.preprocess,
    )
    result = readout(towers, t1, image_x)
    return {
        "run": name,
        "arm": arm,
        "configuration": dataclasses.asdict(configuration),
        "stop_step": stop,
        "cells": _cells_record(cells),
        "replay": {
            "size": len(pool),
            "removed": pool.removed,
            "fingerprint": pool.fingerprint,
        },
        "lora": saved,
        "t1": _readout_record(result, t1.quotas),
    }


def run_cd_dm(
    *,
    data: StepBData,
    load: BaseLoader,
    make_source: SourceMaker,
    replay: Callable[[Iterable[str]], ReplayPool],
    settings: pt.TrainSettings,
    batch_size: int,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Runs CD and DM when an arm passes, else records why not (cd-dm).

    CD (protocol line 94) and DM (line 95) take the selected arm with its
    chosen configuration, trained on the original schedule and stopped at
    its recorded best-D_a step index, on the CD and DM cells with the
    replay captions naming a test category removed; both are scored on T1
    only. CD's H2 test against B0 at level alpha/m and CD minus DM are
    added to the decision.

    Args:
        data: The step-B inputs.
        load: Loads a fresh base.
        make_source: Builds the batch source for a loaded handle.
        replay: Opens the replay pool without the captions naming the given
            categories.
        settings: The trainer settings.
        batch_size: Images per T1 forward pass.
        work_dir: Step-B cache directory.
        out_dir: `results/phase5-step-b/`, with the decision.

    Returns:
        The record written to `CD_DM_FILE`.

    Raises:
        IntegrityError: A record was written from other inputs.
    """
    path = out_dir / CD_DM_FILE
    decided = _read_json(out_dir / DECISION_FILE)
    arm = decided["selected"]
    if arm is None:
        return _kept_or_write(
            path,
            {"decision": decided.get("inputs")},
            lambda: {
                "ran": False,
                "reason": (
                    f"no arm passes (tier {decided['tier']}): CD and DM run "
                    "only when an arm passes, so their hours stay unspent "
                    "(protocol line 94)"
                ),
            },
        )
    record = _read_json(out_dir / f"{arm}.json")
    chosen = record["configurations"][record["chosen"]]
    configuration = pt.Configuration(
        chosen["learning_rate"], chosen["lambda_ord"], chosen["steps"]
    )
    stop = int(chosen["best_step"])
    inputs = {
        "decision": decided.get("inputs"),
        "arm": arm,
        "lora": record["lora"],
        "configuration": dataclasses.asdict(configuration),
        "stop_step": stop,
        "settings": settings_record(settings),
    }

    def run_both() -> dict[str, Any]:
        test = sorted(sampler.test_categories(data.t1))
        training = data.training()
        cd_cells = sampler.cd_cells(training, set(test))
        cells = {
            CD: cd_cells,
            DM: sampler.dm_cells(training, set(test), cd_cells),
        }
        t1 = manifest_set(T1_SET, data.t1, data.read_phase4, controls=True)
        pool = functools.cache(lambda: replay(test))

        def train_run(name: str, cell_set: sampler.CellSet) -> dict[str, Any]:
            filtered = pool()
            with encoder_scope(
                functools.partial(_adapted, load, arm, settings.device)
            ) as adapted:
                return {
                    "excluded_categories": test,
                    **_cd_run(
                        name,
                        cell_set,
                        filtered,
                        adapted(),
                        arm=arm,
                        configuration=configuration,
                        stop=stop,
                        make_source=make_source,
                        t1=t1,
                        settings=settings,
                        batch_size=batch_size,
                        work_dir=work_dir,
                    ),
                }

        runs = {
            name: _kept_or_write(
                out_dir / f"{name}.json",
                inputs,
                functools.partial(train_run, name, cell_set),
            )
            for name, cell_set in cells.items()
        }
        return _cd_dm_record(data, out_dir, decided, arm, stop, t1, runs)

    return _kept_or_write(path, inputs, run_both)


def _cd_dm_record(
    data: StepBData,
    out_dir: pathlib.Path,
    decided: Mapping[str, Any],
    arm: str,
    stop: int,
    t1: ScoringSet,
    runs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Adds CD's H2 test and CD minus DM to the decision; returns cd-dm."""
    family = _recorded_family(out_dir)
    level = family.level
    if level is None:
        raise ValueError("an arm was selected but family F is empty")
    b0 = _read_json(out_dir / B0_FILE)
    replicates = int(decided["inputs"]["replicates"])
    deltas = decision.rho_wc_deltas(
        _items(t1, runs[CD]["t1"]["scores"]),
        _items(t1, b0["readout"][T1_SET]["scores"]),
        _items(t1, b0["probe"]["scores"][T1_SET]),
        t1.quotas,
        pm.set_draws(np.asarray(t1.image), replicates),
        level=level,
    )
    cd_rho, dm_rho = (runs[n]["t1"]["rho_wc"] for n in (CD, DM))
    cd = decision.CdResult(
        decision.h2_test(deltas),
        None if cd_rho is None or dm_rho is None else cd_rho - dm_rho,
    )
    _write_json(
        out_dir / DECISION_FILE,
        {
            "inputs": decided["inputs"],
            **decide(
                data=data,
                out_dir=out_dir,
                family=family,
                replicates=replicates,
                cd=cd,
            ),
        },
    )
    return {
        "ran": True,
        "arm": arm,
        "stop_step": stop,
        "cd": cd.as_dict(),
        "cd_minus_dm": cd.cd_minus_dm,
        "t1_rho_wc": {CD: cd_rho, DM: dm_rho},
        "disclosures": list(CD_DISCLOSURES),
    }


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _hours(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError("must be a positive number of hours")
    return number


def configure_parser(parser: argparse.ArgumentParser) -> None:
    """Adds the options of the `clipfam phase5-step-b` subcommand.

    Args:
        parser: The subcommand's parser.
    """
    parser.add_argument(
        "--stage",
        required=True,
        choices=STAGES,
        help=(
            "replay: CC3M replay pool (E and D closures, 200,000 cut) and the "
            "training images; smoke: the bf16 CUDA trainer test, then r and "
            "the steps per configuration of each arm; b0: the frozen base "
            "(readout s, T2, probe, D_a comparator); train: B4a and B4b over "
            "the grid with futility; eval: family F, guards, T1, T2, T3, "
            "H1 to H4 and the tiers; cd-dm: CD and DM, only when an arm passes"
        ),
    )
    parser.add_argument("--device", default="cuda", help="torch device")
    parser.add_argument(
        "--batch-size",
        type=_positive,
        default=64,
        help="images per evaluation forward pass",
    )
    parser.add_argument(
        "--micro-blocks",
        type=_positive,
        default=1,
        help="counting blocks of 16 cells per training micro-batch",
    )
    parser.add_argument(
        "--micro-replay",
        type=_positive,
        default=64,
        help="replay pairs per training micro-batch",
    )
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="enable activation checkpointing in the trained towers",
    )
    parser.add_argument(
        "--cap-hours",
        type=_hours,
        default=CAP_HOURS,
        help=(
            "L4-hour cap of step B; a stage whose projection exceeds what "
            "remains is refused (default: %(default)s, the owner's go)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=_positive,
        default=8,
        help="hashing threads of the replay stage",
    )
    paths = (
        (
            "--results-dir",
            pathlib.Path("results"),
            "results root (the CLI default is CLIPFAM_RESULTS_DIR, else "
            "results)",
        ),
        ("--data-dir", pathlib.Path("data/phase5"), "Phase 5 images"),
        ("--phase4-data-dir", pathlib.Path("data/phase4"), "Phase 4 images"),
        ("--cache-dir", pathlib.Path("cache/phase5"), "Phase 5 caches"),
    )
    for flag, default, text in paths:
        parser.add_argument(flag, type=pathlib.Path, default=default, help=text)


def step_b_data(args: argparse.Namespace) -> StepBData:
    """Reads the step-B inputs from the step-A, split and Phase 4 outputs.

    Args:
        args: Parsed `clipfam phase5-step-b` options.

    Returns:
        The inputs; the training cells and T2 are read on first use.

    Raises:
        IntegrityError: A manifest fails gate G1 or a pin differs.
    """
    step_dir = args.results_dir / phase5_run.STEP_A_RUN
    step_a = _read_json(step_dir / phase5_run.DECISION)
    split = phase5_data.load_split(args.results_dir / phase5_run.SPLIT_RUN)
    t1, t3 = phase5_run.primary_manifests(args.results_dir)

    @functools.cache
    def training() -> Mapping[tuple[str, int], Sequence[int]]:
        return sampler.load_training(
            results_dir=args.results_dir / phase5_run.SPLIT_RUN,
            cache_dir=args.cache_dir,
            manifests_dir=args.results_dir / phase4_run.FETCH_RUN,
        ).training

    @functools.cache
    def countbench() -> phase5_run.CountBenchData:
        return phase5_run.countbench_rows(
            fetch.fetch_image_shards("countbench")
        )

    return StepBData(
        base=reg.ENCODERS[step_a["base"]["choice"]],
        dev=split.dev,
        fitting=split.fitting,
        training=training,
        t1=t1,
        t3=t3,
        read_phase4=phase4_run.ImageStore(args.phase4_data_dir).read,
        read_coco=phase5_run.coco_reader(args.data_dir),
        countbench=countbench,
        step_a=step_a,
        step_a_record=lambda name: _read_json(step_dir / f"{name}.json"),
    )


def _set_images(data: StepBData, names: Iterable[str]) -> int:
    """Counts the distinct images of named sets, plus T2, reading no bytes."""
    ids: dict[str, set[Any]] = {
        D_A: {item.image_id for item in data.dev.half(D_A)},
        D_B: {item.image_id for item in data.dev.half(D_B)},
        FIT_SET: {cell.image_id for cell in data.fitting},
        T1_SET: {item["image_id"] for item in data.t1.items},
        T3_SET: {item["image_id"] for item in data.t3.items},
    }
    return sum(len(ids[name]) for name in names) + p5_decision.T2_ITEMS


def _required(path: pathlib.Path, stage: str) -> dict[str, Any]:
    """Reads a record an earlier stage writes.

    Raises:
        ValueError: The record is missing; the message names the stage.
    """
    if not path.is_file():
        raise ValueError(f"No record at {path}: run --stage {stage} first")
    return _read_json(path)


def _smoke(out_dir: pathlib.Path) -> dict[str, Any]:
    return _required(out_dir / SMOKE_FILE, "smoke")


def stage_projection(
    stage: str, data: StepBData, out_dir: pathlib.Path, work_dir: pathlib.Path
) -> float:
    """Projects the L4 hours a stage still needs.

    A stage whose result exists projects 0; images are counted by their
    identifiers, no bytes are read. replay and smoke have fixed estimates.
    b0 scales the images it embeds (D_a, D_b, the fitting set, T1, T3, T2)
    by the smoke run's images per second. eval is 0 when F is empty; else
    each guard record still missing (B0 and every arm in F) counts a third
    of the guards' 2 h, and each arm in F without its endpoint record
    counts the images of D_b, T1, T3 and T2. train is the unfinished share
    of each arm's 8 h. cd-dm is 0 when no arm passes or its record matches
    the decision; else each of CD and DM without its record counts the
    selected arm's best step, less the steps it has saved, over the arm's
    r.

    Args:
        stage: The stage.
        data: The step-B inputs.
        out_dir: `results/phase5-step-b/`.
        work_dir: Step-B cache directory.

    Returns:
        The projected hours.

    Raises:
        ValueError: A stage runs before a record it reads exists (smoke
            for b0 and train, the train records for eval, the decision
            for cd-dm).
    """
    if stage == "replay":
        return 0.0 if (out_dir / REPLAY_FILE).is_file() else REPLAY_HOURS
    if stage == "smoke":
        return 0.0 if (out_dir / SMOKE_FILE).is_file() else SMOKE_HOURS
    if stage == "cd-dm":
        return _cd_dm_projection(out_dir, work_dir)
    if stage == "eval":
        return _eval_projection(data, out_dir)
    smoke = _smoke(out_dir)
    if stage == "train":
        return sum(
            0.0
            if (out_dir / f"{arm}.json").is_file()
            else train_projection(
                work_dir / CHECKPOINTS_DIR / arm,
                int(smoke["arms"][arm]["steps_per_configuration"]),
            )
            for arm in ARMS
        )
    if (out_dir / B0_FILE).is_file():
        return 0.0
    images = _set_images(data, (D_A, D_B, FIT_SET, T1_SET, T3_SET))
    return images / float(smoke["images_per_second"]) / 3600.0


def _eval_projection(data: StepBData, out_dir: pathlib.Path) -> float:
    if (out_dir / DECISION_FILE).is_file():
        return 0.0
    family = [
        arm
        for arm in ARMS
        if _reached(_required(out_dir / f"{arm}.json", "train"))
    ]
    if not family:
        return 0.0
    share = GUARDS_HOURS / (1 + len(ARMS))
    guard_hours = share * sum(
        not (out_dir / f"{model}{GUARDS_SUFFIX}").is_file()
        for model in (B0, *family)
    )
    pending = sum(
        not (out_dir / f"{arm}{ENDPOINTS_SUFFIX}").is_file() for arm in family
    )
    if not pending:
        return guard_hours
    images = _set_images(data, (D_B, T1_SET, T3_SET))
    per_second = float(_smoke(out_dir)["images_per_second"])
    return guard_hours + pending * images / per_second / 3600.0


def _cd_dm_projection(out_dir: pathlib.Path, work_dir: pathlib.Path) -> float:
    decided = _required(out_dir / DECISION_FILE, "eval")
    path = out_dir / CD_DM_FILE
    if path.is_file() and _read_json(path).get("inputs", {}).get(
        "decision"
    ) == json.loads(json.dumps(decided.get("inputs"))):
        return 0.0
    arm = decided["selected"]
    if arm is None:
        return 0.0
    record = _read_json(out_dir / f"{arm}.json")
    best = int(record["configurations"][record["chosen"]]["best_step"])
    steps = 0
    for name in CD_RUNS:
        if (out_dir / f"{name}.json").is_file():
            continue
        state = work_dir / CHECKPOINTS_DIR / name / pt.STATE_FILE
        steps += best - (_saved_step(state) if state.is_file() else 0)
    rate = float(_smoke(out_dir)["arms"][arm]["steps_per_hour"])
    return steps / rate


def run(
    args: argparse.Namespace,
    *,
    data: StepBData | None = None,
    load: BaseLoader | None = None,
    score_guards: GuardScorer | None = None,
) -> int:
    """Runs one stage of `clipfam phase5-step-b` under the budget cap.

    Every stage resumes from what it wrote, and its measured wall hours are
    recorded in `budget.json` against `--cap-hours`, even when it fails.

    Args:
        args: Options from `configure_parser`.
        data: The step-B inputs; read from the result files when None.
        load: Loads a fresh base; `phase5_run.load_encoder` when None.
        score_guards: The guard scorer; `guard_scorer` when None.

    Returns:
        0 when the stage finished.

    Raises:
        BudgetExceededError: The stage's projection exceeds the remaining
            cap.
        IntegrityError: A record or cache was made from other inputs.
        ValueError: A stage runs before the one it reads.
    """
    out_dir = args.results_dir / STEP_B_RUN
    work_dir = args.cache_dir / WORK_DIR
    replay_dir = work_dir / REPLAY_DIR
    inputs = step_b_data(args) if data is None else data
    budget = Budget(out_dir / BUDGET_FILE, args.cap_hours)
    projected = stage_projection(args.stage, inputs, out_dir, work_dir)
    budget.check(args.stage, projected)
    fixes = int(inputs.step_a_record(inputs.base.name)["loader_fixes"])
    if load is None:
        load = functools.partial(
            phase5_run.load_encoder,
            inputs.base,
            fixes,
            device=args.device,
            batch_size=args.batch_size,
        )
    settings = pt.TrainSettings(
        form=inputs.base.loss_form,
        micro_blocks=args.micro_blocks,
        micro_replay=args.micro_replay,
        device=torch.device(args.device),
        grad_checkpointing=args.grad_checkpointing,
    )

    full_pool = functools.cache(lambda: ReplayPool(replay_dir))

    def make_source(
        handle: models.ModelHandle, replay: ReplayPool | None = None
    ) -> BatchSource:
        return BatchSource(
            training=inputs.training(),
            replay=full_pool() if replay is None else replay,
            read_coco=inputs.read_coco,
            preprocess=handle.preprocess,
            tokenize=handle.tokenizer,
        )

    with budget.stage(args.stage, projected):
        _run_stage(
            args,
            inputs,
            load=load,
            identity=_identity(inputs, base_pins(inputs.base, fixes)),
            score_guards=score_guards,
            settings=settings,
            make_source=make_source,
            full_pool=full_pool,
            out_dir=out_dir,
            work_dir=work_dir,
        )
    _LOG.info(
        "Stage %s done; %.2f of %g L4 h spent",
        args.stage,
        budget.spent,
        budget.cap_hours,
    )
    return 0


def base_pins(base: reg.Phase5Encoder, loader_fixes: int) -> dict[str, str]:
    """Returns the base's pins as `phase5_run.load_encoder` gives them.

    The pins are computed from the registry and the installed open_clip
    version, so no weights are loaded.

    Args:
        base: The base chosen in step A.
        loader_fixes: Its manual loader fixes, from its step-A record.

    Returns:
        The checkpoint pin and the preprocessing identity.
    """
    return {
        "checkpoint_pin": phase5_run.loader_pin(base.spec, loader_fixes),
        "preprocess": phase4_run.preprocess_id(
            importlib.metadata.version("open-clip-torch")
        ),
    }


def _identity(data: StepBData, pins: Mapping[str, str]) -> dict[str, Any]:
    return {
        "base": data.base.name,
        "step_a": _fingerprint(data.step_a),
        **pins,
    }


def _run_stage(
    args: argparse.Namespace,
    data: StepBData,
    *,
    load: BaseLoader,
    identity: Mapping[str, Any],
    score_guards: GuardScorer | None,
    settings: pt.TrainSettings,
    make_source: SourceMaker,
    full_pool: Callable[[], ReplayPool],
    out_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> None:
    replay_dir = work_dir / REPLAY_DIR

    def trained() -> dict[str, Any]:
        return {
            **identity,
            "settings": settings_record(settings),
            "batch_size": args.batch_size,
            "replay": full_pool().fingerprint,
        }

    if args.stage == "replay":
        sources = phase5_data.DEFAULT_SOURCES

        def save_training_images() -> int:
            images = sampler.required_images(data.training())
            instances = devsplit.read_instances(
                sources.fetch(sources.coco_files[0])
            )
            phase5_data.save_coco_images(
                images, instances, sources, args.data_dir / "coco"
            )
            return len(images)

        run_replay(
            references=replay.load_references(
                args.cache_dir,
                args.results_dir / phase4_run.FETCH_RUN,
                args.results_dir / phase5_run.SPLIT_RUN,
            ),
            replay_dir=replay_dir,
            out_dir=out_dir,
            shards=replay.hub_shards,
            open_shard=replay.hub_opener(),
            workers=args.workers,
            save_training_images=save_training_images,
        )
    elif args.stage == "smoke":
        run_smoke(
            load=load,
            make_source=make_source,
            d_a=dev_set(data.dev, D_A, data.read_coco),
            settings=settings,
            batch_size=args.batch_size,
            out_dir=out_dir,
            inputs=trained(),
            seconds=SMOKE_SECONDS,
        )
    elif args.stage == "b0":
        run_b0(
            load=load,
            data=data,
            work_dir=work_dir,
            out_dir=out_dir,
            inputs=identity,
        )
    elif args.stage == "train":
        smoke_inputs = trained()
        smoke = _kept(out_dir / SMOKE_FILE, smoke_inputs)
        if smoke is None:
            raise ValueError(
                f"No smoke record in {out_dir}: run --stage smoke first"
            )
        b0 = _kept(out_dir / B0_FILE, identity)
        if b0 is None:
            raise ValueError(f"No b0 record in {out_dir}: run --stage b0 first")
        comparator = b0["comparator"]
        d_a = dev_set(data.dev, D_A, data.read_coco)
        for arm in ARMS:
            run_train(
                arm=arm,
                load=load,
                make_source=make_source,
                d_a=d_a,
                settings=settings,
                batch_size=args.batch_size,
                smoke=smoke,
                comparator=comparator,
                work_dir=work_dir,
                out_dir=out_dir,
                inputs={
                    **smoke_inputs,
                    "steps": smoke["arms"][arm]["steps_per_configuration"],
                    "comparator": comparator,
                },
            )
    elif args.stage == "eval":
        run_eval(
            data=data,
            load=load,
            score_guards=score_guards or guard_scorer(work_dir),
            work_dir=work_dir,
            out_dir=out_dir,
        )
    else:
        run_cd_dm(
            data=data,
            load=load,
            make_source=make_source,
            replay=lambda exclude: ReplayPool(replay_dir, exclude),
            settings=settings,
            batch_size=args.batch_size,
            work_dir=work_dir,
            out_dir=out_dir,
        )
