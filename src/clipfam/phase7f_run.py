"""Phase 7 Stage 7F runner: merge weights of saved adapters, scored in full.

Executable via `python -m clipfam.phase7f_run --stage <stage>`:
  - `sweep`: Scores all 54 pairs of merge weights of one saved Stage 7E
    adapter (`--arm`) on ImageNet, Flickr30k, PixMo-Count and CountBench, and
    with `--dev` also on the outside checks. Image vectors depend only on the
    image weight and caption vectors only on the text weight, so 9 image
    passes and 6 caption passes give every pair.
  - `reach`: Applies the stop rule of the representative run to one sweep.
  - `select`: Selects weights with the outside checks for the three seeds of
    one recipe and applies the seed rule.
  - `vismin`: Scores the public VisMin CLIP L/14 with both activations.
  - `train`: Trains one Stage 7F arm (`--arm`) with the Stage 7E trainer and
    writes it next to the Stage 7E arms.
  - `cause`: Applies the stop rule of the two DFN-2B runs with one loss each.
  - `arm`: Applies the stop rule of one new CLIP L/14 arm.

Stage 7F is post hoc. Its rules live in `analysis/phase7f_decision.py` and
were committed before any run. TallyQA-VG is never loaded.
"""

import argparse
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import csv
import dataclasses
import gc
import itertools
import json
import logging
import pathlib
from typing import Any
from typing import cast
import zipfile

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch
from torch import nn

from clipfam import embed
from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_data
from clipfam import phase5_guards as guards
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_run
from clipfam import phase6_train_run as p6_train
from clipfam import phase7c_run as run7c
from clipfam import phase7e_lora as lora7e
from clipfam import phase7e_run as run7e
from clipfam.analysis import _arrays
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7f_decision as rules

_LOG = logging.getLogger(__name__)

STAGE7F_DIR = pathlib.Path("results/phase7-stage7f")
IMAGENET_DIR = pathlib.Path("data/phase5/imagenet")
VISMIN = "vismin-l14"
VISMIN_ACTIVATIONS: Mapping[str, str] = {
    "quickgelu": "ViT-L-14-quickgelu",
    "gelu": "ViT-L-14",
}
"""The activation of the original CLIP and that of the VisMin model card."""
MAX_REPLAY_ITEMS: Mapping[str, int] = {
    rules.IMAGENET_TEST: 10,
    rules.FLICKR_TEST: 10,
    rules.PIXMO: run7c.MAX_REPLAY_DIFFERENCE,
    rules.COUNTBENCH: run7c.MAX_REPLAY_DIFFERENCE,
}
"""Largest difference in items from the scores that Stage 7E recorded."""
_FLICKR_30K = "nlphuji/flickr30k"
_FLICKR_30K_REVISION = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
FLICKR_30K_FILES = tuple(
    phase3_registry.HubFile(
        _FLICKR_30K, _FLICKR_30K_REVISION, name, size, sha256, "dataset"
    )
    for name, size, sha256 in (
        (
            "flickr30k-images.zip",
            4_390_240_817,
            "2ce2420c0d17f0531deaa89ac657b4d5067ec519da16ff1ea12acbf5619c7391",
        ),
        (
            "flickr_annotations_30k.csv",
            12_896_305,
            "395990db603ab8bafd5c7ab2746b22058bb1e75b78b3eb56ad755931364ac137",
        ),
    )
)
"""All Flickr30k images and the captions with their split."""

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True, eq=False)
class Task:
    """One set that a pair of image and caption vectors is scored on.

    Attributes:
        name: Set name, a key of the rules.
        images: Returns the decoded images in order.
        n_images: Number of images.
        embed_texts: Returns the unit text vectors of one encoder.
        correct: Marks the correct items from unit image and text vectors.
    """

    name: str
    images: Callable[[], Iterable[Image.Image]]
    n_images: int
    embed_texts: Callable[[pipe.Encoder], FloatArray]
    correct: Callable[[FloatArray, FloatArray], BoolArray]


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unit(vectors: npt.NDArray[Any]) -> FloatArray:
    return _arrays.unit_rows(np.asarray(vectors, dtype=np.float64))


def imagenet_task(name: str, rows: Sequence[parity.ValidationRow]) -> Task:
    """Builds an ImageNet zero-shot task with the 80 OpenAI templates.

    Args:
        name: Set name.
        rows: The images with their labels.

    Returns:
        The task.
    """
    labels = np.array([row.label for row in rows])
    return Task(
        name=name,
        images=lambda: (p4.decode_rgb(row.image) for row in rows),
        n_images=len(rows),
        embed_texts=lambda encoder: parity.classifier_weights(
            encoder, embed.ENSEMBLE_TEMPLATES
        ),
        correct=lambda x, w: np.asarray(
            np.argmax(x @ w.T, axis=1) == labels, dtype=np.bool_
        ),
    )


def flickr_task(
    name: str,
    entries: Sequence[guards.FlickrImage],
    images_zip: pathlib.Path,
    prefix: str,
) -> Task:
    """Builds a text-to-image retrieval task; an item is a caption.

    Args:
        name: Set name.
        entries: Images with their captions.
        images_zip: Archive of the images.
        prefix: Folder of the images inside the archive.

    Returns:
        The task.
    """
    captions = [caption for entry in entries for caption in entry.captions]
    own = np.repeat(
        np.arange(len(entries)), [len(entry.captions) for entry in entries]
    )

    def images() -> Iterator[Image.Image]:
        with zipfile.ZipFile(images_zip) as archive:
            for entry in entries:
                yield p4.decode_rgb(archive.read(prefix + entry.filename))

    return Task(
        name=name,
        images=images,
        n_images=len(entries),
        embed_texts=lambda encoder: _unit(encoder.embed_texts(captions)),
        correct=lambda x, t: guards.text_to_image_hits(x, t, own),
    )


def counting_task(
    name: str,
    control: run7c.ControlSet,
    wording: str,
    keep: BoolArray | None = None,
) -> Task:
    """Builds a nine-way counting task from a control set.

    Args:
        name: Set name.
        control: The set.
        wording: Caption wording of `control.variants`.
        keep: Items to score; None scores all.

    Returns:
        The task.
    """
    swap = control.variants[wording]
    kept = np.ones(len(swap.truth), dtype=np.bool_) if keep is None else keep

    def correct(x: FloatArray, t: FloatArray) -> BoolArray:
        picked = ctl.item_cosines(swap, x @ t.T).argmax(axis=1)
        right = picked + int(ctl.COUNTS[0]) == np.asarray(swap.truth)
        return np.asarray(right[kept], dtype=np.bool_)

    return Task(
        name=name,
        images=control.images,
        n_images=control.rows,
        embed_texts=lambda encoder: _unit(
            encoder.embed_texts(list(swap.texts))
        ),
        correct=correct,
    )


def read_flickr_split(
    listing: pathlib.Path, split: str
) -> tuple[guards.FlickrImage, ...]:
    """Reads one split of the full Flickr30k annotation file.

    Args:
        listing: The pinned `flickr_annotations_30k.csv`.
        split: `train`, `val` or `test`.

    Returns:
        The images of the split in file order.

    Raises:
        ValueError: The split is empty.
    """
    with listing.open(encoding="utf-8", newline="") as handle:
        entries = tuple(
            guards.FlickrImage(row["filename"], tuple(json.loads(row["raw"])))
            for row in csv.DictReader(handle)
            if row["split"] == split
        )
    if not entries:
        raise ValueError(f"{listing} has no {split} images")
    return entries


def imagenet_dev_rows(labels: npt.ArrayLike, per_class: int = 10) -> list[int]:
    """Returns validation rows that the 10,000-image test never uses.

    Args:
        labels: Class index of every validation row.
        per_class: Images per class of the test subset and of this one.

    Returns:
        The next `per_class` rows of each class, in dataset order.
    """
    n_classes = int(np.max(np.asarray(labels))) + 1
    test = parity.parity_subset(labels, per_class, n_classes=n_classes)
    both = parity.parity_subset(labels, 2 * per_class, n_classes=n_classes)
    return [int(row) for row in np.setdiff1d(both, test)]


def paper_tasks(imagenet_dir: pathlib.Path = IMAGENET_DIR) -> list[Task]:
    """Builds the retention tests and the two counting tests of the paper."""
    flickr_zip, flickr_csv = (
        phase5_data.DEFAULT_SOURCES.fetch(pin)
        for pin in phase5_data.FLICKR_FILES
    )
    return [
        imagenet_task(
            rules.IMAGENET_TEST,
            phase5_run.ImageNetSubsets(imagenet_dir).rows(
                phase5_run.FULL_CHECK
            ),
        ),
        flickr_task(
            rules.FLICKR_TEST,
            guards.read_flickr_listing(flickr_csv),
            flickr_zip,
            phase5_data.FLICKR_PREFIX,
        ),
        *counting_tasks(),
    ]


def counting_tasks() -> list[Task]:
    """Builds PixMo-Count without overlapping images, and CountBench."""
    shards, items = run7c.fetch_pixmo()
    overlap = run7c._read_json(run7c.STAGE7C_DIR / run7c.OVERLAP_FILE)
    removed = set(overlap["removed_image_sha256"])
    keep = np.array([item.image_sha256 not in removed for item in items])
    return [
        counting_task(
            rules.PIXMO,
            run7c._pixmo_control(shards, items),
            ctl.PRIMARY_TEMPLATE,
            keep,
        ),
        counting_task(rules.COUNTBENCH, run7c._t2_control(), ctl.READOUT),
    ]


def dev_tasks() -> list[Task]:
    """Builds the outside checks: other ImageNet and Flickr30k images."""
    images_zip, listing = (
        phase5_data.DEFAULT_SOURCES.fetch(pin) for pin in FLICKR_30K_FILES
    )
    wanted = imagenet_dev_rows(parity.read_labels())
    return [
        imagenet_task(
            rules.IMAGENET_DEV, tuple(parity.iter_validation(wanted))
        ),
        flickr_task(
            rules.FLICKR_DEV,
            read_flickr_split(listing, "val"),
            images_zip,
            "flickr30k-images/",
        ),
    ]


def preprocess_all(
    task: Task,
    preprocess: Callable[[Image.Image], torch.Tensor],
    *,
    workers: int = 8,
    chunk: int = 256,
) -> torch.Tensor:
    """Preprocesses the images of a task once, for every image weight.

    Args:
        task: The task.
        preprocess: Image transform of the encoder.
        workers: Threads.
        chunk: Decoded images held at a time.

    Returns:
        The stacked inputs, in image order.

    Raises:
        ValueError: The task yields another number of images than it states.
    """
    out: list[torch.Tensor] = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for batch in itertools.batched(task.images(), chunk):
            out.extend(pool.map(preprocess, batch))
    if len(out) != task.n_images:
        raise ValueError(
            f"{task.name}: {len(out)} images, expected {task.n_images}"
        )
    return torch.stack(out)


def score_grid(
    tasks: Sequence[Task],
    *,
    set_weights: Callable[[float, float], None],
    embed_pixels: Callable[[torch.Tensor], npt.NDArray[Any]],
    encoder: pipe.Encoder,
    pixels: Mapping[str, torch.Tensor],
    grid_vis: Sequence[float],
    grid_text: Sequence[float],
) -> dict[tuple[float, float], dict[str, BoolArray]]:
    """Scores every pair of merge weights on every task.

    Args:
        tasks: The tasks.
        set_weights: Sets the image and text weight of the live adapters.
        embed_pixels: Returns raw image vectors of preprocessed images.
        encoder: The same model, for captions.
        pixels: Preprocessed images per task.
        grid_vis: Image weights.
        grid_text: Text weights.

    Returns:
        The correct items per task, by `(image weight, text weight)`.
    """
    text_x: dict[float, dict[str, FloatArray]] = {}
    for alpha_text in grid_text:
        set_weights(0.0, alpha_text)
        text_x[alpha_text] = {t.name: t.embed_texts(encoder) for t in tasks}
        _LOG.info("captions done for text weight %s", alpha_text)
    scored: dict[tuple[float, float], dict[str, BoolArray]] = {}
    for alpha_vis in grid_vis:
        set_weights(alpha_vis, 0.0)
        image_x = {t.name: _unit(embed_pixels(pixels[t.name])) for t in tasks}
        for alpha_text in grid_text:
            scored[alpha_vis, alpha_text] = {
                t.name: t.correct(image_x[t.name], text_x[alpha_text][t.name])
                for t in tasks
            }
        _LOG.info("images done for image weight %s", alpha_vis)
    return scored


def check_replay(
    counts: Mapping[str, int], recorded: Mapping[str, int], what: str
) -> None:
    """Compares counts with the ones that Stage 7E recorded.

    Args:
        counts: Correct items per set.
        recorded: Recorded correct items per set.
        what: Name of the model for the message.

    Raises:
        ValueError: A count differs by more than `MAX_REPLAY_ITEMS`.
    """
    for name, want in recorded.items():
        if abs(counts[name] - want) > MAX_REPLAY_ITEMS[name]:
            raise ValueError(
                f"{what}: {name} is {counts[name]}, recorded {want}"
            )


def recorded_counts(
    model: str, stage7e_dir: pathlib.Path = run7e.STAGE7E_DIR
) -> dict[str, int]:
    """Reads the test counts of a base or arm from the Stage 7E records.

    Args:
        model: A base or arm name of Stage 7E.
        stage7e_dir: Stage 7E results directory.

    Returns:
        Correct items per test set.
    """
    if model in run7e.SUPPORTED_BASES:
        path = stage7e_dir / "base" / f"{model}.json"
    else:
        path = stage7e_dir / "arms" / model / "eval_merged.json"
    scores = run7c._read_json(path)["scores"]
    table = run7c._read_json(stage7e_dir / run7e.CONTROLS_FILE)["models"]
    pixmo = table[model]["pixmo_count"]["primary_metrics"]["correct"]
    return {
        rules.IMAGENET_TEST: int(scores["imagenet_10k"]["n_correct"]),
        rules.FLICKR_TEST: int(scores["flickr_1k"]["n_hits"]),
        rules.COUNTBENCH: int(scores["t2"]["correct"]),
        rules.PIXMO: int(pixmo),
    }


def _embed_pixels(
    model: Any, device: str, batch_size: int
) -> Callable[[torch.Tensor], npt.NDArray[Any]]:
    def run(pixels: torch.Tensor) -> npt.NDArray[Any]:
        with torch.inference_mode():
            return np.concatenate(
                [
                    model.encode_image(batch.to(device), normalize=False)
                    .float()
                    .cpu()
                    .numpy()
                    for batch in torch.split(pixels, batch_size)
                ]
            )

    return run


def run_sweep(
    arm_name: str,
    adapter: pathlib.Path,
    *,
    tasks: Sequence[Task],
    out_dir: pathlib.Path = STAGE7F_DIR,
    stage7e_dir: pathlib.Path = run7e.STAGE7E_DIR,
    step: int | None = None,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores the weight grid of one saved adapter.

    The frozen pair, and for a Stage 7E arm the pair that Stage 7E selected,
    must reproduce their recorded scores, else nothing is written.

    Args:
        arm_name: Stage 7E or 7F arm.
        adapter: The arm's `adapter-step-*.pt` of the step to score.
        tasks: The sets to score.
        out_dir: Stage 7F results directory.
        stage7e_dir: Stage 7E results directory.
        step: Training step; the selected step when None.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The record written to `sweeps/<arm_name>.json`, with the step in the
        name when it is not the selected one. The correct items of every pair
        go to `scores/` under the same name.

    Raises:
        ValueError: The adapter is of another arm or step, or a recorded
            score is not reproduced.
    """
    wise = run7c._read_json(stage7e_dir / "arms" / arm_name / "wise_ft.json")
    selected_step = int(wise["selected_checkpoint_step"])
    step = selected_step if step is None else step
    state = torch.load(adapter, map_location="cpu", weights_only=True)
    if (
        f"{step:05d}" not in adapter.name
        or state["run_name"] != arm_name
        or int(state["checkpoint_step"]) != step
    ):
        raise ValueError(f"{adapter} is not step {step} of {arm_name}")
    base_name = lora7e.ARMS_BY_NAME[arm_name].base_name
    loaded, _ = run7e.load_stage7e_base(
        base_name, device=device, batch_size=batch_size
    )
    handle_model = p6_train._require_open_clip_handle(loaded, base_name)
    model = cast(nn.Module, handle_model.model)
    handle = lora7e.apply_native_clip_lora(
        model,
        rank=int(state["meta"]["rank"].item()),
        alpha=float(state["meta"]["alpha"].item()),
        adapt_text=lora7e.has_text_lora(state),
    )
    model.eval()

    def set_weights(alpha_vis: float, alpha_text: float) -> None:
        lora7e.apply_native_wise_ft(
            model, handle, state, alpha_vis=alpha_vis, alpha_text=alpha_text
        )

    grid = next(
        sweep["grid"]
        for sweep in wise["sweeps"]
        if int(sweep["checkpoint_step"]) == step
    )
    dev = {(p["alpha_vis"], p["alpha_text"]): p["metrics"] for p in grid}
    scored = score_grid(
        tasks,
        set_weights=set_weights,
        embed_pixels=_embed_pixels(model, device, batch_size),
        encoder=loaded.towers,
        pixels={
            t.name: preprocess_all(t, handle_model.preprocess) for t in tasks
        },
        grid_vis=sorted({pair[0] for pair in dev}),
        grid_text=sorted({pair[1] for pair in dev}),
    )
    counts = {
        pair: {name: int(right.sum()) for name, right in by_task.items()}
        for pair, by_task in scored.items()
    }
    chosen = (wise["selected"]["alpha_vis"], wise["selected"]["alpha_text"])
    names = {t.name for t in tasks}
    known = [((0.0, 0.0), base_name)]
    if step == selected_step and arm_name in run7e.ALL_MODELS:
        known.append((chosen, arm_name))
    for pair, model_name in known:
        recorded = recorded_counts(model_name, stage7e_dir)
        check_replay(
            counts[pair],
            {name: n for name, n in recorded.items() if name in names},
            model_name,
        )
    record = {
        "post_hoc": True,
        "arm": arm_name,
        "base_name": base_name,
        "checkpoint_step": step,
        "selected_step": selected_step,
        "stage7e_selected": list(chosen),
        "items": {
            name: int(right.size) for name, right in scored[0.0, 0.0].items()
        },
        "frozen": counts[0.0, 0.0],
        "points": [
            {
                "alpha_vis": pair[0],
                "alpha_text": pair[1],
                "correct": counts[pair],
                **{
                    key: dev[pair][key]
                    for key in ("d_nat_top1", "d_b_top1", "d_b_rho")
                },
            }
            for pair in sorted(scored)
        ],
    }
    pairs = sorted(scored)
    name = sweep_name(arm_name, None if step == selected_step else step)
    run7c._write_arrays(
        out_dir / "scores" / f"{name}.npz",
        {
            "pairs": np.array(pairs),
            **{
                name: np.stack([scored[pair][name] for pair in pairs])
                for name in sorted(names)
            },
        },
    )
    run7c._write_json(out_dir / "sweeps" / f"{name}.json", record)
    return record


def sweep_name(arm_name: str, step: int | None = None) -> str:
    """Returns the file stem of a sweep; `step` None is the selected step."""
    return arm_name if step is None else f"{arm_name}-step{step:05d}"


def _correct_at(
    record: Mapping[str, Any], pair: Sequence[float], name: str
) -> int:
    return next(
        int(point["correct"][name])
        for point in record["points"]
        if [point["alpha_vis"], point["alpha_text"]] == list(pair)
    )


def run_cause(
    seed: int = 1, step: int = 400, out_dir: pathlib.Path = STAGE7F_DIR
) -> dict[str, object]:
    """Applies the stop rule of the two DFN-2B runs with one loss each.

    Args:
        seed: Training seed.
        step: Training step, scored with unscaled adapters.
        out_dir: Stage 7F results directory.

    Returns:
        The verdict written to `cause-seed<seed>.json`.
    """
    correct: dict[str, int] = {}
    record: dict[str, Any] = {}
    for family in ("reponly", "norep"):
        arm = f"p7f-dfn-{family}-seed{seed}"
        paths = [
            out_dir / "sweeps" / f"{sweep_name(arm, s)}.json"
            for s in (None, step)
        ]
        record = next(
            r
            for r in (run7c._read_json(p) for p in paths if p.is_file())
            if r["checkpoint_step"] == step
        )
        correct[family] = _correct_at(record, (1.0, 1.0), rules.IMAGENET_TEST)
    verdict = rules.cause_verdict(
        record["frozen"][rules.IMAGENET_TEST],
        correct["reponly"],
        correct["norep"],
        record["items"][rules.IMAGENET_TEST],
    )
    run7c._write_json(out_dir / f"cause-seed{seed}.json", verdict)
    return verdict


def run_arm(
    arm_name: str, out_dir: pathlib.Path = STAGE7F_DIR
) -> dict[str, object]:
    """Applies the stop rule of one new CLIP L/14 arm.

    Args:
        arm_name: Stage 7F arm with a finished sweep.
        out_dir: Stage 7F results directory.

    Returns:
        The verdict written to `arm-<arm_name>.json`.
    """
    record = run7c._read_json(out_dir / "sweeps" / f"{arm_name}.json")
    verdict = rules.arm_verdict(
        _correct_at(record, record["stage7e_selected"], rules.COUNTBENCH)
    )
    run7c._write_json(out_dir / f"arm-{arm_name}.json", verdict)
    return verdict


def _points(record: Mapping[str, Any]) -> list[rules.WeightPoint]:
    return [rules.WeightPoint(**point) for point in record["points"]]


def run_reach(
    arm_name: str, out_dir: pathlib.Path = STAGE7F_DIR
) -> dict[str, object]:
    """Applies the stop rule of the representative run to one sweep.

    Args:
        arm_name: Stage 7E arm with a finished sweep.
        out_dir: Stage 7F results directory.

    Returns:
        The verdict written to `reach-<arm_name>.json`.
    """
    record = run7c._read_json(out_dir / "sweeps" / f"{arm_name}.json")
    verdict = rules.reach_verdict(
        _points(record), record["frozen"], record["items"]
    )
    run7c._write_json(out_dir / f"reach-{arm_name}.json", verdict)
    return verdict


def run_select(
    recipe: str,
    seeds: Sequence[int] = (1, 2, 3),
    out_dir: pathlib.Path = STAGE7F_DIR,
) -> dict[str, Any]:
    """Selects weights with the outside checks and applies the seed rule.

    Args:
        recipe: Arm name without its seed, such as `p7e-dfn-core`.
        seeds: Training seeds.
        out_dir: Stage 7F results directory.

    Returns:
        The record written to `select-<recipe>.json`.
    """
    selected: list[rules.WeightPoint] = []
    record: dict[str, Any] = {}
    for seed in seeds:
        record = run7c._read_json(
            out_dir / "sweeps" / f"{recipe}-seed{seed}.json"
        )
        selected.append(
            rules.select_guarded(
                _points(record), record["frozen"], record["items"]
            )
        )
    out = {
        "post_hoc": True,
        "recipe": recipe,
        "items": record["items"],
        "frozen": record["frozen"],
        "selected": [dataclasses.asdict(point) for point in selected],
        **rules.seeds_verdict(selected, record["frozen"], record["items"]),
    }
    run7c._write_json(out_dir / f"select-{recipe}.json", out)
    return out


def run_vismin(
    *,
    tasks: Sequence[Task],
    out_dir: pathlib.Path = STAGE7F_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores the public VisMin weights with both activation functions.

    Args:
        tasks: The sets to score, ImageNet among them.
        out_dir: Stage 7F results directory.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The record written to `vismin.json`.
    """
    entry = p5_reg.ENCODERS[VISMIN]
    correct: dict[str, dict[str, int]] = {}
    for activation, architecture in VISMIN_ACTIVATIONS.items():
        loaded = phase5_run.load_encoder(
            dataclasses.replace(
                entry,
                spec=dataclasses.replace(entry.spec, architecture=architecture),
            ),
            0,
            device=device,
            batch_size=batch_size,
        )
        correct[activation] = {
            t.name: int(
                t.correct(
                    _unit(loaded.towers.embed_images(t.images())),
                    t.embed_texts(loaded.towers),
                ).sum()
            )
            for t in tasks
        }
        del loaded
        _free_memory()
    top1 = {
        name: 100.0 * counts[rules.IMAGENET_TEST] / phase5_run.FULL_CHECK
        for name, counts in correct.items()
    }
    record = {
        "post_hoc": True,
        "correct": correct,
        "imagenet_top1": top1,
        "published_top1": rules.VISMIN_PUBLISHED_TOP1,
        "activation": rules.vismin_verdict(top1),
    }
    run7c._write_json(out_dir / "vismin.json", record)
    return record


def build_parser() -> argparse.ArgumentParser:
    """Builds the command line of the stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "sweep",
            "reach",
            "select",
            "vismin",
            "train",
            "cause",
            "arm",
        ),
        required=True,
    )
    parser.add_argument("--arm", action="append", default=[])
    parser.add_argument("--recipe", default="p7e-dfn-core")
    parser.add_argument(
        "--adapters", type=pathlib.Path, default=pathlib.Path("adapters")
    )
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one stage and logs its record.

    Args:
        argv: Command line, without the program name.

    Returns:
        The exit code.
    """
    logging.basicConfig(level=logging.INFO)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage in ("sweep", "reach", "train", "arm") and not args.arm:
        parser.error(f"--stage {args.stage} needs --arm")
    if args.stage == "sweep":
        tasks = paper_tasks() + (dev_tasks() if args.dev else [])
        for arm in args.arm:
            wise = run7c._read_json(
                run7e.STAGE7E_DIR / "arms" / arm / "wise_ft.json"
            )
            step = int(args.step or wise["selected_checkpoint_step"])
            run_sweep(
                arm,
                args.adapters / arm / f"adapter-step-{step:05d}.pt",
                tasks=tasks,
                step=step,
                device=args.device,
                batch_size=args.batch_size,
            )
            _free_memory()
            _LOG.info("sweep of %s done", arm)
    elif args.stage == "reach":
        for arm in args.arm:
            _LOG.info("reach %s: %s", arm, json.dumps(run_reach(arm)))
    elif args.stage == "train":
        for arm in args.arm:
            run7e.run_train_arm(
                arm, device=args.device, eval_batch_size=args.batch_size
            )
    elif args.stage == "cause":
        _LOG.info("cause: %s", json.dumps(run_cause(args.seed)))
    elif args.stage == "arm":
        for arm in args.arm:
            _LOG.info("arm %s: %s", arm, json.dumps(run_arm(arm)))
    elif args.stage == "select":
        _LOG.info("select: %s", json.dumps(run_select(args.recipe)))
    else:
        record = run_vismin(
            tasks=paper_tasks(),
            device=args.device,
            batch_size=args.batch_size,
        )
        _LOG.info("vismin: %s", json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
