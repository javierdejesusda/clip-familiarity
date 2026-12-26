"""Phase 7 Stage 7F inference: frozen encoders, retention sets, COCO vectors.

Executable via `python -m clipfam.phase7f_inference --stage <stage>`:
  - `frozen`: Scores one large frozen encoder (`--model`) on PixMo-Count and
    CountBench with the caption of the paper.
  - `models`: Scores one frozen or tuned model of the paper (`--model`) on the
    tests of the paper and on seven more classification sets, keeps the
    correct items per image, and saves its vectors of the balanced COCO
    images and count captions for retrieval over the whole index.
  - `retention`: Applies the rule of the seven sets to the finished models.

Stage 7F is post hoc. The sets, the samples and the rule were committed before
any of these runs. TallyQA-VG is never loaded.
"""

import argparse
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
import concurrent.futures
import dataclasses
import gc
import itertools
import json
import logging
import pathlib
import tarfile
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image
import torch

from clipfam import phase3_registry
from clipfam import phase4_registry as p4
from clipfam import phase5_data
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_run
from clipfam import phase5_step_b_run as p5_b
from clipfam import phase6_registry
from clipfam import phase7_registry
from clipfam import phase7_run as run7
from clipfam import phase7c_run as run7c
from clipfam import phase7e_run as run7e
from clipfam import phase7f_run as run7f
from clipfam.analysis import phase7f_decision as rules

_LOG = logging.getLogger(__name__)

GOPT = "siglip2-gopt-384"
FROZEN_ENCODERS: tuple[str, ...] = (
    "PE-Core-G14-448",
    "metaclip2-h14-worldwide",
    "tulip-g16-384",
    "tipsv2-g14",
    "c-radiov4-h-siglip2g",
    "fg-clip2-so400m",
    "siglip2-so400m-512",
    "siglip2-so400m-384",
    "siglip2-so400m-14-378",
    "siglip2-so400m-naflex",
    "siglip2-so400m-224",
    "dfn5b-h14-378",
    "tulip-so400m-14-384",
    "tipsv2-so400m14",
    "PE-Core-L14-336",
    "mobileclip2-s4",
)
"""All frozen encoders of the paper without a PixMo-Count score yet."""
MODELS: tuple[str, ...] = (
    GOPT,
    *(f"p7c-std-lora-seed{seed}" for seed in (1, 2, 3)),
    "l14-openai",
    *(f"p7e-l14-core-seed{seed}" for seed in (1, 2, 3)),
    *(f"p7e-l14-norep-seed{seed}" for seed in (1, 2, 3)),
    "dfn-l14-dfn2b",
    *(f"p7e-dfn-core-seed{seed}" for seed in (1, 2, 3)),
)
"""The three frozen encoders and their tuned models."""
MAX_IMAGES = 5_000
"""Images per retention set; larger sets are sampled once with seed 0."""
AUDIT_DIRS = ("phase5-step-a", "phase6-audit", "phase7-audit")


@dataclasses.dataclass(frozen=True)
class WebDataset:
    """One zero-shot classification set of the CLIP benchmark collection.

    Attributes:
        name: Set name, a key of the rules.
        classnames: File with one class name per line, in label order.
        templates: File with one caption per line, `{c}` for the class.
        shards: Tar files of the test split, in order.
    """

    name: str
    classnames: phase3_registry.HubFile
    templates: phase3_registry.HubFile
    shards: tuple[phase3_registry.HubFile, ...]


def _wds(
    name: str,
    repo: str,
    revision: str,
    files: Sequence[tuple[str, int, str]],
) -> WebDataset:
    pins = tuple(
        phase3_registry.HubFile(repo, revision, path, size, sha256, "dataset")
        for path, size, sha256 in files
    )
    return WebDataset(name, pins[0], pins[1], pins[2:])


RETENTION_SETS: tuple[WebDataset, ...] = (
    _wds(
        "imagenet_v2",
        "clip-benchmark/wds_imagenetv2",
        "98e9ba6774264333352659a9eb8dc47e3c7164b1",
        (
            (
                "classnames.txt",
                11_814,
                "8800e39242cbed4c6889376e20a49cfdaf4f84a773a6686d15c3b39972ef94c4",
            ),
            (
                "zeroshot_classification_templates.txt",
                1_828,
                "639a1cf9e5e9f6bb6806145a01767bf24ea262e4311edec9db31fa73ad1a7dc5",
            ),
            (
                "test/0.tar",
                319_682_560,
                "026541bc35e800f202ed4e48ca8a407c38e1aa0855c0b31fca95da3499d4c19b",
            ),
            (
                "test/1.tar",
                319_805_440,
                "50ee1f37e00cd7a1c1d2ab5a13d782955b4a7b023788cc689a43960a53e34aac",
            ),
            (
                "test/2.tar",
                318_955_520,
                "ff6397832f9274bf3f5c188eb4a4c36c505037dc781b356cf5d89f4a084d4800",
            ),
            (
                "test/3.tar",
                324_597_760,
                "7903c7b889d6b03f94628ea969b4e7c5ae41f0710fa93da725258f5b17331b49",
            ),
        ),
    ),
    _wds(
        "imagenet_r",
        "clip-benchmark/wds_imagenet-r",
        "610f29c229d98ccba7e12ef270643cd533205abb",
        (
            (
                "classnames.txt",
                2_027,
                "2d2c64759075b9bce1b5f1435f9e9068af10cb0917236d031e8232604438f1c2",
            ),
            (
                "zeroshot_classification_templates.txt",
                1_828,
                "639a1cf9e5e9f6bb6806145a01767bf24ea262e4311edec9db31fa73ad1a7dc5",
            ),
            (
                "test/0.tar",
                554_967_040,
                "3af74f9dcc08b76b8760123f0997ddb05787c34fa291ce423493b7d9e749cfb5",
            ),
            (
                "test/1.tar",
                609_914_880,
                "6d2b7e2f20f7df3531017382b0e40456436505ce0bdb7a968c7d78551d5d399b",
            ),
            (
                "test/2.tar",
                572_037_120,
                "815e97f1ca185974892b18f97be395b4af561bd125345fb592e27c45b3f0ba0b",
            ),
            (
                "test/3.tar",
                484_792_320,
                "93ced66d77b9b305ca6e5a212097edb316b7defbf279eb7188763edc16b171a7",
            ),
        ),
    ),
    _wds(
        "cifar100",
        "clip-benchmark/wds_vtab-cifar100",
        "c181ce0341d21e40ebe4f35a8fc56dd547e20418",
        (
            (
                "classnames.txt",
                725,
                "4a53f81a8af29bb6aa646bfe2c455db1b061edfde82a39c0cfc313ef536c681b",
            ),
            (
                "zeroshot_classification_templates.txt",
                480,
                "e8982f1bdffabc5944b0897070e69e29c17d74f8fddf0bd218c366661e9d73ea",
            ),
            (
                "test/0.tar",
                14_059_520,
                "38727d7feb29dec23401bc53b58dc4e26acf560623baa55cb970b969ffc6d4de",
            ),
            (
                "test/1.tar",
                14_049_280,
                "f4e60ebcb1dafc9ebc7559fd38ae8bdf6e612fba4662dc3bdf71a8153b31ae7a",
            ),
            (
                "test/2.tar",
                14_028_800,
                "73189101de892fe0e9ba12e4838db173d76f3d35206873d89b1a8e44d3741117",
            ),
            (
                "test/3.tar",
                14_018_560,
                "77e71135f3b1330ac428810c768a2bbe76669beff772a3982a1a9f0fb111deb3",
            ),
        ),
    ),
    _wds(
        "food101",
        "clip-benchmark/wds_food101",
        "147a52fcbbb4f9d14293f9e2d821744d6883efef",
        (
            (
                "classnames.txt",
                1_184,
                "66d80317ae31bf14e31456ba7fef887a3d0b3990966cbd5211dbccbf7c118e98",
            ),
            (
                "zeroshot_classification_templates.txt",
                32,
                "d4e99563608235cfdc826372f7f14ef5cbbc864f9f8d51abfa37543e35af2c1f",
            ),
            (
                "test/0.tar",
                342_620_160,
                "7b8fc315e34d9efa30985a2e3fbe9912150287b6dd3db66b753d9e704174116f",
            ),
            (
                "test/1.tar",
                343_777_280,
                "0c0a4e962a595b8a5e8a3237e0518b872956f6eedfea673c3a261f44f833b24d",
            ),
            (
                "test/2.tar",
                338_769_920,
                "2cf2fb199815d3aa7973610e438373fe0a4cdea1a1bc5fb9ecf733ce97899b97",
            ),
            (
                "test/3.tar",
                343_787_520,
                "07d4aadba438695d19cb4ec5777ebb392f4d2ea1a39638d557a4f78143d94ad7",
            ),
            (
                "test/4.tar",
                2_928_640,
                "e9078cf9c0ebedc71757cd2b8f633c64b4fff84457eebf03ee7696d8017df189",
            ),
        ),
    ),
    _wds(
        "pets",
        "clip-benchmark/wds_vtab-pets",
        "3fbd1f21f076311402bb2bf2a9d1a04b72a4266d",
        (
            (
                "classnames.txt",
                469,
                "4637dec81b547b32c59f6c6ed93a77fcbfc3e2ecc818b329ddac7fc434f5fbd2",
            ),
            (
                "zeroshot_classification_templates.txt",
                33,
                "3e6d7739413190bb4f85026569092ac674a4b56c10b9ee682182dded263ea6f6",
            ),
            (
                "test/0.tar",
                602_183_680,
                "fe13faf42a028036df2d362fc856911204a94c4433a2bbc280e74dd99b2b3608",
            ),
            (
                "test/1.tar",
                286_801_920,
                "5eec0981e43f6fdb10478d87b31eb2dc84ed57462d1dbfaa06b4a54a8e11dbbe",
            ),
        ),
    ),
    _wds(
        "dtd",
        "clip-benchmark/wds_vtab-dtd",
        "29062156eb1fd4d076e6923f1b4960ca5de919d7",
        (
            (
                "classnames.txt",
                394,
                "b5a36bd7012d5b019f0330d9c2ed1c9ed9a92d9698368220b0e6fe25acd86367",
            ),
            (
                "zeroshot_classification_templates.txt",
                210,
                "1c2bfc27388909ab35b42d3ed2798c5af1438edb269d37bca4a12b68f5c67b9d",
            ),
            (
                "test/0.tar",
                463_400_960,
                "ac2c8095372771a97078194bcf9d4c062951e5da3a6bb8c289687eb5da2f1c38",
            ),
        ),
    ),
    _wds(
        "eurosat",
        "clip-benchmark/wds_vtab-eurosat",
        "8b9fc2f2ea9dcb1b70a56fc1ebe445492004c326",
        (
            (
                "classnames.txt",
                204,
                "4148595e47f9001c2c8ce38a02ce3afa9dc9f12c2d4ca8227507711a5957481e",
            ),
            (
                "zeroshot_classification_templates.txt",
                111,
                "27b923581dfaf073b6bf46cb4ac76aa34443c6b3640ebb19face59b059cca30d",
            ),
            (
                "test/0.tar",
                21_831_680,
                "1350ea409fcc2dca1f07dcbf43feaea7ae1f23ce667079dee39d8a4efb0df64f",
            ),
            (
                "test/1.tar",
                21_872_640,
                "1d044d31a46044b68209c12b2d7969a28dda16e72acf60341a2034405ab012e5",
            ),
            (
                "test/2.tar",
                3_481_600,
                "4b394fd98d28bfb1e1ea08c7e9ec8205620739741c3e46f36f241dee824fad3c",
            ),
        ),
    ),
)
"""Test splits, templates and class names, all pinned."""


def read_samples(
    shards: Sequence[pathlib.Path], limit: int = MAX_IMAGES
) -> tuple[list[int], Callable[[], Iterator[bytes]]]:
    """Samples images of tar shards without holding them in memory.

    Args:
        shards: Tar files with `<key>.cls` and one image file per key.
        limit: Largest number of images; a larger set is sampled uniformly
            without replacement, with seed 0.

    Returns:
        The labels, and a function that yields the image bytes, both in the
        order of the shards.

    Raises:
        ValueError: A key has no label or no image.
    """
    found: list[tuple[pathlib.Path, str, int]] = []
    for shard in shards:
        labels: dict[str, int] = {}
        images: dict[str, str] = {}
        with tarfile.open(shard) as archive:
            for member in archive:
                key, _, suffix = member.name.rpartition(".")
                if suffix == "cls":
                    data = archive.extractfile(member)
                    assert data is not None
                    labels[key] = int(data.read())
                elif member.isfile():
                    images[key] = member.name
        if labels.keys() != images.keys():
            raise ValueError(f"{shard}: labels and images do not match")
        found.extend((shard, images[key], labels[key]) for key in images)
    if len(found) > limit:
        rows = np.random.default_rng(0).choice(
            len(found), size=limit, replace=False
        )
        found = [found[int(row)] for row in np.sort(rows)]

    def read() -> Iterator[bytes]:
        for shard, group in itertools.groupby(found, key=lambda row: row[0]):
            with tarfile.open(shard) as archive:
                for _, name, _ in group:
                    data = archive.extractfile(name)
                    assert data is not None
                    yield data.read()

    return [label for _, _, label in found], read


def retention_task(
    entry: WebDataset,
    fetch: Callable[[Any], pathlib.Path] = phase5_data.DEFAULT_SOURCES.fetch,
    limit: int = MAX_IMAGES,
) -> run7f.Task:
    """Builds the zero-shot task of one set with its own templates.

    Args:
        entry: The set.
        fetch: Returns the local path of a pinned file.
        limit: Largest number of images.

    Returns:
        The task.

    Raises:
        ValueError: A label has no class name.
    """
    names = fetch(entry.classnames).read_text(encoding="utf-8").splitlines()
    # Tokenizers differ in how they read an underscore, so none is left.
    names = [n.strip().replace("_", " ") for n in names if n.strip()]
    lines = fetch(entry.templates).read_text(encoding="utf-8").splitlines()
    templates = [
        line.strip().replace("{c}", "{}") for line in lines if line.strip()
    ]
    labels, read = read_samples([fetch(pin) for pin in entry.shards], limit)
    truth = np.array(labels)
    if truth.min() < 0 or truth.max() >= len(names):
        raise ValueError(f"{entry.name}: a label has no class name")
    return run7f.Task(
        name=entry.name,
        images=lambda: (p4.decode_rgb(data) for data in read()),
        n_images=len(labels),
        embed_texts=lambda encoder: parity.classifier_weights(
            encoder, templates, names
        ),
        correct=lambda x, w: np.asarray(
            np.argmax(x @ w.T, axis=1) == truth, dtype=np.bool_
        ),
    )


def load_frozen(
    name: str, *, device: str, batch_size: int
) -> phase5_run.LoadedEncoder:
    """Loads a frozen encoder of the paper by its label.

    Args:
        name: Encoder label of any of the three registries.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The encoder.

    Raises:
        ValueError: No registry holds the label.
    """
    if name in p5_reg.ENCODERS:
        return phase5_run.load_encoder(
            p5_reg.ENCODERS[name], 0, device=device, batch_size=batch_size
        )
    if name in phase6_registry.BY_NAME:
        return phase6_registry.load_candidate(
            phase6_registry.BY_NAME[name], device=device, batch_size=batch_size
        )
    if name in phase7_registry.BY_NAME:
        return phase7_registry.load_candidate(
            phase7_registry.BY_NAME[name], device=device, batch_size=batch_size
        )
    raise ValueError(f"unknown encoder {name!r}")


def recorded_countbench(
    name: str, results: pathlib.Path = pathlib.Path("results")
) -> int:
    """Returns the CountBench score that an earlier phase recorded.

    Args:
        name: Encoder label.
        results: Results directory.

    Returns:
        Correct items.

    Raises:
        ValueError: No record of the encoder exists.
    """
    for folder in reversed(AUDIT_DIRS):
        path = results / folder / f"{name}.json"
        if path.is_file():
            return int(run7c._read_json(path)["t2"]["correct"])
    raise ValueError(f"no recorded CountBench score of {name}")


def _embed(
    task: run7f.Task,
    loaded: phase5_run.LoadedEncoder,
    batch_size: int,
    workers: int = 8,
) -> npt.NDArray[np.float64]:
    """Embeds the images of a task, preprocessing them in threads."""
    handle = loaded.handle
    if handle is None:
        return run7f._unit(loaded.towers.embed_images(task.images()))
    towers = phase5_run.HandleEncoder(
        dataclasses.replace(handle, preprocess=p5_b._already_preprocessed),
        batch_size,
        phase5_run.TEXT_BATCH,
    )
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        ready = (
            image
            for batch in itertools.batched(task.images(), 4 * batch_size)
            for image in pool.map(handle.preprocess, batch)
        )
        return run7f._unit(
            towers.embed_images(cast(Iterator[Image.Image], ready))
        )


def score(
    loaded: phase5_run.LoadedEncoder,
    tasks: Sequence[run7f.Task],
    batch_size: int,
) -> dict[str, run7f.BoolArray]:
    """Marks the correct items of one model on every task.

    Args:
        loaded: The model.
        tasks: The tasks.
        batch_size: Images per forward pass.

    Returns:
        Correct items per task.
    """
    out: dict[str, run7f.BoolArray] = {}
    for task in tasks:
        x = _embed(task, loaded, batch_size)
        if len(x) != task.n_images:
            raise ValueError(
                f"{task.name}: {len(x)} images, expected {task.n_images}"
            )
        out[task.name] = task.correct(x, task.embed_texts(loaded.towers))
        _LOG.info("%s: %d of %d", task.name, out[task.name].sum(), len(x))
    return out


def _write(
    folder: pathlib.Path,
    name: str,
    correct: Mapping[str, run7f.BoolArray],
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    record = {
        "post_hoc": True,
        "model": name,
        **extra,
        "correct": {task: int(right.sum()) for task, right in correct.items()},
        "items": {task: int(right.size) for task, right in correct.items()},
    }
    run7c._write_arrays(folder / "scores" / f"{name}.npz", dict(correct))
    run7c._write_json(folder / f"{name}.json", record)
    return record


def run_frozen(
    name: str,
    tasks: Sequence[run7f.Task],
    *,
    out_dir: pathlib.Path = run7f.STAGE7F_DIR,
    device: str = "cuda",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Scores one frozen encoder on the counting tests.

    Args:
        name: Encoder label.
        tasks: The counting tasks, CountBench among them.
        out_dir: Stage 7F results directory.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The record written to `frozen/<name>.json`.

    Raises:
        ValueError: CountBench differs from the recorded score by more than
            the tolerance of Stage 7E; nothing is written then.
    """
    loaded = load_frozen(name, device=device, batch_size=batch_size)
    correct = score(loaded, tasks, batch_size)
    run7f.check_replay(
        {rules.COUNTBENCH: int(correct[rules.COUNTBENCH].sum())},
        {rules.COUNTBENCH: recorded_countbench(name)},
        name,
    )
    return _write(
        out_dir / "frozen",
        name,
        correct,
        {"checkpoint_pin": loaded.checkpoint_pin},
    )


def load_model(
    name: str, adapters: pathlib.Path, *, device: str, batch_size: int
) -> phase5_run.LoadedEncoder:
    """Loads a frozen or tuned model of the paper at its selected weights.

    Args:
        name: One of `MODELS`.
        adapters: Folder with `<name>/adapter-step-*.pt` of tuned models.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The model, adapters merged.
    """
    if name == GOPT or name in run7e.SUPPORTED_BASES:
        return load_frozen(name, device=device, batch_size=batch_size)
    gopt = name.startswith("p7c-")
    folder = (
        run7.CASP7_DIR / name if gopt else run7e.STAGE7E_DIR / "arms" / name
    )
    wise = run7c._read_json(folder / "wise_ft.json")
    step = int(wise["selected_checkpoint_step"])
    path = adapters / name / f"adapter-step-{step:05d}.pt"
    load = (
        run7._load_merged_casp_encoder
        if gopt
        else run7e.load_merged_stage7e_encoder
    )
    loaded, meta, _ = load(
        path,
        device=device,
        batch_size=batch_size,
        override_alpha_vis=wise["selected"]["alpha_vis"],
        override_alpha_text=wise["selected"]["alpha_text"],
    )
    if meta["run_name"] != name or int(meta["checkpoint_step"]) != step:
        raise ValueError(f"{path} is not step {step} of {name}")
    return loaded


def recorded_model(name: str) -> dict[str, int]:
    """Returns the recorded test scores of one of `MODELS`.

    Args:
        name: Model name.

    Returns:
        Correct items per test.
    """
    if name != GOPT and not name.startswith("p7c-"):
        return run7f.recorded_counts(name)
    if name == GOPT:
        scores = run7c._read_json(
            pathlib.Path("results/phase6-audit") / f"{name}.json"
        )
        imagenet = scores["parity"]
    else:
        scores = run7c._read_json(run7.CASP7_DIR / name / "eval_merged.json")[
            "scores"
        ]
        imagenet = scores["imagenet_10k"]
    table = run7c._read_json(run7c.STAGE7C_DIR / run7c.CONTROLS_FILE)["models"]
    return {
        rules.IMAGENET_TEST: int(imagenet["n_correct"]),
        rules.FLICKR_TEST: int(scores["flickr_1k"]["n_hits"]),
        rules.PIXMO: int(table[name]["pixmo_count"]["correct"]["shows"]),
        rules.COUNTBENCH: int(table[name]["t2"]["correct"]),
    }


def run_model(
    name: str,
    tasks: Sequence[run7f.Task],
    coco: run7c.ControlSet,
    *,
    adapters: pathlib.Path,
    out_dir: pathlib.Path = run7f.STAGE7F_DIR,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Scores one model of the paper and saves its COCO vectors.

    Args:
        name: One of `MODELS`.
        tasks: The tasks to score.
        coco: The balanced COCO images with their count captions.
        adapters: Folder with the adapters of the tuned models.
        out_dir: Stage 7F results directory.
        device: Torch device string.
        batch_size: Images per forward pass.

    Returns:
        The record written to `models/<name>.json`. The unit vectors go to
        `vectors/<name>.npz`.

    Raises:
        ValueError: A recorded score is not reproduced; nothing is written.
    """
    loaded = load_model(name, adapters, device=device, batch_size=batch_size)
    correct = score(loaded, tasks, batch_size)
    counts = {task: int(right.sum()) for task, right in correct.items()}
    run7f.check_replay(
        counts,
        {k: n for k, n in recorded_model(name).items() if k in counts},
        name,
    )
    texts = coco.variants[run7c._primary(coco)].texts
    images = run7f.Task(
        name=coco.name,
        images=coco.images,
        n_images=coco.rows,
        embed_texts=lambda encoder: run7f._unit(
            encoder.embed_texts(list(texts))
        ),
        correct=lambda x, t: np.ones(len(x), dtype=np.bool_),
    )
    run7c._write_arrays(
        out_dir / "vectors" / f"{name}.npz",
        {
            "images": _embed(images, loaded, batch_size).astype(np.float32),
            "texts": images.embed_texts(loaded.towers).astype(np.float32),
            "image_sha256": np.array(coco.identity, dtype=np.str_),
            "captions": np.array(texts, dtype=np.str_),
        },
    )
    return _write(
        out_dir / "models",
        name,
        correct,
        {"checkpoint_pin": loaded.checkpoint_pin},
    )


def run_retention(out_dir: pathlib.Path = run7f.STAGE7F_DIR) -> dict[str, Any]:
    """Applies the retention rule to every recipe of `MODELS`.

    Args:
        out_dir: Stage 7F results directory.

    Returns:
        The record written to `retention.json`.
    """
    names = [entry.name for entry in RETENTION_SETS]
    out: dict[str, Any] = {"post_hoc": True, "sets": names}
    for recipe, base in (
        ("p7c-std-lora", GOPT),
        ("p7e-l14-core", "l14-openai"),
        ("p7e-l14-norep", "l14-openai"),
        ("p7e-dfn-core", "dfn-l14-dfn2b"),
    ):
        frozen = run7c._read_json(out_dir / "models" / f"{base}.json")
        seeds = [
            run7c._read_json(out_dir / "models" / f"{recipe}-seed{seed}.json")
            for seed in (1, 2, 3)
        ]
        out[recipe] = rules.retention_verdict(
            [{n: r["correct"][n] for n in names} for r in seeds],
            {n: frozen["correct"][n] for n in names},
            {n: frozen["items"][n] for n in names},
        )
    run7c._write_json(out_dir / "retention.json", out)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Builds the command line of the stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("frozen", "models", "retention"), required=True
    )
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument(
        "--adapters", type=pathlib.Path, default=pathlib.Path("adapters")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one stage; finished models are skipped.

    Args:
        argv: Command line, without the program name.

    Returns:
        The exit code: 1 when a model failed, after all others were tried.
    """
    logging.basicConfig(level=logging.INFO)
    parser = build_parser()
    args = parser.parse_args(argv)
    known = {"frozen": FROZEN_ENCODERS, "models": MODELS}.get(args.stage, ())
    if unknown := set(args.model) - set(known):
        parser.error(f"unknown models {sorted(unknown)}")
    if args.stage == "retention":
        _LOG.info("retention: %s", json.dumps(run_retention()))
        return 0
    todo = [
        name
        for name in args.model or known
        if not (run7f.STAGE7F_DIR / args.stage / f"{name}.json").is_file()
    ]
    if args.stage == "frozen":
        tasks = run7f.counting_tasks()
    else:
        tasks = [
            *run7f.paper_tasks(),
            *(retention_task(entry) for entry in RETENTION_SETS),
        ]
        coco = run7c._ranking_control(
            run7c.ranking_sets(
                phase5_data.MANIFESTS_DIR, pathlib.Path("data/phase4")
            )[phase5_run.T1_SET]
        )
    failed: list[str] = []
    for name in todo:
        try:
            if args.stage == "frozen":
                run_frozen(
                    name,
                    tasks,
                    device=args.device,
                    batch_size=args.batch_size,
                )
            else:
                run_model(
                    name,
                    tasks,
                    coco,
                    adapters=args.adapters,
                    device=args.device,
                    batch_size=args.batch_size,
                )
            _LOG.info("%s of %s done", args.stage, name)
        except Exception:
            _LOG.exception("%s of %s failed", args.stage, name)
            failed.append(name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if failed:
        _LOG.error("failed: %s", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
