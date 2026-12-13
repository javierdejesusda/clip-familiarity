"""Phase 6A runner: sealed T4 build, Dec-2026 frozen SOTA audit and summary.

Executable via `python -m clipfam.phase6_audit_run` with resumable stages:
`t4` (build and freeze sealed T4), `audit` (evaluate the five untested
Apache-2.0 candidates plus the `siglip2-so400m-384` anchor on T2, T1, T3, T4,
ImageNet parity and Flickr30k) and `summary` (resolve C**_frozen, exact
McNemar comparisons and the recommended Phase 6B WebLI base).
"""

import argparse
from collections.abc import Sequence
import gc
import json
import logging
import pathlib
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
import torch

from clipfam import countbench
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase4_run
from clipfam import phase5_data
from clipfam import phase5_guards as guards
from clipfam import phase5_parity as parity
from clipfam import phase5_registry as p5_reg
from clipfam import phase5_run
from clipfam import phase6_registry as reg6
from clipfam import phase6_t4 as t4
from clipfam.analysis import phase5_metrics as pm
from clipfam.analysis import phase5_step_b_decision as dec_b

_LOG = logging.getLogger(__name__)

AUDIT_DIR = pathlib.Path("results/phase6-audit")
CACHE_DIR = pathlib.Path("cache/phase6")
T4_IMAGES_DIR = pathlib.Path("data/phase6/t4")
T4_MANIFEST_FILE = "t4-manifest.json"
SUMMARY_FILE = "summary.json"
ANCHOR_ENCODER = "siglip2-so400m-384"
WEBLI_CORPUS = "WebLI"
LEVEL = 0.05


def _write_json(path: pathlib.Path, content: Any) -> None:
    phase4_run._write(path, phase4_run._canonical(content))


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(phase4_run._read(path))
    return loaded


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _exclusion_hashes(
    *,
    phase5_cache_dir: pathlib.Path,
    manifests_dir: pathlib.Path,
) -> dict[str, int]:
    """Loads all Phase 5 E-set difference hashes from caches and manifests."""
    _, hashes, _ = phase5_data.reference_sets(
        manifests_dir, phase5_data.DEFAULT_SOURCES
    )
    for name, label in (
        ("imagenet", phase5_data.IMAGENET_LABEL),
        ("flickr30k", phase5_data.FLICKR_LABEL),
        ("countbench", phase5_data.T2_LABEL),
    ):
        path = phase5_cache_dir / f"dhash-{name}.json"
        if not path.is_file():
            raise p4.IntegrityError(f"Missing Phase 5 hash cache {path}")
        raw = _read_json(path)
        for key, value in raw["hashes"].items():
            hashes[f"{label}:{key}"] = int(str(value), 16)
    return hashes


def run_build_t4(
    *,
    audit_dir: pathlib.Path = AUDIT_DIR,
    t4_images_dir: pathlib.Path = T4_IMAGES_DIR,
    phase5_cache_dir: pathlib.Path = pathlib.Path("cache/phase5"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    per_count_quota: int = t4.DEFAULT_PER_COUNT_QUOTA,
) -> t4.T4Manifest:
    """Downloads pinned TallyQA-test shards and builds the sealed T4 set."""
    manifest_path = audit_dir / T4_MANIFEST_FILE
    if manifest_path.is_file():
        loaded = t4.load_t4_manifest(manifest_path)
        if all(
            (t4_images_dir / f"{it.image_sha256}.bin").is_file()
            for it in loaded.items
        ):
            _LOG.info("Keeping existing sealed T4 manifest %s", manifest_path)
            return loaded
    exclusion = _exclusion_hashes(
        phase5_cache_dir=phase5_cache_dir, manifests_dir=manifests_dir
    )
    shard_paths = [
        pathlib.Path(
            hf_hub_download(
                repo_id=t4.TALLYQA_TEST_REPO,
                filename=filename,
                revision=t4.TALLYQA_TEST_REVISION,
                repo_type="dataset",
                token=False,
            )
        )
        for filename in t4.TALLYQA_TEST_SHARDS
    ]
    t4_images_dir.mkdir(parents=True, exist_ok=True)

    def save_img(sha: str, data: bytes) -> None:
        phase4_run._write_bytes(t4_images_dir / f"{sha}.bin", data)

    manifest = t4.build_t4_manifest(
        t4.iter_tallyqa_parquet(shard_paths),
        exclusion_hashes=exclusion,
        per_count_quota=per_count_quota,
        save_image=save_img,
    )
    t4.save_t4_manifest(manifest_path, manifest)
    dhash_record = {
        "pins": {
            "repo": t4.TALLYQA_TEST_REPO,
            "revision": t4.TALLYQA_TEST_REVISION,
            "manifest_sha256": manifest.sha256,
        },
        "hashes": {
            it.image_sha256: f"{it.dhash:016x}" for it in manifest.items
        },
    }
    _write_json(CACHE_DIR / "dhash-t4.json", dhash_record)
    return manifest


def _t2_record_for_loaded(
    loaded: phase5_run.LoadedEncoder,
    *,
    context_length: int,
    cb_data: phase5_run.CountBenchData,
    cache_path: pathlib.Path,
) -> dict[str, Any]:
    grid = [
        countbench.candidate_captions(text, count)
        for text, count in zip(cb_data.texts, cb_data.counts, strict=True)
    ]
    unique = list(dict.fromkeys(text for row in grid for text in row))
    position = {text: idx for idx, text in enumerate(unique)}
    index = np.array([[position[text] for text in row] for row in grid])
    key = phase5_run.embedding_key(
        phase5_run.T2_SET,
        cb_data.identity,
        loaded.checkpoint_pin,
        loaded.preprocess,
    )
    image_x = phase5_run.cached_images(
        loaded.towers,
        cb_data.images,
        count=len(cb_data.texts),
        path=cache_path,
        key=key,
    )
    text_x = phase5_run._unit_texts(loaded.towers, unique)
    tokens = loaded.token_counts(unique)
    metrics = pm.t2_metrics(
        image_x, text_x[index], cb_data.counts, tokens[index], context_length
    )
    return {
        "top1": metrics.top1,
        "correct": metrics.correct,
        "items": metrics.items,
        "wilson_low": metrics.wilson_low,
        "wilson_high": metrics.wilson_high,
        "predictions": metrics.predictions.tolist(),
        "truncated_items": metrics.truncated_items,
        "truncated_captions": metrics.truncated_captions,
        "top1_untruncated": metrics.top1_untruncated,
        "context_length": context_length,
        "candidates": len(unique),
    }


def _phase4_reader(data_dir: pathlib.Path, set_name: str) -> Any:
    def read(image_id: str) -> bytes:
        path = data_dir / set_name / f"{image_id}.jpg"
        if not path.is_file():
            path = data_dir / set_name / f"{image_id}.bin"
        return path.read_bytes()

    return read


def run_audit(
    *,
    candidates: Sequence[str] | None = None,
    audit_dir: pathlib.Path = AUDIT_DIR,
    cache_dir: pathlib.Path = CACHE_DIR,
    t4_images_dir: pathlib.Path = T4_IMAGES_DIR,
    phase4_data_dir: pathlib.Path = pathlib.Path("data/phase4"),
    phase5_imagenet_dir: pathlib.Path = pathlib.Path("data/phase5/imagenet"),
    manifests_dir: pathlib.Path = phase5_data.MANIFESTS_DIR,
    device: str = "cuda",
    batch_size: int = 32,
    run_full_guards: bool = False,
) -> tuple[str, ...]:
    """Evaluates Phase 6A frozen SOTA candidates and the anchor encoder."""
    manifest = t4.load_t4_manifest(audit_dir / T4_MANIFEST_FILE)
    cb_shard = phase5_data.DEFAULT_SOURCES.fetch(phase5_data.COUNTBENCH_FILE)
    cb_data = phase5_run.countbench_rows((cb_shard,))
    t1_manifest = phase5_run.ranking_manifest(
        pipe.load_manifest(manifests_dir / f"manifest-{p4.COCO_FRESH}.json")
    )
    t3_manifest = phase5_run.without_images(
        phase5_run.ranking_manifest(
            pipe.load_manifest(
                manifests_dir / f"manifest-{p4.PIXMO_POINTS}.json"
            )
        ),
        phase5_run.T3_UNAVAILABLE_IMAGES,
    )
    imagenet = phase5_run.ImageNetSubsets(phase5_imagenet_dir)
    flickr_zip, flickr_csv = (
        phase5_data.DEFAULT_SOURCES.fetch(pin)
        for pin in phase5_data.FLICKR_FILES
    )
    names = (
        tuple(candidates)
        if candidates is not None
        else (ANCHOR_ENCODER, *(c.name for c in reg6.CANDIDATES))
    )
    measured: list[str] = []
    for name in names:
        out_path = audit_dir / f"{name}.json"
        if out_path.is_file():
            _LOG.info("Keeping existing Phase 6A record %s", out_path)
            measured.append(name)
            continue
        _LOG.info("Evaluating Phase 6A frozen candidate %s", name)
        if name == ANCHOR_ENCODER:
            p5_enc = p5_reg.ENCODERS[name]
            loaded = phase5_run.load_encoder(
                p5_enc, 0, device=device, batch_size=batch_size
            )
            context_len = p5_enc.text.context_length
            corpus = p5_enc.corpus
            license_id = p5_enc.license.license_id
            published = p5_enc.imagenet.top1 if p5_enc.imagenet else None
            revision = p5_enc.spec.revision
            protocol_id = p5_enc.protocol_id
        else:
            entry = reg6.BY_NAME[name]
            loaded = reg6.load_candidate(
                entry, device=device, batch_size=batch_size
            )
            context_len = entry.context_length
            corpus = entry.corpus
            license_id = entry.license_id
            published = entry.imagenet_top1
            revision = entry.revision
            protocol_id = entry.protocol_id

        enc_cache = cache_dir / "embeddings" / name
        t2_rec = _t2_record_for_loaded(
            loaded,
            context_length=context_len,
            cb_data=cb_data,
            cache_path=enc_cache / "t2.npz",
        )
        t4_rec = t4.score_t4(
            towers=loaded.towers,
            token_counts=loaded.token_counts,
            context_length=context_len,
            manifest=manifest,
            read_image=lambda sha: (t4_images_dir / f"{sha}.bin").read_bytes(),
            cache_path=enc_cache / "t4.npz",
            checkpoint_pin=loaded.checkpoint_pin,
            preprocess=loaded.preprocess,
        )
        t1_rec = phase5_run.readout_record(
            loaded,
            t1_manifest,
            named_set=phase5_run.T1_SET,
            plurals=p5_reg.PLURALS,
            read_image=_phase4_reader(phase4_data_dir, p4.COCO_FRESH),
            cache_path=enc_cache / "t1.npz",
        )
        t3_rec = phase5_run.readout_record(
            loaded,
            t3_manifest,
            named_set=phase5_run.T3_SET,
            plurals=p5_reg.T3_PLURALS,
            read_image=_phase4_reader(phase4_data_dir, p4.PIXMO_POINTS),
            cache_path=enc_cache / "t3.npz",
        )
        parity_rec: dict[str, Any] | None = None
        parity_passed = True
        if published is not None:
            templates = parity.choose_templates(None, None)
            p_res = parity.check_parity(
                loaded.towers,
                name,
                imagenet.rows(phase5_run.FULL_CHECK),
                published=published,
                templates=templates,
                revision=imagenet.revision,
            )
            parity_rec = p_res.as_dict()
            parity_passed = bool(p_res.passed)
        else:
            # Still record 10k ImageNet top-1 for direct comparison
            in10k = guards.imagenet_top1(
                loaded.towers,
                imagenet.rows(phase5_run.FULL_CHECK),
                expected_images=phase5_run.FULL_CHECK,
            )
            parity_rec = {
                "encoder": name,
                "measured_top1": in10k.top1,
                "n_correct": in10k.n_correct,
                "n_images": in10k.n_images,
                "published_top1": None,
                "passed": True,
                "subset_size": phase5_run.FULL_CHECK,
            }
        flickr_rec = guards.flickr_text_to_image_r1(
            loaded.towers, flickr_zip, flickr_csv
        ).as_dict()
        imagenet_full_rec = (
            guards.imagenet_top1(loaded.towers).as_dict()
            if run_full_guards
            else None
        )
        vision_p, text_p, total_p = loaded.params
        record = {
            "encoder": name,
            "protocol_id": protocol_id,
            "revision": revision,
            "corpus": corpus,
            "license_id": license_id,
            "checkpoint_pin": loaded.checkpoint_pin,
            "preprocess": loaded.preprocess,
            "params": {"vision": vision_p, "text": text_p, "total": total_p},
            "parity": parity_rec,
            "parity_passed": parity_passed,
            "flickr_1k": flickr_rec,
            "imagenet_50k": imagenet_full_rec,
            "t2": t2_rec,
            "t4": t4_rec,
            "t1": t1_rec,
            "t3": t3_rec,
        }
        _write_json(out_path, record)
        del loaded
        _free_memory()
        measured.append(name)
    return tuple(measured)


def summarize_audit(
    *,
    phase5_step_a_dir: pathlib.Path = pathlib.Path("results/phase5-step-a"),
    phase6_audit_dir: pathlib.Path = AUDIT_DIR,
    t2_truth: Sequence[int],
) -> dict[str, Any]:
    """Combines Phase 5 Step A and Phase 6A to lock C**_frozen and base.

    Args:
        phase5_step_a_dir: Committed Phase 5 step-A results directory.
        phase6_audit_dir: Phase 6A audit results directory.
        t2_truth: Ground-truth counts of CountBench-491 in shard order.

    Returns:
        Summary dict with `c_star_frozen`, `c_star_webli`, `recommended_base`,
        Paiss threshold checks and per-encoder McNemar comparisons.
    """
    truth = np.asarray(t2_truth, dtype=np.int64)
    anchor_path = phase5_step_a_dir / f"{ANCHOR_ENCODER}.json"
    anchor = _read_json(anchor_path)
    anchor_preds = np.asarray(anchor["t2"]["predictions"], dtype=np.int64)
    anchor_correct = anchor_preds == truth

    rows: list[dict[str, Any]] = [
        {
            "encoder": ANCHOR_ENCODER,
            "source": "phase5-step-a",
            "corpus": str(anchor.get("corpus", WEBLI_CORPUS)),
            "license_id": "apache-2.0",
            "parity_passed": True,
            "t2_correct": int(anchor["t2"]["correct"]),
            "t2_items": int(anchor["t2"]["items"]),
            "t2_top1": float(anchor["t2"]["correct"])
            / float(anchor["t2"]["items"]),
            "t1_s_weighted": anchor.get("t1", {}).get("s", {}).get("weighted"),
            "t3_s_weighted": anchor.get("t3", {}).get("s", {}).get("weighted"),
            "t4_correct": None,
            "total_params": int(anchor.get("params", {}).get("total", 0)),
            "mcnemar_vs_so400m_384": None,
        }
    ]
    for path in sorted(phase6_audit_dir.glob("*.json")):
        if path.name in (T4_MANIFEST_FILE, SUMMARY_FILE):
            continue
        rec = _read_json(path)
        name = str(rec["encoder"])
        if name == ANCHOR_ENCODER:
            rows[0]["t4_correct"] = (
                int(rec["t4"]["correct"]) if rec.get("t4") else None
            )
            continue
        preds = np.asarray(rec["t2"]["predictions"], dtype=np.int64)
        mc = dec_b.mcnemar(
            preds == truth,
            anchor_correct,
            other=ANCHOR_ENCODER,
            level=LEVEL,
        )
        rows.append(
            {
                "encoder": name,
                "source": "phase6-audit",
                "corpus": str(rec.get("corpus", "")),
                "license_id": str(rec.get("license_id", "")),
                "parity_passed": bool(rec.get("parity_passed", False)),
                "t2_correct": int(rec["t2"]["correct"]),
                "t2_items": int(rec["t2"]["items"]),
                "t2_top1": float(rec["t2"]["correct"])
                / float(rec["t2"]["items"]),
                "t1_s_weighted": rec.get("t1", {}).get("s", {}).get("weighted"),
                "t3_s_weighted": rec.get("t3", {}).get("s", {}).get("weighted"),
                "t4_correct": (
                    int(rec["t4"]["correct"]) if rec.get("t4") else None
                ),
                "total_params": int(rec.get("params", {}).get("total", 0)),
                "mcnemar_vs_so400m_384": mc.as_dict(),
            }
        )

    rows.sort(key=lambda r: (-int(r["t2_correct"]), int(r["total_params"])))
    c_star = rows[0]
    webli_ok = [
        r
        for r in rows
        if r["corpus"] == WEBLI_CORPUS
        and r["license_id"] == "apache-2.0"
        and r["parity_passed"]
    ]
    c_star_webli = webli_ok[0] if webli_ok else c_star
    summary = {
        "paiss_statistical_threshold": dec_b.TIER_A_MIN_T2,
        "paiss_dominance_threshold": dec_b.DOMINANCE_T2,
        "c_star_frozen": {
            "name": c_star["encoder"],
            "t2_correct": c_star["t2_correct"],
            "corpus": c_star["corpus"],
        },
        "c_star_webli": {
            "name": c_star_webli["encoder"],
            "t2_correct": c_star_webli["t2_correct"],
        },
        "recommended_base": c_star_webli["encoder"],
        "frozen_beats_paiss_statistical": [
            r["encoder"]
            for r in rows
            if int(r["t2_correct"]) >= dec_b.TIER_A_MIN_T2
        ],
        "frozen_beats_paiss_dominance": [
            r["encoder"]
            for r in rows
            if int(r["t2_correct"]) >= dec_b.DOMINANCE_T2
        ],
        "rows": rows,
    }
    _write_json(phase6_audit_dir / SUMMARY_FILE, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 6A stages (`t4`, `audit`, `summary`, `all`)."""
    parser = argparse.ArgumentParser(
        prog="phase6_audit_run",
        description="Run Phase 6A sealed T4 build and frozen SOTA audit.",
    )
    parser.add_argument(
        "--stage",
        choices=("t4", "audit", "summary", "all"),
        default="all",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quota", type=int, default=t4.DEFAULT_PER_COUNT_QUOTA)
    parser.add_argument("--full-guards", action="store_true")
    parser.add_argument("--candidates", nargs="*", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.stage in ("t4", "all"):
        run_build_t4(per_count_quota=args.quota)
    if args.stage in ("audit", "all"):
        run_audit(
            candidates=args.candidates,
            device=args.device,
            batch_size=args.batch_size,
            run_full_guards=args.full_guards,
        )
    if args.stage in ("summary", "all"):
        cb_shard = phase5_data.DEFAULT_SOURCES.fetch(
            phase5_data.COUNTBENCH_FILE
        )
        cb_data = phase5_run.countbench_rows((cb_shard,))
        summarize_audit(t2_truth=cb_data.counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
