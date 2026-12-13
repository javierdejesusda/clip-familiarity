"""Tests for Phase 6A audit summary, C**_frozen resolution and base pick."""

import json
import pathlib

from clipfam import phase6_audit_run as audit


def _write_json(path: pathlib.Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")


def _t2_preds(n_correct: int, total: int = 491) -> list[int]:
    # Ground truth pattern: cycle 2..10; match first n_correct, mismatch rest
    truth = [2 + (i % 9) for i in range(total)]
    return [
        truth[i] if i < n_correct else (2 + ((i + 1) % 9)) for i in range(total)
    ]


def test_summarize_audit_identifies_c_star_frozen_and_webli_base(
    tmp_path: pathlib.Path,
) -> None:
    p5_dir = tmp_path / "phase5-step-a"
    p6_dir = tmp_path / "phase6-audit"
    truth = [2 + (i % 9) for i in range(491)]

    _write_json(
        p5_dir / "decision.json",
        {
            "c_star": {"name": "siglip2-so400m-384", "t2_correct": 378},
            "g_checked": ["siglip2-so400m-384"],
        },
    )
    _write_json(
        p5_dir / "siglip2-so400m-384.json",
        {
            "encoder": "siglip2-so400m-384",
            "corpus": "WebLI",
            "params": {
                "vision": 428256704,
                "text": 707782898,
                "total": 1136039602,
            },
            "t2": {"correct": 378, "items": 491, "predictions": _t2_preds(378)},
            "t1": {"s": {"weighted": 0.313}},
            "t3": {"s": {"weighted": 0.149}},
        },
    )
    # Phase 6A candidates: fg-clip2 396 (LAION), siglip2-512 389 (WebLI)
    for name, corpus, t2_c, t4_c, parity_ok in (
        ("siglip2-so400m-512", "WebLI", 389, 540, True),
        ("siglip2-so400m-14-378", "WebLI", 381, 520, True),
        ("siglip2-gopt-384", "WebLI", 386, 535, True),
        ("siglip2-so400m-naflex", "WebLI", 383, 525, True),
        ("fg-clip2-so400m", "LAION-2B plus FineHARD", 396, 560, True),
    ):
        _write_json(
            p6_dir / f"{name}.json",
            {
                "encoder": name,
                "corpus": corpus,
                "license_id": "apache-2.0",
                "params": {
                    "vision": 428000000,
                    "text": 707000000,
                    "total": 1135000000,
                },
                "parity_passed": parity_ok,
                "t2": {
                    "correct": t2_c,
                    "items": 491,
                    "top1": t2_c / 491.0,
                    "predictions": _t2_preds(t2_c),
                },
                "t1": {"s": {"weighted": 0.33}},
                "t3": {"s": {"weighted": 0.18}},
                "t4": {
                    "correct": t4_c,
                    "items": 900,
                    "top1": t4_c / 900.0,
                    "predictions": [2] * 900,
                },
            },
        )

    summary = audit.summarize_audit(
        phase5_step_a_dir=p5_dir,
        phase6_audit_dir=p6_dir,
        t2_truth=truth,
    )
    assert summary["c_star_frozen"]["name"] == "fg-clip2-so400m"
    assert summary["c_star_frozen"]["t2_correct"] == 396
    assert summary["c_star_webli"]["name"] == "siglip2-so400m-512"
    assert summary["c_star_webli"]["t2_correct"] == 389
    assert summary["recommended_base"] == "siglip2-so400m-512"
    assert summary["paiss_statistical_threshold"] == 394
    assert summary["paiss_dominance_threshold"] == 411
    assert summary["frozen_beats_paiss_statistical"] == ["fg-clip2-so400m"]
    assert summary["frozen_beats_paiss_dominance"] == []
    # McNemar p-value against siglip2-so400m-384 is present and valid
    row_512 = next(
        r for r in summary["rows"] if r["encoder"] == "siglip2-so400m-512"
    )
    assert row_512["mcnemar_vs_so400m_384"]["arm_only"] == 11
    assert row_512["mcnemar_vs_so400m_384"]["other_only"] == 0
    assert row_512["mcnemar_vs_so400m_384"]["p_value"] < 0.01


def test_summarize_audit_skips_failed_parity_base(
    tmp_path: pathlib.Path,
) -> None:
    p5_dir = tmp_path / "phase5-step-a"
    p6_dir = tmp_path / "phase6-audit"
    truth = [2 + (i % 9) for i in range(491)]
    _write_json(
        p5_dir / "decision.json",
        {"c_star": {"name": "siglip2-so400m-384", "t2_correct": 378}},
    )
    _write_json(
        p5_dir / "siglip2-so400m-384.json",
        {
            "encoder": "siglip2-so400m-384",
            "corpus": "WebLI",
            "params": {
                "vision": 428256704,
                "text": 707782898,
                "total": 1136039602,
            },
            "t2": {"correct": 378, "items": 491, "predictions": _t2_preds(378)},
        },
    )
    _write_json(
        p6_dir / "siglip2-so400m-512.json",
        {
            "encoder": "siglip2-so400m-512",
            "corpus": "WebLI",
            "license_id": "apache-2.0",
            "params": {
                "vision": 428000000,
                "text": 707000000,
                "total": 1135000000,
            },
            "parity_passed": False,
            "t2": {"correct": 400, "items": 491, "predictions": _t2_preds(400)},
        },
    )
    summary = audit.summarize_audit(
        phase5_step_a_dir=p5_dir,
        phase6_audit_dir=p6_dir,
        t2_truth=truth,
    )
    assert summary["recommended_base"] == "siglip2-so400m-384"
    assert summary["c_star_frozen"]["name"] == "siglip2-so400m-512"


def test_phase4_reader_uses_image_store_layout(tmp_path: pathlib.Path) -> None:
    (tmp_path / "coco").mkdir(parents=True)
    (tmp_path / "pixmo").mkdir(parents=True)
    (tmp_path / "coco" / "12345").write_bytes(b"coco-bytes")
    (tmp_path / "pixmo" / "abcdef").write_bytes(b"pixmo-bytes")
    read_coco = audit._phase4_reader(tmp_path, "coco-fresh")
    read_pixmo = audit._phase4_reader(tmp_path, "pixmo-points")
    assert read_coco("12345") == b"coco-bytes"
    assert read_pixmo("abcdef") == b"pixmo-bytes"
