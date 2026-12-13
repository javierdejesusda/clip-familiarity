"""Tests for Phase 7 CLI runner and sealed-T4 isolation guarantees."""

import json
import pathlib

from clipfam import phase7_run as run7


def test_diag_overlap_reads_only_dhash_cache_never_t4_manifest(
    tmp_path: pathlib.Path,
) -> None:
    dhash_t4 = tmp_path / "dhash-t4.json"
    dhash_t4.write_text(
        json.dumps(
            {
                "pins": {"manifest_sha256": "deadbeef"},
                "hashes": {
                    "s1": "0000000000000000",
                    "s2": "ffffffffffffffff",
                },
            }
        ),
        encoding="utf-8",
    )
    ref_inv = tmp_path / "reference_inventory.json"
    ref_inv.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "benchmark": "tallyqa-simple",
                        "dhash": "0000000000000001",
                        "sha256": "abc",
                    },
                    {
                        "benchmark": "countbench",
                        "dhash": "5555555555555555",
                        "sha256": "def",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "out" / "t4-phase3-overlap.json"

    report = run7.run_diag_overlap(
        dhash_t4_path=dhash_t4,
        reference_inventory_path=ref_inv,
        out_path=out_path,
    )

    assert out_path.is_file()
    assert report["t4_count"] == 2
    assert report["by_benchmark"]["tallyqa-simple"]["near_le_max"] == 1
    assert report["by_benchmark"]["tallyqa-simple"]["exact_d0"] == 0
    assert report["by_benchmark"]["countbench"]["near_le_max"] == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["by_benchmark"]["tallyqa-simple"]["near_le_max"] == 1


def test_phase5a_t4_backfill_targets_exclude_phase6a_anchor() -> None:
    targets = run7.phase5a_t4_backfill_targets()

    assert len(targets) == 25
    assert "siglip2-so400m-384" not in targets
    assert "siglip2-b16-webli" in targets
    assert "PE-Core-G14-448" in targets
    assert "vismin-l14" in targets


def test_summarize_phase7a_audit_ranks_models_and_compares_to_casp() -> None:
    records = [
        {
            "encoder": "tipsv2-g14",
            "corpus": "WebLI",
            "license_id": "apache-2.0",
            "parity_passed": True,
            "t2": {"correct": 390, "items": 491, "top1": 390 / 491},
            "t4": {"correct": 120, "items": 450, "top1": 120 / 450},
            "t1": {"s": {"weighted": 0.31}},
            "t3": {"s": {"weighted": 0.21}},
            "flickr_1k": {"r1": 85.0},
            "parity": {"measured_top1": 80.5},
        },
        {
            "encoder": "mobileclip2-s4",
            "corpus": "DataCompDR-2B",
            "license_id": "apple-amlr",
            "parity_passed": True,
            "t2": {"correct": 350, "items": 491, "top1": 350 / 491},
            "t4": {"correct": 100, "items": 450, "top1": 100 / 450},
            "t1": {"s": {"weighted": 0.25}},
            "t3": {"s": {"weighted": 0.15}},
            "flickr_1k": {"r1": 79.0},
            "parity": {"measured_top1": 81.8},
        },
    ]

    summary = run7.summarize_phase7a_records(
        records, frozen_leader_t2=407, casp_t2=438, casp_t4=152
    )

    assert summary["best_phase7a_t2"]["encoder"] == "tipsv2-g14"
    assert not summary["any_beats_frozen_siglip2_gopt_t2"]
    assert not summary["any_beats_casp_t2"]
    assert not summary["any_beats_casp_t4"]
    assert [row["encoder"] for row in summary["rows"]] == [
        "tipsv2-g14",
        "mobileclip2-s4",
    ]


def test_cli_parser_accepts_all_phase7_stages() -> None:
    parser = run7.build_parser()
    args = parser.parse_args(
        [
            "--stage",
            "train-arm",
            "--arm",
            "p7-abl-no-spatial",
            "--device",
            "cpu",
        ]
    )
    assert args.stage == "train-arm"
    assert args.arm == "p7-abl-no-spatial"
    assert args.device == "cpu"


def test_should_run_full_in50k_triggers_at_frozen_leader_thresholds() -> None:
    assert not run7.should_run_full_in50k(406, 128)
    assert run7.should_run_full_in50k(407, 100)
    assert run7.should_run_full_in50k(350, 129)
    assert run7.should_run_full_in50k(410, 135)


def test_axis_manifest_filters_unavailable_and_missing_pixmo_boundary(
    tmp_path: pathlib.Path,
) -> None:
    from clipfam import phase4_pipeline as pipe
    from clipfam import phase5_run

    unavailable_id = phase5_run.T3_UNAVAILABLE_IMAGES[0]
    pixmo_dir = tmp_path / "pixmo"
    pixmo_dir.mkdir(parents=True)
    (pixmo_dir / "rank_ok").write_bytes(b"img")
    manifest = pipe.Manifest(
        set_name="pixmo-points",
        status="available",
        quotas={"cat": 2},
        items=(
            {"image_id": unavailable_id, "ranking": True, "boundary": False},
            {"image_id": "rank_ok", "ranking": True, "boundary": True},
            {"image_id": "bound_missing", "ranking": False, "boundary": True},
        ),
        sha256="c" * 64,
    )

    filtered = run7._axis_manifest_for_set(
        "pixmo-points", manifest, phase4_data_dir=tmp_path
    )

    assert [it["image_id"] for it in filtered.items] == ["rank_ok"]
