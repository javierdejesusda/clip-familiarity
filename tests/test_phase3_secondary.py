"""Tests for the cross-model secondary labels of the Phase 3 study."""

from collections.abc import Iterable
from collections.abc import Mapping
import copy
import dataclasses
import json
import pathlib
import subprocess
from typing import Any

import pytest

from clipfam import captions
from clipfam import phase3_pipeline
from clipfam import phase3_registry
from clipfam import phase3_secondary
from clipfam import report
from clipfam.analysis import phase3_decision
from clipfam.analysis import scale_fixed

_NAMES = tuple(phase3_registry.PHASE3_LINEAGES)
_EVAL = phase3_pipeline.EVAL_BENCHMARKS
_PIXMO, _TALLY = phase3_decision.DECISION_BENCHMARKS


def _row(mae: float, top1: float) -> dict[str, float]:
    return {"top1": top1, "mae": mae}


def _checkpoint(
    *, rho_wc: float = 0.4, rho_t: float = 0.5, mae: float = 1.0
) -> dict[str, Any]:
    top1 = 0.3
    return {
        "seed": 0,
        "synthetic": {"seeds": {"0": {"rho_t": rho_t}}},
        "benchmarks": {
            bench: {"p1": {"within_category": {"rho": rho_wc}}}
            for bench in _EVAL
        },
        "methods": {
            "benchmarks": {
                bench: {
                    "baselines": {
                        name: _row(mae, top1)
                        for name in (
                            "zs_single",
                            "zs_ensemble",
                            "zs_pool_debiased",
                        )
                    },
                    "rungs": {
                        rung: {
                            "axis_only": _row(mae, top1),
                            "axiscount_nt": _row(mae, top1),
                        }
                        for rung in phase3_decision.RUNGS
                    },
                    "sample_efficiency": {
                        method: {"label_efficient": False}
                        for method in ("axiscount_nt", "axis_only")
                    },
                }
                for bench in _EVAL
            }
        },
        "transductive": {
            bench: {
                "label": "transductive",
                "methods": {
                    "axiscount_transductive": {
                        "transductive": True,
                        "metrics": _row(mae, top1),
                    }
                },
                "s2": {"survives_matched": False, "prior_dependent": False},
            }
            for bench in _EVAL
        },
        "confounds": {
            bench: {"dominance_ols": {"n_dominant": False}} for bench in _EVAL
        },
        "scale": {
            "fixed": {
                "fits": {
                    fmt: {
                        name: {"labels": [scale_fixed.INDETERMINATE]}
                        for name in scale_fixed.RANGES
                    }
                    for fmt in captions.FORMATS
                }
            }
        },
    }


def _models(names: Iterable[str] = _NAMES) -> dict[str, dict[str, Any]]:
    return {name: _checkpoint() for name in names}


def _plant(
    models: Mapping[str, dict[str, Any]],
    path: tuple[str, ...],
    names: Iterable[str],
    value: object = True,
) -> None:
    for name in names:
        node = models[name]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value


def _efficient(bench: str, method: str = "axiscount_nt") -> tuple[str, ...]:
    return (
        "methods",
        "benchmarks",
        bench,
        "sample_efficiency",
        method,
        "label_efficient",
    )


def _s2(bench: str, flag: str) -> tuple[str, ...]:
    return ("transductive", bench, "s2", flag)


def _labels(models: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return phase3_secondary.secondary_labels(models, {}, benchmarks=_EVAL)


def _failure(name: str) -> dict[str, object]:
    return {"model": name, "seed": 0, "load_failed": "RuntimeError: broken"}


def test_s1_label_holds_at_12_of_18_on_both_decision_benchmarks() -> None:
    models = _models()
    for bench in phase3_decision.DECISION_BENCHMARKS:
        _plant(models, _efficient(bench), _NAMES[:12])

    found = _labels(models)["s1"]

    assert found["label"] == "axis more label-efficient"
    entry = found["methods"]["axiscount_nt"]
    assert entry["holds"] is True
    assert entry["count"] == {_PIXMO: 12, _TALLY: 12}
    assert entry["models"][_PIXMO] == list(_NAMES[:12])
    assert found["methods"]["axis_only"]["holds"] is False
    assert found["methods"]["axis_only"]["count"] == {_PIXMO: 0, _TALLY: 0}


def test_s1_label_fails_with_11_of_18_on_one_benchmark() -> None:
    models = _models()
    _plant(models, _efficient(_PIXMO, "axis_only"), _NAMES)
    _plant(models, _efficient(_TALLY, "axis_only"), _NAMES[:11])

    entry = _labels(models)["s1"]["methods"]["axis_only"]

    assert entry["holds"] is False
    assert entry["count"] == {_PIXMO: 18, _TALLY: 11}


def test_s1_never_reads_countbench() -> None:
    models = _models()
    _plant(models, _efficient("countbench"), _NAMES)
    _plant(models, _efficient(_PIXMO), _NAMES)
    _plant(models, _efficient(_TALLY), _NAMES[:11])

    entry = _labels(models)["s1"]["methods"]["axiscount_nt"]

    assert entry["holds"] is False
    assert set(entry["count"]) == {_PIXMO, _TALLY}


def test_missing_and_load_failed_checkpoints_fail_every_condition() -> None:
    models: dict[str, Any] = _models(_NAMES[1:])
    models[_NAMES[1]] = _failure(_NAMES[1])
    for bench in phase3_decision.DECISION_BENCHMARKS:
        _plant(models, _efficient(bench), _NAMES[2:14])
        _plant(models, _s2(bench, "survives_matched"), _NAMES[2:14])
        _plant(models, _s2(bench, "prior_dependent"), _NAMES[2:14])

    found = _labels(models)

    assert found["missing"] == [_NAMES[0]]
    assert found["load_failed"] == [_NAMES[1]]
    assert found["n_models"] == 18
    assert found["min_models"] == 12
    assert found["s1"]["methods"]["axiscount_nt"]["holds"] is True
    for bench in phase3_decision.DECISION_BENCHMARKS:
        assert (
            found["s2"]["benchmarks"][bench]["survives_matched"]["count"] == 12
        )

    for name in _NAMES[2:4]:
        models[name] = _failure(name)
    found = _labels(models)

    assert found["s1"]["methods"]["axiscount_nt"]["count"] == {
        _PIXMO: 10,
        _TALLY: 10,
    }
    assert found["s1"]["methods"]["axiscount_nt"]["holds"] is False
    for bench in phase3_decision.DECISION_BENCHMARKS:
        s2 = found["s2"]["benchmarks"][bench]
        assert s2["survives_matched"] == {
            "label": "survives the matched baseline",
            "holds": False,
            "count": 10,
            "models": list(_NAMES[4:14]),
        }
        assert s2["prior_dependent"]["holds"] is False
        assert found["s5"]["benchmarks"][bench]["no_result"] == 4


def test_s2_labels_each_decision_benchmark_at_12_of_18_as_transductive() -> (
    None
):
    models = _models()
    _plant(models, _s2(_PIXMO, "survives_matched"), _NAMES[:12])
    _plant(models, _s2(_TALLY, "survives_matched"), _NAMES[:11])
    _plant(models, _s2(_TALLY, "prior_dependent"), _NAMES[3:15])
    _plant(models, _s2("countbench", "survives_matched"), _NAMES)

    found = _labels(models)["s2"]

    assert found["label"] == "transductive"
    assert set(found["benchmarks"]) == {_PIXMO, _TALLY}
    pixmo, tally = found["benchmarks"][_PIXMO], found["benchmarks"][_TALLY]
    assert pixmo["survives_matched"]["holds"] is True
    assert pixmo["survives_matched"]["count"] == 12
    assert pixmo["prior_dependent"] == {
        "label": "prior-dependent",
        "holds": False,
        "count": 0,
        "models": [],
    }
    assert tally["survives_matched"]["holds"] is False
    assert tally["survives_matched"]["count"] == 11
    assert tally["prior_dependent"]["holds"] is True
    assert tally["prior_dependent"]["models"] == list(_NAMES[3:15])


def test_s2_names_the_priors_behind_prior_dependent_per_a9() -> None:
    found = _labels(_models())["s2"]["benchmarks"]

    assert found[_TALLY]["prior_dependent_priors"] == ["tally"]
    assert found[_PIXMO]["prior_dependent_priors"] == ["small_heavy", "tally"]


def test_s4_tallies_the_scale_labels_per_format_and_range() -> None:
    models = _models(_NAMES[1:])
    path = ("scale", "fixed", "fits", "digit", "1..10", "labels")
    _plant(models, path, _NAMES[1:6], [scale_fixed.LOG, scale_fixed.MAGNITUDE])
    _plant(models, path, _NAMES[6:8], [scale_fixed.LINEAR])
    models[_NAMES[8]] = _failure(_NAMES[8])

    found = _labels(models)["s4"]

    assert found["analysis"] == "fixed"
    assert found["tallies"]["digit"]["1..10"] == {
        scale_fixed.LOG: 5,
        scale_fixed.LINEAR: 2,
        scale_fixed.INDETERMINATE: 9,
        scale_fixed.MAGNITUDE: 5,
        "no_result": 2,
    }
    assert found["tallies"]["word"]["11..100"][scale_fixed.INDETERMINATE] == 16
    assert set(found["tallies"]) == set(captions.FORMATS)
    assert set(found["tallies"]["word"]) == set(scale_fixed.RANGES)


def test_s5_tallies_the_n_dominant_label_per_decision_benchmark() -> None:
    models = _models()
    path = ("confounds", _PIXMO, "dominance_ols", "n_dominant")
    _plant(models, path, _NAMES[:7])
    _plant(
        models,
        ("confounds", "countbench", "dominance_ols", "n_dominant"),
        _NAMES,
    )

    found = _labels(models)["s5"]

    assert found["label"] == "N-dominant"
    assert set(found["benchmarks"]) == {_PIXMO, _TALLY}
    assert found["benchmarks"][_PIXMO] == {
        "count": 7,
        "models": list(_NAMES[:7]),
        "no_result": 0,
    }
    assert found["benchmarks"][_TALLY]["count"] == 0


def test_countercurate_pair_is_named_in_the_context_registry() -> None:
    assert phase3_secondary.FINE_TUNE in phase3_registry.PHASE3_CONTEXT_SPECS
    assert phase3_secondary.BASE in phase3_registry.PHASE3_CONTEXT_SPECS
    assert phase3_secondary.FINE_TUNE != phase3_secondary.BASE


def test_countercurate_pair_reports_fine_tune_minus_base() -> None:
    context = {
        phase3_secondary.FINE_TUNE: _checkpoint(rho_wc=0.7, rho_t=0.6, mae=0.5),
        phase3_secondary.BASE: _checkpoint(rho_wc=0.4, rho_t=0.5, mae=1.25),
    }

    found = phase3_secondary.secondary_labels(
        _models(), context, benchmarks=_EVAL
    )["exploratory"]["countercurate"]

    assert found["label"] == "exploratory"
    assert found["status"] == "reported"
    assert found["fine_tune"] == phase3_secondary.FINE_TUNE
    assert found["base"] == phase3_secondary.BASE
    assert found["rho_t"] == pytest.approx(
        {"fine_tune": 0.6, "base": 0.5, "difference": 0.1}
    )
    assert set(found["benchmarks"]) == set(_EVAL)
    bench = found["benchmarks"][_TALLY]
    assert bench["rho_wc"] == pytest.approx(
        {"fine_tune": 0.7, "base": 0.4, "difference": 0.3}
    )
    methods = bench["methods"]
    assert set(methods) == {
        "zs_single",
        "zs_ensemble",
        "zs_pool_debiased",
        *(f"axiscount_nt_{rung}" for rung in phase3_decision.RUNGS),
        "axiscount_transductive",
    }
    assert methods["axiscount_nt_R2"]["transductive"] is False
    assert methods["axiscount_nt_R2"]["mae"] == {
        "fine_tune": 0.5,
        "base": 1.25,
        "difference": -0.75,
    }
    assert methods["axiscount_transductive"]["transductive"] is True
    assert methods["zs_single"]["top1"] == {
        "fine_tune": 0.3,
        "base": 0.3,
        "difference": 0.0,
    }


def test_countercurate_pair_difference_is_null_when_a_value_is_undefined() -> (
    None
):
    fine = _checkpoint()
    fine["benchmarks"][_PIXMO]["p1"]["within_category"]["rho"] = None
    context = {
        phase3_secondary.FINE_TUNE: fine,
        phase3_secondary.BASE: _checkpoint(),
    }

    found = phase3_secondary.secondary_labels(
        _models(), context, benchmarks=_EVAL
    )["exploratory"]["countercurate"]

    assert found["benchmarks"][_PIXMO]["rho_wc"] == {
        "fine_tune": None,
        "base": 0.4,
        "difference": None,
    }


@pytest.mark.parametrize(
    "context",
    [
        {},
        {phase3_secondary.FINE_TUNE: _checkpoint()},
        {
            phase3_secondary.FINE_TUNE: _checkpoint(),
            phase3_secondary.BASE: _failure(phase3_secondary.BASE),
        },
    ],
)
def test_countercurate_pair_is_missing_without_both_checkpoints(
    context: dict[str, Any],
) -> None:
    models = _models()
    _plant(models, _efficient(_PIXMO), _NAMES)
    _plant(models, _efficient(_TALLY), _NAMES)

    found = phase3_secondary.secondary_labels(models, context, benchmarks=_EVAL)

    pair = found["exploratory"]["countercurate"]
    assert pair["status"] == "missing"
    assert phase3_secondary.BASE in pair["missing"]
    assert "benchmarks" not in pair
    assert found["s1"]["methods"]["axiscount_nt"]["holds"] is True


def test_summary_text_lists_the_counts_s6_and_labels_transductive() -> None:
    models = _models()
    for bench in phase3_decision.DECISION_BENCHMARKS:
        _plant(models, _efficient(bench), _NAMES[:12])
    _plant(models, _s2(_PIXMO, "survives_matched"), _NAMES[:13])
    labels = _labels(models)

    text = phase3_secondary.summary_text(labels, {_PIXMO: 2 / 3, _TALLY: 0.5})

    assert text.startswith("## Secondary (no gate)\n")
    assert (
        "- S1 axis more label-efficient, axiscount_nt: pixmo-test 12 of 18, "
        "tallyqa-simple 12 of 18; label holds." in text
    )
    assert (
        "- S1 axis more label-efficient, axis_only: pixmo-test 0 of 18, "
        "tallyqa-simple 0 of 18; label does not hold." in text
    )
    assert (
        "- S2 survives the matched baseline (transductive): pixmo-test 13 of "
        "18, holds; tallyqa-simple 0 of 18, does not hold." in text
    )
    assert "- S2 prior-dependent (transductive):" in text
    assert "tallyqa-simple 0 of 18, does not hold (tally only, A9)." in text
    assert (
        "- S4 scale labels, digit 1..10: log 0, linear 0, indeterminate 18, "
        "magnitude beyond covariates 0, no result 0." in text
    )
    assert (
        "- S5 N-dominant: pixmo-test 0 of 18, tallyqa-simple 0 of 18." in text
    )
    assert (
        "- S6 share of checkpoints with rho_wc at least 0.50: "
        "pixmo-test 0.667, tallyqa-simple 0.500." in text
    )
    assert "CounterCurate pair (exploratory, no label): missing" in text
    lowered = text.lower()
    assert "training-free repair" not in lowered
    assert "beats" not in lowered
    assert "\u2014" not in text


def test_summary_text_points_to_the_reported_pair() -> None:
    context = {
        phase3_secondary.FINE_TUNE: _checkpoint(),
        phase3_secondary.BASE: _checkpoint(),
    }
    labels = phase3_secondary.secondary_labels(
        _models(), context, benchmarks=_EVAL
    )

    text = phase3_secondary.summary_text(labels, {_PIXMO: 0.0, _TALLY: 0.0})

    assert (
        "- CounterCurate pair (exploratory, no label): fine-tune minus base "
        "in secondary.json." in text
    )


@pytest.fixture
def git_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers the provenance calls of report.write_step without git."""
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **_: "deadbeef" if args[1] == "rev-parse" else "",
    )


_INSTRUMENT = {
    "countbench": {"instrument": {"spearman": 0.9}},
    "pixmo-test": {"instrument": {"spearman": 0.8}},
    "tallyqa-simple": {"instrument": {"spearman": 0.3}},
}


def _model_metrics(index: int, *, seed: int = 0) -> dict[str, Any]:
    rho = 0.6 + 0.01 * index
    bands = {band: 0.2 for band in phase3_decision.NULL_BANDS}
    benches = phase3_decision.DECISION_BENCHMARKS
    p1 = phase3_decision.P1Result(rho, bands, rho, 0.1, 0.1)
    p3 = phase3_decision.P3Result(
        halves={
            half: {
                bench: phase3_decision.Ranking(rho, bands) for bench in benches
            }
            for half in phase3_decision.HALVES
        },
        held_out_rho=(0.8, 0.8),
        seed_rho_t=(0.7, 0.71, 0.72),
        seed_k3=(True, True, True),
    )
    found = _checkpoint(rho_wc=rho)
    found["seed"] = seed
    found["settings"] = phase3_decision.preregistered_settings()
    for bench in benches:
        found["benchmarks"][bench]["p1"]["instrument"] = dict(
            _INSTRUMENT[bench]["instrument"]
        )
    found["decision_inputs"] = {
        "p1": {bench: dataclasses.asdict(p1) for bench in benches},
        "p2": {
            rung: {
                bench: dataclasses.asdict(
                    phase3_decision.P2Result(
                        mae=0.8 + 0.005 * index,
                        mae_b2=1.0,
                        perm_mae_q05=1.2,
                        mae_diff_upper={
                            name: -0.05 - 0.001 * index
                            for name in phase3_decision.REQUIRED_BASELINES[rung]
                        },
                        top1_diff_upper=0.02,
                    )
                )
                for bench in benches
            }
            for rung in phase3_decision.RUNGS
        },
        "p3": dataclasses.asdict(p3),
    }
    return found


def _write(
    results: pathlib.Path, name: str, metrics: Mapping[str, Any]
) -> None:
    report.write_step(
        results,
        phase3_pipeline.RUN,
        name,
        metrics,
        inputs={},
        model_spec=None,
        count_kind=None,
        seeds={"seed": 0},
    )


def _write_models(
    results: pathlib.Path,
    names: Iterable[str],
    efficient: Iterable[str] = (),
    **options: Any,
) -> None:
    planted = set(efficient)
    for index, name in enumerate(names):
        found = _model_metrics(index, **options)
        if name in planted:
            for bench in phase3_decision.DECISION_BENCHMARKS:
                _plant({name: found}, _efficient(bench), [name])
        _write(results, name, found)


def _read(path: pathlib.Path) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return body


def test_update_decision_writes_secondary_json_beside_the_decision(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES, efficient=_NAMES[:12])
    broken = _NAMES[-1]
    _write(tmp_path, broken, _failure(broken))

    decision = phase3_pipeline.update_decision(
        tmp_path, phase3_pipeline.RUN, _INSTRUMENT
    )

    assert decision is not None
    folder = tmp_path / phase3_pipeline.RUN
    body = _read(folder / "secondary.json")
    assert body["seeds"] == {"seed": 0}
    assert body["inputs"]["models"] == list(phase3_pipeline.DECISION_MODELS)
    assert body["inputs"]["context_models"] == list(
        phase3_pipeline.CONTEXT_MODELS
    )
    assert body["inputs"]["load_failed"] == [broken]
    metrics = body["metrics"]
    assert metrics["load_failed"] == [broken]
    assert metrics["s1"]["methods"]["axiscount_nt"]["holds"] is True
    assert metrics["s1"]["methods"]["axiscount_nt"]["count"] == {
        _PIXMO: 12,
        _TALLY: 12,
    }
    assert metrics["exploratory"]["countercurate"]["status"] == "missing"


def test_update_decision_leaves_decision_json_unchanged(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES, efficient=_NAMES)
    expected = {
        name: _model_metrics(index) for index, name in enumerate(_NAMES)
    }
    p1, p2, p3 = phase3_pipeline._decision_inputs(expected)
    instrument_rho = {
        bench: _INSTRUMENT[bench]["instrument"]["spearman"]
        for bench in phase3_decision.DECISION_BENCHMARKS
    }
    reference = phase3_decision.decide_phase3(
        p1,
        p2,
        p3,
        instrument_rho,
        settings=phase3_decision.preregistered_settings(),
    )

    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)

    body = _read(tmp_path / phase3_pipeline.RUN / "decision.json")
    assert body["metrics"] == json.loads(
        json.dumps(report._json_value(reference.to_dict()))
    )
    assert body["inputs"] == {
        "models": list(phase3_pipeline.DECISION_MODELS),
        "covariates_run": phase3_pipeline.COVARIATES_RUN,
        "instrument_rho": instrument_rho,
        "load_failed": [],
    }


def _context(rho_t: float, *, seed: int = 0) -> dict[str, Any]:
    found = _model_metrics(0, seed=seed)
    found["synthetic"]["seeds"]["0"]["rho_t"] = rho_t
    return found


def _pair_after_update(results: pathlib.Path) -> dict[str, Any]:
    phase3_pipeline.update_decision(results, phase3_pipeline.RUN, _INSTRUMENT)
    body = _read(results / phase3_pipeline.RUN / "secondary.json")
    pair: dict[str, Any] = body["metrics"]["exploratory"]["countercurate"]
    return pair


def test_update_decision_reads_the_countercurate_pair_at_seed_0(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES)
    _write(tmp_path, phase3_secondary.FINE_TUNE, _context(0.75))
    _write(tmp_path, phase3_secondary.BASE, _context(0.5))
    folder = tmp_path / phase3_pipeline.RUN

    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)

    pair = _read(folder / "secondary.json")["metrics"]["exploratory"][
        "countercurate"
    ]
    assert pair["status"] == "reported"
    assert pair["rho_t"]["difference"] == pytest.approx(0.25)

    _write(tmp_path, phase3_secondary.BASE, _context(0.5, seed=1))
    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)

    pair = _read(folder / "secondary.json")["metrics"]["exploratory"][
        "countercurate"
    ]
    assert pair["status"] == "missing"
    assert pair["missing"] == [phase3_secondary.BASE]


def test_update_decision_drops_a_context_checkpoint_with_other_settings(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES)
    _write(tmp_path, phase3_secondary.FINE_TUNE, _context(0.75))
    base = _context(0.5)
    key = next(iter(base["settings"]))
    base["settings"] = {**base["settings"], key: "other"}
    _write(tmp_path, phase3_secondary.BASE, base)

    pair = _pair_after_update(tmp_path)

    assert pair["status"] == "missing"
    assert pair["missing"] == [phase3_secondary.BASE]


def test_update_decision_drops_a_context_checkpoint_with_other_covariates(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES)
    fine = _context(0.75)
    fine["benchmarks"][_TALLY]["p1"]["instrument"] = {"spearman": 0.1}
    _write(tmp_path, phase3_secondary.FINE_TUNE, fine)
    _write(tmp_path, phase3_secondary.BASE, _context(0.5))

    pair = _pair_after_update(tmp_path)

    assert pair["status"] == "missing"
    assert pair["missing"] == [phase3_secondary.FINE_TUNE]


def test_update_decision_writes_no_decision_when_the_secondary_fails(
    tmp_path: pathlib.Path, git_stub: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_models(tmp_path, _NAMES)

    def broken(*_: object, **__: object) -> dict[str, object]:
        raise KeyError("unknown scale label")

    monkeypatch.setattr(phase3_secondary, "secondary_labels", broken)

    with pytest.raises(KeyError):
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
    assert not (tmp_path / phase3_pipeline.RUN / "decision.json").exists()


def test_update_decision_keeps_the_secondary_section_in_the_summary(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES, efficient=_NAMES[:12])

    decision = phase3_pipeline.update_decision(
        tmp_path, phase3_pipeline.RUN, _INSTRUMENT
    )
    report.write_summary(tmp_path, phase3_pipeline.RUN)

    assert decision is not None
    summary = (tmp_path / phase3_pipeline.RUN / "summary.md").read_text("utf-8")
    assert summary.startswith(
        f"# Run: phase3\n\nDecision: **{decision.decision}**\n"
    )
    assert phase3_decision.summary_text(decision).strip() in summary
    section = summary.index("## Secondary (no gate)")
    assert section < summary.index("## Step results")
    assert "axiscount_nt: pixmo-test 12 of 18" in summary[section:]
    assert "- S6 share of checkpoints with rho_wc at least 0.50:" in summary
    assert "- [secondary.json](secondary.json)" in summary
    assert "- [decision.json](decision.json)" in summary


def test_update_decision_writes_no_secondary_while_a_checkpoint_is_missing(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES[:-1])

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )
    assert not (tmp_path / phase3_pipeline.RUN / "secondary.json").exists()


def test_update_decision_removes_a_stale_secondary_with_the_decision(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES)
    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)
    folder = tmp_path / phase3_pipeline.RUN
    assert (folder / "secondary.json").is_file()
    _write_models(tmp_path, _NAMES[:1], seed=1)

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )
    assert not (folder / "decision.json").exists()
    assert not (folder / "secondary.json").exists()
    summary = (folder / "summary.md").read_text("utf-8")
    assert "Secondary" not in summary
    assert "secondary.json" not in summary
    assert summary.startswith("# Run: phase3\n\n## Step results\n")


def test_update_decision_removes_a_secondary_left_without_its_decision(
    tmp_path: pathlib.Path, git_stub: None
) -> None:
    _write_models(tmp_path, _NAMES)
    phase3_pipeline.update_decision(tmp_path, phase3_pipeline.RUN, _INSTRUMENT)
    folder = tmp_path / phase3_pipeline.RUN
    (folder / "decision.json").unlink()
    _write_models(tmp_path, _NAMES[:1], seed=1)

    assert (
        phase3_pipeline.update_decision(
            tmp_path, phase3_pipeline.RUN, _INSTRUMENT
        )
        is None
    )
    assert not (folder / "secondary.json").exists()
    summary = (folder / "summary.md").read_text("utf-8")
    assert "secondary.json" not in summary
    assert summary.startswith("# Run: phase3\n\n## Step results\n")


def test_secondary_labels_never_mutate_their_inputs() -> None:
    models = _models()
    before = copy.deepcopy(models)

    _labels(models)

    assert models == before
