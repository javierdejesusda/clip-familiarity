from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pytest

from clipfam import report
from clipfam.analysis import known
from clipfam.analysis import seen


@pytest.mark.parametrize(
    ("rho", "norm", "random", "seen_gain", "known_gain", "cosine", "expected"),
    [
        (0.29, 0.1, 0.1, 0.02, 0.05, 0.6, "kill"),
        (0.45, 0.5, 0.1, 0.02, 0.05, 0.6, "kill"),
        (0.45, 0.1, 0.5, 0.02, 0.05, 0.6, "kill"),
        (0.45, -0.45, 0.1, 0.02, 0.05, 0.6, "kill"),
        (0.55, 0.1, 0.1, 0.009, 0.05, 0.05, "kill"),
        (0.55, 0.1, 0.1, 0.02, 0, 0.6, "continue"),
        (0.55, 0.1, 0.1, None, None, 0.6, "continue"),
        (0.55, 0.1, 0.1, 0.02, 0.05, -0.6, "continue"),
        (0.55, 0.1, 0.1, 0.02, 0.05, 0.05, "continue"),
        (0.55, 0.1, 0.1, 0.02, 0, 0.05, "unclear"),
        (0.4, 0.1, 0.1, 0.02, 0.05, 0.6, "unclear"),
        (None, 0.1, 0.1, 0.02, 0.05, 0.6, "unclear"),
        (0.55, 0.1, 0.1, 0.02, 0.05, None, "unclear"),
        (0.5, 0.1, 0.1, 0.01, 0.05, 0.1, "continue"),
    ],
)
def test_pilot_decision(
    rho, norm, random, seen_gain, known_gain, cosine, expected
):
    within = seen.WithinGroup({}, rho)
    band = seen.SpearmanBand(None, seen.WithinGroup({}, random), (), ())
    cv = seen.SchemeResult(None, within, 0.2, band, 100)
    text = seen.SeenResult(
        {"ridge": seen.MethodResult(np.array([1.0]), {"logo": cv})},
        band,
        {"norm": norm},
        {"norm": seen.WithinGroup({}, norm)},
    )
    direction = known.DirectionResult(np.array([1.0]), np.array([1.0]))
    image = known.KnownResult(
        direction,
        direction,
        {
            "mcm": 0.69,
            "msp": 0.68,
            "msp+norm": 0.69,
            "norm": 0.60,
            "mcm+norm": 0.70,
            "mcm+norm+seen_image": None
            if seen_gain is None
            else 0.70 + seen_gain,
            "mcm+norm+seen_text": None
            if seen_gain is None
            else 0.70 + seen_gain,
            "mcm+norm+known": None if known_gain is None else 0.70 + known_gain,
        },
        {
            "known_vs_seen_text": known.CosineBand(
                cosine, 0.1, 0.08, (), covariance_abs_q95=0.1
            )
        },
    )
    decision = report.decide_pilot(text, image, norm_key="norm")
    assert decision.decision == expected
    assert decision.to_dict()["decision"] == expected
    assert decision.reasons


def test_writer_saves_metrics_provenance_and_short_summary(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    path = report.write_step(
        tmp_path / "results",
        "pilot",
        "seen",
        {
            "rho": np.float32(0.5),
            "direction": np.array([1, 0]),
            "precise": np.longdouble(0.75),
            "undefined": float("nan"),
        },
        inputs={"source": Path("data/counts.json")},
        model_spec={"name": "b32"},
        count_kind="integrated_tlemmatized_i0.7",
        seeds={"seen": 7},
        repo_dir=repo,
    )
    assert path == tmp_path / "results" / "pilot" / "seen.json"
    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    payload = json.loads(raw)
    assert payload["metrics"] == {
        "rho": 0.5,
        "direction": [1, 0],
        "undefined": None,
        "precise": 0.75,
    }
    assert payload["inputs"] == {"source": str(Path("data/counts.json"))}
    assert payload["model_spec"] == {"name": "b32"}
    assert payload["count_kind"] == "integrated_tlemmatized_i0.7"
    assert payload["seeds"] == {"seen": 7}
    assert payload["git_sha"] == sha
    assert payload["git_dirty"] is bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True
        ).strip()
    )
    assert payload["package_versions"]["numpy"] == np.__version__
    assert payload["package_versions"]["python"] == platform.python_version()
    assert payload["package_versions"]["transformers"] == metadata.version(
        "transformers"
    )

    summary = report.write_summary(
        tmp_path / "results",
        "pilot",
        report.PilotDecision("unclear", ("Insufficient evidence.",)),
    )
    assert summary == path.parent / "summary.md"
    text = summary.read_text(encoding="utf-8")
    assert "unclear" in text
    assert "Insufficient evidence." in text
    assert "seen.json" in text


def test_summary_without_decision_keeps_verdict_and_refreshes_links(tmp_path):
    initial = report.PilotDecision("kill", ("First reason.", "Second reason."))
    summary = report.write_summary(tmp_path, "pilot", initial)
    (summary.parent / "known.json").touch()

    assert report.write_summary(tmp_path, "pilot") == summary
    assert (
        "Decision: **kill**\n\n- First reason.\n- Second reason.\n"
        in summary.read_text(encoding="utf-8")
    )
    assert "[known.json](known.json)" in summary.read_text(encoding="utf-8")

    report.write_summary(tmp_path, "pilot", report.PilotDecision("unclear", ()))
    text = summary.read_text(encoding="utf-8")
    assert "Decision: **unclear**" in text
    assert "First reason." not in text


def test_unsafe_result_paths_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="run"):
        report.write_summary(tmp_path, "../pilot")
    assert list(tmp_path.iterdir()) == []


def _text_result(partial, norm_key="norm"):
    within = seen.WithinGroup({}, 0.65)
    band = seen.SpearmanBand(None, seen.WithinGroup({}, 0.1), (), ())
    cv = seen.SchemeResult(None, within, partial, band, 100)
    return seen.SeenResult(
        {"ridge": seen.MethodResult(np.array([1.0]), {"logo": cv})},
        band,
        {},
        {norm_key: seen.WithinGroup({}, 0.2)},
    )


@pytest.mark.parametrize("partial", [-0.1, 0])
def test_nonpositive_partial_spearman_kills(partial):
    result = report.decide_pilot(_text_result(partial), None, norm_key="norm")
    assert result.decision == "kill"
    assert any("Partial Spearman" in reason for reason in result.reasons)


def test_missing_explicit_norm_control_raises():
    with pytest.raises(ValueError, match="Norm control 'raw_norm'"):
        report.decide_pilot(_text_result(0.2), None, norm_key="raw_norm")
    verdict = report.decide_pilot(
        _text_result(0.2, "raw_norm"), None, norm_key="raw_norm"
    )
    assert verdict.decision == "unclear"


def test_seen_gain_uses_stronger_msp_norm_baseline():
    direction = known.DirectionResult(np.array([1.0]), np.array([1.0]))
    image = known.KnownResult(
        direction,
        direction,
        {
            "mcm+norm": 0.70,
            "msp+norm": 0.76,
            "mcm+norm+seen_text": 0.765,
            "msp+norm+seen_text": 0.764,
        },
        {
            "known_vs_seen_text": known.CosineBand(
                0.05, 0.1, 0.08, (), covariance_abs_q95=0.1
            )
        },
    )
    result = report.decide_pilot(_text_result(0.2), image, norm_key="norm")
    assert result.decision == "kill"
    assert any(
        "MSP+norm" in reason and "+0.005" in reason for reason in result.reasons
    )


@pytest.mark.parametrize(
    ("covariance", "permutation"), [(0.30, 0.10), (0.10, 0.30)]
)
def test_decision_uses_both_fitted_cosine_bands(covariance, permutation):
    direction = known.DirectionResult(np.array([1.0]), np.array([1.0]))
    image = known.KnownResult(
        direction,
        direction,
        {"mcm+norm": 0.70, "msp+norm": 0.69, "mcm+norm+seen_text": 0.705},
        {
            "known_vs_seen_text": known.CosineBand(
                0.2, 0.1, permutation, (), covariance_abs_q95=covariance
            )
        },
    )
    result = report.decide_pilot(_text_result(0.2), image, norm_key="norm")
    assert result.decision == "kill"
    assert "covariance-matched and class-level null bands" in result.reasons[0]


def test_undefined_partial_cannot_produce_continue():
    direction = known.DirectionResult(np.array([1.0]), np.array([1.0]))
    image = known.KnownResult(
        direction,
        direction,
        {},
        {
            "known_vs_seen_text": known.CosineBand(
                0.9, 0.1, 0.1, (), covariance_abs_q95=0.1
            )
        },
    )
    result = report.decide_pilot(_text_result(None), image, norm_key="norm")
    assert result.decision == "unclear"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_git_dirty_ignores_result_files_but_not_source_edits(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-q", "-m", "init")

    def dirty() -> object:
        path = report.write_step(
            repo / "results",
            "run",
            "step",
            {"rho": 0.5},
            inputs={},
            model_spec=None,
            count_kind=None,
            seeds={},
            repo_dir=repo,
        )
        return json.loads(path.read_text(encoding="utf-8"))["git_dirty"]

    assert dirty() is False
    assert dirty() is False
    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert dirty() is True
