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
        (0.45, 0.5, 0.5, 0.02, 0.05, 0.6, "kill"),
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
    cv = seen.SchemeResult(None, within, None, band)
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
        {"known_vs_seen_text": known.CosineBand(cosine, 0.1, 0.08, ())},
    )
    decision = report.decide_pilot(text, image)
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
    assert payload["package_versions"]["numpy"] == np.__version__
    assert payload["package_versions"]["python"] == platform.python_version()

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


def test_unsafe_result_paths_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="run"):
        report.write_summary(tmp_path, "../pilot")
    assert list(tmp_path.iterdir()) == []
