"""Pilot decision rules and reproducible result artifacts."""

from collections.abc import Mapping
import dataclasses
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import re
import subprocess
from typing import Literal
from typing import Protocol

import numpy as np

from clipfam.analysis import known
from clipfam.analysis import seen

KILL_WITHIN_GROUP_RHO = 0.30
CONTINUE_WITHIN_GROUP_RHO = 0.50
MIN_SEEN_AUROC_GAIN = 0.01

MIN_PARTIAL_SPEARMAN = 0.0
_PACKAGES = (
    "clipfam",
    "huggingface-hub",
    "nltk",
    "numpy",
    "open-clip-torch",
    "pandas",
    "pillow",
    "pyarrow",
    "scikit-learn",
    "scipy",
    "torch",
    "transformers",
)
_ARTIFACT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

type DecisionName = Literal["kill", "continue", "unclear"]


class _Result(Protocol):
    def to_dict(self) -> dict[str, object]: ...


class Verdict(Protocol):
    """A run decision and the reasons listed under it in the summary."""

    @property
    def decision(self) -> str:
        """The decision label."""

    @property
    def reasons(self) -> tuple[str, ...]:
        """One sentence per reason."""


@dataclasses.dataclass(frozen=True)
class PilotDecision:
    """A pilot verdict and the evidence behind it."""

    decision: DecisionName
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Export the verdict and reasons for JSON."""
        return {"decision": self.decision, "reasons": list(self.reasons)}


def decide_pilot(
    seen_result: seen.SeenResult | None,
    known_result: known.KnownResult | None,
    *,
    norm_key: str,
) -> PilotDecision:
    """Apply the kill and continue rules to the primary text direction.

    Args:
        seen_result: Primary text exposure run. Use ridge with groups held out.
        known_result: Primary image run including class-held-out text scores.
        norm_key: Key of the pre-normalization norm in the text controls.

    Raises:
        ValueError: The requested norm control is missing from a text result.

    Returns:
        A verdict with evidence from valid metrics only. The image-side
        exposure variant is reported but does not replace the primary one.
    """
    rho = norm = random_rho = partial = None
    if seen_result is not None:
        ridge = seen_result.methods.get("ridge")
        logo = ridge.schemes.get("logo") if ridge is not None else None
        if logo is not None:
            rho = logo.within_group.mean
            partial = logo.partial_spearman
        if norm_key not in seen_result.control_within_group:
            raise ValueError(f"Norm control {norm_key!r} is missing")
        norm = seen_result.control_within_group[norm_key].mean
        random_rho = seen_result.random_band.within_group.mean

    reasons = []
    if rho is not None:
        if rho < KILL_WITHIN_GROUP_RHO:
            reasons.append(
                f"Held-out within-group rho {rho:.3f} is below "
                f"{KILL_WITHIN_GROUP_RHO:.2f}."
            )
        if norm is not None and rho <= abs(norm):
            reasons.append(
                f"Within-group rho {rho:.3f} does not exceed the absolute "
                f"norm-control rho ({abs(norm):.3f})."
            )
        if random_rho is not None and rho <= random_rho:
            reasons.append(
                f"Within-group rho {rho:.3f} does not exceed the "
                f"random band ({random_rho:.3f})."
            )
    if partial is not None and partial <= MIN_PARTIAL_SPEARMAN:
        reasons.append(f"Partial Spearman {partial:.3f} is not positive.")

    comparison = None
    auc: dict[str, float | None] = {}
    if known_result is not None:
        comparison = known_result.cosines.get("known_vs_seen_text")
        auc = known_result.auroc
    baseline_keys = ("mcm+norm", "msp+norm")
    baselines = [
        (key, value)
        for key in baseline_keys
        if (value := auc.get(key)) is not None
    ]
    baseline_key, baseline = max(
        baselines, key=lambda item: item[1], default=("", None)
    )
    text_auc = _best_auc(
        auc, tuple(f"{key}+seen_text" for key in baseline_keys)
    )
    known_auc = _best_auc(auc, tuple(f"{key}+known" for key in baseline_keys))
    cosine = comparison.cosine if comparison is not None else None
    cosine_threshold = comparison.decision_abs_q95 if comparison else None
    inside_null = (
        cosine is not None
        and cosine_threshold is not None
        and abs(cosine) <= cosine_threshold
    )
    if (
        baseline is not None
        and text_auc is not None
        and inside_null
        and text_auc < baseline + MIN_SEEN_AUROC_GAIN
    ):
        reasons.append(
            f"Best text stack adds {text_auc - baseline:+.3f} AUROC over "
            f"{baseline_key.upper().replace('+NORM', '+norm')} (less than "
            f"{MIN_SEEN_AUROC_GAIN:.2f}); its cosine with known does not "
            "exceed both the covariance-matched and class-level null bands."
        )
    if reasons:
        return PilotDecision("kill", tuple(reasons))

    if (
        rho is None
        or rho < CONTINUE_WITHIN_GROUP_RHO
        or norm is None
        or random_rho is None
        or partial is None
        or cosine_threshold is None
        or cosine is None
    ):
        return PilotDecision(
            "unclear",
            (
                "The pilot does not establish the required within-group "
                "signal and cosine/AUROC evidence.",
            ),
        )

    text_reason = f"Held-out within-group rho is {rho:.3f}."
    if cosine > cosine_threshold:
        return PilotDecision(
            "continue",
            (text_reason, f"Known and seen-text align (cosine {cosine:.3f})."),
        )

    label_free = [
        auc.get(name) for name in ("mcm", "msp", "norm", *baseline_keys)
    ]
    if (
        (cosine < -cosine_threshold or (inside_null and text_auc is not None))
        and known_auc is not None
        and all(value is not None and known_auc > value for value in label_free)
    ):
        return PilotDecision(
            "continue",
            (
                text_reason,
                f"The directions do not positively align "
                f"(cosine {cosine:.3f}), and the known score beats each "
                "label-free baseline.",
            ),
        )
    return PilotDecision(
        "unclear",
        (
            text_reason,
            "The cosine and AUROC evidence establishes neither "
            "alignment nor a dissociation with improved known AUROC.",
        ),
    )


def _best_auc(
    auc: Mapping[str, float | None], keys: tuple[str, ...]
) -> float | None:
    return max(
        (value for key in keys if (value := auc.get(key)) is not None),
        default=None,
    )


def _safe_name(name: str, field: str) -> str:
    if not _ARTIFACT_NAME.fullmatch(name) or name.endswith("."):
        raise ValueError(f"Invalid {field} name: {name!r}")
    return name


def _json_value(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.floating):
        return _json_value(float(value))
    if isinstance(value, (np.integer, np.bool_, np.str_)):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Cannot serialize {type(value).__name__} in a report")


def _package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _source_pathspec(results_dir: Path, repo_dir: Path | None) -> list[str]:
    """Return the Git pathspec that leaves generated results out.

    Result files written by the current run would otherwise mark the tree as
    dirty, so the flag would only ever describe the outputs, not the code.

    Args:
        results_dir: Root directory for results.
        repo_dir: Checkout directory; defaults to cwd.

    Returns:
        The pathspec for the source files of the checkout.
    """
    root = (repo_dir or Path.cwd()).resolve()
    target = results_dir.resolve()
    if not target.is_relative_to(root) or target == root:
        return ["."]
    return [".", f":(exclude){target.relative_to(root).as_posix()}"]


def write_step(
    results_dir: Path,
    run: str,
    step: str,
    result: Mapping[str, object] | _Result,
    *,
    inputs: Mapping[str, object],
    model_spec: Mapping[str, object] | None,
    count_kind: str | None,
    seeds: Mapping[str, int],
    repo_dir: Path | None = None,
) -> Path:
    """Write a step's strict JSON metrics and provenance.

    Args:
        results_dir: Root directory for results.
        run: Single directory name for this run.
        step: Step name without the JSON extension.
        result: Metrics mapping or an object exposing to_dict.
        inputs: Input identifiers, paths and run settings.
        model_spec: Model identifier and configuration, if applicable.
        count_kind: Frequency source key, if applicable.
        seeds: Names and values of random seeds.
        repo_dir: Checkout directory for Git provenance; defaults to cwd.

    Returns:
        Path of the JSON artifact.
    """
    folder = results_dir / _safe_name(run, "run")
    output = folder / f"{_safe_name(step, 'step')}.json"
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                *_source_pathspec(results_dir, repo_dir),
            ],
            cwd=repo_dir,
            text=True,
        ).strip()
    )
    payload = {
        "metrics": result if isinstance(result, Mapping) else result.to_dict(),
        "inputs": inputs,
        "model_spec": model_spec,
        "count_kind": count_kind,
        "seeds": seeds,
        "package_versions": _package_versions(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
    }
    text = json.dumps(
        _json_value(payload), indent=2, sort_keys=True, allow_nan=False
    )
    folder.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    return output


def write_summary(
    results_dir: Path, run: str, decision: Verdict | None = None
) -> Path:
    """Write the run's short Markdown summary and links to step artifacts.

    Args:
        results_dir: Root directory for results.
        run: Single directory name for this run.
        decision: Optional replacement verdict. None keeps an existing verdict.

    Returns:
        Path of the Markdown summary.
    """
    folder = results_dir / _safe_name(run, "run")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "summary.md"
    lines = [f"# Run: {run}", ""]
    if decision is not None:
        lines.extend((f"Decision: **{decision.decision}**", ""))
        lines.extend(f"- {reason}" for reason in decision.reasons)
        lines.append("")
    elif output.is_file():
        _, _, body = output.read_text(encoding="utf-8").partition("\n\n")
        block = body.partition("\n## Step results\n")[0].rstrip()
        if block.startswith("Decision: **"):
            lines.extend((block, ""))
    steps = sorted(folder.glob("*.json"))
    if steps:
        lines.extend(("## Step results", ""))
        lines.extend(f"- [{path.name}]({path.name})" for path in steps)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
