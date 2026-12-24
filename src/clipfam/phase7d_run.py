"""Phase 7 Stage 7D runner: the check after seed 1, and the final comparison.

Executable via `python -m clipfam.phase7d_run --stage <stage>`:
  - `gate`: Applies the committed check to seed 1 and prints one `GATE` line.
    Seeds 2 and 3 start only after a person has read it.
  - `summary`: Writes the control table and `decision.json` from the saved
    files, on a CPU.

The arms are trained and evaluated by `phase7_run` (`train-arm`, `eval-arm`)
and scored by `phase7c_run` (`controls`), in this order. The rules are in
`analysis/phase7d_decision.py`, committed before any run code existed. The
registered T2 count of an arm is the one of its evaluation, as in Stage 7C.
The sealed set T4 appears in aggregates only.
"""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import json
import pathlib
from typing import Any

from clipfam import phase7_run as run7
from clipfam import phase7c_run as run7c
from clipfam.analysis import phase7c_controls as ctl
from clipfam.analysis import phase7d_decision as rules

ARMS = run7c.NATURAL_COUNT_ARMS
GATE_FILE = "gate.json"
RULES_COMMIT = "e249c14"
"""Commit of the decision rules, pushed before any run code existed."""
T2_ITEMS = 491
PIXMO_ITEMS = 962
"""Items behind the balanced reference counts of the rules."""


@dataclasses.dataclass(frozen=True, eq=False)
class SeedScores:
    """Everything the rules and tables read of one natural-count seed.

    Attributes:
        table: Its entry of `controls.json`.
        endpoints: The numbers that the rules compare.
    """

    table: Mapping[str, Any]
    endpoints: rules.NaturalSeed


def load_seed(
    arm: str,
    *,
    out_dir: pathlib.Path,
    casp_dir: pathlib.Path,
    stage7c_dir: pathlib.Path,
) -> SeedScores:
    """Scores one natural-count arm from its saved files.

    Args:
        arm: The arm.
        out_dir: Stage 7D results directory.
        casp_dir: Directory of the arm evaluations.
        stage7c_dir: Stage 7C results directory, for the PixMo-Count images
            that every model leaves out.

    Returns:
        The scores.

    Raises:
        ValueError: The items are not those of the balanced reference.
    """
    record = run7c._read_json(out_dir / "controls" / f"{arm}.json")
    evaluation = run7c._read_json(casp_dir / arm / "eval_merged.json")["scores"]
    overlap = run7c._read_json(stage7c_dir / run7c.OVERLAP_FILE)
    table = {
        "adapter": record["adapter"],
        "image_blind": record["image_blind"],
        **run7c.counting_controls(
            run7c._read_arrays(out_dir / "scores" / f"{arm}.npz"),
            float(record["logit_scale"]),
            frozenset(overlap["removed_image_sha256"]),
        ),
    }
    for key, name, expected in (
        ("t2", "T2", T2_ITEMS),
        ("pixmo_count", "PixMo-Count", PIXMO_ITEMS),
    ):
        items = table[key]["items"]
        if items != expected:
            raise ValueError(f"{arm}: {items} {name} items, not {expected}")
    return SeedScores(
        table=table,
        endpoints=rules.NaturalSeed(
            t2_correct=int(evaluation["t2"]["correct"]),
            t2_with_offsets=int(table["t2"]["with_offsets"]),
            pixmo_correct=int(
                table["pixmo_count"]["correct"][ctl.PRIMARY_TEMPLATE]
            ),
            in10k_pct=float(evaluation["imagenet_10k"]["top1"]),
            flickr_pct=float(evaluation["flickr_1k"]["r1"]),
        ),
    )


def _check(seed: rules.NaturalSeed) -> dict[str, Any]:
    return rules.check_first_seed(
        t2_correct=seed.t2_correct, pixmo_correct=seed.pixmo_correct
    )


def run_gate(
    *,
    out_dir: pathlib.Path = run7c.STAGE7D_DIR,
    casp_dir: pathlib.Path = run7.CASP7_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
) -> dict[str, Any]:
    """Applies the committed check to seed 1.

    Args:
        out_dir: Stage 7D results directory.
        casp_dir: Directory of the arm evaluations.
        stage7c_dir: Stage 7C results directory.

    Returns:
        The endpoints of seed 1, the check, and the advice, `go` or `stop`,
        as written to `gate.json`.
    """
    seed = load_seed(
        ARMS[0], out_dir=out_dir, casp_dir=casp_dir, stage7c_dir=stage7c_dir
    ).endpoints
    check = _check(seed)
    record = {
        "arm": ARMS[0],
        **dataclasses.asdict(seed),
        "check": check,
        "advice": "go" if check["go_on"] else "stop",
    }
    run7c._write_json(out_dir / GATE_FILE, record)
    return record


def run_summary(
    *,
    out_dir: pathlib.Path = run7c.STAGE7D_DIR,
    casp_dir: pathlib.Path = run7.CASP7_DIR,
    stage7c_dir: pathlib.Path = run7c.STAGE7C_DIR,
) -> dict[str, Any]:
    """Writes the control table and the decision from the saved files.

    Args:
        out_dir: Stage 7D results directory.
        casp_dir: Directory of the arm evaluations.
        stage7c_dir: Stage 7C results directory.

    Returns:
        The decision. `balance` is None until all three seeds are complete,
        and `first_seed` is None without seed 1.

    Raises:
        FileNotFoundError: No seed has both its evaluation and its controls.
    """
    scores = {
        seed: load_seed(
            arm, out_dir=out_dir, casp_dir=casp_dir, stage7c_dir=stage7c_dir
        )
        for seed, arm in zip(rules.SEEDS, ARMS, strict=True)
        if (out_dir / "controls" / f"{arm}.json").is_file()
        and (casp_dir / arm / "eval_merged.json").is_file()
    }
    if not scores:
        raise FileNotFoundError(f"no complete natural-count seed in {out_dir}")
    run7c._write_json(
        out_dir / run7c.CONTROLS_FILE,
        {
            "post_hoc": True,
            "models": {
                ARMS[rules.SEEDS.index(seed)]: value.table
                for seed, value in scores.items()
            },
        },
    )
    endpoints = {seed: value.endpoints for seed, value in scores.items()}
    first = rules.SEEDS[0]
    decision = {
        "post_hoc": True,
        "rules": "src/clipfam/analysis/phase7d_decision.py",
        "rules_commit": RULES_COMMIT,
        "seeds": list(endpoints),
        "first_seed": _check(endpoints[first]) if first in endpoints else None,
        "balance": (
            rules.decide_balance(list(endpoints.values()))
            if len(endpoints) == len(rules.SEEDS)
            else None
        ),
    }
    run7c._write_json(out_dir / run7c.DECISION_FILE, decision)
    return decision


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser for `python -m clipfam.phase7d_run`."""
    parser = argparse.ArgumentParser(description="Phase 7 Stage 7D runner.")
    parser.add_argument("--stage", required=True, choices=("gate", "summary"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the Stage 7D stages."""
    args = build_parser().parse_args(argv)
    if args.stage == "gate":
        print("GATE", json.dumps(run_gate()))
    else:
        run_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
