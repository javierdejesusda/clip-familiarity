"""The pre-set Phase 5 step-A decisions over per-encoder records.

Pure rules of the adopted Phase 5 protocol: the kill rule (line 54), the
near-threshold fixed point of loader parity (line 48), C* and the
parity-failed labels (line 60), base selection (line 58) and gate S2 (line
69). The encoder metadata the rules read (group, corpus, license, published
ImageNet-1k number, base candidates) comes from `phase5_registry`; the
measured values (T2, parity outcomes, parameter counts, D probe `rho_wc`)
come from the runner. Every result has a JSON-ready dict form.
"""

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
import dataclasses
import enum
import math
from typing import Any

from clipfam import phase5_registry
from clipfam.analysis import phase5_metrics

T2_ITEMS = 491
"""CountBench items scored by T2."""
KILL_THRESHOLD = 394
"""T2 correct out of 491 at which the kill rule fires (protocol line 54)."""
NEAR_THRESHOLD_ITEMS = 15
"""Items within which an encoder takes the 10,000-image check."""
FAILED_PARITY_LABEL = "measured under a load that failed parity"
BASE_LICENSES = ("apache-2.0", "mit")
"""Licenses a base may carry (protocol line 58), compared case-blind."""
BASE_CORPORA = ("WebLI", "PE", phase5_registry.OPENAI_WIT)
"""Corpora a base may come from (not LAION-lineage)."""
_CORPORA_TEXT = f"{', '.join(BASE_CORPORA[:-1])} or {BASE_CORPORA[-1]}"
MAX_VISION_PARAMS = 450_000_000
"""The "at most about 450M" vision tower cap of protocol line 58, as a hard
cap. open_clip 4.2.2 builds the SigLIP 2 so400m vision towers with
427,680,704 (ViT-SO400M-14-SigLIP2) and 428,256,704
(ViT-SO400M-16-SigLIP2-384) parameters, so both fit."""
BASE_RHO_MARGIN = 0.01
"""Within this D probe `rho_wc` of the highest, the smaller tower wins."""
S2_MIN_POINT = 0.05
"""Smallest H_nl advantage on D_b that passes gate S2 (protocol line 69)."""
_ROUNDING = 1e-9
"""Absorbs float error at the decision boundaries (0.60 - 0.59 > 0.01)."""
_GROUPS = (phase5_registry.G_FROZEN_GROUP, phase5_registry.G_TUNED_GROUP)


class PendingCheckError(ValueError):
    """A T2 value is read while a near-threshold check is still owed."""


class ParityState(enum.StrEnum):
    """Outcome of one loader parity check."""

    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED = "failed"


@dataclasses.dataclass(frozen=True)
class ParityCheck:
    """The state of one parity check of one encoder.

    An encoder gets one loader fix and one rerun: FAILED with `fix_used`
    False is a first failure whose rerun is still owed; FAILED with
    `fix_used` True is final.

    Attributes:
        state: Outcome of the latest run.
        fix_used: Whether the check ran with the encoder's one loader fix
            (its rerun, or a later check of an encoder already fixed).

    Raises:
        ValueError: A check that has not run used a fix.
    """

    state: ParityState = ParityState.NOT_RUN
    fix_used: bool = False

    def __post_init__(self) -> None:
        """Rejects a fix on a check that has not run."""
        if self.state is ParityState.NOT_RUN and self.fix_used:
            raise ValueError("a check that has not run cannot use a fix")

    @property
    def final_failure(self) -> bool:
        """Whether the check failed after its loader fix and rerun."""
        return self.state is ParityState.FAILED and self.fix_used

    @property
    def rerun_owed(self) -> bool:
        """Whether the check failed once and its rerun is still owed."""
        return self.state is ParityState.FAILED and not self.fix_used

    def as_dict(self) -> dict[str, Any]:
        """Returns the check with JSON types only."""
        return {"state": str(self.state), "fix_used": self.fix_used}


@dataclasses.dataclass(frozen=True)
class EncoderRecord:
    """What the step-A decisions read about one encoder.

    Attributes:
        name: Encoder name in `phase5_registry.ENCODERS`.
        group: 'g_frozen' or 'g_tuned'.
        t2_correct: T2 items correct out of 491.
        published: Whether a published ImageNet-1k zero-shot number exists.
        parity_1k: The 1,000-image parity check.
        parity_10k: The 10,000-image parity check.
        vision_params: Measured vision tower parameters.
        total_params: Measured parameters of the whole dual encoder.
        license_id: License identifier of the weights.
        license_evidence: Whether evidence covering the weights exists.
        corpus: Pretraining corpus label.
        d_probe_rho_wc: D probe `rho_wc`, or None when not measured.

    Raises:
        ValueError: A field is out of range or inconsistent.
    """

    name: str
    group: str
    t2_correct: int
    published: bool
    parity_1k: ParityCheck
    parity_10k: ParityCheck
    vision_params: int
    total_params: int
    license_id: str
    license_evidence: bool
    corpus: str
    d_probe_rho_wc: float | None

    def __post_init__(self) -> None:
        """Rejects out-of-range or inconsistent fields."""
        if not 0 <= self.t2_correct <= T2_ITEMS:
            raise ValueError(f"{self.name}: T2 must lie in [0, {T2_ITEMS}]")
        if self.group not in _GROUPS:
            raise ValueError(f"{self.name}: unknown group {self.group!r}")
        ran = (self.parity_1k.state, self.parity_10k.state) != (
            ParityState.NOT_RUN,
            ParityState.NOT_RUN,
        )
        if not self.published and ran:
            raise ValueError(
                f"{self.name}: no published number, so no parity check runs"
            )
        if not 0 < self.vision_params <= self.total_params:
            raise ValueError(f"{self.name}: invalid parameter counts")
        if self.parity_1k.fix_used and self.parity_10k.rerun_owed:
            raise ValueError(
                f"{self.name}: the encoder already used its one loader fix, "
                "so a 10,000-image failure is final"
            )

    @property
    def frozen(self) -> bool:
        """Whether the encoder is in G-frozen."""
        return self.group == phase5_registry.G_FROZEN_GROUP

    @property
    def parity_failed(self) -> bool:
        """Whether a parity check failed after its loader fix and rerun."""
        return self.parity_1k.final_failure or self.parity_10k.final_failure

    def as_dict(self) -> dict[str, Any]:
        """Returns the record with JSON types only."""
        record = dataclasses.asdict(self)
        record["parity_1k"] = self.parity_1k.as_dict()
        record["parity_10k"] = self.parity_10k.as_dict()
        record["parity_failed"] = self.parity_failed
        return record


def encoder_record(
    name: str,
    *,
    t2_correct: int,
    vision_params: int,
    total_params: int,
    parity_1k: ParityCheck = ParityCheck(),
    parity_10k: ParityCheck = ParityCheck(),
    d_probe_rho_wc: float | None = None,
) -> EncoderRecord:
    """Builds a record whose metadata comes from the Phase 5 registry.

    Args:
        name: Encoder name in `phase5_registry.ENCODERS`.
        t2_correct: T2 items correct out of 491.
        vision_params: Measured vision tower parameters.
        total_params: Measured parameters of the whole dual encoder.
        parity_1k: The 1,000-image parity check.
        parity_10k: The 10,000-image parity check.
        d_probe_rho_wc: D probe `rho_wc`, when measured.

    Returns:
        The record, with group, corpus, license and the published number
        read from the registry.

    Raises:
        KeyError: The name is not a Phase 5 encoder.
        ValueError: As `EncoderRecord`.
    """
    encoder = phase5_registry.ENCODERS[name]
    return EncoderRecord(
        name=name,
        group=encoder.group,
        t2_correct=t2_correct,
        published=encoder.imagenet is not None,
        parity_1k=parity_1k,
        parity_10k=parity_10k,
        vision_params=vision_params,
        total_params=total_params,
        license_id=encoder.license.license_id,
        license_evidence=encoder.license.evidence is not None,
        corpus=encoder.corpus,
        d_probe_rho_wc=d_probe_rho_wc,
    )


def _frozen(records: Iterable[EncoderRecord]) -> list[EncoderRecord]:
    return [r for r in records if r.frozen]


def _by_t2(records: Iterable[EncoderRecord]) -> list[EncoderRecord]:
    return sorted(records, key=lambda r: (-r.t2_correct, r.name))


def g_checked(records: Iterable[EncoderRecord]) -> tuple[str, ...]:
    """Returns the G-frozen encoders that did not fail parity.

    Args:
        records: Per-encoder records.

    Returns:
        Their names in descending T2 order, ties by name. An encoder with
        no published number cannot be checked and stays in.
    """
    return tuple(
        r.name for r in _by_t2(_frozen(records)) if not r.parity_failed
    )


def _check_initial(record: EncoderRecord) -> None:
    unfinished = record.parity_1k.rerun_owed or (
        record.parity_1k.state is ParityState.NOT_RUN
        and record.parity_10k.state is ParityState.NOT_RUN
    )
    if record.published and unfinished:
        raise ValueError(
            f"{record.name}: the initial parity check, with its loader fix "
            "and rerun, must finish before the near-threshold checks"
        )


def _top_g_checked(records: Iterable[EncoderRecord]) -> int | None:
    return max(
        (r.t2_correct for r in _frozen(records) if not r.parity_failed),
        default=None,
    )


def _pending(records: Sequence[EncoderRecord]) -> list[EncoderRecord]:
    names = [r.name for r in records]
    if len(set(names)) != len(names):
        raise ValueError("duplicate encoder names")
    frozen = _frozen(records)
    for r in frozen:
        _check_initial(r)
    top = _top_g_checked(frozen)

    def near(t2: int) -> bool:
        if abs(t2 - KILL_THRESHOLD) <= NEAR_THRESHOLD_ITEMS:
            return True
        return top is not None and abs(t2 - top) <= NEAR_THRESHOLD_ITEMS

    owed = []
    for r in frozen:
        if r.parity_failed or not r.published:
            continue
        only_subset = (
            r.parity_1k.state is ParityState.PASSED
            and r.parity_10k.state is ParityState.NOT_RUN
        )
        if r.parity_10k.rerun_owed or (only_subset and near(r.t2_correct)):
            owed.append(r)
    return _by_t2(owed)


def next_near_threshold_check(
    records: Sequence[EncoderRecord],
) -> str | None:
    """Returns the next encoder owed a 10,000-image check (protocol line 48).

    Recomputed from the current records on every call. A G-frozen encoder
    with a published number that has passed only the 1,000-image check is
    owed the check when its T2 is within NEAR_THRESHOLD_ITEMS of
    KILL_THRESHOLD or of the highest G-checked T2 (the highest G-checked
    encoder is within 0 of itself). A first failure is owed its rerun after
    the loader fix whatever its T2. Encoders without a published number,
    parity-failed encoders and G-tuned encoders are never owed one.

    Args:
        records: Per-encoder records.

    Returns:
        The owed encoder with the highest T2 (ties: ascending name), or None
        once G-checked and its T2 values have stopped changing.

    Raises:
        ValueError: A published G-frozen encoder has not finished its
            initial parity check (including its loader fix and rerun).
    """
    owed = _pending(records)
    return owed[0].name if owed else None


def _require_settled(records: Sequence[EncoderRecord]) -> None:
    owed = _pending(records)
    if owed:
        raise PendingCheckError(
            "near-threshold checks pending: " + ", ".join(r.name for r in owed)
        )


@dataclasses.dataclass(frozen=True)
class KillRule:
    """The kill rule of protocol line 54.

    Attributes:
        firing_t2: G-frozen encoders, parity-failed ones included, with T2
            at least KILL_THRESHOLD, as (name, T2) in descending T2 order,
            ties by name.
    """

    firing_t2: tuple[tuple[str, int], ...]

    @property
    def fired(self) -> bool:
        """Whether any G-frozen encoder reaches the threshold."""
        return bool(self.firing_t2)

    @property
    def firing(self) -> tuple[str, ...]:
        """Names of the firing encoders."""
        return tuple(name for name, _ in self.firing_t2)

    def as_dict(self) -> dict[str, Any]:
        """Returns the result with JSON types only."""
        return {
            "fired": self.fired,
            "threshold": KILL_THRESHOLD,
            "items": T2_ITEMS,
            "firing": [
                {"name": name, "t2_correct": t2} for name, t2 in self.firing_t2
            ],
        }


def kill_rule(records: Sequence[EncoderRecord]) -> KillRule:
    """Applies the kill rule over every G-frozen encoder.

    Args:
        records: Per-encoder records after the near-threshold checks.

    Returns:
        The encoders that make the rule fire; G-tuned encoders never count.

    Raises:
        PendingCheckError: A near-threshold check is still owed, so a T2
            value would be used before its check.
    """
    _require_settled(records)
    return KillRule(
        tuple(
            (r.name, r.t2_correct)
            for r in _by_t2(_frozen(records))
            if r.t2_correct >= KILL_THRESHOLD
        )
    )


type CheckRunner = Callable[[EncoderRecord], EncoderRecord]
"""Runs one 10,000-image check (or its rerun after the loader fix)."""


@dataclasses.dataclass(frozen=True)
class AuditEntry:
    """One near-threshold check of the fixed point.

    Attributes:
        step: Zero-based position in the loop.
        encoder: Encoder checked.
        rerun: Whether this was the rerun after the loader fix.
        top_g_checked_t2: Highest G-checked T2 when the check was chosen.
        t2_before: T2 before the check.
        t2_after: T2 after it (a loader fix rescores T2).
        state_before: The 10,000-image check before.
        state_after: The 10,000-image check after.
    """

    step: int
    encoder: str
    rerun: bool
    top_g_checked_t2: int | None
    t2_before: int
    t2_after: int
    state_before: ParityCheck
    state_after: ParityCheck

    def as_dict(self) -> dict[str, Any]:
        """Returns the entry with JSON types only."""
        entry = dataclasses.asdict(self)
        entry["state_before"] = self.state_before.as_dict()
        entry["state_after"] = self.state_after.as_dict()
        return entry


def _validate_run(before: EncoderRecord, after: EncoderRecord) -> None:
    check = after.parity_10k
    if check.state is ParityState.NOT_RUN:
        raise ValueError(f"{before.name}: the 10,000-image check did not run")
    if before.parity_10k.rerun_owed and not check.fix_used:
        raise ValueError(f"{before.name}: a rerun needs the loader fix")
    if (
        after.t2_correct != before.t2_correct
        and not before.parity_10k.rerun_owed
    ):
        raise ValueError(
            f"{before.name}: only the rerun after a loader fix may rescore T2"
        )
    expected = dataclasses.replace(
        before, parity_10k=check, t2_correct=after.t2_correct
    )
    if after != expected:
        raise ValueError(
            f"{before.name}: a check may change only the 10,000-image check "
            "and, after a loader fix, T2"
        )


def resolve_g_checked(
    records: Sequence[EncoderRecord], run_check: CheckRunner
) -> tuple[tuple[EncoderRecord, ...], tuple[AuditEntry, ...]]:
    """Runs the near-threshold fixed point of protocol line 48 to the end.

    Repeatedly asks `next_near_threshold_check` for the owed encoder, runs
    its check through `run_check` and replaces its record, until no check is
    owed. A removal from G-checked or a rescored G-checked T2 changes the
    highest G-checked T2, so every call recomputes who is owed a check.

    Args:
        records: Per-encoder records after the initial parity checks.
        run_check: Runs the owed 10,000-image check (or its rerun after the
            loader fix) and returns the updated record. It may change only
            `parity_10k` and, on the rerun after the loader fix, `t2_correct`.

    Returns:
        The final records in input order and the ordered audit log.

    Raises:
        ValueError: As `next_near_threshold_check`, or `run_check` returned
            a record the rule does not allow.
    """
    current = list(records)
    audit: list[AuditEntry] = []
    while (name := next_near_threshold_check(current)) is not None:
        index = next(i for i, r in enumerate(current) if r.name == name)
        before = current[index]
        top = _top_g_checked(current)
        after = run_check(before)
        _validate_run(before, after)
        audit.append(
            AuditEntry(
                step=len(audit),
                encoder=name,
                rerun=before.parity_10k.rerun_owed,
                top_g_checked_t2=top,
                t2_before=before.t2_correct,
                t2_after=after.t2_correct,
                state_before=before.parity_10k,
                state_after=after.parity_10k,
            )
        )
        current[index] = after
    return tuple(current), tuple(audit)


@dataclasses.dataclass(frozen=True)
class CStar:
    """C* for Tier A (protocol line 60).

    Attributes:
        name: The G-checked encoder with the highest T2.
        t2_correct: Its T2.
        total_params: Its total parameters.
        tied: Every G-checked encoder sharing the highest T2, by name.
    """

    name: str
    t2_correct: int
    total_params: int
    tied: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Returns the result with JSON types only."""
        record = dataclasses.asdict(self)
        record["tied"] = list(self.tied)
        return record


def c_star(records: Sequence[EncoderRecord]) -> CStar:
    """Reads C*: the G-checked encoder with the highest T2.

    Ties go to fewer total parameters, then to the ascending name.

    Args:
        records: Per-encoder records after `resolve_g_checked`.

    Returns:
        C* and the encoders tied with it on T2.

    Raises:
        PendingCheckError: A near-threshold check is still owed; C* is read
            only after the fixed point ends.
        ValueError: No encoder is G-checked.
    """
    _require_settled(records)
    checked = [r for r in _frozen(records) if not r.parity_failed]
    if not checked:
        raise ValueError("no G-checked encoder")
    top = max(r.t2_correct for r in checked)
    tied = sorted(
        (r for r in checked if r.t2_correct == top),
        key=lambda r: (r.total_params, r.name),
    )
    best = tied[0]
    return CStar(
        name=best.name,
        t2_correct=best.t2_correct,
        total_params=best.total_params,
        tied=tuple(sorted(r.name for r in tied)),
    )


@dataclasses.dataclass(frozen=True)
class ParityLabels:
    """The parity-failed labels of protocol line 60.

    Attributes:
        c_star: Name of C*.
        c_star_t2: T2 of C*.
        failed: Every parity-failed G-frozen encoder as (name, T2), in
            descending T2 order, ties by name.
        at_or_above_c_star: The parity-failed encoders whose T2 is at or
            above C*'s (H4 also tests against them).
    """

    c_star: str
    c_star_t2: int
    failed: tuple[tuple[str, int], ...]
    at_or_above_c_star: tuple[str, ...]

    def sentences(self) -> tuple[str, ...]:
        """Names each parity-failed encoder with its T2 and the label."""
        return tuple(
            f"{name}: T2 {t2}/{T2_ITEMS}, {FAILED_PARITY_LABEL}"
            for name, t2 in self.failed
        )

    def as_dict(self) -> dict[str, Any]:
        """Returns the labels with JSON types only."""
        return {
            "label": FAILED_PARITY_LABEL,
            "c_star": self.c_star,
            "c_star_t2": self.c_star_t2,
            "failed": [
                {"name": name, "t2_correct": t2} for name, t2 in self.failed
            ],
            "at_or_above_c_star": list(self.at_or_above_c_star),
        }


def parity_labels(records: Sequence[EncoderRecord]) -> ParityLabels:
    """Labels every parity-failed G-frozen encoder against C*.

    Args:
        records: Per-encoder records after `resolve_g_checked`.

    Returns:
        The labels.

    Raises:
        PendingCheckError: As `c_star`.
        ValueError: As `c_star`.
    """
    best = c_star(records)
    failed = [r for r in _by_t2(_frozen(records)) if r.parity_failed]
    return ParityLabels(
        c_star=best.name,
        c_star_t2=best.t2_correct,
        failed=tuple((r.name, r.t2_correct) for r in failed),
        at_or_above_c_star=tuple(
            r.name for r in failed if r.t2_correct >= best.t2_correct
        ),
    )


@dataclasses.dataclass(frozen=True)
class BaseRow:
    """One encoder's base eligibility (protocol line 58).

    Attributes:
        name: Encoder name.
        eligible: Whether every condition holds.
        reasons: Each failed condition, empty when eligible.
        d_probe_rho_wc: D probe `rho_wc`, or None.
        vision_params: Vision tower parameters.
    """

    name: str
    eligible: bool
    reasons: tuple[str, ...]
    d_probe_rho_wc: float | None
    vision_params: int

    def as_dict(self) -> dict[str, Any]:
        """Returns the row with JSON types only."""
        row = dataclasses.asdict(self)
        row["reasons"] = list(self.reasons)
        return row


def _base_reasons(record: EncoderRecord) -> tuple[str, ...]:
    reasons = []
    if not record.frozen:
        reasons.append("not G-frozen")
    if record.name not in phase5_registry.BASE_CANDIDATES:
        reasons.append("not a base candidate")
    if record.license_id.lower() not in BASE_LICENSES:
        reasons.append(
            f"license {record.license_id!r} is not Apache-2.0 or MIT"
        )
    if not record.license_evidence:
        reasons.append("no license evidence covering the weights")
    if record.corpus not in BASE_CORPORA:
        reasons.append(f"corpus {record.corpus!r} is not {_CORPORA_TEXT}")
    if record.vision_params > MAX_VISION_PARAMS:
        reasons.append(
            f"vision tower {record.vision_params} parameters exceeds "
            f"{MAX_VISION_PARAMS}"
        )
    if record.parity_10k.state is not ParityState.PASSED:
        reasons.append("10,000-image loader parity not passed")
    rho = record.d_probe_rho_wc
    if rho is None or not math.isfinite(rho):
        reasons.append("no D probe rho_wc")
    return tuple(reasons)


@dataclasses.dataclass(frozen=True)
class BaseSelection:
    """The base encoder choice of protocol line 58.

    Attributes:
        choice: The chosen base, or None when no encoder is eligible.
        highest_rho_wc: Highest D probe `rho_wc` among eligible encoders.
        within_margin: Eligible encoders within BASE_RHO_MARGIN of it, by
            name.
        rows: The eligibility of every encoder, in input order.
    """

    choice: str | None
    highest_rho_wc: float | None
    within_margin: tuple[str, ...]
    rows: tuple[BaseRow, ...]

    def as_dict(self) -> dict[str, Any]:
        """Returns the selection with JSON types only."""
        return {
            "choice": self.choice,
            "highest_rho_wc": self.highest_rho_wc,
            "within_margin": list(self.within_margin),
            "margin": BASE_RHO_MARGIN,
            "max_vision_params": MAX_VISION_PARAMS,
            "rows": [row.as_dict() for row in self.rows],
        }


def select_base(records: Sequence[EncoderRecord]) -> BaseSelection:
    """Chooses the base encoder; T2 and the other tests play no part.

    Eligible: G-frozen, in `phase5_registry.BASE_CANDIDATES`, license
    Apache-2.0 or MIT with evidence covering the weights, corpus in
    BASE_CORPORA, vision tower at most MAX_VISION_PARAMS, the 10,000-image
    loader parity check passed (with or without the loader fix) and a
    defined D probe `rho_wc`. Among the eligible encoders within
    BASE_RHO_MARGIN of the highest D probe `rho_wc`, the smaller vision
    tower wins, then the higher `rho_wc`, then the ascending name.

    Args:
        records: Per-encoder records.

    Returns:
        The choice and the eligibility of every encoder.

    Raises:
        ValueError: A G-frozen base candidate failed its 10,000-image check
            once and its rerun after the loader fix is still owed.
    """
    for r in records:
        if (
            r.frozen
            and r.name in phase5_registry.BASE_CANDIDATES
            and r.parity_10k.rerun_owed
        ):
            raise ValueError(f"{r.name}: 10,000-image check rerun owed")
    rows = tuple(
        BaseRow(
            name=r.name,
            eligible=not reasons,
            reasons=reasons,
            d_probe_rho_wc=r.d_probe_rho_wc,
            vision_params=r.vision_params,
        )
        for r in records
        for reasons in (_base_reasons(r),)
    )
    eligible = [row for row in rows if row.eligible]
    if not eligible:
        return BaseSelection(None, None, (), rows)
    rho = {
        row.name: row.d_probe_rho_wc
        for row in eligible
        if row.d_probe_rho_wc is not None
    }
    highest = max(rho.values())
    close = [
        row
        for row in eligible
        if highest - rho[row.name] <= BASE_RHO_MARGIN + _ROUNDING
    ]
    best = min(
        close, key=lambda row: (row.vision_params, -rho[row.name], row.name)
    )
    return BaseSelection(
        choice=best.name,
        highest_rho_wc=highest,
        within_margin=tuple(sorted(row.name for row in close)),
        rows=rows,
    )


@dataclasses.dataclass(frozen=True)
class S2Gate:
    """The gate S2 decision of protocol line 69.

    Attributes:
        passed: Whether B1 and B2 run.
        point: rho_wc(H_nl) - max(rho_wc(H_lin), rho_wc(H_mid)) on D_b.
        low: Lower endpoint (2.5th percentile) of its paired bootstrap 95%
            interval, or None when undefined.
        high: Upper endpoint, or None when undefined.
        undefined: Number of undefined replicates.
        reasons: Each failed condition, empty when the gate passes.
    """

    passed: bool
    point: float | None
    low: float | None
    high: float | None
    undefined: int
    reasons: tuple[str, ...]

    @property
    def runs_b1_b2(self) -> bool:
        """Whether arms B1 and B2 run; both are dropped otherwise."""
        return self.passed

    def as_dict(self) -> dict[str, Any]:
        """Returns the decision with JSON types only."""
        return {
            "passed": self.passed,
            "runs_b1_b2": self.runs_b1_b2,
            "point": self.point,
            "low": self.low,
            "high": self.high,
            "undefined": self.undefined,
            "min_point": S2_MIN_POINT,
            "reasons": list(self.reasons),
        }


def s2_gate(contrast: phase5_metrics.Contrast) -> S2Gate:
    """Applies gate S2 to the D_b contrast.

    Passes when the point contrast is at least S2_MIN_POINT (up to float
    rounding) and the lower endpoint of its paired bootstrap interval is
    defined and strictly above 0. An undefined point or interval fails.

    Args:
        contrast: rho_wc(H_nl) - max(rho_wc(H_lin), rho_wc(H_mid)) on D_b,
            from `phase5_metrics.paired_contrast` over the D_b draws.

    Returns:
        The decision and why.
    """
    point = contrast.point
    interval = contrast.interval
    reasons = []
    if point is None or not math.isfinite(point):
        reasons.append("point undefined")
    elif point < S2_MIN_POINT - _ROUNDING:
        reasons.append(f"point {point:g} below {S2_MIN_POINT:g}")
    if interval.low is None:
        reasons.append(
            f"interval undefined ({interval.undefined} undefined replicates)"
        )
    elif not interval.low > 0.0:
        reasons.append(f"interval lower endpoint {interval.low:g} not above 0")
    return S2Gate(
        passed=not reasons,
        point=point,
        low=interval.low,
        high=interval.high,
        undefined=interval.undefined,
        reasons=tuple(reasons),
    )
