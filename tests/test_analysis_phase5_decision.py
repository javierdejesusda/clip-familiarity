"""Tests for the Phase 5 step-A decision rules."""

import dataclasses
import json
from typing import Any

import numpy as np
import pytest

from clipfam import phase5_registry
from clipfam.analysis import phase4_stats as ps
from clipfam.analysis import phase5_decision as pd
from clipfam.analysis import phase5_metrics

PASSED = pd.ParityCheck(pd.ParityState.PASSED)
FAILED_FINAL = pd.ParityCheck(pd.ParityState.FAILED, fix_used=True)
FAILED_ONCE = pd.ParityCheck(pd.ParityState.FAILED)
NOT_RUN = pd.ParityCheck()


def _record(
    name: str,
    t2: int,
    *,
    group: str = phase5_registry.G_FROZEN_GROUP,
    published: bool = True,
    parity_1k: pd.ParityCheck = PASSED,
    parity_10k: pd.ParityCheck = NOT_RUN,
    vision: int = 100_000_000,
    total: int = 200_000_000,
    license_id: str = "apache-2.0",
    evidence: bool = True,
    corpus: str = "WebLI",
    rho: float | None = None,
) -> pd.EncoderRecord:
    if not published:
        parity_1k = NOT_RUN
    return pd.EncoderRecord(
        name=name,
        group=group,
        t2_correct=t2,
        published=published,
        parity_1k=parity_1k,
        parity_10k=parity_10k,
        vision_params=vision,
        total_params=total,
        license_id=license_id,
        license_evidence=evidence,
        corpus=corpus,
        d_probe_rho_wc=rho,
    )


def _checked(name: str, t2: int, **kwargs: Any) -> pd.EncoderRecord:
    return _record(name, t2, parity_10k=PASSED, **kwargs)


class TestEncoderRecord:
    def test_from_registry_reads_metadata(self) -> None:
        record = pd.encoder_record(
            "siglip2-so400m-224",
            t2_correct=350,
            vision_params=427_680_704,
            total_params=1_135_463_602,
            parity_10k=PASSED,
            d_probe_rho_wc=0.61,
        )
        assert record.group == phase5_registry.G_FROZEN_GROUP
        assert record.corpus == "WebLI"
        assert record.license_id == "apache-2.0"
        assert record.license_evidence is True
        assert record.published is True
        assert record.parity_1k == pd.ParityCheck()
        assert record.parity_10k == PASSED
        assert record.d_probe_rho_wc == 0.61

    def test_from_registry_openai_has_no_weights_evidence(self) -> None:
        record = pd.encoder_record(
            "b16-openai", t2_correct=300, vision_params=1, total_params=2
        )
        assert record.corpus == phase5_registry.OPENAI_WIT
        assert record.license_evidence is False

    def test_from_registry_unpublished_and_tuned(self) -> None:
        record = pd.encoder_record(
            "b32-laion2b-countercurate",
            t2_correct=300,
            vision_params=1,
            total_params=2,
        )
        assert record.group == phase5_registry.G_TUNED_GROUP
        assert record.published is False

    def test_from_registry_unknown_name(self) -> None:
        with pytest.raises(KeyError):
            pd.encoder_record(
                "nope", t2_correct=1, vision_params=1, total_params=2
            )

    @pytest.mark.parametrize("t2", [-1, 492])
    def test_rejects_t2_out_of_range(self, t2: int) -> None:
        with pytest.raises(ValueError, match="T2"):
            _record("a", t2)

    def test_rejects_checks_without_published_number(self) -> None:
        with pytest.raises(ValueError, match="published"):
            pd.EncoderRecord(
                name="a",
                group=phase5_registry.G_FROZEN_GROUP,
                t2_correct=1,
                published=False,
                parity_1k=PASSED,
                parity_10k=pd.ParityCheck(),
                vision_params=1,
                total_params=2,
                license_id="mit",
                license_evidence=True,
                corpus="WebLI",
                d_probe_rho_wc=None,
            )

    def test_rejects_fix_on_a_check_not_run(self) -> None:
        with pytest.raises(ValueError, match="fix"):
            pd.ParityCheck(pd.ParityState.NOT_RUN, fix_used=True)

    def test_rejects_a_10k_rerun_owed_after_the_1k_fix(self) -> None:
        fixed = pd.ParityCheck(pd.ParityState.PASSED, fix_used=True)
        with pytest.raises(ValueError, match="one loader fix"):
            _record("a", 390, parity_1k=fixed, parity_10k=FAILED_ONCE)

    def test_rejects_unknown_group(self) -> None:
        with pytest.raises(ValueError, match="group"):
            _record("a", 1, group="other")

    def test_rejects_vision_tower_above_total(self) -> None:
        with pytest.raises(ValueError, match="parameter"):
            _record("a", 1, vision=3, total=2)

    def test_parity_failed_only_after_the_fix(self) -> None:
        assert not _record("a", 1, parity_1k=FAILED_ONCE).parity_failed
        assert _record("a", 1, parity_1k=FAILED_FINAL).parity_failed
        assert _record(
            "a", 1, parity_1k=PASSED, parity_10k=FAILED_FINAL
        ).parity_failed

    def test_as_dict_is_json_ready(self) -> None:
        record = _record("a", 10, parity_10k=FAILED_ONCE, rho=0.5)
        data = record.as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["parity_10k"] == {"state": "failed", "fix_used": False}
        assert data["t2_correct"] == 10
        assert data["parity_failed"] is False


class TestKillRule:
    def test_393_does_not_fire(self) -> None:
        result = pd.kill_rule([_checked("a", 393), _checked("b", 10)])
        assert result.fired is False
        assert result.firing == ()

    def test_394_fires(self) -> None:
        result = pd.kill_rule([_checked("a", 394), _checked("b", 10)])
        assert result.fired is True
        assert result.firing == ("a",)

    def test_parity_failed_encoder_counts(self) -> None:
        result = pd.kill_rule([_record("a", 400, parity_1k=FAILED_FINAL)])
        assert result.firing == ("a",)

    def test_tuned_encoder_never_counts(self) -> None:
        tuned = _record("t", 491, group=phase5_registry.G_TUNED_GROUP)
        assert pd.kill_rule([tuned, _checked("a", 1)]).fired is False

    def test_firing_in_descending_t2_then_name(self) -> None:
        records = [_checked("c", 394), _checked("b", 400), _checked("a", 394)]
        assert pd.kill_rule(records).firing == ("b", "a", "c")

    def test_raises_while_a_check_is_pending(self) -> None:
        with pytest.raises(pd.PendingCheckError):
            pd.kill_rule([_record("a", 390)])

    def test_as_dict(self) -> None:
        data = pd.kill_rule([_checked("a", 394)]).as_dict()
        assert data == {
            "fired": True,
            "threshold": 394,
            "items": 491,
            "firing": [{"name": "a", "t2_correct": 394}],
        }


class TestGChecked:
    def test_excludes_parity_failed_and_tuned(self) -> None:
        records = [
            _checked("a", 300),
            _record("b", 380, parity_1k=FAILED_FINAL),
            _checked("t", 380, group=phase5_registry.G_TUNED_GROUP),
            _record("u", 200, published=False),
        ]
        assert pd.g_checked(records) == ("a", "u")

    def test_first_failure_with_rerun_owed_stays_in(self) -> None:
        records = [_record("a", 300, parity_10k=FAILED_ONCE)]
        assert pd.g_checked(records) == ("a",)


class TestNextNearThresholdCheck:
    def test_within_15_of_394(self) -> None:
        records = [_record("a", 379), _checked("top", 400)]
        assert pd.next_near_threshold_check(records) == "a"

    def test_16_from_394_and_from_top_is_not_near(self) -> None:
        records = [_record("a", 378), _checked("top", 394)]
        assert pd.next_near_threshold_check(records) is None

    def test_within_15_of_top_g_checked(self) -> None:
        records = [_record("a", 200), _checked("top", 215)]
        assert pd.next_near_threshold_check(records) == "a"

    def test_16_from_top_g_checked_is_not_near(self) -> None:
        records = [_record("a", 199), _checked("top", 215)]
        assert pd.next_near_threshold_check(records) is None

    def test_top_g_checked_encoder_is_near_itself(self) -> None:
        assert pd.next_near_threshold_check([_record("a", 100)]) == "a"

    def test_descending_t2_then_name(self) -> None:
        records = [_record("b", 380), _record("c", 385), _record("a", 380)]
        assert pd.next_near_threshold_check(records) == "c"
        records[1] = _checked("c", 385)
        assert pd.next_near_threshold_check(records) == "a"

    def test_unpublished_is_never_checked_but_sets_the_top(self) -> None:
        records = [_record("u", 300, published=False), _record("a", 285)]
        assert pd.next_near_threshold_check(records) == "a"
        records[1] = _record("a", 284)
        assert pd.next_near_threshold_check(records) is None

    def test_parity_failed_neither_checked_nor_sets_the_top(self) -> None:
        records = [
            _record("f", 300, parity_1k=FAILED_FINAL),
            _record("a", 200),
            _checked("top", 210),
        ]
        assert pd.next_near_threshold_check(records) == "a"
        records[2] = _checked("top", 216)
        assert pd.next_near_threshold_check(records) is None

    def test_tuned_is_ignored(self) -> None:
        tuned = _record("t", 380, group=phase5_registry.G_TUNED_GROUP)
        assert pd.next_near_threshold_check([tuned, _checked("a", 1)]) is None

    def test_owed_rerun_is_next_even_when_not_near(self) -> None:
        records = [
            _record("a", 100, parity_10k=FAILED_ONCE),
            _checked("b", 300),
        ]
        assert pd.next_near_threshold_check(records) == "a"

    def test_passed_10k_check_is_done(self) -> None:
        assert pd.next_near_threshold_check([_checked("a", 390)]) is None

    def test_unfinished_initial_check_raises(self) -> None:
        with pytest.raises(ValueError, match="initial"):
            pd.next_near_threshold_check(
                [_record("a", 1, parity_1k=FAILED_ONCE)]
            )
        with pytest.raises(ValueError, match="initial"):
            pd.next_near_threshold_check(
                [_record("a", 1, parity_1k=pd.ParityCheck())]
            )


def _scripted(
    outcomes: dict[str, list[tuple[pd.ParityCheck, int]]],
) -> tuple[list[str], pd.CheckRunner]:
    calls: list[str] = []

    def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
        calls.append(record.name)
        check, t2 = outcomes[record.name].pop(0)
        return dataclasses.replace(record, parity_10k=check, t2_correct=t2)

    return calls, run


class TestResolveGChecked:
    def test_k1_loader_fix_rescore_triggers_another_check(self) -> None:
        records = [_record("a", 370), _record("b", 352)]
        calls, run = _scripted(
            {
                "a": [
                    (FAILED_ONCE, 370),
                    (pd.ParityCheck(pd.ParityState.PASSED, fix_used=True), 367),
                ],
                "b": [(PASSED, 352)],
            }
        )
        assert (
            pd.next_near_threshold_check([_checked("a", 370), records[1]])
            is None
        )
        final, audit = pd.resolve_g_checked(records, run)
        assert calls == ["a", "a", "b"]
        assert [r.t2_correct for r in final] == [367, 352]
        assert final[0].parity_10k.fix_used is True
        assert [e.encoder for e in audit] == ["a", "a", "b"]
        assert [e.rerun for e in audit] == [False, True, False]
        assert [(e.t2_before, e.t2_after) for e in audit] == [
            (370, 370),
            (370, 367),
            (352, 352),
        ]
        assert audit[2].top_g_checked_t2 == 367
        assert pd.next_near_threshold_check(final) is None

    def test_removal_lowers_the_top_and_changes_who_is_near(self) -> None:
        records = [_record("a", 380), _record("b", 368), _record("c", 360)]
        calls, run = _scripted(
            {
                "a": [(FAILED_ONCE, 380), (FAILED_FINAL, 381)],
                "b": [(PASSED, 368)],
                "c": [(PASSED, 360)],
            }
        )
        final, audit = pd.resolve_g_checked(records, run)
        assert calls == ["a", "a", "b", "c"]
        assert final[0].parity_failed
        assert final[0].t2_correct == 381
        assert pd.g_checked(final) == ("b", "c")
        assert audit[1].state_after == FAILED_FINAL
        assert audit[1].top_g_checked_t2 == 380
        assert audit[3].top_g_checked_t2 == 368
        assert json.loads(json.dumps([e.as_dict() for e in audit]))[1] == {
            "step": 1,
            "encoder": "a",
            "rerun": True,
            "top_g_checked_t2": 380,
            "t2_before": 380,
            "t2_after": 381,
            "state_before": {"state": "failed", "fix_used": False},
            "state_after": {"state": "failed", "fix_used": True},
        }

    def test_nothing_pending_returns_records_unchanged(self) -> None:
        records = [_checked("a", 390), _record("b", 10)]

        def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
            raise AssertionError("no check is owed")

        final, audit = pd.resolve_g_checked(records, run)
        assert final == tuple(records)
        assert audit == ()

    def test_rejects_a_check_that_did_not_run(self) -> None:
        with pytest.raises(ValueError, match="a"):
            pd.resolve_g_checked([_record("a", 390)], lambda r: r)

    def test_rejects_a_rescore_without_the_fix(self) -> None:
        def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
            return dataclasses.replace(record, parity_10k=PASSED, t2_correct=1)

        with pytest.raises(ValueError, match="fix"):
            pd.resolve_g_checked([_record("a", 390)], run)

    def test_rejects_a_rerun_without_the_fix(self) -> None:
        def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
            return dataclasses.replace(record, parity_10k=PASSED)

        with pytest.raises(ValueError, match="fix"):
            pd.resolve_g_checked(
                [_record("a", 390, parity_10k=FAILED_ONCE)], run
            )

    def test_rejects_a_rescore_on_a_first_check_after_the_1k_fix(
        self,
    ) -> None:
        fixed = pd.ParityCheck(pd.ParityState.PASSED, fix_used=True)

        def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
            return dataclasses.replace(record, parity_10k=fixed, t2_correct=1)

        with pytest.raises(ValueError, match="rescore"):
            pd.resolve_g_checked([_record("a", 390, parity_1k=fixed)], run)

    def test_rejects_other_field_changes(self) -> None:
        def run(record: pd.EncoderRecord) -> pd.EncoderRecord:
            return dataclasses.replace(
                record, parity_10k=PASSED, corpus="LAION"
            )

        with pytest.raises(ValueError, match="a"):
            pd.resolve_g_checked([_record("a", 390)], run)

    def test_rejects_duplicate_names(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            pd.resolve_g_checked(
                [_checked("a", 1), _checked("a", 2)], lambda r: r
            )


class TestCStar:
    def test_highest_g_checked_t2(self) -> None:
        records = [
            _checked("a", 380),
            _record("f", 390, parity_1k=FAILED_FINAL),
            _checked("t", 400, group=phase5_registry.G_TUNED_GROUP),
            _checked("b", 370),
        ]
        result = pd.c_star(records)
        assert (result.name, result.t2_correct) == ("a", 380)

    def test_ties_go_to_fewer_total_parameters(self) -> None:
        records = [
            _checked("a", 380, vision=100, total=300),
            _checked("b", 380, vision=100, total=250),
        ]
        result = pd.c_star(records)
        assert result.name == "b"
        assert result.tied == ("a", "b")

    def test_full_tie_goes_to_name(self) -> None:
        records = [_checked("b", 380), _checked("a", 380)]
        assert pd.c_star(records).name == "a"

    def test_unpublished_encoder_stays_in_and_can_be_c_star(self) -> None:
        records = [_record("u", 390, published=False), _checked("a", 380)]
        assert pd.c_star(records).name == "u"

    def test_raises_while_a_check_is_pending(self) -> None:
        records = [_checked("a", 300), _record("b", 290)]
        with pytest.raises(pd.PendingCheckError, match="b"):
            pd.c_star(records)

    def test_raises_without_g_checked_encoders(self) -> None:
        with pytest.raises(ValueError, match="G-checked"):
            pd.c_star([_record("f", 300, parity_1k=FAILED_FINAL)])

    def test_as_dict(self) -> None:
        data = pd.c_star([_checked("a", 380, vision=100, total=300)]).as_dict()
        assert data == {
            "name": "a",
            "t2_correct": 380,
            "total_params": 300,
            "tied": ["a"],
        }


class TestParityLabels:
    def test_names_every_parity_failed_frozen_encoder(self) -> None:
        records = [
            _checked("a", 380),
            _record("f", 390, parity_1k=FAILED_FINAL),
            _record("g", 380, parity_10k=FAILED_FINAL),
            _record("h", 200, parity_1k=FAILED_FINAL),
            _record(
                "t",
                400,
                group=phase5_registry.G_TUNED_GROUP,
                parity_1k=FAILED_FINAL,
            ),
        ]
        result = pd.parity_labels(records)
        assert result.c_star == "a"
        assert result.failed == (("f", 390), ("g", 380), ("h", 200))
        assert result.at_or_above_c_star == ("f", "g")
        assert result.sentences() == (
            "f: T2 390/491, measured under a load that failed parity",
            "g: T2 380/491, measured under a load that failed parity",
            "h: T2 200/491, measured under a load that failed parity",
        )

    def test_no_failures(self) -> None:
        result = pd.parity_labels([_checked("a", 380)])
        assert result.failed == ()
        assert result.at_or_above_c_star == ()

    def test_as_dict(self) -> None:
        records = [
            _checked("a", 380),
            _record("f", 390, parity_1k=FAILED_FINAL),
        ]
        data = pd.parity_labels(records).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data == {
            "label": "measured under a load that failed parity",
            "c_star": "a",
            "c_star_t2": 380,
            "failed": [{"name": "f", "t2_correct": 390}],
            "at_or_above_c_star": ["f"],
        }


def _base(name: str, rho: float | None, **kwargs: Any) -> pd.EncoderRecord:
    defaults: dict[str, Any] = {
        "t2_correct": 300,
        "vision_params": 400_000_000,
        "total_params": 900_000_000,
        "parity_10k": PASSED,
        "d_probe_rho_wc": rho,
    }
    defaults.update(kwargs)
    return pd.encoder_record(name, **defaults)


class TestSelectBase:
    def test_highest_rho_wins(self) -> None:
        records = [
            _base("siglip2-b16-webli", 0.50),
            _base("siglip2-so400m-224", 0.60),
        ]
        result = pd.select_base(records)
        assert result.choice == "siglip2-so400m-224"
        assert result.highest_rho_wc == 0.60
        assert result.within_margin == ("siglip2-so400m-224",)

    def test_within_001_the_smaller_vision_tower_wins(self) -> None:
        records = [
            _base("siglip2-so400m-224", 0.60, vision_params=427_680_704),
            _base("siglip2-b16-webli", 0.59, vision_params=92_000_000),
        ]
        result = pd.select_base(records)
        assert result.choice == "siglip2-b16-webli"
        assert result.within_margin == (
            "siglip2-b16-webli",
            "siglip2-so400m-224",
        )

    def test_just_beyond_001_the_highest_rho_wins(self) -> None:
        records = [
            _base("siglip2-so400m-224", 0.60, vision_params=427_680_704),
            _base("siglip2-b16-webli", 0.5899, vision_params=92_000_000),
        ]
        assert pd.select_base(records).choice == "siglip2-so400m-224"

    def test_equal_vision_towers_go_to_higher_rho_then_name(self) -> None:
        records = [
            _base("siglip2-so400m-224", 0.595, vision_params=427_000_000),
            _base("siglip2-so400m-384", 0.60, vision_params=428_000_000),
            _base("siglip2-b16-webli", 0.598, vision_params=427_000_000),
        ]
        assert pd.select_base(records).choice == "siglip2-b16-webli"
        records[2] = _base(
            "siglip2-b16-webli", 0.595, vision_params=427_000_000
        )
        assert pd.select_base(records).choice == "siglip2-b16-webli"

    def test_parity_fix_that_passed_is_eligible(self) -> None:
        fixed = pd.ParityCheck(pd.ParityState.PASSED, fix_used=True)
        result = pd.select_base(
            [_base("PE-Core-L14-336", 0.5, parity_10k=fixed)]
        )
        assert result.choice == "PE-Core-L14-336"

    def test_ineligible_reasons(self) -> None:
        records = [
            _base("b16-openai", 0.9),
            _base("dfn-l14-dfn2b", 0.9),
            _base(
                "siglip2-so400m-384",
                0.9,
                vision_params=450_000_001,
                total_params=900_000_000,
            ),
            _base(
                "siglip2-so400m-224",
                0.9,
                parity_10k=pd.ParityCheck(),
                parity_1k=PASSED,
            ),
            _base("siglip-b16-webli", 0.9, parity_10k=FAILED_FINAL),
            _base("siglip2-l16-256-webli", None),
            _base("siglip2-b16-webli", float("nan")),
            _base("vismin-l14", 0.9),
            _base("PE-Core-L14-336", 0.4, vision_params=450_000_000),
        ]
        result = pd.select_base(records)
        assert result.choice == "PE-Core-L14-336"
        reasons = {row.name: row.reasons for row in result.rows}
        assert [row.name for row in result.rows] == [r.name for r in records]
        assert reasons["b16-openai"] == (
            "license 'mit (repository code)' is not Apache-2.0 or MIT",
            "no license evidence covering the weights",
        )
        assert reasons["dfn-l14-dfn2b"] == (
            "not a base candidate",
            "license 'apple-amlr' is not Apache-2.0 or MIT",
            "corpus 'DFN' is not WebLI, PE or OpenAI WIT",  # codespell:ignore
        )
        assert reasons["siglip2-so400m-384"] == (
            "vision tower 450000001 parameters exceeds 450000000",
        )
        assert reasons["siglip2-so400m-224"] == (
            "10,000-image loader parity not passed",
        )
        assert reasons["siglip-b16-webli"] == (
            "10,000-image loader parity not passed",
        )
        assert reasons["siglip2-l16-256-webli"] == ("no D probe rho_wc",)
        assert reasons["siglip2-b16-webli"] == ("no D probe rho_wc",)
        assert reasons["vismin-l14"][0] == "not G-frozen"
        assert reasons["PE-Core-L14-336"] == ()

    def test_openai_ids_are_never_eligible(self) -> None:
        for name in ("b16-openai", "b32-openai", "l14-openai"):
            row = pd.select_base([_base(name, 0.9)]).rows[0]
            assert not row.eligible
            assert "no license evidence covering the weights" in row.reasons

    def test_no_eligible_encoder(self) -> None:
        result = pd.select_base([_base("b16-openai", 0.9)])
        assert result.choice is None
        assert result.highest_rho_wc is None
        assert result.within_margin == ()

    def test_raises_while_a_candidate_rerun_is_owed(self) -> None:
        with pytest.raises(ValueError, match="rerun"):
            pd.select_base(
                [_base("siglip2-b16-webli", 0.5, parity_10k=FAILED_ONCE)]
            )

    def test_tests_play_no_part(self) -> None:
        low_t2 = _base("siglip2-so400m-224", 0.60, t2_correct=10)
        high_t2 = _base("siglip2-so400m-384", 0.40, t2_correct=390)
        assert pd.select_base([low_t2, high_t2]).choice == (
            "siglip2-so400m-224"
        )

    def test_as_dict(self) -> None:
        result = pd.select_base(
            [_base("siglip2-b16-webli", 0.5), _base("b16-openai", 0.9)]
        )
        data = result.as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data["choice"] == "siglip2-b16-webli"
        assert data["margin"] == 0.01
        assert data["max_vision_params"] == 450_000_000
        assert data["rows"][0] == {
            "name": "siglip2-b16-webli",
            "eligible": True,
            "reasons": [],
            "d_probe_rho_wc": 0.5,
            "vision_params": 400_000_000,
        }

    def test_vision_tower_cap_is_450m(self) -> None:
        assert pd.MAX_VISION_PARAMS == 450_000_000


def _contrast(
    point: float | None, low: float | None, high: float | None = 0.2
) -> phase5_metrics.Contrast:
    undefined = 0 if low is not None else 101
    return phase5_metrics.Contrast(
        point=point,
        replicates=[],
        interval=ps.Interval(low=low, high=high, undefined=undefined),
    )


class TestS2Gate:
    def test_point_exactly_005_passes(self) -> None:
        result = pd.s2_gate(_contrast(0.05, 0.001))
        assert result.passed is True
        assert result.runs_b1_b2 is True
        assert result.reasons == ()

    def test_point_005_up_to_float_error_passes(self) -> None:
        point = 0.35 - 0.30
        assert point < 0.05
        assert pd.s2_gate(_contrast(point, 0.001)).passed is True

    def test_point_below_005_fails(self) -> None:
        result = pd.s2_gate(_contrast(0.0499, 0.001))
        assert result.passed is False
        assert result.runs_b1_b2 is False
        assert result.reasons == ("point 0.0499 below 0.05",)

    def test_lower_endpoint_exactly_0_fails(self) -> None:
        result = pd.s2_gate(_contrast(0.08, 0.0))
        assert result.passed is False
        assert result.reasons == ("interval lower endpoint 0 not above 0",)

    def test_undefined_interval_fails(self) -> None:
        result = pd.s2_gate(_contrast(0.08, None, None))
        assert result.passed is False
        assert result.reasons == (
            "interval undefined (101 undefined replicates)",
        )

    def test_undefined_point_fails(self) -> None:
        result = pd.s2_gate(_contrast(None, 0.01))
        assert result.passed is False
        assert result.reasons == ("point undefined",)

    def test_every_failed_condition_is_listed(self) -> None:
        result = pd.s2_gate(_contrast(0.01, -0.02))
        assert result.reasons == (
            "point 0.01 below 0.05",
            "interval lower endpoint -0.02 not above 0",
        )

    def test_as_dict(self) -> None:
        data = pd.s2_gate(_contrast(0.06, 0.01, 0.1)).as_dict()
        assert json.loads(json.dumps(data)) == data
        assert data == {
            "passed": True,
            "runs_b1_b2": True,
            "point": 0.06,
            "low": 0.01,
            "high": 0.1,
            "undefined": 0,
            "min_point": 0.05,
            "reasons": [],
        }

    def test_reads_a_real_paired_contrast(self) -> None:
        draws = phase5_metrics.set_draws([1, 2, 3], replicates=5)
        items = ps.Items(
            score=np.array([0.0, 1.0, 2.0]),
            count=np.array([1, 2, 3]),
            category=np.array(["c", "c", "c"]),
            image=np.array([1, 2, 3]),
        )
        contrast = phase5_metrics.paired_contrast(lambda _: 0.1, draws, items)
        result = pd.s2_gate(contrast)
        assert result.passed is True
        assert result.low == pytest.approx(0.1)
