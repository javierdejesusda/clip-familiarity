"""Tests for the Phase 4 pipeline: references, gates, caches and metrics."""

import hashlib
import json
import pathlib
import re

import numpy as np
import pytest

from clipfam import phase3_registry
from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry
from clipfam.analysis import phase4_decision
from clipfam.analysis import phase4_stats

_NAMES = tuple(phase3_registry.PHASE3_LINEAGES)
_ROOT = pathlib.Path(__file__).resolve().parents[1]
_DIM = 16


def _raw(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(len(pipe.caption_texts()), _DIM)).astype(np.float32)


def _phase3_json(scalars: dict[str, float]) -> dict[str, object]:
    direction = {
        name: scalars[name]
        for name in pipe.SCALARS
        if not name.startswith("r0_")
    }
    r0 = {
        "slope": scalars["r0_slope"],
        "intercept": scalars["r0_intercept"],
        "sigma": scalars["r0_sigma"],
        "rung": "text",
    }
    return {"metrics": {"direction": direction, "calibrations": {"R0": r0}}}


def _cache(tmp_path: pathlib.Path, raw: np.ndarray) -> pathlib.Path:
    path = tmp_path / "cache" / pipe.CACHE_FILE
    path.parent.mkdir(parents=True)
    np.savez(path, raw=raw, token_counts=np.zeros(len(raw)))
    return path


def _pin(monkeypatch: pytest.MonkeyPatch, name: str, path: pathlib.Path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(pipe, "CACHE_SHA256", {name: digest})
    return digest


def _no_embedding(texts: tuple[str, ...]) -> np.ndarray:
    raise AssertionError("Route A must not embed captions")


class TestPins:
    def test_cache_digests_cover_the_eighteen_checkpoints(self) -> None:
        assert tuple(pipe.CACHE_SHA256) == _NAMES
        for digest in pipe.CACHE_SHA256.values():
            assert re.fullmatch("[0-9a-f]{64}", digest)

    def test_cache_digest_pinned_values(self) -> None:
        assert pipe.CACHE_SHA256["b32-openai"] == (
            "8baa6eebc230f34583a009531643041bf317b3da10ebb144514b366a2e8d56e8"
        )
        assert pipe.CACHE_SHA256["eva02-l14-merged2b"] == (
            "bd0e779052c09863ecd8f0f2a61eb0e65865558f626cb0873bfb2b1716405971"
        )
        assert pipe.CACHE_FILE == "concepts-raw-0915659df0d5bd6a00ac.npz"

    def test_caption_order_matches_the_pin(self) -> None:
        texts = pipe.caption_texts()
        assert len(texts) == 7512
        digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
        assert digest == pipe.CAPTION_ORDER_SHA256
        assert pipe.CAPTION_ORDER_SHA256 == (
            "66eab982d4a515df8d6ebc69338b7f999d93f2f1e4bea3b5a6ccefc435d1e4f8"
        )

    def test_direction_and_scalar_names(self) -> None:
        assert pipe.DIRECTIONS == (
            "w",
            "w_AA",
            "w_BB",
            "v_pl",
            "w_2to10",
            "w_2to10_AA",
            "w_2to10_BB",
        )
        assert pipe.SCALARS == (
            "cos_aa_bb",
            "cos_aa_w",
            "cos_bb_w",
            "reading_bb_on_aa",
            "reading_aa_on_bb",
            "r0_slope",
            "r0_intercept",
            "r0_sigma",
        )


class TestTextSide:
    def test_caption_sets_of_the_directions(self) -> None:
        side = pipe.text_side(_raw())
        sizes = {name: len(side.captions[name].n) for name in side.captions}
        assert sizes == {
            "w": 1920,
            "w_AA": 480,
            "w_BB": 480,
            "w_2to10": 1728,
            "w_2to10_AA": 432,
            "w_2to10_BB": 432,
        }
        assert set(side.captions["w_2to10"].n.tolist()) == set(range(2, 11))
        assert set(side.directions) == set(pipe.DIRECTIONS)
        for vector in side.directions.values():
            assert vector.shape == (_DIM,)
            assert np.linalg.norm(vector) == pytest.approx(1.0)

    def test_w_is_the_count_direction_of_the_objects(self) -> None:
        from clipfam.analysis import number

        side = pipe.text_side(_raw())
        expected = number.count_direction(
            side.captions["w"], "difference_of_means"
        )
        np.testing.assert_allclose(side.directions["w"], expected)

    def test_refuses_another_row_count(self) -> None:
        with pytest.raises(ValueError, match="7512"):
            pipe.text_side(_raw()[:-1])


class TestCommittedScalars:
    def test_reads_the_committed_phase3_json(self) -> None:
        path = _ROOT / "results" / "phase3" / "b32-openai.json"
        scalars = pipe.committed_scalars(json.loads(path.read_text()))
        assert scalars["cos_aa_bb"] == pytest.approx(0.9195590170919011)
        assert scalars["reading_aa_on_bb"] == pytest.approx(0.874114875258478)
        assert scalars["r0_slope"] == pytest.approx(7.4626725753565735)
        assert scalars["r0_sigma"] == pytest.approx(0.6481018340245145)
        assert tuple(scalars) == pipe.SCALARS


class TestExport:
    def test_route_a_verified(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _raw()
        path = _cache(tmp_path, raw)
        digest = _pin(monkeypatch, "b32-openai", path)
        committed = pipe.text_side(raw).scalars
        ref = pipe.export_reference(
            "b32-openai",
            _phase3_json(dict(committed)),
            cache_path=path,
            embed_captions=_no_embedding,
        )
        assert ref.route == "verified"
        assert ref.cache_sha256 == digest
        assert dict(ref.scalars) == pytest.approx(dict(committed))

    def test_route_a_refuses_differing_scalars(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _raw()
        path = _cache(tmp_path, raw)
        _pin(monkeypatch, "b32-openai", path)
        committed = dict(pipe.text_side(raw).scalars)
        committed["r0_sigma"] += 1e-6
        with pytest.raises(phase4_registry.IntegrityError, match="r0_sigma"):
            pipe.export_reference(
                "b32-openai",
                _phase3_json(committed),
                cache_path=path,
                embed_captions=_no_embedding,
            )

    def test_route_b_when_the_cache_is_absent(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _raw()
        monkeypatch.setattr(pipe, "CACHE_SHA256", {"b32-openai": "0" * 64})
        committed = dict(pipe.text_side(raw).scalars)
        committed["cos_aa_w"] += 5e-5
        calls = []

        def embed(texts: tuple[str, ...]) -> np.ndarray:
            calls.append(texts)
            return raw

        ref = pipe.export_reference(
            "b32-openai",
            _phase3_json(committed),
            cache_path=tmp_path / "missing.npz",
            embed_captions=embed,
        )
        assert ref.route == "reconstructed"
        assert ref.cache_sha256 is None
        assert calls == [pipe.caption_texts()]

    def test_route_b_when_the_digest_fails(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _raw()
        path = _cache(tmp_path, raw)
        monkeypatch.setattr(pipe, "CACHE_SHA256", {"b32-openai": "0" * 64})
        committed = dict(pipe.text_side(raw).scalars)
        ref = pipe.export_reference(
            "b32-openai",
            _phase3_json(committed),
            cache_path=path,
            embed_captions=lambda texts: raw,
        )
        assert ref.route == "reconstructed"

    def test_route_b_refuses_scalars_beyond_its_tolerance(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _raw()
        monkeypatch.setattr(pipe, "CACHE_SHA256", {"b32-openai": "0" * 64})
        committed = dict(pipe.text_side(raw).scalars)
        committed["cos_aa_w"] += 1e-3
        with pytest.raises(phase4_registry.IntegrityError, match="cos_aa_w"):
            pipe.export_reference(
                "b32-openai",
                _phase3_json(committed),
                cache_path=tmp_path / "missing.npz",
                embed_captions=lambda texts: raw,
            )

    def test_no_route_without_cache_or_encoder(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipe, "CACHE_SHA256", {"b32-openai": "0" * 64})
        with pytest.raises(phase4_registry.IntegrityError, match="no route"):
            pipe.export_reference(
                "b32-openai",
                _phase3_json(dict(pipe.text_side(_raw()).scalars)),
                cache_path=tmp_path / "missing.npz",
                embed_captions=None,
            )

    def test_unknown_checkpoint_is_refused(self) -> None:
        with pytest.raises(ValueError, match="checkpoint"):
            pipe.export_reference(
                "b32-laion2b-countercurate",
                {},
                cache_path=None,
                embed_captions=None,
            )


def _references(seed: int = 0) -> dict[str, pipe.Reference]:
    rng = np.random.default_rng(seed)
    refs = {}
    for index, name in enumerate(_NAMES):
        vectors = rng.normal(size=(len(pipe.DIRECTIONS), _DIM))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        refs[name] = pipe.Reference(
            route="verified" if index % 2 else "reconstructed",
            cache_sha256=pipe.CACHE_SHA256[name] if index % 2 else None,
            scalars={key: 0.5 + index for key in pipe.SCALARS},
            directions=dict(zip(pipe.DIRECTIONS, vectors, strict=True)),
        )
    return refs


class TestReferenceFiles:
    def test_round_trip(self, tmp_path: pathlib.Path) -> None:
        refs = _references()
        pipe.write_references(tmp_path, refs)
        loaded = pipe.load_references(tmp_path)
        assert list(loaded) == list(_NAMES)
        for name, ref in refs.items():
            assert loaded[name].route == ref.route
            assert loaded[name].cache_sha256 == ref.cache_sha256
            assert dict(loaded[name].scalars) == dict(ref.scalars)
            for key in pipe.DIRECTIONS:
                np.testing.assert_array_equal(
                    loaded[name].directions[key], ref.directions[key]
                )
                assert loaded[name].directions[key].dtype == np.float64

    def test_files_are_deterministic(self, tmp_path: pathlib.Path) -> None:
        refs = _references()
        pipe.write_references(tmp_path / "a", refs)
        pipe.write_references(tmp_path / "b", refs)
        for name in ("directions.npz", "directions.json"):
            assert (tmp_path / "a" / name).read_bytes() == (
                tmp_path / "b" / name
            ).read_bytes()

    def test_npz_layout_and_sidecar(self, tmp_path: pathlib.Path) -> None:
        pipe.write_references(tmp_path, _references())
        with np.load(tmp_path / "directions.npz") as data:
            assert sorted(data.files) == sorted(
                f"{name}/{key}" for name in _NAMES for key in pipe.DIRECTIONS
            )
        text = (tmp_path / "directions.json").read_text()
        sidecar = json.loads(text)
        assert text.endswith("}\n")
        assert sidecar["caption_order_sha256"] == pipe.CAPTION_ORDER_SHA256
        assert sidecar["checkpoints"]["b16-openai"]["route"] == "verified"
        assert sidecar["checkpoints"]["b32-openai"]["cache_sha256"] is None

    def test_load_refuses_a_sidecar_without_arrays(
        self, tmp_path: pathlib.Path
    ) -> None:
        refs = _references()
        pipe.write_references(tmp_path, refs)
        sidecar = json.loads((tmp_path / "directions.json").read_text())
        sidecar["checkpoints"]["b32-laion2b-countercurate"] = sidecar[
            "checkpoints"
        ]["b32-openai"]
        (tmp_path / "directions.json").write_text(json.dumps(sidecar))
        with pytest.raises(
            phase4_registry.IntegrityError, match="countercurate"
        ):
            pipe.load_references(tmp_path)


class TestGateG3:
    def test_passes_with_matching_directions(self) -> None:
        refs = _references()
        recomputed = {
            key: 2.0 * value
            for key, value in refs["b32-openai"].directions.items()
        }
        record = pipe.check_g3(refs, "b32-openai", recomputed)
        assert record["route"] == "reconstructed"
        assert set(record["cosines"]) == set(pipe.DIRECTIONS)
        assert all(v == pytest.approx(1.0) for v in record["cosines"].values())

    def test_missing_reference_fails(self) -> None:
        refs = _references()
        del refs["dfn-b16-dfn2b"]
        recomputed = dict(refs["b32-openai"].directions)
        with pytest.raises(phase4_registry.IntegrityError, match="G3"):
            pipe.check_g3(refs, "b32-openai", recomputed)

    def test_missing_direction_fails(self) -> None:
        refs = _references()
        recomputed = dict(refs["b32-openai"].directions)
        del recomputed["v_pl"]
        with pytest.raises(phase4_registry.IntegrityError, match="v_pl"):
            pipe.check_g3(refs, "b32-openai", recomputed)

    def test_cosine_below_the_floor_fails(self) -> None:
        refs = _references()
        recomputed = dict(refs["b32-openai"].directions)
        bent = recomputed["w_BB"].copy()
        bent[0] += 2e-3
        recomputed["w_BB"] = bent
        with pytest.raises(phase4_registry.IntegrityError, match="w_BB"):
            pipe.check_g3(refs, "b32-openai", recomputed)


class TestAgreement:
    """A7 and A8: U3 copies equal the registry and the decision module."""

    def test_u3_copies_equal_their_sources(self) -> None:
        assert phase4_stats.PROBE_FOLDS == phase4_registry.PROBE_FOLDS
        assert phase4_stats.BOOTSTRAP == phase4_decision.BOOTSTRAP
        assert phase4_stats.PERMUTATIONS == phase4_decision.PERMUTATIONS
        assert (
            phase4_stats.MAX_UNDEFINED_REPLICATES
            == phase4_decision.MAX_UNDEFINED_REPLICATES
        )

    @pytest.mark.parametrize("image_id", ["0", "139", "581929", "a" * 64])
    def test_probe_fold_equals_the_registry(self, image_id: str) -> None:
        assert phase4_stats.probe_fold(image_id) == phase4_registry.fold_of(
            image_id
        )

    def test_decision_benchmarks_are_the_primary_sets(self) -> None:
        assert phase4_decision.DECISION_BENCHMARKS == (
            phase4_registry.PRIMARY_SETS
        )

    def test_settings_read_the_registry_prominence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = phase4_decision.preregistered_settings()
        assert settings["prominence_low"] == phase4_registry.PROMINENCE_LOW
        monkeypatch.setattr(phase4_registry, "PROMINENCE_LOW", 0.125)
        assert phase4_decision.preregistered_settings()["prominence_low"] == (
            0.125
        )
