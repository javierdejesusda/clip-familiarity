"""Tests for the Phase 4 pipeline: references, gates, caches and metrics."""

import dataclasses
import functools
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

    @pytest.mark.parametrize("side", ["committed", "recomputed"])
    def test_a_nan_scalar_is_refused(
        self,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        side: str,
    ) -> None:
        raw = _raw()
        committed = dict(pipe.text_side(raw).scalars)
        if side == "committed":
            committed["r0_sigma"] = float("nan")
        else:
            original = pipe.text_side

            def nan_side(values) -> pipe.TextSide:
                result = original(values)
                scalars = dict(result.scalars, r0_sigma=float("nan"))
                return dataclasses.replace(result, scalars=scalars)

            monkeypatch.setattr(pipe, "text_side", nan_side)
        path = _cache(tmp_path, raw)
        _pin(monkeypatch, "b32-openai", path)
        with pytest.raises(phase4_registry.IntegrityError, match="r0_sigma"):
            pipe.export_reference(
                "b32-openai",
                _phase3_json(committed),
                cache_path=path,
                embed_captions=_no_embedding,
            )

    def test_route_b_refuses_a_non_finite_direction(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from clipfam import captions

        raw = _raw()
        committed = dict(pipe.text_side(raw).scalars)
        start = len(captions.count_captions()) + len(
            captions.readout_captions()
        )
        poisoned = raw.copy()
        poisoned[start : start + len(captions.plural_captions())] = np.nan
        monkeypatch.setattr(pipe, "CACHE_SHA256", {"b32-openai": "0" * 64})
        with pytest.raises(phase4_registry.IntegrityError, match="v_pl"):
            pipe.export_reference(
                "b32-openai",
                _phase3_json(committed),
                cache_path=tmp_path / "missing.npz",
                embed_captions=lambda texts: poisoned,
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

    def test_load_refuses_an_unknown_checkpoint(
        self, tmp_path: pathlib.Path
    ) -> None:
        pipe.write_references(tmp_path, _references())

        def add(sidecar: dict) -> None:
            entries = sidecar["checkpoints"]
            entries["b32-laion2b-countercurate"] = entries["b32-openai"]

        _edit_sidecar(tmp_path, add)
        with pytest.raises(
            phase4_registry.IntegrityError, match="countercurate"
        ):
            pipe.load_references(tmp_path)

    def test_load_refuses_a_sidecar_without_arrays(
        self, tmp_path: pathlib.Path
    ) -> None:
        pipe.write_references(tmp_path, _references())
        _edit_arrays(tmp_path, lambda arrays: arrays.pop("b16-openai/w_AA"))
        with pytest.raises(
            phase4_registry.IntegrityError, match="No reference array"
        ):
            pipe.load_references(tmp_path)

    @pytest.mark.parametrize(
        ("edit", "match"),
        [
            pytest.param(
                lambda a: a.__setitem__("b16-openai/w", 2 * a["b16-openai/w"]),
                "unit",
                id="non-unit",
            ),
            pytest.param(
                lambda a: a.__setitem__(
                    "b16-openai/w",
                    np.reshape(a["b16-openai/w"], (2, _DIM // 2)),
                ),
                "one-dimensional",
                id="two-dimensional",
            ),
        ],
    )
    def test_load_refuses_a_bad_vector(
        self, tmp_path: pathlib.Path, edit, match: str
    ) -> None:
        pipe.write_references(tmp_path, _references())
        _edit_arrays(tmp_path, edit)
        with pytest.raises(phase4_registry.IntegrityError, match=match):
            pipe.load_references(tmp_path)

    @pytest.mark.parametrize(
        ("edit", "match"),
        [
            pytest.param(
                lambda s: s.__setitem__("caption_order_sha256", "0" * 64),
                "caption order",
                id="caption-order",
            ),
            pytest.param(
                lambda s: s["checkpoints"]["b32-openai"].__setitem__(
                    "route", "bogus"
                ),
                "route",
                id="bad-route",
            ),
            pytest.param(
                lambda s: s["checkpoints"]["b16-openai"].__setitem__(
                    "cache_sha256", None
                ),
                "digest",
                id="verified-without-digest",
            ),
            pytest.param(
                lambda s: s["checkpoints"]["b16-openai"].__setitem__(
                    "cache_sha256", "0" * 64
                ),
                "digest",
                id="verified-with-another-digest",
            ),
            pytest.param(
                lambda s: s["checkpoints"]["b32-openai"].__setitem__(
                    "cache_sha256", pipe.CACHE_SHA256["b32-openai"]
                ),
                "digest",
                id="reconstructed-with-a-digest",
            ),
            pytest.param(
                lambda s: s["checkpoints"]["b32-openai"]["scalars"].__setitem__(
                    "r0_sigma", float("nan")
                ),
                "scalar",
                id="nan-scalar",
            ),
        ],
    )
    def test_load_refuses_a_bad_sidecar(
        self, tmp_path: pathlib.Path, edit, match: str
    ) -> None:
        pipe.write_references(tmp_path, _references())
        _edit_sidecar(tmp_path, edit)
        with pytest.raises(phase4_registry.IntegrityError, match=match):
            pipe.load_references(tmp_path)

    @pytest.mark.parametrize("name", ["directions.json", "directions.npz"])
    def test_load_refuses_a_missing_file(
        self, tmp_path: pathlib.Path, name: str
    ) -> None:
        pipe.write_references(tmp_path, _references())
        (tmp_path / name).unlink()
        with pytest.raises(phase4_registry.IntegrityError, match=name):
            pipe.load_references(tmp_path)


def _edit_sidecar(directory: pathlib.Path, edit) -> None:
    path = directory / "directions.json"
    sidecar = json.loads(path.read_text())
    edit(sidecar)
    path.write_text(json.dumps(sidecar))


def _edit_arrays(directory: pathlib.Path, edit) -> None:
    path = directory / "directions.npz"
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    edit(arrays)
    np.savez(path, **arrays)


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

    def test_unknown_checkpoint_fails(self) -> None:
        refs = _references()
        recomputed = dict(refs["b32-openai"].directions)
        with pytest.raises(phase4_registry.IntegrityError, match="G3"):
            pipe.check_g3(refs, "b32-laion2b-countercurate", recomputed)

    def test_another_shape_fails(self) -> None:
        refs = _references()
        recomputed = dict(refs["b32-openai"].directions)
        recomputed["w"] = np.append(recomputed["w"], 0.0)
        with pytest.raises(phase4_registry.IntegrityError, match="shape"):
            pipe.check_g3(refs, "b32-openai", recomputed)

    def test_zero_vector_fails_without_a_warning(self) -> None:
        refs = _references()
        recomputed = dict(refs["b32-openai"].directions)
        recomputed["w_AA"] = np.zeros(_DIM)
        with pytest.raises(phase4_registry.IntegrityError, match="w_AA"):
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


_COCO_CATEGORIES = (
    "boat",
    "book",
    "bottle",
    "broccoli",
    "car",
    "carrot",
    "chair",
    "cow",
    "cup",
    "person",
)
_PIXMO_CATEGORIES = phase4_registry.PIXMO_ALLOWLIST[:10]
_PIXELS = 8
_SCALE = 40.0


def _png(vector: np.ndarray) -> bytes:
    import io

    from PIL import Image

    values = np.clip(np.round(128 + _SCALE * vector), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(values.reshape(1, _PIXELS, 3)).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_vector(
    rng: np.random.Generator, base: np.ndarray, count: int
) -> np.ndarray:
    vector = base + 0.3 * rng.normal(size=3 * _PIXELS)
    vector[0] += 0.6 * np.log2(count)
    vector[1] += 0.5 * (count >= 2)
    return vector


class _Fixture:
    """Manifests, image bytes and table covariates of one synthetic set."""

    def __init__(
        self,
        set_name: str,
        *,
        quota: int = 10,
        categories: int = 10,
        status: str = "available",
        seed: int = 0,
    ) -> None:
        self.set_name = set_name
        self.images: dict[str, bytes] = {}
        rng = np.random.default_rng(seed)
        coco = set_name in phase4_registry.COCO_SETS
        names = (_COCO_CATEGORIES if coco else _PIXMO_CATEGORIES)[:categories]
        items: list[dict[str, object]] = []
        next_id = 1000 * (seed + 1)
        shared: str | None = None
        for c, category in enumerate(names):
            base = rng.normal(size=3 * _PIXELS)
            base[:2] = 0.0
            for count in range(1, 11):
                size = quota * (3 if count <= 2 else 1)
                for index in range(size):
                    if count == 3 and index == 0 and c == 1 and shared:
                        image_id = shared
                    else:
                        next_id += 1
                        image_id = (
                            str(next_id)
                            if coco
                            else hashlib.sha256(
                                str(next_id).encode()
                            ).hexdigest()
                        )
                        self.images[image_id] = _png(
                            _image_vector(rng, base, count)
                        )
                    if count == 3 and index == 0 and c == 0:
                        shared = image_id
                    items.append(
                        self._item(rng, image_id, category, count, coco)
                    )
        for category in names:
            twos = sorted(
                (
                    i
                    for i in items
                    if i["category"] == category and i["count"] == 2
                ),
                key=lambda i: str(i["key"]),
            )
            for item in twos[:quota]:
                item["ranking"] = True
        items.sort(key=lambda i: (i["category"], i["count"], i["key"]))
        self.manifest = {
            "set": set_name,
            "status": status,
            "quotas": {name: quota for name in names}
            if status == "available"
            else {},
            "items": items if status == "available" else [],
        }

    def _item(
        self,
        rng: np.random.Generator,
        image_id: str,
        category: str,
        count: int,
        coco: bool,
    ) -> dict[str, object]:
        data = self.images[image_id]
        item: dict[str, object] = {
            "image_id": int(image_id) if coco else image_id,
            "category": category,
            "count": count,
            "key": phase4_registry.item_key(self.set_name, image_id, category),
            "ranking": count >= 3,
            "boundary": count <= 2,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "dhash": "0" * 16,
            "mean_gradient": float(rng.uniform(1, 5)),
            "jpeg_bpp": float(rng.uniform(0.5, 3)),
        }
        if coco:
            area = float(rng.uniform(0.001, 0.05))
            item |= {
                "item_area": area,
                "n_other": int(rng.integers(0, 20)),
                "cover": area * count,
                "has_crowd": bool(rng.integers(0, 2)),
            }
        else:
            item["n_labels_other"] = int(rng.integers(0, 15))
            if self.set_name == phase4_registry.PIXMO_MIXED:
                item["method"] = "counting" if count >= 4 else "pointing"
        return item

    def text(self) -> str:
        return (
            json.dumps(
                self.manifest, sort_keys=True, indent=1, ensure_ascii=True
            )
            + "\n"
        )

    def write(self, directory: pathlib.Path) -> pathlib.Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"manifest-{self.set_name}.json"
        path.write_bytes(self.text().encode("utf-8"))
        return path

    def read(self, image_id: str) -> bytes:
        return self.images[image_id]


@functools.cache
def _caption_numbers() -> dict[str, int]:
    from clipfam import captions

    return {item.text: item.n for item in captions.count_captions() if item.n}


def _number_of(text: str) -> int | None:
    words = {
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    numbers = _caption_numbers()
    if text in numbers:
        return numbers[text]
    for word in text.split():
        if word in words:
            return words[word]
    return None


class _StubEncoder:
    """A deterministic encoder whose images encode their own embedding."""

    def __init__(self) -> None:
        self.image_calls = 0
        self.text_calls = 0

    def embed_texts(self, texts) -> np.ndarray:
        self.text_calls += 1
        rows = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).normal(size=3 * _PIXELS)
            n = _number_of(text)
            if n is not None:
                vector[0] += 2.0 * np.log2(n)
            if text.endswith("s") and " " not in text:
                vector[1] += 2.0
            rows.append(vector)
        return np.asarray(rows, dtype=np.float32)

    def embed_images(self, images) -> np.ndarray:
        self.image_calls += 1
        rows = [
            (np.asarray(image, dtype=np.float64).reshape(-1) - 128) / _SCALE
            for image in images
        ]
        return np.asarray(rows, dtype=np.float32)

    def logit_scale(self) -> float:
        return 100.0


def _all_fixtures(mixed: str = "unavailable") -> dict[str, _Fixture]:
    return {
        phase4_registry.COCO_FRESH: _Fixture(phase4_registry.COCO_FRESH),
        phase4_registry.PIXMO_POINTS: _Fixture(
            phase4_registry.PIXMO_POINTS, seed=1
        ),
        phase4_registry.COCO_PROMINENT: _Fixture(
            phase4_registry.COCO_PROMINENT, seed=2
        ),
        phase4_registry.PIXMO_MIXED: _Fixture(
            phase4_registry.PIXMO_MIXED, status=mixed, seed=3
        ),
    }


class TestManifests:
    def test_load_reads_items_and_the_file_hash(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        path = fixture.write(tmp_path)
        manifest = pipe.load_manifest(path)
        assert manifest.set_name == phase4_registry.COCO_FRESH
        assert manifest.status == "available"
        assert manifest.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        assert dict(manifest.quotas) == {c: 10 for c in _COCO_CATEGORIES}
        assert len(manifest.items) == 10 * 140

    def test_missing_manifest_is_refused(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(phase4_registry.IntegrityError, match="committed"):
            pipe.load_manifest(tmp_path / "manifest-coco-fresh.json")

    def test_set_name_must_match_the_file(self, tmp_path: pathlib.Path) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        path = tmp_path / "manifest-coco-prominent.json"
        path.write_text(fixture.text())
        with pytest.raises(phase4_registry.IntegrityError, match="coco-fresh"):
            pipe.load_manifest(path)

    def test_load_all_refuses_an_unavailable_primary_set(
        self, tmp_path: pathlib.Path
    ) -> None:
        for fixture in _all_fixtures().values():
            fixture.write(tmp_path)
        _Fixture(phase4_registry.PIXMO_POINTS, status="unavailable").write(
            tmp_path
        )
        with pytest.raises(phase4_registry.IntegrityError, match="G1"):
            pipe.load_manifests(tmp_path)

    def test_load_all_accepts_an_unavailable_secondary_set(
        self, tmp_path: pathlib.Path
    ) -> None:
        for fixture in _all_fixtures().values():
            fixture.write(tmp_path)
        manifests = pipe.load_manifests(tmp_path)
        assert tuple(manifests) == phase4_registry.SET_ORDER
        assert manifests[phase4_registry.PIXMO_MIXED].status == "unavailable"

    def test_load_all_needs_every_manifest(
        self, tmp_path: pathlib.Path
    ) -> None:
        for name, fixture in _all_fixtures().items():
            if name != phase4_registry.COCO_PROMINENT:
                fixture.write(tmp_path)
        with pytest.raises(phase4_registry.IntegrityError, match="committed"):
            pipe.load_manifests(tmp_path)


def _edited(tmp_path: pathlib.Path, edit) -> pathlib.Path:
    fixture = _Fixture(phase4_registry.COCO_FRESH)
    edit(fixture.manifest)
    return fixture.write(tmp_path)


class TestBalance:
    def test_balanced_manifest_passes(self, tmp_path: pathlib.Path) -> None:
        pipe.load_manifest(_edited(tmp_path, lambda m: None))

    def test_a_missing_ranking_item_fails(self, tmp_path: pathlib.Path) -> None:
        def drop(manifest):
            manifest["items"].remove(
                next(
                    i
                    for i in manifest["items"]
                    if i["category"] == "cow" and i["count"] == 7
                )
            )

        path = _edited(tmp_path, drop)
        with pytest.raises(phase4_registry.IntegrityError, match="balance"):
            pipe.load_manifest(path)

    def test_a_boundary_side_short_fails(self, tmp_path: pathlib.Path) -> None:
        def flip(manifest):
            for item in manifest["items"]:
                if item["count"] == 1 and item["category"] == "cup":
                    item["boundary"] = False
                    break

        with pytest.raises(phase4_registry.IntegrityError, match="balance"):
            pipe.load_manifest(_edited(tmp_path, flip))

    def test_fewer_than_ten_categories_fail(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH, categories=9)
        with pytest.raises(phase4_registry.IntegrityError, match="10"):
            pipe.load_manifest(fixture.write(tmp_path))

    def test_a_quota_below_the_floor_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH, quota=9)
        with pytest.raises(phase4_registry.IntegrityError, match="quota"):
            pipe.load_manifest(fixture.write(tmp_path))

    def test_a_non_finite_covariate_fails(self, tmp_path: pathlib.Path) -> None:
        def poison(manifest):
            manifest["items"][5]["item_area"] = float("nan")

        with pytest.raises(phase4_registry.IntegrityError, match="finite"):
            pipe.load_manifest(_edited(tmp_path, poison))

    def test_an_image_with_two_byte_records_fails(
        self, tmp_path: pathlib.Path
    ) -> None:
        def split(manifest):
            shared = [
                i
                for i in manifest["items"]
                if i["count"] == 3
                and sum(
                    j["image_id"] == i["image_id"] for j in manifest["items"]
                )
                == 2
            ]
            shared[0]["size"] += 1

        with pytest.raises(phase4_registry.IntegrityError, match="byte"):
            pipe.load_manifest(_edited(tmp_path, split))


def _cell(manifest: dict, category: str, count: int) -> list[dict]:
    return sorted(
        (
            item
            for item in manifest["items"]
            if item["category"] == category and item["count"] == count
        ),
        key=lambda item: item["key"],
    )


def _resort(manifest: dict) -> None:
    manifest["items"].sort(key=lambda i: (i["category"], i["count"], i["key"]))


def _disjoint_twos(manifest: dict) -> None:
    cell = _cell(manifest, "cow", 2)
    for index, item in enumerate(cell[:10]):
        item["ranking"] = False
        extra = dict(item, image_id=900000 + index, ranking=True)
        extra["boundary"] = False
        extra["key"] = phase4_registry.item_key(
            phase4_registry.COCO_FRESH, str(extra["image_id"]), "cow"
        )
        manifest["items"].append(extra)
    _resort(manifest)


def _last_twos_ranked(manifest: dict) -> None:
    cell = _cell(manifest, "cow", 2)
    for item in cell[:10]:
        item["ranking"] = False
    for item in cell[-10:]:
        item["ranking"] = True


def _repeated_item(manifest: dict) -> None:
    cell = _cell(manifest, "cow", 7)
    items = manifest["items"]
    items.remove(cell[1])
    items.insert(items.index(cell[0]) + 1, dict(cell[0]))


def _set_field(field: str, value: object, index: int = 5):
    def edit(manifest: dict) -> None:
        manifest["items"][index][field] = value

    return edit


def _drop_field(field: str):
    def edit(manifest: dict) -> None:
        del manifest["items"][5][field]

    return edit


def _float_quota(manifest: dict) -> None:
    manifest["quotas"]["cow"] = 10.0


def _string_ids(manifest: dict) -> None:
    for item in manifest["items"]:
        item["image_id"] = str(item["image_id"])


def _forged_key(manifest: dict) -> None:
    manifest["items"][5]["key"] += "0"


def _true_count(manifest: dict) -> None:
    item = next(i for i in manifest["items"] if i["count"] == 1)
    item["count"] = True


def _swapped(manifest: dict) -> None:
    items = manifest["items"]
    items[0], items[1] = items[1], items[0]


class TestItemRules:
    """Gate G1 item rules of memo section 3.2 and the U2 manifest writer."""

    @pytest.mark.parametrize(
        "edit",
        [
            pytest.param(_disjoint_twos, id="disjoint-n2-roles"),
            pytest.param(_last_twos_ranked, id="last-n2-ranked"),
            pytest.param(_repeated_item, id="repeated-item"),
            pytest.param(_set_field("item_area", None), id="area-none"),
            pytest.param(_drop_field("mean_gradient"), id="no-gradient"),
            pytest.param(_forged_key, id="forged-key"),
            pytest.param(_float_quota, id="float-quota"),
            pytest.param(_string_ids, id="string-coco-ids"),
            pytest.param(_set_field("sha256", "Z" * 64), id="bad-sha256"),
            pytest.param(_set_field("dhash", "0" * 15), id="short-dhash"),
            pytest.param(_set_field("dhash", "G" * 16), id="bad-dhash"),
            pytest.param(_true_count, id="bool-count"),
            pytest.param(_set_field("ranking", 0), id="int-ranking"),
            pytest.param(_set_field("has_crowd", 1), id="int-has-crowd"),
            pytest.param(_set_field("n_other", 3.5), id="float-n-other"),
            pytest.param(_set_field("size", True), id="bool-size"),
            pytest.param(_set_field("url", "http://x"), id="extra-field"),
            pytest.param(
                _set_field("jpeg_bpp", float("inf")), id="infinite-bpp"
            ),
            pytest.param(_swapped, id="item-order"),
        ],
    )
    def test_manifest_breaking_a_rule_is_refused(
        self, tmp_path: pathlib.Path, edit
    ) -> None:
        with pytest.raises(phase4_registry.IntegrityError, match="G1"):
            pipe.load_manifest(_edited(tmp_path, edit))

    def test_mixed_method_must_be_pointing_or_counting(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.PIXMO_MIXED)
        pipe.load_manifest(fixture.write(tmp_path / "ok"))
        fixture.manifest["items"][5]["method"] = "drawing"
        with pytest.raises(phase4_registry.IntegrityError, match="method"):
            pipe.load_manifest(fixture.write(tmp_path / "bad"))

    def test_pixmo_id_must_be_lowercase_hex(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.PIXMO_POINTS)
        item = fixture.manifest["items"][5]
        item["image_id"] = item["image_id"].upper()
        with pytest.raises(phase4_registry.IntegrityError, match="G1"):
            pipe.load_manifest(fixture.write(tmp_path))

    def test_coco_ids_are_sorted_as_numbers(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = pipe.load_manifest(fixture.write(tmp_path))
        ids, _, _ = pipe.manifest_images(manifest)
        expected = sorted({i["image_id"] for i in fixture.manifest["items"]})
        assert ids.tolist() == expected
        assert ids.dtype.kind == "i"

    def test_unavailable_primary_reports_g1_without_secondaries(
        self, tmp_path: pathlib.Path
    ) -> None:
        _Fixture(phase4_registry.COCO_FRESH).write(tmp_path)
        _Fixture(phase4_registry.PIXMO_POINTS, status="unavailable").write(
            tmp_path
        )
        with pytest.raises(
            phase4_registry.IntegrityError, match="G1: primary set pixmo"
        ):
            pipe.load_manifests(tmp_path)


def _prominent_candidates(drop: int = 0) -> list:
    from clipfam import phase4_benchmarks

    quotas = [17] * 16 + [14]
    names = sorted(f"c{index:02d}" for index in range(17))
    candidates = []
    image = 0
    for name, quota in zip(names, quotas, strict=True):
        for count in range(1, 11):
            for _ in range(quota * (3 if count <= 2 else 1)):
                image += 1
                item = phase4_registry.Phase4Item(
                    phase4_registry.COCO_PROMINENT, str(image), name, count
                )
                candidates.append(phase4_benchmarks.Candidate(item, {}))
    return candidates[drop:]


class TestProminentTables:
    def test_reproduces_seventeen_categories_and_2574_items(self) -> None:
        quotas = pipe.check_prominent_tables(_prominent_candidates())
        assert len(quotas) == 17
        assert 9 * sum(quotas.values()) == 2574
        assert pipe.PROMINENT_RANKING_ITEMS == 2574

    def test_other_tables_stop_the_fetch(self) -> None:
        with pytest.raises(phase4_registry.IntegrityError, match="2574"):
            pipe.check_prominent_tables(_prominent_candidates(drop=1))


def _loaded(tmp_path: pathlib.Path, fixture: _Fixture) -> pipe.Manifest:
    return pipe.load_manifest(fixture.write(tmp_path / "fetch"))


def _embed(fixture, manifest, encoder, cache, read=None) -> pipe.SetImages:
    return pipe.embed_set(
        encoder,
        manifest,
        read_image=read or fixture.read,
        cache_path=cache,
        checkpoint_pin="b32-openai@rev",
        preprocess="pre-1",
    )


class TestImageCacheKey:
    def test_key_binds_every_part(self, tmp_path: pathlib.Path) -> None:
        manifest = _loaded(tmp_path, _Fixture(phase4_registry.COCO_FRESH))
        base = pipe.image_cache_key(
            manifest, checkpoint_pin="a", preprocess="p"
        )
        assert re.fullmatch("[0-9a-f]{64}", base)
        assert base == pipe.image_cache_key(
            manifest, checkpoint_pin="a", preprocess="p"
        )
        assert base != pipe.image_cache_key(
            manifest, checkpoint_pin="b", preprocess="p"
        )
        assert base != pipe.image_cache_key(
            manifest, checkpoint_pin="a", preprocess="q"
        )
        other = dataclasses.replace(manifest, sha256="0" * 64)
        assert base != pipe.image_cache_key(
            other, checkpoint_pin="a", preprocess="p"
        )

    def test_key_is_the_hash_of_its_parts(self, tmp_path: pathlib.Path) -> None:
        manifest = _loaded(tmp_path, _Fixture(phase4_registry.PIXMO_POINTS))
        ids, hashes, _ = pipe.manifest_images(manifest)
        parts = {
            "set": manifest.set_name,
            "manifest_sha256": manifest.sha256,
            "image_sha256": list(hashes),
            "checkpoint": "a",
            "preprocess": "p",
        }
        expected = hashlib.sha256(
            json.dumps(parts, sort_keys=True).encode("utf-8")
        ).hexdigest()
        assert (
            pipe.image_cache_key(manifest, checkpoint_pin="a", preprocess="p")
            == expected
        )
        assert list(ids) == sorted(ids)


class TestEmbedSet:
    def test_embeds_once_then_reads_the_cache(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = _loaded(tmp_path, fixture)
        encoder = _StubEncoder()
        cache = tmp_path / "cache" / "coco-fresh.npz"
        first = _embed(fixture, manifest, encoder, cache)
        second = _embed(fixture, manifest, encoder, cache)
        assert encoder.image_calls == 1
        ids, _, _ = pipe.manifest_images(manifest)
        np.testing.assert_array_equal(first.ids, ids)
        np.testing.assert_allclose(first.x, second.x)
        assert first.x.shape == (len(ids), 3 * _PIXELS)
        np.testing.assert_allclose(np.linalg.norm(first.x, axis=1), 1.0)
        assert first.key == pipe.image_cache_key(
            manifest, checkpoint_pin="b32-openai@rev", preprocess="pre-1"
        )
        assert first.ids.dtype.kind == "i"

    def test_changed_image_byte_is_refused(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.PIXMO_POINTS)
        manifest = _loaded(tmp_path, fixture)
        victim = next(iter(fixture.images))

        def read(image_id: str) -> bytes:
            data = fixture.read(image_id)
            return (
                data[:-1] + bytes([data[-1] ^ 1])
                if image_id == victim
                else data
            )

        with pytest.raises(phase4_registry.IntegrityError, match="G2"):
            _embed(fixture, manifest, _StubEncoder(), tmp_path / "c.npz", read)
        assert not (tmp_path / "c.npz").exists()

    def test_changed_byte_is_refused_with_a_cache(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.PIXMO_POINTS)
        manifest = _loaded(tmp_path, fixture)
        cache = tmp_path / "c.npz"
        _embed(fixture, manifest, _StubEncoder(), cache)
        victim = next(iter(fixture.images))
        fixture.images[victim] += b"\0"
        with pytest.raises(phase4_registry.IntegrityError, match="G2"):
            _embed(fixture, manifest, _StubEncoder(), cache)

    def test_missing_image_is_refused(self, tmp_path: pathlib.Path) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = _loaded(tmp_path, fixture)

        def read(image_id: str) -> bytes:
            raise FileNotFoundError(image_id)

        with pytest.raises(phase4_registry.IntegrityError, match="G2"):
            _embed(fixture, manifest, _StubEncoder(), tmp_path / "c.npz", read)

    def test_cache_of_another_manifest_is_refused(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = _loaded(tmp_path, fixture)
        cache = tmp_path / "c.npz"
        _embed(fixture, manifest, _StubEncoder(), cache)
        fixture.manifest["items"][0]["jpeg_bpp"] += 1.0
        other = pipe.load_manifest(fixture.write(tmp_path / "other"))
        assert other.sha256 != manifest.sha256
        encoder = _StubEncoder()
        with pytest.raises(phase4_registry.IntegrityError, match="manifest"):
            _embed(fixture, other, encoder, cache)
        assert encoder.image_calls == 0

    def test_unavailable_manifest_is_refused(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.PIXMO_MIXED, status="unavailable")
        manifest = _loaded(tmp_path, fixture)
        with pytest.raises(phase4_registry.IntegrityError, match="unavailable"):
            _embed(fixture, manifest, _StubEncoder(), tmp_path / "c.npz")


class _NanEncoder(_StubEncoder):
    def embed_images(self, images) -> np.ndarray:
        raw = super().embed_images(images)
        raw[3, 2] = np.nan
        return raw


def _rewrite_cache(cache: pathlib.Path, **arrays) -> None:
    with np.load(cache) as data:
        stored = {name: data[name] for name in data.files}
    stored |= arrays
    for name in [name for name, value in stored.items() if value is None]:
        del stored[name]
    np.savez(cache, **stored)


class TestEmbedSetCache:
    """Gate G2 on the cached and the fresh embeddings."""

    @pytest.fixture
    def cached(self, tmp_path: pathlib.Path):
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = _loaded(tmp_path, fixture)
        cache = tmp_path / "c.npz"
        _embed(fixture, manifest, _StubEncoder(), cache)
        with np.load(cache) as data:
            raw = data["raw"]
        return fixture, manifest, cache, raw

    def test_cache_of_three_dimensions_is_refused(self, cached) -> None:
        fixture, manifest, cache, raw = cached
        _rewrite_cache(cache, raw=raw.reshape(len(raw), 2, -1))
        encoder = _StubEncoder()
        with pytest.raises(phase4_registry.IntegrityError, match="G2"):
            _embed(fixture, manifest, encoder, cache)
        assert encoder.image_calls == 0

    def test_cache_with_a_nan_is_refused(self, cached) -> None:
        fixture, manifest, cache, raw = cached
        poisoned = raw.copy()
        poisoned[4, 1] = np.nan
        _rewrite_cache(cache, raw=poisoned)
        with pytest.raises(phase4_registry.IntegrityError, match="finite"):
            _embed(fixture, manifest, _StubEncoder(), cache)

    @pytest.mark.parametrize("field", ["key", "raw"])
    def test_cache_without_a_field_is_refused(self, cached, field) -> None:
        fixture, manifest, cache, _ = cached
        _rewrite_cache(cache, **{field: None})
        with pytest.raises(phase4_registry.IntegrityError, match=field):
            _embed(fixture, manifest, _StubEncoder(), cache)

    def test_non_finite_encoder_output_is_refused(
        self, tmp_path: pathlib.Path
    ) -> None:
        fixture = _Fixture(phase4_registry.COCO_FRESH)
        manifest = _loaded(tmp_path, fixture)
        cache = tmp_path / "c.npz"
        with pytest.raises(phase4_registry.IntegrityError, match="finite"):
            _embed(fixture, manifest, _NanEncoder(), cache)
        assert not cache.exists()


_REPLICATES = 25
_NULL = 10


class _Run:
    """One stubbed end-to-end run over synthetic manifests and images."""

    def __init__(self, root: pathlib.Path, mixed: str = "unavailable") -> None:
        self.fixtures = _all_fixtures(mixed)
        fetch = root / "fetch"
        for fixture in self.fixtures.values():
            fixture.write(fetch)
        self.manifests = pipe.load_manifests(fetch)
        self.encoder = _StubEncoder()
        self.images = {
            name: _embed(
                self.fixtures[name],
                manifest,
                self.encoder,
                root / "cache" / f"{name}.npz",
            )
            for name, manifest in self.manifests.items()
            if manifest.status == "available"
        }
        side = pipe.text_side(self.encoder.embed_texts(pipe.caption_texts()))
        self.committed = {key: float(v) for key, v in side.scalars.items()}
        self.references = {
            name: pipe.Reference(
                route="reconstructed",
                cache_sha256=None,
                scalars=self.committed,
                directions=side.directions,
            )
            for name in _NAMES
        }

    def measure(self, **changes) -> dict:
        arguments = {
            "checkpoint": "b32-openai",
            "references": self.references,
            "manifests": self.manifests,
            "images": self.images,
            "committed": self.committed,
            "replicates": _REPLICATES,
            "null_samples": _NULL,
            "checkpoint_pin": "b32-openai@rev",
            "preprocess": "pre-1",
        } | changes
        return pipe.measure_checkpoint(self.encoder, **arguments)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> _Run:
    return _Run(tmp_path_factory.mktemp("run"))


@pytest.fixture(scope="module")
def metrics(run: _Run) -> dict:
    return run.measure()


def _projection(run: _Run, set_name: str, vector: np.ndarray) -> np.ndarray:
    """The projection of every manifest item of a set on vector."""
    images = run.images[set_name]
    row = {image_id: i for i, image_id in enumerate(images.ids.tolist())}
    items = run.manifests[set_name].items
    rows = np.array([row[item["image_id"]] for item in items])
    return images.x[rows] @ vector


def _ranking_items(
    run: _Run, set_name: str, score: np.ndarray, controls: list[str]
) -> phase4_stats.Items:
    items = [i for i in run.manifests[set_name].items if i["ranking"]]
    mask = np.array([i["ranking"] for i in run.manifests[set_name].items])
    columns = [
        [
            float(item["method"] == "counting")
            if name == "method_counting"
            else float(item[name])
            for name in controls
        ]
        for item in items
    ]
    return phase4_stats.Items(
        score=score[mask],
        count=np.array([i["count"] for i in items]),
        category=np.array([i["category"] for i in items]),
        image=np.array([i["image_id"] for i in items]),
        controls=np.asarray(columns, dtype=np.float64),
    )


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> tuple[_Run, dict]:
    run = _Run(tmp_path_factory.mktemp("mixed"), mixed="available")
    return run, run.measure()


class TestMixedMethods:
    """S7 on an available `pixmo-mixed` (memo section 7)."""

    def test_s7_record(self, mixed) -> None:
        run, metrics = mixed
        record = metrics["sets"]["pixmo-mixed"]
        controls = [
            "n_labels_other",
            "mean_gradient",
            "jpeg_bpp",
            "method_counting",
        ]
        assert record["controls"] == controls
        assert record["status"] == "available"
        assert record["cache_key"] == run.images["pixmo-mixed"].key
        assert set(record) == {
            "status",
            "manifest_sha256",
            "cache_key",
            "items",
            "directions",
            "a_adj",
            "partial_wc",
            "controls",
        }
        w = run.references["b32-openai"].directions["w"]
        items = _ranking_items(
            run, "pixmo-mixed", _projection(run, "pixmo-mixed", w), controls
        )
        quotas = run.manifests["pixmo-mixed"].quotas
        assert record["a_adj"]["value"] == pytest.approx(
            phase4_stats.a_adj(items, quotas), abs=1e-12
        )
        assert record["partial_wc"]["value"] == pytest.approx(
            phase4_stats.partial_wc(items, quotas), abs=1e-12
        )
        without_method = dataclasses.replace(
            items, controls=items.controls[:, :3]
        )
        assert record["partial_wc"]["value"] != pytest.approx(
            phase4_stats.partial_wc(without_method, quotas), abs=1e-9
        )
        for key in ("a_adj", "partial_wc"):
            estimate = record[key]
            assert estimate["low"] <= estimate["value"] <= estimate["high"]
            assert estimate["undefined"] == 0
        direction = record["directions"]["w"]
        assert set(record["directions"]) == {"w"}
        assert direction["rho_wc"] == pytest.approx(
            phase4_stats.rho_wc(items, quotas), abs=1e-12
        )
        assert set(direction["null_q95"]) == set(phase4_decision.NULL_BANDS)
        assert direction["t1"] == (direction["rho_wc"] >= 0.30)


class TestMeasure:
    def test_top_level_record(self, metrics: dict) -> None:
        assert metrics["checkpoint"] == "b32-openai"
        assert metrics["lineage"] == "openai"
        assert metrics["reference"]["route"] == "reconstructed"
        assert all(
            v == pytest.approx(1.0)
            for v in metrics["reference"]["cosines"].values()
        )
        assert metrics["settings"] == {
            **phase4_decision.preregistered_settings(),
            "bootstrap": _REPLICATES,
            "null_samples": _NULL,
        }
        assert tuple(metrics["sets"]) == phase4_registry.SET_ORDER
        assert metrics["sets"]["pixmo-mixed"] == {"status": "unavailable"}

    def test_set_provenance(self, run: _Run, metrics: dict) -> None:
        record = metrics["sets"]["coco-fresh"]
        manifest = run.manifests["coco-fresh"]
        assert record["status"] == "available"
        assert record["manifest_sha256"] == manifest.sha256
        assert record["cache_key"] == run.images["coco-fresh"].key
        assert record["items"] == {
            "ranking": 900,
            "boundary": 600,
            "images": len(run.images["coco-fresh"].ids),
            "categories": 10,
        }

    def test_q1_ordering_on_the_ranking_set(self, metrics: dict) -> None:
        for name in phase4_registry.PRIMARY_SETS:
            q1 = metrics["sets"][name]["q1"]
            assert q1["rho_wc"]["value"] > 0.5
            assert q1["rho_wc"]["low"] <= q1["rho_wc"]["value"]
            assert q1["rho_wc"]["undefined"] == 0
            assert q1["rho_wc_helper"] == pytest.approx(
                q1["rho_wc"]["value"], abs=1e-12
            )
            assert q1["a_adj"]["low"] > 0.5
            assert set(q1["snr"]) == {"snr", "slope", "sd"}

    def test_directions_with_their_bands(self, metrics: dict) -> None:
        directions = metrics["sets"]["coco-fresh"]["directions"]
        assert set(directions) == {
            "w",
            "w_AA",
            "w_BB",
            "w_2to10",
            "w_2to10_AA",
            "w_2to10_BB",
        }
        for record in directions.values():
            assert set(record["null_q95"]) == set(phase4_decision.NULL_BANDS)
            t2 = all(
                abs(record["rho_wc"]) > band
                for band in record["null_q95"].values()
            )
            assert record["t1"] == (record["rho_wc"] >= 0.30)
            assert record["t2"] == t2
        assert directions["w"]["rho_wc"] == pytest.approx(
            metrics["sets"]["coco-fresh"]["q1"]["rho_wc"]["value"]
        )

    def test_q2_one_versus_many(self, metrics: dict) -> None:
        q2 = metrics["sets"]["pixmo-points"]["q2"]
        for key in ("a12", "a12_plural", "d"):
            assert set(q2[key]) == {"value", "low", "high", "undefined"}
        assert q2["d"]["value"] == pytest.approx(
            q2["a12_plural"]["value"] - q2["a12"]["value"]
        )
        assert q2["a12"]["value"] > 0.5
        assert set(q2["curve"]) == {str(n) for n in range(1, 11)}
        assert q2["curve"]["10"] > q2["curve"]["2"]
        assert 0 <= q2["a1m"] <= 1
        assert 0 <= q2["a1m_plural"] <= 1

    def test_q3_partial_and_strata(self, metrics: dict) -> None:
        coco = metrics["sets"]["coco-fresh"]["q3"]
        assert coco["controls"] == [
            "item_area",
            "n_other",
            "mean_gradient",
            "jpeg_bpp",
        ]
        assert coco["partial_wc"]["value"] > 0
        strata = coco["strata"]
        assert set(strata) == {
            "low_prominence",
            "clutter_terciles",
            "no_crowd",
            "single_item_images",
        }
        assert len(strata["clutter_terciles"]) == 3
        assert strata["single_item_images"]["n_items"] == 898
        pixmo = metrics["sets"]["pixmo-points"]["q3"]
        assert pixmo["controls"] == [
            "n_labels_other",
            "mean_gradient",
            "jpeg_bpp",
        ]
        assert "strata" not in pixmo
        assert pixmo["object_size"] is False

    def test_q4_probe_and_baselines(self, metrics: dict) -> None:
        q4 = metrics["sets"]["coco-fresh"]["q4"]
        assert q4["probe"]["rho_wc"] > 0.3
        assert set(q4["cross_probe"]) == {"rho_wc", "a_adj", "trained_on"}
        assert q4["cross_probe"]["trained_on"] == "pixmo-points"
        assert set(q4["zero_shot"]) == {"rho_wc", "a_adj", "difference"}

    def test_q5_refit_and_q6_told_support(self, metrics: dict) -> None:
        record = metrics["sets"]["coco-fresh"]
        assert set(record["q5"]) == {"rho_wc", "a_adj", "difference"}
        assert set(record["q6"]) == {
            "label",
            "mae",
            "constant_mae",
            "null_p5",
        }
        assert record["q6"]["label"] == "R0 with a told support"
        assert record["q6"]["constant_mae"] == pytest.approx(20 / 9)

    def test_q7_structure(self, metrics: dict) -> None:
        q7 = metrics["sets"]["coco-fresh"]["q7"]
        assert set(q7["per_category"]) == set(_COCO_CATEGORIES)
        values = list(q7["per_category"].values())
        assert q7["unweighted_mean"] == pytest.approx(np.mean(values))
        assert q7["without_person"] is not None
        assert set(q7) >= {"overlap", "no_overlap"}

    def test_q7_mean_is_undefined_with_an_undefined_category(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from clipfam.analysis import seen

        class FirstUndefined:
            calls = 0

            def spearman(self, x, y) -> float:
                FirstUndefined.calls += 1
                return float("nan") if self.calls == 1 else seen.spearman(x, y)

        monkeypatch.setattr(pipe, "seen", FirstUndefined())
        sets = run.measure()["sets"]
        q7 = sets["coco-fresh"]["q7"]
        assert q7["per_category"]["boat"] is None
        assert all(
            value is not None
            for name, value in q7["per_category"].items()
            if name != "boat"
        )
        assert q7["unweighted_mean"] is None
        pixmo = sets["pixmo-points"]["q7"]
        assert pixmo["unweighted_mean"] == pytest.approx(
            np.mean(list(pixmo["per_category"].values()))
        )

    def test_t5_plural_on_the_ranking_set(self, metrics: dict) -> None:
        plural = metrics["sets"]["coco-fresh"]["plural"]
        q1 = metrics["sets"]["coco-fresh"]["q1"]
        assert plural["difference"]["value"] == pytest.approx(
            q1["rho_wc"]["value"] - plural["rho_wc"]["value"]
        )

    def test_secondary_sets(self, metrics: dict) -> None:
        prominent = metrics["sets"]["coco-prominent"]
        assert set(prominent) == {
            "status",
            "manifest_sha256",
            "cache_key",
            "items",
            "directions",
        }
        assert set(prominent["directions"]) == {"w"}

    def test_json_is_canonical_and_deterministic(
        self, run: _Run, metrics: dict
    ) -> None:
        text = pipe.metrics_json(metrics)
        assert text.endswith("\n")
        assert json.loads(text) == json.loads(pipe.metrics_json(run.measure()))
        assert text == pipe.metrics_json(run.measure())

    def test_decision_inputs(self, metrics: dict) -> None:
        results = pipe.benchmark_results(metrics)
        assert tuple(results) == phase4_registry.PRIMARY_SETS
        coco = results["coco-fresh"]
        record = metrics["sets"]["coco-fresh"]
        assert (
            coco.directions["w"].rho_wc == record["directions"]["w"]["rho_wc"]
        )
        assert coco.a_adj_lower == record["q1"]["a_adj"]["low"]
        assert coco.partial_lower == record["q3"]["partial_wc"]["low"]
        assert coco.plural_rho_wc == record["plural"]["rho_wc"]["value"]
        assert coco.a12_upper == record["q2"]["a12"]["high"]
        assert coco.d_lower == record["q2"]["d"]["low"]
        rng = np.random.default_rng(3)
        inputs = {}
        for bench, result in results.items():
            inputs[bench] = {}
            for name in _NAMES:
                shift = rng.normal(scale=0.01, size=3)
                directions = {
                    key: dataclasses.replace(
                        value, rho_wc=value.rho_wc + shift[0]
                    )
                    for key, value in result.directions.items()
                }
                inputs[bench][name] = dataclasses.replace(
                    result,
                    directions=directions,
                    a12=result.a12 + shift[1],
                    a12_plural=result.a12_plural + shift[2],
                )
        decision = phase4_decision.decide_phase4(
            inputs, settings=phase4_decision.preregistered_settings()
        )
        assert decision.random_intercepts
        assert all(
            fit is not None for fit in decision.random_intercepts.values()
        )
        assert decision.transfer in (
            phase4_decision.BOTH_BENCHMARKS,
            phase4_decision.PIXMO_POINTS_ONLY,
            phase4_decision.COCO_FRESH_ONLY,
            phase4_decision.NOT_REPLICATED,
        )

    def test_projections_use_the_committed_vector(self, run: _Run) -> None:
        recomputed = run.references["b32-openai"].directions["w"]
        rng = np.random.default_rng(7)
        other = rng.normal(size=recomputed.shape)
        other -= (other @ recomputed) * recomputed
        bent = recomputed + 1e-4 * other / np.linalg.norm(other)
        bent /= np.linalg.norm(bent)
        reference = run.references["b32-openai"]
        directions = dict(reference.directions, w=bent)
        references = dict(run.references)
        references["b32-openai"] = dataclasses.replace(
            reference, directions=directions
        )
        metrics = run.measure(references=references)
        cosine = metrics["reference"]["cosines"]["w"]
        assert pipe.G3_MIN_COSINE <= cosine < 1 - 1e-12
        items = run.manifests["coco-fresh"].items
        ones = np.array([i["boundary"] and i["count"] == 1 for i in items])
        committed = _projection(run, "coco-fresh", bent)[ones].mean()
        fresh = _projection(run, "coco-fresh", recomputed)[ones].mean()
        curve = metrics["sets"]["coco-fresh"]["q2"]["curve"]["1"]
        assert curve == pytest.approx(committed, rel=1e-12)
        assert curve != pytest.approx(fresh, rel=1e-9)

    def test_default_settings_are_preregistered(self) -> None:
        import inspect

        parameters = inspect.signature(pipe.measure_checkpoint).parameters
        settings = phase4_decision.preregistered_settings()
        assert parameters["replicates"].default == settings["bootstrap"]
        assert parameters["null_samples"].default == settings["null_samples"]

    def test_missing_reference_fails_g3(self, run: _Run) -> None:
        references = dict(run.references)
        del references["l14-openai"]
        with pytest.raises(phase4_registry.IntegrityError, match="G3"):
            run.measure(references=references)

    @pytest.mark.parametrize(
        "changes",
        [
            pytest.param({"checkpoint_pin": "l14-openai@rev"}, id="pin"),
            pytest.param({"preprocess": "pre-2"}, id="preprocess"),
        ],
    )
    def test_images_of_another_checkpoint_are_refused(
        self, run: _Run, changes: dict
    ) -> None:
        with pytest.raises(phase4_registry.IntegrityError, match="G2"):
            run.measure(**changes)

    def test_images_of_another_set_are_refused(self, run: _Run) -> None:
        images = dict(run.images)
        images["coco-fresh"] = run.images["coco-prominent"]
        with pytest.raises(phase4_registry.IntegrityError, match="coco-fresh"):
            run.measure(images=images)
