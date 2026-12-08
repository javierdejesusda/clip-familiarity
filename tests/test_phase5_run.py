import argparse
import collections
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
import dataclasses
import hashlib
import io
import json
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
import pytest

from clipfam import phase4_pipeline as pipe
from clipfam import phase4_registry as p4
from clipfam import phase5_devsplit as ds
from clipfam import phase5_parity
from clipfam import phase5_registry as reg
from clipfam import phase5_run as run
from clipfam.analysis import phase5_decision as dec

DIM = 8


def _vector(seed_text: str) -> npt.NDArray[np.float32]:
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:4])
    return np.random.default_rng(seed).normal(size=DIM).astype(np.float32)


class StubTowers:
    """A deterministic pipe.Encoder: images map to their mean color."""

    def __init__(self, shift: float = 0.0) -> None:
        self.shift = shift
        self.images_seen = 0
        self.texts_seen = 0

    def embed_texts(self, texts: Sequence[str]) -> npt.NDArray[Any]:
        self.texts_seen += len(texts)
        return np.stack([_vector(t) for t in texts]).reshape(len(texts), DIM)

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        rows = []
        for image in images:
            self.images_seen += 1
            red = float(np.asarray(image)[..., 0].mean()) / 255.0
            row = np.cos(np.arange(DIM) * (red + self.shift) * 3.0) + 0.1
            rows.append(row.astype(np.float32))
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), DIM)

    def logit_scale(self) -> float:
        return 100.0


class StubTokenizer:
    """Encodes one id per word; special tokens add a start and an end."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = [len(w) for w in text.split()]
        return [0, *words, 1] if add_special_tokens else words


def _png(red: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (red, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _loaded(
    towers: StubTowers | None = None,
    *,
    params: tuple[int, int, int] = (100, 50, 150),
    pin: str = "pin",
) -> run.LoadedEncoder:
    return run.LoadedEncoder(
        towers=towers or StubTowers(),
        token_counts=lambda texts: run.special_token_counts(
            StubTokenizer(), texts
        ),
        params=params,
        checkpoint_pin=pin,
        preprocess="prep",
    )


def test_special_token_counts_include_start_and_end_tokens() -> None:
    counts = run.special_token_counts(StubTokenizer(), ["two dogs", "a cat"])

    np.testing.assert_array_equal(counts, [4, 4])
    assert counts.dtype == np.int64


def test_initial_parity_size_gives_eligible_candidates_10000() -> None:
    siglip = reg.ENCODERS["siglip2-so400m-224"]

    assert run.initial_parity_size(siglip, 400_000_000) == 10_000


def test_initial_parity_size_gives_other_published_encoders_1000() -> None:
    assert run.initial_parity_size(reg.ENCODERS["b16-openai"], 1) == 1_000
    assert run.initial_parity_size(reg.ENCODERS["dfn5b-h14-378"], 1) == 1_000


def test_initial_parity_size_gives_oversized_candidate_1000() -> None:
    siglip = reg.ENCODERS["siglip2-so400m-224"]

    assert run.initial_parity_size(siglip, 500_000_000) == 1_000


def test_initial_parity_size_skips_tuned_and_unpublished() -> None:
    assert run.initial_parity_size(reg.ENCODERS["vismin-l14"], 1) is None
    counter = reg.ENCODERS["b32-laion2b-countercurate"]
    assert run.initial_parity_size(counter, 1) is None


def test_parity_templates_follow_the_recorded_set() -> None:
    recorded = run.parity_templates(reg.ENCODERS["PE-Core-L14-336"])
    fallback = run.parity_templates(reg.ENCODERS["siglip2-b16-webli"])

    assert recorded.rule is phase5_parity.TemplateRule.RECORDED
    assert len(recorded.templates) == 80
    assert recorded.templates[0].format("dog") == "a bad photo of a dog."
    assert fallback.rule is phase5_parity.TemplateRule.OPENAI


def test_drop_clause_keeps_everything_within_budget() -> None:
    decision = run.drop_clause(lambda dropped: 3.0)

    assert decision.dropped == frozenset()
    assert decision.excess_hours == 0.0
    assert not decision.charged_to_cap
    assert decision.steps == ((frozenset(), 3.0),)


def test_drop_clause_drops_pe_g_and_metaclip2_first() -> None:
    first = frozenset({"PE-Core-G14-448", "metaclip2-h14-worldwide"})

    decision = run.drop_clause(lambda dropped: 3.9 if dropped else 4.1)

    assert decision.dropped == first
    assert [hours for _, hours in decision.steps] == [4.1, 3.9]
    assert not decision.charged_to_cap


def test_drop_clause_drops_dfn5b_next() -> None:
    def hours(dropped: frozenset[str]) -> float:
        return 3.5 if "dfn5b-h14-378" in dropped else 4.5

    decision = run.drop_clause(hours)

    assert decision.dropped == frozenset(
        {"PE-Core-G14-448", "metaclip2-h14-worldwide", "dfn5b-h14-378"}
    )
    assert len(decision.steps) == 3


def test_drop_clause_runs_in_full_and_charges_the_excess() -> None:
    def hours(dropped: frozenset[str]) -> float:
        return 6.0 - len(dropped) * 0.5

    decision = run.drop_clause(hours)

    assert decision.dropped == frozenset()
    assert decision.charged_to_cap
    assert decision.excess_hours == pytest.approx(2.0)
    assert [h for _, h in decision.steps] == [6.0, 5.0, 4.5]


def test_drop_clause_boundary_at_four_hours_is_within_budget() -> None:
    assert run.drop_clause(lambda dropped: 4.0).dropped == frozenset()


def test_ensure_lock_writes_the_lock_with_the_imagenet_revision(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "notes" / "lock.json"

    run.ensure_lock(path, "rev1", package_versions={"x": "1"})

    lock = json.loads(path.read_text(encoding="utf-8"))
    assert lock["datasets"]["imagenet_1k"]["revision"] == "rev1"
    assert lock["parity"] == []


def test_ensure_lock_keeps_an_existing_lock(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "lock.json"
    run.ensure_lock(path, "rev1", package_versions={"x": "1"})
    reg.append_parity_result(path, {"encoder": "a"})

    run.ensure_lock(path, "rev1", package_versions={"x": "1"})

    assert json.loads(path.read_text(encoding="utf-8"))["parity"] == [
        {"encoder": "a"}
    ]


def test_ensure_lock_refuses_other_package_versions(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "lock.json"
    run.ensure_lock(path, "rev1", package_versions={"x": "1"})
    before = path.read_bytes()

    with pytest.raises(p4.IntegrityError, match="package versions"):
        run.ensure_lock(path, "rev1", package_versions={"x": "2"})

    assert path.read_bytes() == before


def test_ensure_lock_refuses_another_imagenet_revision(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "lock.json"
    run.ensure_lock(path, "rev1", package_versions={"x": "1"})

    with pytest.raises(p4.IntegrityError, match="rev2"):
        run.ensure_lock(path, "rev2")


T1_CATEGORIES = ("apple", "banana")
T3_CATEGORIES = ("car", "tree")
DEV_CATEGORIES = ("cat", "dog")
LONG_CAPTION = "two " + " ".join(["word"] * 80)


class StubImageNet:
    revision = "rev-in"

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def rows(self, size: int) -> tuple[phase5_parity.ValidationRow, ...]:
        self.sizes.append(size)
        return tuple(
            phase5_parity.ValidationRow(i, i % 3, b"") for i in range(size)
        )


class ParityStub:
    """Records each parity call and returns a fixed outcome."""

    def __init__(self, passed: bool = True, lock: pathlib.Path | None = None):
        self.passed = passed
        self.lock = lock
        self.calls: list[tuple[str, int, str]] = []

    def __call__(
        self,
        encoder: pipe.Encoder,
        name: str,
        rows: Iterable[phase5_parity.ValidationRow],
        *,
        published: float,
        templates: phase5_parity.TemplateChoice,
        revision: str,
    ) -> phase5_parity.ParityResult:
        if self.lock is not None:
            assert self.lock.is_file(), "parity ran before the lock file"
        n = len(list(rows))
        self.calls.append((name, n, str(templates.rule)))
        return phase5_parity.ParityResult(
            encoder=name,
            subset_size=n,
            measured_top1=published if self.passed else 0.0,
            published_top1=published,
            template_rule=templates.rule,
            passed=self.passed,
            n_correct=n if self.passed else 0,
            n_images=n,
            imagenet_revision=revision,
        )


def _manifest(
    set_name: str, categories: Sequence[str], coco: bool, base: int
) -> tuple[pipe.Manifest, dict[str, bytes]]:
    items = []
    store: dict[str, bytes] = {}
    for c, category in enumerate(categories):
        for n in range(2, 11):
            number = base + 100 * c + n
            image_id: Any = number if coco else f"{number:064x}"
            data = _png(20 * n + 7 * c)
            store[str(image_id)] = data
            items.append(
                {
                    "image_id": image_id,
                    "category": category,
                    "count": n,
                    "ranking": True,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
            )
    manifest = pipe.Manifest(
        set_name=set_name,
        status="available",
        quotas=dict.fromkeys(categories, 1),
        items=tuple(items),
        sha256=f"{set_name}-sha",
    )
    return manifest, store


def _dev() -> tuple[ds.DevSplit, dict[int, bytes]]:
    items = []
    images: dict[int, bytes] = {}
    image_id = 5000
    for c, category in enumerate(DEV_CATEGORIES):
        for n in range(10, 1, -1):
            for half in ds.HALVES:
                image_id += 1
                images[image_id] = _png(20 * n + 5 * c + len(half))
                items.append(ds.DevItem(category, n, image_id, half))
    return ds.DevSplit(dict.fromkeys(DEV_CATEGORIES, 2), tuple(items)), images


def _countbench() -> run.CountBenchData:
    words = ("two", "three", "four", "five", "six", "seven", "eight", "nine")
    texts = [f"{word} dogs on grass" for word in words]
    counts = list(range(2, 10))
    texts.append(LONG_CAPTION)
    counts.append(2)
    pngs = [_png(25 * n) for n in counts]
    return run.CountBenchData(
        texts=tuple(texts),
        counts=tuple(counts),
        identity=("cb-sha",),
        images=lambda: [p4.decode_rgb(data) for data in pngs],
    )


def _data() -> run.StepAData:
    t1, t1_store = _manifest("coco-fresh", T1_CATEGORIES, True, 1000)
    t3, t3_store = _manifest("pixmo-points", T3_CATEGORIES, False, 3000)
    dev, dev_images = _dev()
    stores = {"coco-fresh": t1_store, "pixmo-points": t3_store}
    return run.StepAData(
        countbench=_countbench(),
        t1=t1,
        t3=t3,
        read_phase4=lambda set_name, image_id: stores[set_name][image_id],
        dev=dev,
        read_coco=dev_images.__getitem__,
        imagenet=StubImageNet(),
    )


class Loads:
    """An encoder loader that records each load."""

    def __init__(self, shift_per_fix: float = 0.3) -> None:
        self.calls: list[tuple[str, int]] = []
        self.shift_per_fix = shift_per_fix
        self.towers: list[StubTowers] = []

    def __call__(
        self, encoder: reg.Phase5Encoder, loader_fixes: int
    ) -> run.LoadedEncoder:
        self.calls.append((encoder.name, loader_fixes))
        towers = StubTowers(shift=self.shift_per_fix * loader_fixes)
        self.towers.append(towers)
        pin = f"{encoder.name}:{loader_fixes}"
        return _loaded(towers, params=(400_000_000, 1, 400_000_001), pin=pin)


def _step_a(
    tmp_path: pathlib.Path,
    names: Sequence[str],
    *,
    data: run.StepAData | None = None,
    loads: Loads | None = None,
    parity: ParityStub | None = None,
    dropped: frozenset[str] = frozenset(),
    loader_fix: bool = False,
) -> tuple[str, ...]:
    lock = tmp_path / "lock.json"
    run.ensure_lock(lock, "rev-in", package_versions={"x": "1"})
    return run.run_step_a(
        names,
        data=data or _data(),
        load=loads or Loads(),
        step_dir=tmp_path / "results" / run.STEP_A_RUN,
        cache_dir=tmp_path / "cache",
        lock_path=lock,
        dropped=dropped,
        loader_fix=loader_fix,
        parity=parity or ParityStub(),
    )


def _result(tmp_path: pathlib.Path, name: str) -> dict[str, Any]:
    path = tmp_path / "results" / run.STEP_A_RUN / f"{name}.json"
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def test_step_a_writes_every_metric_of_an_encoder(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["siglip2-b16-webli"])

    result = _result(tmp_path, "siglip2-b16-webli")
    assert result["encoder"] == "siglip2-b16-webli"
    assert result["group"] == reg.G_FROZEN_GROUP
    assert result["dropped"] is False
    assert result["loader_fixes"] == 0
    assert result["params"] == {
        "vision": 400_000_000,
        "text": 1,
        "total": 400_000_001,
    }
    t2 = result["t2"]
    assert t2["items"] == 9
    assert len(t2["predictions"]) == 9
    assert set(t2["predictions"]) <= set(range(2, 11))
    assert 0 <= t2["correct"] <= 9
    assert t2["wilson_low"] <= t2["top1"] <= t2["wilson_high"]
    assert t2["context_length"] == 64
    for name in ("t1", "t3"):
        assert set(result[name]) >= {"items", "images", "s", "q4"}
        assert set(result[name]["s"]) == {"weighted", "unweighted"}
        assert set(result[name]["q4"]) == {"weighted", "unweighted"}
    assert result["t1"]["items"] == 18
    assert result["t3"]["items"] == 18
    assert result["d_probe"]["items"] == 36
    assert set(result["d_probe"]) >= {"weighted", "unweighted"}


def test_step_a_counts_captions_truncated_with_special_tokens(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["siglip2-b16-webli", "b16-openai"])

    siglip = _result(tmp_path, "siglip2-b16-webli")["t2"]
    assert siglip["truncated_items"] == 1
    assert siglip["truncated_captions"] == 9
    openai = _result(tmp_path, "b16-openai")["t2"]
    assert openai["context_length"] == 77
    assert openai["truncated_items"] == 1
    assert openai["truncated_captions"] == 9


def test_step_a_does_not_truncate_a_caption_that_fits(
    tmp_path: pathlib.Path,
) -> None:
    data = _data()
    fits = "two " + " ".join(["word"] * 61)
    countbench = dataclasses.replace(
        data.countbench, texts=(*data.countbench.texts[:-1], fits)
    )

    _step_a(
        tmp_path,
        ["siglip2-b16-webli"],
        data=dataclasses.replace(data, countbench=countbench),
    )

    t2 = _result(tmp_path, "siglip2-b16-webli")["t2"]
    assert t2["truncated_items"] == 0
    assert t2["truncated_captions"] == 0


def test_lock_file_is_written_before_any_parity_run(
    tmp_path: pathlib.Path,
) -> None:
    lock = tmp_path / "lock.json"
    parity = ParityStub(lock=lock)

    _step_a(tmp_path, ["b16-openai"], parity=parity)

    entries = json.loads(lock.read_text(encoding="utf-8"))["parity"]
    assert [e["encoder"] for e in entries] == ["b16-openai"]
    assert entries[0]["subset_size"] == 1_000
    assert entries[0]["loader_fixes"] == 0


def test_step_a_refuses_to_run_without_the_lock_file(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        run.run_step_a(
            ["b16-openai"],
            data=_data(),
            load=Loads(),
            step_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            lock_path=tmp_path / "missing.json",
            parity=ParityStub(),
        )


def test_step_a_selects_the_initial_parity_subset_size(
    tmp_path: pathlib.Path,
) -> None:
    parity = ParityStub()

    _step_a(
        tmp_path,
        ["siglip2-b16-webli", "b16-openai", "vismin-l14"],
        parity=parity,
    )

    assert parity.calls == [
        ("siglip2-b16-webli", 10_000, "openai-80"),
        ("b16-openai", 1_000, "openai-80"),
    ]
    siglip = _result(tmp_path, "siglip2-b16-webli")
    assert siglip["initial_parity_size"] == 10_000
    assert siglip["parity_10k"] == {"state": "passed", "fix_used": False}
    assert siglip["parity_1k"] == {"state": "not_run", "fix_used": False}
    openai = _result(tmp_path, "b16-openai")
    assert openai["parity_1k"] == {"state": "passed", "fix_used": False}
    tuned = _result(tmp_path, "vismin-l14")
    assert tuned["initial_parity_size"] is None
    assert tuned["parity_results"] == []


def test_step_a_records_a_failed_parity_check(tmp_path: pathlib.Path) -> None:
    _step_a(tmp_path, ["b16-openai"], parity=ParityStub(passed=False))

    result = _result(tmp_path, "b16-openai")
    assert result["parity_1k"] == {"state": "failed", "fix_used": False}
    assert result["parity_results"][0]["passed"] is False


def test_dropped_encoder_keeps_t2_and_parity_only(
    tmp_path: pathlib.Path,
) -> None:
    parity = ParityStub()

    _step_a(
        tmp_path,
        ["PE-Core-G14-448"],
        parity=parity,
        dropped=frozenset({"PE-Core-G14-448"}),
    )

    result = _result(tmp_path, "PE-Core-G14-448")
    assert result["dropped"] is True
    assert "protocol line 52" in result["drop_reason"]
    assert result["t2"]["items"] == 9
    assert result["t1"] is None
    assert result["t3"] is None
    assert result["d_probe"] is None
    assert parity.calls == [("PE-Core-G14-448", 1_000, "recorded")]


def test_step_a_skips_a_valid_result_on_resume(tmp_path: pathlib.Path) -> None:
    _step_a(tmp_path, ["b16-openai"])
    loads = Loads()

    measured = _step_a(tmp_path, ["b16-openai", "b32-openai"], loads=loads)

    assert measured == ("b32-openai",)
    assert loads.calls == [("b32-openai", 0)]


def test_step_a_refuses_a_result_measured_on_other_inputs(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["b16-openai"])
    data = _data()
    other = dataclasses.replace(data.t1, sha256="another")

    with pytest.raises(p4.IntegrityError, match="other inputs"):
        _step_a(
            tmp_path, ["b16-openai"], data=dataclasses.replace(data, t1=other)
        )


def test_primary_manifests_leave_out_only_the_unavailable_t3_images() -> None:
    fetch_dir = pathlib.Path("results/phase4-fetch")
    full_t1, full_t3 = (
        run.ranking_manifest(pipe.load_manifest(fetch_dir / name))
        for name in (
            "manifest-coco-fresh.json",
            "manifest-pixmo-points.json",
        )
    )
    pinned = set(run.T3_UNAVAILABLE_IMAGES)

    t1, t3 = run.primary_manifests(pathlib.Path("results"))

    assert len(pinned) == 17
    assert list(run.T3_UNAVAILABLE_IMAGES) == sorted(pinned)
    assert pinned <= set(run.item_images(full_t3))
    assert t1 == full_t1
    assert (len(full_t3.items), len(t3.items)) == (1_746, 1_728)
    assert t3.quotas == full_t3.quotas
    assert t3.sha256 == full_t3.sha256
    assert t3.items == tuple(
        i for i in full_t3.items if str(i["image_id"]) not in pinned
    )
    left_out = collections.Counter(
        i["category"] for i in full_t3.items if str(i["image_id"]) in pinned
    )
    assert left_out == {
        "building": 2,
        "chair": 1,
        "flower": 2,
        "person": 2,
        "plant": 4,
        "sign": 3,
        "window": 4,
    }


def test_primary_manifests_refuse_a_t3_without_every_pinned_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = (*run.T3_UNAVAILABLE_IMAGES, "0" * 64)
    monkeypatch.setattr(run, "T3_UNAVAILABLE_IMAGES", pinned)

    expected = f"lacks 1 of the {len(pinned)} "
    with pytest.raises(p4.IntegrityError, match=expected):
        run.primary_manifests(pathlib.Path("results"))


def test_without_images_keeps_the_quotas_and_hash() -> None:
    manifest, _ = _manifest("pixmo-points", T3_CATEGORIES, False, 3000)
    present = str(manifest.items[3]["image_id"])

    kept = run.without_images(manifest, [present, "f" * 64])

    assert kept.items == manifest.items[:3] + manifest.items[4:]
    assert kept.quotas == manifest.quotas
    assert kept.sha256 == manifest.sha256


def _unreadable(
    read: Callable[[str, str], bytes], image_id: str
) -> Callable[[str, str], bytes]:
    def read_or_fail(set_name: str, other: str) -> bytes:
        if other == image_id:
            raise FileNotFoundError(other)
        return read(set_name, other)

    return read_or_fail


def _without_first_t3_image(
    t3: pipe.Manifest, read: Callable[[str, str], bytes]
) -> dict[str, Any]:
    """Drops the first T3 image and makes its bytes unreadable."""
    first = str(t3.items[0]["image_id"])
    return {
        "t3": run.without_images(t3, [first]),
        "read_phase4": _unreadable(read, first),
    }


def test_step_a_scores_t3_without_the_images_left_out(
    tmp_path: pathlib.Path,
) -> None:
    data = _data()
    data = dataclasses.replace(
        data, **_without_first_t3_image(data.t3, data.read_phase4)
    )

    _step_a(tmp_path, ["siglip2-b16-webli"], data=data)

    result = _result(tmp_path, "siglip2-b16-webli")
    assert result["t3_excluded"] == list(run.T3_UNAVAILABLE_IMAGES)
    assert result["t3"]["items"] == 17
    assert result["t3"]["images"] == 17
    assert result["t3"]["s"]["weighted"] is not None


def test_step_a_refuses_a_result_measured_on_other_t3_items(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["b16-openai"])
    data = _data()
    data = dataclasses.replace(
        data, **_without_first_t3_image(data.t3, data.read_phase4)
    )

    with pytest.raises(p4.IntegrityError, match="other inputs"):
        _step_a(tmp_path, ["b16-openai"], data=data)


def test_step_a_still_refuses_a_missing_t3_image(
    tmp_path: pathlib.Path,
) -> None:
    data = _data()
    read = _unreadable(data.read_phase4, str(data.t3.items[0]["image_id"]))

    with pytest.raises(p4.IntegrityError, match="is missing"):
        _step_a(
            tmp_path,
            ["siglip2-b16-webli"],
            data=dataclasses.replace(data, read_phase4=read),
        )


def test_step_a_reuses_its_embedding_caches(tmp_path: pathlib.Path) -> None:
    _step_a(tmp_path, ["b16-openai"])
    (tmp_path / "results" / run.STEP_A_RUN / "b16-openai.json").unlink()
    loads = Loads()

    _step_a(tmp_path, ["b16-openai"], loads=loads)

    assert loads.towers[0].images_seen == 0
    assert _result(tmp_path, "b16-openai")["t2"]["items"] == 9


def test_step_a_refuses_a_cache_built_for_another_checkpoint(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["b16-openai"])
    (tmp_path / "results" / run.STEP_A_RUN / "b16-openai.json").unlink()

    class OtherPin(Loads):
        def __call__(
            self, encoder: reg.Phase5Encoder, loader_fixes: int
        ) -> run.LoadedEncoder:
            loaded = super().__call__(encoder, loader_fixes)
            return dataclasses.replace(loaded, checkpoint_pin="moved")

    with pytest.raises(p4.IntegrityError, match="another"):
        _step_a(tmp_path, ["b16-openai"], loads=OtherPin())


def test_loader_fix_reruns_the_encoder_and_its_owed_check(
    tmp_path: pathlib.Path,
) -> None:
    _step_a(tmp_path, ["b16-openai"], parity=ParityStub(passed=False))
    before = _result(tmp_path, "b16-openai")
    loads = Loads(shift_per_fix=0.37)
    parity = ParityStub()

    _step_a(
        tmp_path, ["b16-openai"], loads=loads, parity=parity, loader_fix=True
    )

    after = _result(tmp_path, "b16-openai")
    assert loads.calls == [("b16-openai", 1)]
    assert loads.towers[0].images_seen > 0
    assert after["loader_fixes"] == 1
    assert after["parity_1k"] == {"state": "passed", "fix_used": True}
    assert parity.calls == [("b16-openai", 1_000, "openai-80")]
    assert len(after["parity_results"]) == 2
    assert after["parity_results"][1]["rerun"] is True
    assert after["t2"]["predictions"] != before["t2"]["predictions"]


def test_loader_fix_needs_an_owed_check(tmp_path: pathlib.Path) -> None:
    _step_a(tmp_path, ["b16-openai"])

    with pytest.raises(ValueError, match="no parity check is owed"):
        _step_a(tmp_path, ["b16-openai"], loader_fix=True)


def test_loader_fix_needs_an_earlier_result(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="no earlier result"):
        _step_a(tmp_path, ["b16-openai"], loader_fix=True)


def _imagenet_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "imagenet"
    root.mkdir()
    subset = [3 * i + 1 for i in range(1_000)]
    for row in subset:
        (root / f"{row}.bin").write_bytes(f"img{row}".encode())
    labels = {
        "revision": "rev-in",
        "rows": {str(row): row % 1_000 for row in subset},
        "subset_1000": subset,
        "subset_10000": [],
    }
    (root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return root


def test_imagenet_subsets_read_rows_from_disk_once(
    tmp_path: pathlib.Path,
) -> None:
    root = _imagenet_dir(tmp_path)
    subsets = run.ImageNetSubsets(root)

    rows = subsets.rows(1_000)
    for path in root.glob("*.bin"):
        path.unlink()
    again = subsets.rows(1_000)

    assert subsets.revision == "rev-in"
    assert len(rows) == 1_000
    assert rows[0] == phase5_parity.ValidationRow(1, 1, b"img1")
    assert rows[1].row_index == 4
    assert again is rows


def test_imagenet_subsets_refuse_a_subset_of_the_wrong_size(
    tmp_path: pathlib.Path,
) -> None:
    subsets = run.ImageNetSubsets(_imagenet_dir(tmp_path))

    with pytest.raises(ValueError, match="10000"):
        subsets.rows(10_000)


def test_countbench_rows_come_from_the_pinned_shard(
    tmp_path: pathlib.Path,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "countbench.parquet"
    table = pa.table(
        {
            "image": [{"bytes": _png(40), "path": None}] * 2,
            "text": ["two dogs", "three cats"],
            "question": ["how many dogs?", "how many cats?"],
            "number": [2, 3],
        }
    )
    pq.write_table(table, path)

    data = run.countbench_rows([path])

    assert data.texts == ("two dogs", "three cats")
    assert data.counts == (2, 3)
    assert data.identity == (hashlib.sha256(path.read_bytes()).hexdigest(),)
    images = list(data.images())
    assert [image.size for image in images] == [(4, 4), (4, 4)]


def test_checkpoint_pin_names_the_loader_fixes() -> None:
    spec = reg.ENCODERS["b16-openai"].spec

    assert run.loader_pin(spec, 0) == run.phase4_run.checkpoint_pin(spec)
    assert run.loader_pin(spec, 2).endswith(":loader-fix-2")


class FakeClock:
    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_measure_throughput_times_images_and_texts() -> None:
    towers = StubTowers()
    sample = [_png(10), _png(20)]

    speed = run.measure_throughput(
        towers, sample, ["a", "b", "c"], seconds=10.0, clock=FakeClock()
    )

    assert speed.images > 0
    assert speed.texts > 0
    assert towers.images_seen == speed.images + 1
    assert speed.images_per_second == pytest.approx(
        speed.images / speed.image_seconds
    )
    assert speed.image_seconds >= 8.0
    assert speed.text_seconds >= 2.0
    assert speed.embedding_width == DIM


def test_encoder_work_counts_every_stage() -> None:
    data = _data()
    candidates = len(
        {
            text
            for text, count in zip(
                data.countbench.texts, data.countbench.counts, strict=True
            )
            for text in run.countbench.candidate_captions(text, count)
        }
    )
    readouts = 2 * 2 * 9 * 2

    siglip = run.encoder_work(
        reg.ENCODERS["siglip2-b16-webli"], data, 1, dropped=False
    )
    openai = run.encoder_work(
        reg.ENCODERS["b16-openai"], data, 1, dropped=False
    )
    tuned = run.encoder_work(reg.ENCODERS["vismin-l14"], data, 1, dropped=False)
    dropped = run.encoder_work(
        reg.ENCODERS["PE-Core-G14-448"], data, 1, dropped=True
    )

    set_images = 9 + 18 + 18 + 36
    assert siglip == run.Work(
        images=set_images + 10_000,
        texts=candidates + readouts + 80_000,
        loads=1,
        probe_fits=1,
    )
    assert openai == run.Work(
        images=set_images + 1_000 + 10_000,
        texts=candidates + readouts + 2 * 80_000,
        loads=2,
        probe_fits=1,
    )
    assert tuned == run.Work(
        images=set_images, texts=candidates + readouts, loads=1, probe_fits=1
    )
    assert dropped == run.Work(
        images=9 + 1_000 + 10_000, texts=candidates + 2 * 80_000, loads=2
    )


def _speeds(images_per_second: float) -> dict[str, run.Throughput]:
    return {
        name: run.Throughput(
            images=10,
            image_seconds=10 / images_per_second,
            texts=1_000,
            text_seconds=1.0,
            load_seconds=10.0,
            params=(1, 1, 2),
        )
        for name in reg.ENCODERS
    }


def test_projection_fits_the_budget_without_drops() -> None:
    projection = run.build_projection(_speeds(1_000.0), _data())

    assert projection["drop"]["dropped"] == []
    assert projection["drop"]["charged_to_cap"] is False
    assert projection["budget_hours"] == 4.0
    assert set(projection["encoders"]) == set(reg.ENCODERS)
    entry = projection["encoders"]["b16-openai"]
    assert entry["hours_full"] > 0
    assert "method" in projection


def test_projection_runs_in_full_and_charges_the_excess() -> None:
    projection = run.build_projection(_speeds(0.5), _data())

    drop = projection["drop"]
    assert drop["dropped"] == []
    assert drop["charged_to_cap"] is True
    full = drop["steps"][0]["hours"]
    assert drop["excess_hours"] == pytest.approx(full - 4.0)
    assert len(drop["steps"]) == 3
    assert projection["hours"] == pytest.approx(full)


def test_projection_adds_the_probe_fit_when_the_d_stage_runs() -> None:
    data = _data()
    untimed = run.build_projection(_speeds(1_000.0), data)
    speeds = {
        name: dataclasses.replace(speed, fit_seconds=360.0)
        for name, speed in _speeds(1_000.0).items()
    }

    timed = run.build_projection(speeds, data)

    for name in reg.ENCODERS:
        entry, before = timed["encoders"][name], untimed["encoders"][name]
        assert entry["hours_full"] == pytest.approx(before["hours_full"] + 0.1)
        assert entry["hours_dropped"] == pytest.approx(before["hours_dropped"])
        assert entry["stages"]["D"]["probe_fits"] == 1
        assert entry["stages"]["T2"]["probe_fits"] == 0
        assert entry["throughput"]["fit_seconds"] == 360.0
    assert timed["hours"] == pytest.approx(untimed["hours"] + 2.6)


def test_probe_fit_seconds_times_one_probe_on_d_shaped_data() -> None:
    dev, _ = _dev()
    clock = FakeClock(step=2.5)
    seen: list[dict[str, Any]] = []

    def probe(
        image_x: npt.ArrayLike, count: npt.ArrayLike, image_ids: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        x = np.asarray(image_x)
        seen.append(
            {
                "x": x,
                "count": list(np.asarray(count).tolist()),
                "ids": list(np.asarray(image_ids).tolist()),
            }
        )
        return np.zeros(len(x))

    seconds = run.probe_fit_seconds(dev, 12, probe=probe, clock=clock)

    assert seconds == 2.5
    assert len(seen) == 1
    x = seen[0]["x"]
    assert x.shape == (36, 12)
    assert x.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1.0, rtol=1e-6)
    assert seen[0]["count"] == [item.count for item in dev.items]
    assert seen[0]["ids"] == [item.image_id for item in dev.items]
    again = run.probe_fit_seconds(dev, 12, probe=probe, clock=FakeClock())
    np.testing.assert_array_equal(seen[1]["x"], x)
    assert again == 1.0


class ProbeStub:
    """A probe fit that advances the smoke clock by the embedding width."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.widths: list[int] = []

    def __call__(
        self, image_x: npt.ArrayLike, count: npt.ArrayLike, ids: npt.ArrayLike
    ) -> npt.NDArray[np.float64]:
        width = np.shape(image_x)[1]
        self.widths.append(width)
        self.clock.now += width
        return np.zeros(np.shape(image_x)[0])


class WideTowers(StubTowers):
    """StubTowers whose image embeddings are 4 columns wider."""

    def embed_images(self, images: Iterable[Image.Image]) -> npt.NDArray[Any]:
        rows = super().embed_images(images)
        return np.concatenate([rows, np.ones((len(rows), 4))], axis=1)


class WidthLoads(Loads):
    """Loads WideTowers for the named encoders."""

    def __init__(self, wide: frozenset[str]) -> None:
        super().__init__()
        self.wide = wide

    def __call__(
        self, encoder: reg.Phase5Encoder, loader_fixes: int
    ) -> run.LoadedEncoder:
        loaded = super().__call__(encoder, loader_fixes)
        if encoder.name not in self.wide:
            return loaded
        return dataclasses.replace(loaded, towers=WideTowers())


def _smoke(
    tmp_path: pathlib.Path,
    names: Sequence[str],
    loads: Loads | None = None,
    clock: FakeClock | None = None,
) -> dict[str, Any] | None:
    clock = clock or FakeClock()
    return run.run_smoke(
        names,
        data=_data(),
        load=loads or Loads(),
        step_dir=tmp_path / run.STEP_A_RUN,
        clock=clock,
        probe=ProbeStub(clock),
    )


def test_smoke_times_the_probe_fit_once_per_embedding_width(
    tmp_path: pathlib.Path,
) -> None:
    names = list(reg.ENCODERS)
    wide = frozenset({names[1], names[5]})
    clock = FakeClock()
    probe = ProbeStub(clock)

    for batch in (names[:3], names):
        run.run_smoke(
            batch,
            data=_data(),
            load=WidthLoads(wide),
            step_dir=tmp_path / run.STEP_A_RUN,
            clock=clock,
            probe=probe,
        )

    assert probe.widths == [DIM, DIM + 4]
    step_dir = tmp_path / run.STEP_A_RUN
    smoke = json.loads((step_dir / "smoke.json").read_text(encoding="utf-8"))
    projection = json.loads(
        (step_dir / run.PROJECTION).read_text(encoding="utf-8")
    )
    for name in names:
        width = DIM + 4 if name in wide else DIM
        entry = smoke["encoders"][name]
        assert entry["embedding_width"] == width
        assert entry["fit_seconds"] == width + 1.0
        throughput = projection["encoders"][name]["throughput"]
        assert throughput["fit_seconds"] == width + 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [("seconds", 60.0), ("sample_images", [1, 2, 3])],
)
def test_smoke_refuses_to_resume_a_smoke_test_of_other_inputs(
    tmp_path: pathlib.Path, field: str, value: Any
) -> None:
    names = list(reg.ENCODERS)
    _smoke(tmp_path, names[:3])
    path = tmp_path / run.STEP_A_RUN / "smoke.json"
    smoke = json.loads(path.read_text(encoding="utf-8"))
    smoke[field] = value
    path.write_text(json.dumps(smoke), encoding="utf-8")
    loads = Loads()

    with pytest.raises(p4.IntegrityError, match=field):
        _smoke(tmp_path, names, loads)

    assert loads.calls == []


def test_smoke_writes_the_projection_once_every_encoder_is_timed(
    tmp_path: pathlib.Path,
) -> None:
    names = list(reg.ENCODERS)

    first = _smoke(tmp_path, names[:3])
    loads = Loads()
    projection = _smoke(tmp_path, names, loads)

    assert first is None
    assert [name for name, _ in loads.calls] == names[3:]
    step_dir = tmp_path / run.STEP_A_RUN
    smoke = json.loads((step_dir / "smoke.json").read_text(encoding="utf-8"))
    assert set(smoke["encoders"]) == set(names)
    assert smoke["encoders"]["b16-openai"]["load_seconds"] == 1.0
    assert smoke["encoders"]["b16-openai"]["params"] == [
        400_000_000,
        1,
        400_000_001,
    ]
    written = json.loads(
        (step_dir / run.PROJECTION).read_text(encoding="utf-8")
    )
    assert projection == written
    assert written["smoke_seconds"] == run.SMOKE_SECONDS


PASSED = {"state": "passed", "fix_used": False}
NOT_RUN = {"state": "not_run", "fix_used": False}


def _write_records(
    step_dir: pathlib.Path, t2: dict[str, int] | None = None
) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    t2 = t2 or {}
    for index, (name, encoder) in enumerate(reg.ENCODERS.items()):
        size = run.initial_parity_size(encoder, 400_000_000)
        candidate = name in reg.BASE_CANDIDATES
        record = {
            "encoder": name,
            "loader_fixes": 0,
            "t2": {"correct": t2.get(name, 100 + index)},
            "params": {"vision": 400_000_000, "total": 500_000_000 + index},
            "parity_1k": PASSED if size == 1_000 else NOT_RUN,
            "parity_10k": PASSED if size == 10_000 else NOT_RUN,
            "parity_results": [],
            "d_probe": {"weighted": 0.1 + 0.01 * index if candidate else 0.0},
        }
        (step_dir / f"{name}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )


def _record_file(step_dir: pathlib.Path, name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (step_dir / f"{name}.json").read_text(encoding="utf-8")
    )
    return loaded


class CheckStub:
    def __init__(self, outcomes: dict[str, bool] | None = None) -> None:
        self.outcomes = outcomes or {}
        self.calls: list[str] = []

    def __call__(self, record: dec.EncoderRecord) -> dec.EncoderRecord:
        self.calls.append(record.name)
        passed = self.outcomes.get(record.name, True)
        state = dec.ParityState.PASSED if passed else dec.ParityState.FAILED
        return dataclasses.replace(
            record, parity_10k=dec.ParityCheck(state, False)
        )


def test_decide_runs_owed_checks_then_writes_the_decision(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir, {"dfn5b-h14-378": 400, "b16-openai": 390})
    check = CheckStub()

    outcome = run.decide(step_dir, check)

    assert outcome.owed is None
    assert check.calls == ["dfn5b-h14-378", "b16-openai"]
    decision = json.loads((step_dir / run.DECISION).read_text(encoding="utf-8"))
    assert decision == outcome.decision
    assert decision["kill_rule"]["fired"] is True
    assert decision["c_star"]["name"] == "dfn5b-h14-378"
    assert decision["base"]["choice"] == "PE-Core-L14-336"
    assert [e["encoder"] for e in decision["audit"]] == check.calls
    assert decision["parity_labels"]["failed"] == []
    assert len(decision["g_checked"]) == 24
    assert _record_file(step_dir, "b16-openai")["parity_10k"] == PASSED
    assert not (step_dir / run.DECIDE_STATE).exists()


def test_decide_stops_at_a_first_failure_and_writes_the_state(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir, {"dfn5b-h14-378": 400})
    check = CheckStub({"dfn5b-h14-378": False})

    outcome = run.decide(step_dir, check)

    assert outcome.owed == ("dfn5b-h14-378", 10_000)
    assert outcome.decision is None
    assert outcome.message is not None
    assert "one loader fix is owed for dfn5b-h14-378" in outcome.message
    assert "--loader-fix" in outcome.message
    assert check.calls == ["dfn5b-h14-378"]
    assert _record_file(step_dir, "dfn5b-h14-378")["parity_10k"] == {
        "state": "failed",
        "fix_used": False,
    }
    state = json.loads(
        (step_dir / run.DECIDE_STATE).read_text(encoding="utf-8")
    )
    assert state["status"] == "loader_fix_owed"
    assert state["encoder"] == "dfn5b-h14-378"
    assert state["subset_size"] == 10_000
    assert [e["encoder"] for e in state["history"]] == ["dfn5b-h14-378"]
    assert not (step_dir / run.DECISION).exists()


def test_decide_stops_before_any_check_when_an_initial_rerun_is_owed(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir)
    path = step_dir / "b32-openai.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["parity_1k"] = {"state": "failed", "fix_used": False}
    path.write_text(json.dumps(record), encoding="utf-8")
    check = CheckStub()

    outcome = run.decide(step_dir, check)

    assert outcome.owed == ("b32-openai", 1_000)
    assert check.calls == []


def test_decide_resumes_after_the_loader_fix_rescored_t2(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir, {"dfn5b-h14-378": 400})
    run.decide(step_dir, CheckStub({"dfn5b-h14-378": False}))
    path = step_dir / "dfn5b-h14-378.json"
    fixed = json.loads(path.read_text(encoding="utf-8"))
    fixed["loader_fixes"] = 1
    fixed["t2"]["correct"] = 380
    fixed["parity_10k"] = {"state": "passed", "fix_used": True}
    path.write_text(json.dumps(fixed), encoding="utf-8")
    check = CheckStub()

    outcome = run.decide(step_dir, check)

    assert outcome.owed is None
    assert outcome.decision is not None
    assert outcome.decision["c_star"]["name"] == "dfn5b-h14-378"
    assert outcome.decision["c_star"]["t2_correct"] == 380
    assert outcome.decision["kill_rule"]["fired"] is False
    assert [e["encoder"] for e in outcome.decision["earlier_runs"]] == [
        "dfn5b-h14-378"
    ]
    assert not (step_dir / run.DECIDE_STATE).exists()


def test_decide_records_a_final_failure_as_parity_failed(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir, {"dfn5b-h14-378": 400})
    path = step_dir / "dfn5b-h14-378.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["parity_10k"] = {"state": "failed", "fix_used": True}
    path.write_text(json.dumps(record), encoding="utf-8")

    outcome = run.decide(step_dir, CheckStub())

    assert outcome.decision is not None
    labels = outcome.decision["parity_labels"]
    assert labels["failed"] == [{"name": "dfn5b-h14-378", "t2_correct": 400}]
    assert outcome.decision["kill_rule"]["firing"][0]["name"] == (
        "dfn5b-h14-378"
    )


def test_decide_needs_every_encoder_record(tmp_path: pathlib.Path) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir)
    (step_dir / "vismin-l14.json").unlink()

    with pytest.raises(ValueError, match="vismin-l14"):
        run.decide(step_dir, CheckStub())


def test_check_runner_runs_the_10000_image_check_and_records_it(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir)
    lock = tmp_path / "lock.json"
    run.ensure_lock(lock, "rev-in", package_versions={"x": "1"})
    imagenet = StubImageNet()
    loads = Loads()
    parity = ParityStub(passed=False, lock=lock)
    runner = run.check_runner(
        loads, imagenet, step_dir=step_dir, lock_path=lock, parity=parity
    )
    before = run.encoder_record_of(_record_file(step_dir, "b16-openai"))

    after = runner(before)

    assert after == dataclasses.replace(
        before,
        parity_10k=dec.ParityCheck(dec.ParityState.FAILED, False),
    )
    assert loads.calls == [("b16-openai", 0)]
    assert imagenet.sizes == [10_000]
    stored = _record_file(step_dir, "b16-openai")
    assert stored["parity_10k"] == {"state": "failed", "fix_used": False}
    assert stored["parity_results"][-1]["subset_size"] == 10_000
    assert stored["parity_results"][-1]["near_threshold"] is True
    entries = json.loads(lock.read_text(encoding="utf-8"))["parity"]
    assert entries[-1]["encoder"] == "b16-openai"


def _mark_loader_fixed(step_dir: pathlib.Path, name: str) -> None:
    stored = _record_file(step_dir, name)
    stored["loader_fixes"] = 1
    stored["parity_1k"] = {"state": "passed", "fix_used": True}
    (step_dir / f"{name}.json").write_text(json.dumps(stored), encoding="utf-8")


def test_check_runner_counts_an_earlier_loader_fix_as_the_one_fix(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir)
    _mark_loader_fixed(step_dir, "b16-openai")
    lock = tmp_path / "lock.json"
    run.ensure_lock(lock, "rev-in", package_versions={"x": "1"})
    loads = Loads()
    runner = run.check_runner(
        loads,
        StubImageNet(),
        step_dir=step_dir,
        lock_path=lock,
        parity=ParityStub(passed=False, lock=lock),
    )
    before = run.encoder_record_of(_record_file(step_dir, "b16-openai"))

    after = runner(before)

    assert after.parity_10k == dec.ParityCheck(dec.ParityState.FAILED, True)
    assert after.parity_10k.final_failure
    assert loads.calls == [("b16-openai", 1)]
    assert _record_file(step_dir, "b16-openai")["parity_10k"] == {
        "state": "failed",
        "fix_used": True,
    }


def test_decide_owes_no_second_loader_fix_after_a_fixed_encoder_fails(
    tmp_path: pathlib.Path,
) -> None:
    step_dir = tmp_path / run.STEP_A_RUN
    _write_records(step_dir, {"dfn5b-h14-378": 400})
    _mark_loader_fixed(step_dir, "dfn5b-h14-378")
    lock = tmp_path / "lock.json"
    run.ensure_lock(lock, "rev-in", package_versions={"x": "1"})
    failing = ParityStub(passed=False, lock=lock)
    passing = ParityStub(passed=True, lock=lock)

    def parity(
        encoder: pipe.Encoder,
        name: str,
        rows: Iterable[phase5_parity.ValidationRow],
        **kwargs: Any,
    ) -> phase5_parity.ParityResult:
        stub = failing if name == "dfn5b-h14-378" else passing
        return stub(encoder, name, rows, **kwargs)

    runner = run.check_runner(
        Loads(),
        StubImageNet(),
        step_dir=step_dir,
        lock_path=lock,
        parity=parity,
    )

    outcome = run.decide(step_dir, runner)

    assert outcome.owed is None
    assert outcome.decision is not None
    assert outcome.decision["parity_labels"]["failed"] == [
        {"name": "dfn5b-h14-378", "t2_correct": 400}
    ]
    assert "dfn5b-h14-378" not in outcome.decision["g_checked"]
    assert [call[:2] for call in failing.calls] == [("dfn5b-h14-378", 10_000)]


def test_owed_reruns_refuses_a_second_loader_fix() -> None:
    result = {
        "encoder": "b16-openai",
        "loader_fixes": 1,
        "parity_1k": {"state": "passed", "fix_used": False},
        "parity_10k": {"state": "failed", "fix_used": False},
    }

    with pytest.raises(ValueError, match="one loader fix"):
        run.owed_reruns(result)


def test_cached_kept_refuses_a_cache_without_its_arrays(
    tmp_path: pathlib.Path,
) -> None:
    data = _data()
    path = tmp_path / "dref.npz"
    np.savez(path, values=np.empty(0))

    with pytest.raises(p4.IntegrityError, match="no array"):
        run.cached_kept(
            lambda images, categories: [], data.dev.items, data.read_coco, path
        )


def _fitting() -> tuple[tuple[ds.CellItem, ...], dict[int, bytes]]:
    cells = []
    images = {}
    for n in range(2, 11):
        for c, category in enumerate(DEV_CATEGORIES):
            image_id = 9000 + 10 * n + c
            images[image_id] = _png(20 * n + 3 * c)
            cells.append(ds.CellItem(category, n, image_id))
    cells.append(ds.CellItem("dog", 4, 9020))
    return tuple(cells), images


def _s2_inputs() -> run.S2Inputs:
    data = _data()
    fitting, fit_images = _fitting()
    dev_images = {i: data.read_coco(i) for i in data.dev.images}
    images = {**dev_images, **fit_images}
    return run.S2Inputs(
        dev=data.dev,
        fitting=fitting,
        t1=data.t1,
        t3=data.t3,
        read_phase4=data.read_phase4,
        read_coco=images.__getitem__,
    )


class ExtractStub:
    """Stands in for phase5_tokens.extract; the count is in the red."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        handle: Any,
        images: Iterable[Image.Image],
        *,
        path: pathlib.Path,
        set_name: str,
        image_ids: Any,
        image_sha256: Sequence[str],
        checkpoint_pin: str,
        preprocess: str,
        batch_size: int,
    ) -> Any:
        red = np.array([np.asarray(i)[..., 0].mean() for i in images])
        n = len(red)
        self.calls.append(
            {
                "set": set_name,
                "path": path,
                "ids": list(np.asarray(image_ids).tolist()),
                "sha": list(image_sha256),
                "pin": checkpoint_pin,
                "batch": batch_size,
            }
        )
        final = np.stack([red, np.ones(n)], axis=1).astype(np.float32)
        return run.phase5_tokens.TokenCache(
            path=path,
            key="k",
            blocks=(1, 2, 3),
            grid=(2, 2),
            tokens=np.zeros((n, 3, 1, 4), dtype=np.float16),
            block_means=np.zeros((n, 3, 4), dtype=np.float32),
            final=final,
            image_ids=np.asarray(image_ids),
        )


class HeadsStub:
    """Fits nothing; H_nl reads the count exactly, the ridges with noise."""

    def __init__(self) -> None:
        self.fit_calls: list[tuple[int, int, list[str]]] = []
        self.score_sets: list[int] = []

    def fit(
        self,
        fit: Any,
        dev_a: Any,
        text: Any,
        quotas_a: Any,
        *,
        device: Any,
    ) -> Any:
        self.fit_calls.append((len(fit.rows), len(dev_a.rows), sorted(text)))
        ridge = run.phase5_s2.RidgeFit(
            "lin", 1.0, (0.5,), 0.5, np.zeros(2), 0.0
        )
        return run.phase5_s2.FittedHeads(
            lin=ridge,
            mid=dataclasses.replace(ridge, kind="mid"),
            nl=run.phase5_s2.HnlFit(
                head=None,
                learning_rate=1e-3,
                epoch=3,
                curve={1e-3: (0.4, 0.6, 0.7)},
                d_a=0.7,
            ),
        )

    def score(
        self, heads: Any, cell_set: Any, text: Any, *, device: Any
    ) -> dict[str, npt.NDArray[np.float64]]:
        self.score_sets.append(len(cell_set.rows))
        target = np.log2(cell_set.cells.count.astype(np.float64))
        wobble = np.sin(np.arange(len(target)) * 1.7)
        return {
            "H_lin": target + 2.0 * wobble,
            "H_mid": target + 3.0 * wobble,
            "H_nl": target,
        }


def _detect(
    images: Sequence[Image.Image], categories: Sequence[str]
) -> list[npt.NDArray[np.float64]]:
    kept = []
    for image in images:
        n = int(np.asarray(image)[..., 0].mean() // 20)
        kept.append(np.array([0.9] * n + [0.3] * 3, dtype=np.float64))
    return kept


def _decision(
    step_dir: pathlib.Path,
    base: str | None,
    *,
    loader_fixes: int = 0,
    step_a_inputs: str = "step-a-inputs",
) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / run.DECISION).write_text(
        json.dumps({"base": {"choice": base}}), encoding="utf-8"
    )
    if base is not None:
        record = {
            "encoder": base,
            "loader_fixes": loader_fixes,
            "inputs_sha256": step_a_inputs,
        }
        (step_dir / f"{base}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )


def _s2(
    tmp_path: pathlib.Path,
    *,
    extract: ExtractStub | None = None,
    heads: HeadsStub | None = None,
    loads: Loads | None = None,
    inputs: run.S2Inputs | None = None,
    replicates: int = 200,
) -> dict[str, Any]:
    heads = heads or HeadsStub()
    return run.run_s2(
        step_dir=tmp_path / run.STEP_A_RUN,
        s2_dir=tmp_path / run.S2_RUN,
        cache_dir=tmp_path / "cache",
        inputs=inputs or _s2_inputs(),
        load=loads or Loads(),
        device="cpu",
        batch_size=16,
        extract=extract or ExtractStub(),
        fit=heads.fit,
        score=heads.score,
        detect=_detect,
        replicates=replicates,
    )


def test_s2_extracts_tokens_of_every_set_on_the_base(
    tmp_path: pathlib.Path,
) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    extract = ExtractStub()
    loads = Loads()

    _s2(tmp_path, extract=extract, loads=loads)

    assert loads.calls == [("siglip2-b16-webli", 0)]
    by_set = {call["set"]: call for call in extract.calls}
    assert list(by_set) == ["fit", "D", "T1", "T3"]
    root = tmp_path / "cache" / "tokens" / "siglip2-b16-webli"
    assert by_set["fit"]["path"] == root / "fit"
    assert by_set["T3"]["path"] == root / "T3"
    _, fit_images = _fitting()
    assert by_set["fit"]["ids"] == sorted(fit_images)
    assert (
        by_set["fit"]["sha"][0]
        == hashlib.sha256(fit_images[min(fit_images)]).hexdigest()
    )
    assert len(by_set["D"]["ids"]) == 36
    assert len(by_set["T1"]["ids"]) == 18
    assert by_set["T1"]["pin"] == "siglip2-b16-webli:0"
    assert by_set["D"]["batch"] == 16


def test_s2_fits_on_the_fitting_set_and_reads_the_gate_on_d_b(
    tmp_path: pathlib.Path,
) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    heads = HeadsStub()

    record = _s2(tmp_path, heads=heads)

    assert heads.fit_calls == [
        (19, 18, sorted((*T1_CATEGORIES, *DEV_CATEGORIES)))
    ]
    assert heads.score_sets == [18, 18, 18]
    assert record["base"] == "siglip2-b16-webli"
    assert record["sets"]["t3_excluded"] == list(run.T3_UNAVAILABLE_IMAGES)
    assert record["gate"]["passed"] is True
    assert record["gate"]["point"] == pytest.approx(record["contrast"]["point"])
    assert record["contrast"]["replicates"] == 200
    assert set(record["descriptive"]) == {"T1", "T3"}
    assert record["descriptive"]["T1"]["H_nl"]["weighted"] == pytest.approx(1.0)
    assert record["d_ref"]["d_b"]["weighted"] is not None
    written = json.loads(
        (tmp_path / run.S2_RUN / "siglip2-b16-webli.json").read_text(
            encoding="utf-8"
        )
    )
    assert written == record


def test_s2_caches_the_d_ref_detections(tmp_path: pathlib.Path) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    _s2(tmp_path)
    (tmp_path / run.S2_RUN / "siglip2-b16-webli.json").unlink()
    calls = []

    def counting(
        images: Sequence[Image.Image], categories: Sequence[str]
    ) -> list[npt.NDArray[np.float64]]:
        calls.append(len(images))
        return _detect(images, categories)

    run.run_s2(
        step_dir=tmp_path / run.STEP_A_RUN,
        s2_dir=tmp_path / run.S2_RUN,
        cache_dir=tmp_path / "cache",
        inputs=_s2_inputs(),
        load=Loads(),
        device="cpu",
        batch_size=16,
        extract=ExtractStub(),
        fit=HeadsStub().fit,
        score=HeadsStub().score,
        detect=counting,
        replicates=200,
    )

    assert calls == []


def test_s2_needs_a_chosen_base(tmp_path: pathlib.Path) -> None:
    _decision(tmp_path / run.STEP_A_RUN, None)

    with pytest.raises(ValueError, match="no base"):
        _s2(tmp_path)


def test_s2_keeps_an_existing_result(tmp_path: pathlib.Path) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    first = _s2(tmp_path)
    loads = Loads()

    again = _s2(tmp_path, loads=loads)

    assert again == first
    assert loads.calls == []
    assert len(first["inputs_sha256"]) == 64


def _other_fitting(tmp_path: pathlib.Path) -> dict[str, Any]:
    inputs = _s2_inputs()
    return {"inputs": dataclasses.replace(inputs, fitting=inputs.fitting[:-1])}


def _other_halves(tmp_path: pathlib.Path) -> dict[str, Any]:
    inputs = _s2_inputs()
    first, *rest = inputs.dev.items
    flipped = dataclasses.replace(
        first, half="D_b" if first.half == "D_a" else "D_a"
    )
    dev = dataclasses.replace(inputs.dev, items=(flipped, *rest))
    return {"inputs": dataclasses.replace(inputs, dev=dev)}


def _other_t3(tmp_path: pathlib.Path) -> dict[str, Any]:
    inputs = _s2_inputs()
    t3 = dataclasses.replace(inputs.t3, sha256="other-t3")
    return {"inputs": dataclasses.replace(inputs, t3=t3)}


def _other_t3_items(tmp_path: pathlib.Path) -> dict[str, Any]:
    inputs = _s2_inputs()
    changes = _without_first_t3_image(inputs.t3, inputs.read_phase4)
    return {"inputs": dataclasses.replace(inputs, **changes)}


def _other_replicates(tmp_path: pathlib.Path) -> dict[str, Any]:
    return {"replicates": 300}


def _other_step_a_inputs(tmp_path: pathlib.Path) -> dict[str, Any]:
    _decision(
        tmp_path / run.STEP_A_RUN,
        "siglip2-b16-webli",
        step_a_inputs="other-step-a-inputs",
    )
    return {}


def _other_loader_fixes(tmp_path: pathlib.Path) -> dict[str, Any]:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli", loader_fixes=1)
    return {}


@pytest.mark.parametrize(
    "change",
    [
        _other_fitting,
        _other_halves,
        _other_t3,
        _other_t3_items,
        _other_replicates,
        _other_step_a_inputs,
        _other_loader_fixes,
    ],
)
def test_s2_refuses_a_result_measured_on_other_inputs(
    tmp_path: pathlib.Path,
    change: Callable[[pathlib.Path], dict[str, Any]],
) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    _s2(tmp_path)
    out = tmp_path / run.S2_RUN / "siglip2-b16-webli.json"
    before = out.read_bytes()
    loads = Loads()

    with pytest.raises(p4.IntegrityError, match="measured on other inputs"):
        _s2(tmp_path, loads=loads, **change(tmp_path))

    assert loads.calls == []
    assert out.read_bytes() == before


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clipfam phase5")
    run.configure_parser(parser)
    return parser


def test_parser_defaults() -> None:
    args = _parser().parse_args(["--stage", "smoke"])

    assert args.stage == "smoke"
    assert args.model == "all"
    assert args.device == "cuda"
    assert args.batch_size == 64
    assert args.loader_fix is False
    assert args.results_dir == pathlib.Path("results")
    assert args.data_dir == pathlib.Path("data/phase5")
    assert args.phase4_data_dir == pathlib.Path("data/phase4")
    assert args.cache_dir == pathlib.Path("cache/phase5")
    assert args.lock_file == reg.DEFAULT_LOCK_PATH


def test_parser_reads_every_option() -> None:
    args = _parser().parse_args(
        [
            "--stage",
            "step-a",
            "--model",
            "b16-openai",
            "--device",
            "cpu",
            "--batch-size",
            "8",
            "--loader-fix",
            "--results-dir",
            "r",
            "--data-dir",
            "d5",
            "--phase4-data-dir",
            "d4",
            "--cache-dir",
            "c",
            "--lock-file",
            "l.json",
        ]
    )

    assert (args.stage, args.model, args.device) == (
        "step-a",
        "b16-openai",
        "cpu",
    )
    assert args.batch_size == 8
    assert args.loader_fix is True
    assert args.results_dir == pathlib.Path("r")
    assert args.data_dir == pathlib.Path("d5")
    assert args.phase4_data_dir == pathlib.Path("d4")
    assert args.cache_dir == pathlib.Path("c")
    assert args.lock_file == pathlib.Path("l.json")


@pytest.mark.parametrize(
    "argv",
    [
        ["--stage", "train"],
        ["--stage", "smoke", "--model", "nope"],
        ["--stage", "smoke", "--batch-size", "0"],
        [],
    ],
)
def test_parser_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["--stage", "decide", "--model", "b16-openai", "--loader-fix"],
        ["--stage", "step-a", "--loader-fix"],
    ],
)
def test_run_limits_the_loader_fix_to_one_step_a_encoder(
    argv: list[str],
) -> None:
    with pytest.raises(ValueError, match="--loader-fix"):
        run.run(_parser().parse_args(argv))


def test_run_decide_writes_the_lock_and_exits_for_an_owed_fix(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    step_dir = tmp_path / "results" / run.STEP_A_RUN
    _write_records(step_dir)
    path = step_dir / "b32-openai.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["parity_1k"] = {"state": "failed", "fix_used": False}
    path.write_text(json.dumps(record), encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _imagenet_dir(data_dir)
    lock = tmp_path / "lock.json"
    args = _parser().parse_args(
        [
            "--stage",
            "decide",
            "--results-dir",
            str(tmp_path / "results"),
            "--data-dir",
            str(data_dir),
            "--lock-file",
            str(lock),
        ]
    )

    code = run.run(args, load=Loads())

    assert code == run.LOADER_FIX_EXIT
    assert "one loader fix is owed for b32-openai" in caplog.text
    lock_content = json.loads(lock.read_text(encoding="utf-8"))
    assert lock_content["datasets"]["imagenet_1k"]["revision"] == "rev-in"


def test_s2_scores_t3_without_the_images_left_out(
    tmp_path: pathlib.Path,
) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    inputs = _s2_inputs()
    changes = _without_first_t3_image(inputs.t3, inputs.read_phase4)
    extract = ExtractStub()

    record = _s2(
        tmp_path,
        inputs=dataclasses.replace(inputs, **changes),
        extract=extract,
    )

    assert record["sets"]["t3_items"] == 17
    t3_call = next(c for c in extract.calls if c["set"] == "T3")
    assert len(t3_call["ids"]) == 17
    assert record["descriptive"]["T3"]["H_nl"]["weighted"] is not None


def test_s2_still_refuses_a_missing_t3_image(tmp_path: pathlib.Path) -> None:
    _decision(tmp_path / run.STEP_A_RUN, "siglip2-b16-webli")
    inputs = _s2_inputs()
    read = _unreadable(inputs.read_phase4, str(inputs.t3.items[0]["image_id"]))

    with pytest.raises(p4.IntegrityError, match="is missing"):
        _s2(tmp_path, inputs=dataclasses.replace(inputs, read_phase4=read))


def test_run_step_a_needs_the_projection(tmp_path: pathlib.Path) -> None:
    args = _parser().parse_args(
        ["--stage", "step-a", "--results-dir", str(tmp_path)]
    )

    with pytest.raises(ValueError, match="--stage smoke"):
        run.run(args, load_split=lambda results_dir: None, load=Loads())


def test_run_reads_the_split_from_its_run_directory(
    tmp_path: pathlib.Path,
) -> None:
    seen: list[pathlib.Path] = []

    def load_split(results_dir: pathlib.Path) -> None:
        seen.append(results_dir)
        raise LookupError("stop after the split")

    args = _parser().parse_args(
        ["--stage", "smoke", "--results-dir", str(tmp_path)]
    )

    with pytest.raises(LookupError, match="stop after the split"):
        run.run(args, load_split=load_split, load=Loads())
    assert seen == [tmp_path / run.SPLIT_RUN]
