import io
import json
import re

import pytest

from clipfam import fetch


def test_counts_fetches_pinned_paths_and_reuses_local_files(
    tmp_path, monkeypatch
):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(b"content")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    paths = fetch.fetch_counts(tmp_path)
    assert len(paths) == len(set(paths)) == 64
    assert all(path.read_bytes() == b"content" for path in paths)
    assert paths[-1].name == "let_it_wag_class_list.txt"
    assert re.fullmatch("[0-9a-f]{40}", fetch.COUNTS_REVISION)
    assert all(f"/{fetch.COUNTS_REVISION}/" in url for url in calls)
    assert fetch.fetch_counts(tmp_path) == paths
    assert len(calls) == 64


def test_image_shard_paths_use_split_and_hub_cache(monkeypatch, tmp_path):
    calls = []
    cached = {}

    def download(**kwargs):
        calls.append(kwargs)
        path = tmp_path / kwargs["filename"]
        cached[kwargs["filename"]] = str(path)
        return str(path)

    monkeypatch.setattr(fetch.huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        fetch.huggingface_hub,
        "try_to_load_from_cache",
        lambda **kwargs: cached.get(kwargs["filename"]),
    )
    paths = fetch.fetch_image_shards("let-it-wag", shard_indices=[8, 0])
    assert len(paths) == 2
    assert [call["filename"].split("/")[1][:11] for call in calls] == [
        "train-00008",
        "train-00000",
    ]
    assert all(call["repo_type"] == "dataset" for call in calls)
    assert all("local_dir" not in call for call in calls)
    assert (
        fetch.fetch_image_shards("let-it-wag", shard_indices=[0, 8])
        == paths[::-1]
    )
    assert len(calls) == 2
    calls.clear()
    fetch.fetch_image_shards("cifar100")
    assert calls[0]["repo_id"] == "uoft-cs/cifar100"
    assert calls[0]["filename"] == "cifar100/test-00000-of-00001.parquet"
    with pytest.raises(ValueError, match="shard"):
        fetch.fetch_image_shards("cifar100", shard_indices=[-1])


@pytest.mark.network
def test_fetch_real_counts():
    paths = fetch.fetch_counts()
    assert len(paths) == 64
    print(f"Counts: {sum(path.stat().st_size for path in paths)} bytes")
    assert all(path.stat().st_size > 0 for path in paths)


def test_gate_counts_fetch_the_lowercased_files_of_three_corpora(
    tmp_path, monkeypatch
):
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    paths = fetch.fetch_gate_counts(tmp_path)
    assert len(paths) == len(set(paths)) == 27
    assert {path.name for path in paths} == {
        f"{dataset}_{corpus}_lowercased_search_counts.json"
        for dataset in fetch.GATE_DATASETS
        for corpus in ("cc12m", "yfcc15m", "laion400m")
    }
    assert len(fetch.GATE_DATASETS) == 9
    assert all(
        url == f"{fetch.COUNTS_URL}/search_counts/{path.name}"
        for url, path in zip(calls, paths, strict=True)
    )
    assert fetch.fetch_gate_counts(tmp_path) == paths
    assert len(calls) == 27


@pytest.mark.network
def test_fetch_real_gate_counts():
    paths = fetch.fetch_gate_counts()
    assert len(paths) == 27
    for path in paths:
        counts = json.loads(path.read_text(encoding="utf-8"))
        assert counts
        assert all(type(value) is int for value in counts.values())


def test_fetch_image_shards_pins_countbench(monkeypatch, tmp_path):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = tmp_path / "countbench.parquet"
        path.write_bytes(b"cb")
        return str(path)

    monkeypatch.setattr(fetch.huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        fetch.huggingface_hub, "try_to_load_from_cache", lambda **_: None
    )
    paths = fetch.fetch_image_shards("countbench")
    assert len(paths) == 1
    assert calls == [
        {
            "repo_id": "vikhyatk/CountBenchQA",
            "filename": "data/test-00000-of-00001.parquet",
            "revision": "76d600309e9d6147bd3713b4cd431518ac1206c8",
            "repo_type": "dataset",
            "token": False,
        }
    ]
