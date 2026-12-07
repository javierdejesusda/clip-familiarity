"""Tests the difference-hash near-duplicate index."""

import numpy as np

from clipfam import near_index
from clipfam import phase4_registry as p4
from clipfam import phase4_run as run


def _hashes() -> list[int]:
    rng = np.random.default_rng(0)
    base = [int(v) for v in rng.integers(0, 2**64, size=40, dtype=np.uint64)]
    base.append(2**64 - 1)
    hashes = list(base)
    for value in base[:20]:
        for flips in range(1, 8):
            bits = rng.choice(64, size=flips, replace=False)
            flipped = value
            for bit in bits:
                flipped ^= 1 << int(bit)
            hashes.append(flipped)
    return hashes


def test_near_matches_brute_force_hamming_scan() -> None:
    hashes = _hashes()
    index: near_index.NearIndex[int] = near_index.NearIndex()
    for owner, value in enumerate(hashes):
        index.add(value, owner)
    for query in hashes:
        expected = {
            owner
            for owner, value in enumerate(hashes)
            if p4.hamming(query, value) <= p4.DHASH_MAX_DISTANCE
        }
        assert sorted(index.near(query)) == sorted(expected)


def test_near_returns_each_owner_once() -> None:
    index: near_index.NearIndex[str] = near_index.NearIndex()
    index.add(0x0123456789ABCDEF, "a")
    assert index.near(0x0123456789ABCDEF) == ["a"]


def test_near_on_empty_index_is_empty() -> None:
    index: near_index.NearIndex[str] = near_index.NearIndex()
    assert index.near(7) == []


def test_phase4_run_keeps_the_private_alias() -> None:
    index = run._NearIndex()
    assert isinstance(index, near_index.NearIndex)
    owner = object()
    index.add(0b1111, owner)
    assert index.near(0b0000) == [owner]
    assert index.near(0b11111 << 59) == []
