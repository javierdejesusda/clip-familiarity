"""Difference-hash index for near-duplicate queries."""

from collections.abc import Iterator

from clipfam import phase4_registry as p4

_BLOCKS = p4.DHASH_MAX_DISTANCE + 1
_BOUNDS = tuple(64 * i // _BLOCKS for i in range(_BLOCKS + 1))


class NearIndex[T]:
    """Difference hashes indexed for near-duplicate queries.

    Two hashes within DHASH_MAX_DISTANCE agree exactly on at least one of
    DHASH_MAX_DISTANCE + 1 disjoint bit blocks, so only hashes sharing a
    block are compared, with `phase4_registry.near_duplicate`.
    """

    def __init__(self) -> None:
        """Starts an empty index."""
        self._buckets: dict[tuple[int, int], list[tuple[int, T]]] = {}

    def _parts(self, dhash: int) -> Iterator[tuple[int, int]]:
        for block in range(_BLOCKS):
            low, high = _BOUNDS[block], _BOUNDS[block + 1]
            yield block, (dhash >> low) & ((1 << (high - low)) - 1)

    def add(self, dhash: int, owner: T) -> None:
        """Indexes one hash under its owner.

        Args:
            dhash: The 64-bit difference hash.
            owner: The object returned by `near` on a match.
        """
        for part in self._parts(dhash):
            self._buckets.setdefault(part, []).append((dhash, owner))

    def near(self, dhash: int) -> list[T]:
        """Returns the owners within DHASH_MAX_DISTANCE of one hash.

        Args:
            dhash: The 64-bit difference hash to query.

        Returns:
            Each matching owner once (by identity), in discovery order.
        """
        found: dict[int, T] = {}
        for part in self._parts(dhash):
            for other, owner in self._buckets.get(part, ()):
                if p4.near_duplicate(dhash, other):
                    found.setdefault(id(owner), owner)
        return list(found.values())
