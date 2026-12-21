"""Reusable bounded-memory eviction helpers (LRU and O(1) Clock/Second-Chance)."""
from collections import OrderedDict
from typing import Callable, Optional, Tuple, TypeVar

K = TypeVar('K')
V = TypeVar('V')


def lru_trim(store: OrderedDict, cap: int) -> int:
    """Evict oldest items from an OrderedDict until len(store) <= cap."""
    evicted = 0
    while len(store) > cap:
        store.popitem(last=False)
        evicted += 1
    return evicted


def clock_evict_one(
    store: OrderedDict,
    is_protected: Callable[[K, V], bool],
    max_rotations: Optional[int] = None,
) -> Tuple[K, V, bool]:
    """O(1) amortized Clock/Second-Chance priority eviction of one entry.

    Protected entries at the LRU head are rotated to the tail so the next
    eviction does not re-scan them. If every inspected entry is protected,
    falls back to evicting the oldest entry and returns protected=True.
    """
    n = len(store)
    limit = n if max_rotations is None else min(n, max_rotations)
    for _ in range(limit):
        k, v = store.popitem(last=False)
        if not is_protected(k, v):
            return k, v, False
        store[k] = v
    k, v = store.popitem(last=False)
    return k, v, True


def clock_trim(
    store: OrderedDict,
    cap: int,
    is_protected: Callable[[K, V], bool],
    max_rotations: Optional[int] = None,
) -> Tuple[int, int]:
    """Evict entries with Clock/Second-Chance priority until len(store) <= cap.

    Returns (unprotected_evicted, protected_evicted).
    """
    unprot = 0
    prot = 0
    while len(store) > cap:
        _, _, was_prot = clock_evict_one(store, is_protected, max_rotations=max_rotations)
        if was_prot:
            prot += 1
        else:
            unprot += 1
    return unprot, prot

