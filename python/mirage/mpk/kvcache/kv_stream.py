from dataclasses import dataclass, fields, replace
from enum import Enum
from math import prod
from typing import Optional, Tuple

import torch


class KVMode(Enum):
    PAGED = "paged"      # grows with tokens: one group, one page table
    FLAT = "flat"        # one [capacity, width] array, no page table
    BOUNDED = "bounded"  # fixed-size state: one page per request


def _itemsize(dtype) -> int:
    return torch.empty(0, dtype=dtype).element_size()


def _entry_bytes(components) -> int:
    return sum(prod(shape) * _itemsize(dtype) for _, shape, dtype in components)


@dataclass(frozen=True)
class KVSpec:
    """A paged stream as the planner sees it."""
    name: str
    per_entry_bytes: int
    layer_ids: Tuple[int, ...]
    compress_ratio: int = 1
    window_size: Optional[int] = None
    block_size_multiple_of: Optional[int] = None
    bounded: bool = False


@dataclass(frozen=True)
class KVStream:
    """One kind of cache entry and the layers that carry it."""
    name: str
    layers: Tuple[int, ...]
    components: Tuple[Tuple[str, Tuple[int, ...], "torch.dtype"], ...]
    window: int = 0
    compress_ratio: int = 1
    block_size_multiple_of: Optional[int] = None
    kind: KVMode = KVMode.PAGED

    @property
    def paged(self) -> bool:
        return self.kind is not KVMode.FLAT

    @property
    def per_entry_bytes(self) -> int:
        return _entry_bytes(self.components)

    def _flat(self, capacity: int) -> "FlatStream":
        return FlatStream(self.name, tuple(self.layers),
                          tuple(tuple(c) for c in self.components), capacity)

    def _spec(self) -> KVSpec:
        assert not (self.kind is KVMode.BOUNDED and self.window), \
            f"stream {self.name}: a bounded stream has no window"
        return KVSpec(name=self.name,
                      per_entry_bytes=self.per_entry_bytes,
                      layer_ids=tuple(self.layers),
                      compress_ratio=self.compress_ratio,
                      window_size=self.window or None,
                      block_size_multiple_of=self.block_size_multiple_of,
                      bounded=self.kind is KVMode.BOUNDED)


@dataclass(frozen=True)
class FlatStream:
    name: str
    layers: Tuple[int, ...]
    components: Tuple[Tuple[str, Tuple[int, ...], "torch.dtype"], ...]
    capacity: int

    @property
    def per_entry_bytes(self) -> int:
        return _entry_bytes(self.components)

    @property
    def nbytes(self) -> int:
        return len(self.layers) * self.capacity * self.per_entry_bytes


def _hashable(v):
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    return v


def _merge_identical_streams(streams):
    """Fold streams with the same page layout into one.

    Returns (streams, {declared name: merged name}).
    """
    key_fields = [f.name for f in fields(KVStream)
                  if f.name not in ("name", "layers")]
    folded = {}
    for s in streams:
        key = tuple(_hashable(getattr(s, f)) for f in key_fields)
        folded.setdefault(key, []).append(s)

    out, merged_name = [], {}
    for group in folded.values():
        layers = [l for s in group for l in s.layers]
        assert len(set(layers)) == len(layers), \
            f"streams {[s.name for s in group]} share a layer and a layout"
        merged = group[0]
        if len(group) > 1:
            merged = replace(merged, name="+".join(s.name for s in group),
                             layers=tuple(sorted(layers)))
        out.append(merged)
        merged_name.update({s.name: merged.name for s in group})
    return out, merged_name
