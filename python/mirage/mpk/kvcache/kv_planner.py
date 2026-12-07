"""KV cache planner: turn declared KVSpec streams into one KVCache.

Block-major: one page id names one contiguous block holding a page for every
member of the group that owns it. See ``plan_kv_groups()``.
"""

import warnings
from functools import reduce
from math import gcd
from typing import Optional, Tuple

import torch

from .kv_stream import KVSpec, _merge_identical_streams, _check_stream_names
from .kv_cache import (format_bytes, KVCache, resolve_max_tokens_per_request,
                       pages_per_request)


def build_kv_cache(streams, *,
                   kv_budget=None,
                   max_num_pages: Optional[int] = None,
                   max_seq_length: Optional[int] = None,
                   max_num_batched_requests: int = 1,
                   max_num_batched_tokens: int = 1,
                   max_tokens_per_request: Optional[int] = None,
                   device: str = "cuda",
                   verbose: bool = True,
                   **plan_kwargs) -> "KVCache":
    """Declare the streams, plan the geometry, size and allocate the pool --
    the whole cache in one call.

    Give exactly one of ``kv_budget`` (bytes) or ``max_num_pages``.
    ``max_seq_length`` is required with a budget; with an explicit page count
    it only adds the one-request floor check. ``max_tokens_per_request``
    resolves as in PersistentKernel, so both size for the same per-step cap.

    The returned plan owns the pool: ``attach(mpk, layer)`` is the only way
    to a cache tensor. Several streams may cover one layer (DeepSeek-V4's
    windowed + compressed + indexer), each namespaced by name.
    """
    streams = list(streams)
    _check_stream_names(streams)
    flat_streams = [st for st in streams if not st.paged]
    paged_streams, merged_name = _merge_identical_streams(
        [st for st in streams if st.paged])
    if kv_budget is not None and max_seq_length is None:
        raise ValueError(
            "max_seq_length is required with kv_budget: a budget is sized to "
            "hold a request of some length")
    if flat_streams:
        if max_seq_length is None:
            raise ValueError(
                f"max_seq_length is required by unpaged stream(s) "
                f"{[st.name for st in flat_streams]}: a flat cache is indexed "
                f"by absolute position, so its capacity IS the run length")
        if max_num_batched_requests != 1:
            raise ValueError(
                f"unpaged stream(s) {[st.name for st in flat_streams]} with "
                f"max_num_batched_requests={max_num_batched_requests}: a flat "
                f"cache has no request dimension, so two requests would write "
                f"the same rows")

    mtpr = resolve_max_tokens_per_request(max_tokens_per_request,
                                          max_num_batched_tokens)
    if paged_streams:
        plan_kwargs.setdefault("max_tokens_per_request", mtpr)
        row_bytes = {st.name: [reduce(lambda a, b: a * b, shape, 1)
                               * torch.empty(0, dtype=dt).element_size()
                               for _, shape, dt in st.components]
                     for st in paged_streams}
        plan = plan_kv_groups([st._spec() for st in paged_streams],
                              row_bytes=row_bytes, **plan_kwargs)
    else:
        plan = _plan_with_no_paged_streams(**plan_kwargs)
    plan._layouts = {st.name: list(st.components) for st in paged_streams}
    plan.flat_streams = tuple(st._flat(max_seq_length) for st in flat_streams)
    # attach() resolves per DECLARED stream, not per merged group: a layer may
    # carry several, each keeping its own components.
    plan._declared = tuple(streams)
    plan._merged_name = merged_name
    _resolve_pool_size(plan, kv_budget=kv_budget, max_num_pages=max_num_pages,
                       max_seq_length=max_seq_length,
                       max_num_batched_requests=max_num_batched_requests,
                       max_tokens_per_request=mtpr,
                       device=_device_index(device), verbose=verbose)
    return plan._materialize(device=device)


def _device_index(device) -> int:
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        return 0
    return dev.index if dev.index is not None else torch.cuda.current_device()


class KVUnificationError(ValueError):
    """A stream does not fit the shared page size. A ValueError so demos'
    existing ``except ValueError: raise SystemExit(...)`` guard catches it
    without a separate except clause."""


# A bounded group's block_size: more tokens than any request holds, so the
# runtime's ceil(tokens / block_size) gives every request exactly one page.
BOUNDED_BLOCK_SIZE = 1 << 24


def default_kv_tile(target_cc: Optional[int] = None) -> int:
    """KV tile to assume for a spec that declares none."""
    if target_cc is None:
        try:
            props = torch.cuda.get_device_properties(0)
            target_cc = props.major * 10 + props.minor
        except Exception:
            return 64
    return 64 if target_cc >= 90 else 128


def resolve_kv_budget(spec) -> int:
    """Turn a user-facing KV budget into bytes: ``"24GiB"``, ``"512MiB"``, or
    a raw int. A bare number as a string is rejected."""
    if isinstance(spec, int) and not isinstance(spec, bool):
        return int(spec)
    text = str(spec).strip()
    units = {"KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4,
             "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
             "B": 1}
    upper = text.upper()
    for suffix, scale in sorted(units.items(), key=lambda kv: -len(kv[0])):
        if upper.endswith(suffix):
            return int(float(text[:-len(suffix)]) * scale)
    raise ValueError(
        f"KV budget {spec!r} needs a unit, e.g. '24GiB' or '512MiB'.")


def _resolve_pool_size(plan: "KVCache", *, kv_budget=None,
                       max_num_pages: Optional[int] = None,
                       max_seq_length: Optional[int] = None,
                       max_num_batched_requests: int = 1,
                       max_tokens_per_request: int = 1,
                       device: int = 0, verbose: bool = True) -> int:
    """Page count to build the pool with: exactly one of ``kv_budget``/
    ``max_num_pages``. Without ``max_seq_length`` the floor check is
    skipped."""
    if (kv_budget is None) == (max_num_pages is None):
        raise ValueError("give exactly one of kv_budget / max_num_pages")

    if max_num_pages is not None:
        pages, source = max_num_pages, "explicit page count"
    elif plan.page_id_bytes == 0:
        # No paged group: the budget only has to cover the unpaged streams.
        plan.pages_for_budget(resolve_kv_budget(kv_budget))   # budget check
        pages = plan.pages_needed(max_num_batched_requests,
                                  max_seq_length or 1,
                                  max_tokens_per_request)
        source = f"budget {kv_budget} (no paged streams)"
    else:
        pages = plan.pages_for_budget(resolve_kv_budget(kv_budget))
        source = f"budget {kv_budget}"

    if max_seq_length is not None and max_seq_length > BOUNDED_BLOCK_SIZE:
        raise ValueError(
            f"max_seq_length {max_seq_length} exceeds BOUNDED_BLOCK_SIZE "
            f"{BOUNDED_BLOCK_SIZE}: a bounded group would need a second page")
    if max_seq_length is not None:
        # Only one request is guaranteed to fit; more is a runtime choice.
        floor = plan.pages_needed(1, max_seq_length, max_tokens_per_request)
        if pages < floor:
            raise ValueError(
                f"KV pool too small: {source} gives {pages} page(s), but "
                f"even one request at {max_seq_length} tokens needs {floor} "
                f"({format_bytes(plan.budget_bytes(floor))})")

    # MPK_MAX_NUM_PAGES cannot be zero even when nothing allocates a page.
    pages = max(pages, 1)
    plan.max_num_pages = pages          # both sizing sites read it from here
    if verbose:
        print(plan.describe(max_seq_length))
    used = plan.budget_bytes(pages)
    free, total = torch.cuda.mem_get_info(device)
    if verbose:
        flat = (f" + {format_bytes(plan.flat_bytes)} unpaged"
                if plan.flat_streams else "")
        print(f"KV pool: {pages} pages x "
              f"{format_bytes(plan.page_id_bytes)}{flat} = "
              f"{format_bytes(used)}  "
              f"({source}; device has {format_bytes(free)} free of "
              f"{format_bytes(total)})")
    if used > free:
        raise ValueError(
            f"the KV cache alone ({format_bytes(used)}) exceeds free memory "
            f"({format_bytes(free)}), before the model weights")
    return pages


def _plan_with_no_paged_streams(target_page_bytes: Optional[int] = None,
                                block_size: int = 64,
                                target_cc: Optional[int] = None,
                                row_bytes: Optional[dict] = None,
                                block_bytes: Optional[int] = None,
                                max_tokens_per_page: Optional[int] = None,
                                min_tokens_per_page: Optional[int] = None,
                                reference_length: Optional[int] = None,
                                max_tokens_per_request: int = 1
                                ) -> KVCache:
    """Plan for a model with no paged KV: zero groups, zero bytes. Compiles
    at MPK_NUM_KV_GROUPS==0; device arrays that would go zero-length size
    with MPK_NUM_KV_GROUPS_ARRAY instead."""
    if target_page_bytes is not None:
        raise ValueError(
            "target_page_bytes was given but no stream is paged, so there is "
            "no page to size")
    return KVCache(block_bytes=0, groups=())


# Every member page starts on this boundary inside a block.
MEMBER_ALIGN = 16

# No default cap on the tokens one page covers: the planner charges the last,
# partly filled page of the full group to each candidate block directly
# (``_request_waste``), so it needs no cap to keep that page small. A caller
# may still pass ``max_tokens_per_page``, e.g. to bound prefix-reuse
# granularity.
DEFAULT_MAX_TOKENS_PER_PAGE = None

# The planner takes the candidate block with the least waste per request,
# and the fewest groups among equal ones. It used to accept a little more
# waste for fewer groups or larger full pages, to shorten the step boundary;
# with fixed per-slot block tables the boundary barely depends on either.

# A growing (full-lifetime) group that leaves more than this share of its
# blocks unused is reported: that share is lost at every context length.
GROWING_WASTE_WARN = 0.05


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _block_fit(spec: KVSpec, block_size: int, tile: int) -> Tuple[int, int]:
    """(tokens per page, entries per page) for one spec at ``block_size``.

    Entries are floored to whole kernel tiles, and never fewer than one tile:
    in block-major a coarse cache simply covers more tokens per page instead
    of being refused. A bounded spec gets one entry covering more tokens than
    any request holds, so it takes exactly one page per request."""
    if spec.bounded:
        return BOUNDED_BLOCK_SIZE, 1
    entries_per_tile = max(tile // spec.compress_ratio, 1)
    entries = block_size // spec.compress_ratio
    entries -= entries % entries_per_tile
    entries = max(entries, entries_per_tile)
    return entries * spec.compress_ratio, entries


def _scaled_bytes(raw, f: int) -> int:
    """Bytes of member pages (unaligned sizes ``raw``) with tokens x f."""
    return sum(_round_up(r * f, MEMBER_ALIGN) for r in raw)


def _max_scale(raw, block_bytes: int) -> int:
    """Largest integer f whose scaled member pages fit one block; 0 if none."""
    f = block_bytes // max(sum(raw), 1)
    while f > 0 and _scaled_bytes(raw, f) > block_bytes:
        f -= 1
    return f


def _token_unit(spec: KVSpec, tile: int) -> int:
    """Smallest step in tokens per page that keeps a spec tile-legal."""
    return spec.compress_ratio * max(tile // spec.compress_ratio, 1)


def _class_tokens(specs, block_size: int, tiles):
    """Tokens per page for every spec: one common value per lifetime class.

    A class is the set of specs that share a lifetime (window, bounded).
    Its specs take the least tokens per page that is legal for all of them
    (each one's minimum at ``block_size``, rounded up to the lcm of their
    tile steps), so they can share page tables -- this is how a compressed
    cache with ratio 128 rides in the same group as one with ratio 4.
    Larger pages are not chosen here: each group later scales its tokens
    per page by an integer to fill the block."""
    classes = {}
    for s in specs:
        classes.setdefault((s.window_size or 0, s.bounded), []).append(s)
    out = {}
    for (window, bounded), members in classes.items():
        native = {s.name: _block_fit(s, block_size, tiles[s.name])[0]
                  for s in members}
        if bounded or len(members) == 1:
            out.update(native)
            continue
        unit = reduce(_lcm, (_token_unit(s, tiles[s.name]) for s in members))
        common = _round_up(max(native.values()), unit)
        out.update({s.name: common for s in members})
    return out


def _pack_layers(units, block_bytes: int):
    """Greedy in layer order: each unit is one layer's members (their pages,
    in bytes); a layer joins the current group if it fits, else opens a new
    group. A layer larger than the whole block is split into its members.
    Returns groups as lists of member indices, plus whether a layer split."""
    groups, cur, used, split = [], [], 0, False
    for unit in units:
        size = sum(nbytes for _, nbytes in unit)
        pieces = [unit] if size <= block_bytes else [[m] for m in unit]
        split = split or len(pieces) > 1
        for piece in pieces:
            nbytes = sum(b for _, b in piece)
            if cur and used + nbytes > block_bytes:
                groups.append(cur)
                cur, used = [], 0
            cur.extend(i for i, _ in piece)
            used += nbytes
    if cur:
        groups.append(cur)
    return groups, split


def plan_kv_groups(
    specs,
    target_page_bytes: Optional[int] = None,
    block_size: Optional[int] = None,
    target_cc: Optional[int] = None,
    row_bytes: Optional[dict] = None,
    reference_length: Optional[int] = None,
    block_bytes: Optional[int] = None,
    max_tokens_per_page: Optional[int] = None,
    min_tokens_per_page: Optional[int] = None,
    max_tokens_per_request: int = 1,
) -> KVCache:
    """Turn KVSpec declarations into a block-major KVCache.

    One page id names one BLOCK: a contiguous span holding one page for every
    member (one layer of one stream) of the group that owns it. Kernels read
    a member with an ELEMENT page stride (the whole block), so the block only
    needs MEMBER_ALIGN-byte alignment, whatever the entry sizes.

    Only the full-lifetime caches grow with a request; window and bounded
    caches hold a fixed amount per request. So the full caches set the block
    and fill it exactly, and every other cache fits into it.

    1. Classes: specs with the same lifetime (window, bounded) form a class
       and take one common tokens per page T, the least legal for all of
       them (``_class_tokens``). Each class is one bucket, its members
       ordered by layer.
    2. Block size B: ``block_bytes`` if given. Otherwise B = r x m, r the
       bytes of the whole full class at T, so the full caches fill every
       block. m ranges over 1 .. ceil(S / r), S the largest other class
       (past that, every class already fits one group), optionally capped by
       ``max_tokens_per_page``. ``min_tokens_per_page`` raises the lower end
       (and, if needed, the upper end) so that the full caches cover at
       least that many tokens per page: fewer page-table entries per
       request, at the cost of a larger last page. For each m the planner packs and scales
       (steps 3-4) and charges the plan its waste per request
       (``_request_waste``): the part of the window and state groups' blocks
       they leave empty, plus half a full page on average for the last page
       of the full group. It takes the m with the least waste, and the
       fewest groups among equal ones. B never goes below the largest member page.
       Without a full class, B is the largest class.
    3. Groups: each bucket is packed greedily, a layer at a time, into
       blocks of B bytes; if some layer is larger than B, the bucket is
       packed cache by cache instead.
    4. Each group scales its tokens per page by the largest integer f that
       still fits B (and the cap, if one is given; f = 1 for a bounded
       state).

    ``reference_length`` and ``row_bytes`` are accepted for compatibility
    and ignored; ``target_page_bytes`` is a slot-major knob and is refused.
    """
    specs = list(specs)
    assert specs, "need at least one KVSpec"
    names = [s.name for s in specs]
    assert len(set(names)) == len(names), f"duplicate spec names: {names}"
    if target_page_bytes is not None:
        raise ValueError(
            "target_page_bytes is not supported by the block-major planner; "
            "give block_size (tokens) or block_bytes")
    block_size = block_size or 64
    t_max = max_tokens_per_page or DEFAULT_MAX_TOKENS_PER_PAGE
    if t_max is None:
        t_max = 1 << 30
    if min_tokens_per_page is not None:
        if block_bytes is not None:
            raise ValueError("give at most one of block_bytes and "
                             "min_tokens_per_page")
        if min_tokens_per_page > t_max:
            raise ValueError(
                f"min_tokens_per_page={min_tokens_per_page} exceeds "
                f"max_tokens_per_page={t_max}")
    order_of = {s.name: i for i, s in enumerate(specs)}

    tiles = {s.name: (s.block_size_multiple_of if s.block_size_multiple_of
                      else default_kv_tile(target_cc)) for s in specs}
    declared = {s.name: s.block_size_multiple_of is not None for s in specs}

    def entries(s, tokens):
        return 1 if s.bounded else tokens // s.compress_ratio

    def page_bytes(s, tokens):
        return _round_up(entries(s, tokens) * s.per_entry_bytes, MEMBER_ALIGN)

    # 1. classes -> buckets (one per lifetime class), members by layer
    tokens_of = _class_tokens(specs, block_size, tiles)
    by_key = {}
    for s in specs:
        key = (tokens_of[s.name], s.window_size or 0, s.bounded)
        for layer in s.layer_ids:
            by_key.setdefault(key, []).append((layer, order_of[s.name], s))
    buckets = []
    for key in sorted(by_key, key=lambda k: min(m[0] for m in by_key[k])):
        members = sorted(by_key[key], key=lambda m: (m[0], m[1]))
        tokens = key[0]
        buckets.append({
            "key": key,
            "members": [(s, layer) for layer, _, s in members],
            "pages": [page_bytes(s, tokens) for _, _, s in members],
            "raw": [entries(s, tokens) * s.per_entry_bytes
                    for _, _, s in members],
        })
    growing = [b for b in buckets if not b["key"][1] and not b["key"][2]]
    assert len(growing) <= 1, "one full-lifetime class expected"
    largest_page = max(p for b in buckets for p in b["pages"])

    # 2. the block
    def build(B):
        # 3-4. pack each bucket, then scale each group to fill the block
        groups = []
        for b in buckets:
            tokens, window, bounded = b["key"]
            idx_by_layer = {}
            for i, (s, layer) in enumerate(b["members"]):
                idx_by_layer.setdefault(layer, []).append((i, b["pages"][i]))
            units = [idx_by_layer[l] for l in sorted(idx_by_layer)]
            runs, split = _pack_layers(units, B)
            if split:
                # Some layer does not fit one block whole: pack its caches
                # separately, each cache's layers in order, so that the small
                # ones of several layers can still share a block.
                order = sorted(range(len(b["members"])),
                               key=lambda i: (order_of[b["members"][i][0].name],
                                              b["members"][i][1]))
                units = [[(i, b["pages"][i])] for i in order]
                runs, _ = _pack_layers(units, B)
            for run in runs:
                if bounded:
                    f = 1
                else:
                    f = min(_max_scale([b["raw"][i] for i in run], B),
                            max(t_max // tokens, 1))
                    f = max(f, 1)
                offset, out = 0, []
                for i in run:
                    s, layer = b["members"][i]
                    page = page_bytes(s, tokens * f)
                    out.append(KVCache.Member(
                        stream_name=s.name, layer_id=layer,
                        entries_per_page=entries(s, tokens * f),
                        page_bytes=page, offset=offset))
                    offset += page
                assert offset <= B
                first = b["members"][run[0]][0]
                groups.append(KVCache.Group(
                    group_id=len(groups),
                    members=tuple(out),
                    block_size=(BOUNDED_BLOCK_SIZE if bounded else tokens * f),
                    window_size=window,
                    tile=tiles[first.name],
                    tile_declared=declared[first.name],
                ))
        return KVCache(block_bytes=B, groups=tuple(groups))

    if block_bytes is not None:
        B = _round_up(block_bytes, MEMBER_ALIGN)
        if B < largest_page:
            raise KVUnificationError(
                f"block_bytes={block_bytes} is smaller than the largest "
                f"member page ({largest_page} B)")
        plan = build(B)
    elif growing:
        full = growing[0]
        T = full["key"][0]
        others = [sum(b["pages"]) for b in buckets if b is not full]
        S = max(others, default=sum(full["pages"]))
        m_cap = max(t_max // T, 1)
        m_lo = 1
        if min_tokens_per_page is not None:
            m_lo = min(-(-min_tokens_per_page // T), m_cap)
        m_hi = 1
        while m_hi < m_cap and _scaled_bytes(full["raw"], m_hi) < S:
            m_hi += 1
        m_hi = max(m_hi, m_lo)
        # Every m up to the one where each class fits a single group: the
        # waste of the window and state groups is a sawtooth in m, and the
        # full group's last page grows with it, so neither end is best in
        # general. Stop early once half a full page alone exceeds the best.
        cands, best = [], None
        for m in range(m_lo, m_hi + 1):
            B = _scaled_bytes(full["raw"], m)
            if B < largest_page:
                continue
            if best is not None and B / 2 > best:
                break
            plan = build(B)
            w = _request_waste(plan, max_tokens_per_request)
            best = w if best is None else min(best, w)
            t_full = max(g.block_size for g in plan.groups
                         if not g.window_size
                         and g.block_size < BOUNDED_BLOCK_SIZE)
            cands.append((w, -t_full, len(plan.groups), plan))
        if not cands:
            B = largest_page
            warnings.warn(
                f"KV plan: one member page ({largest_page} B) exceeds the "
                f"full caches at {T * m_hi} tokens per page; the block grows "
                f"to fit it and the full caches no longer fill it",
                stacklevel=2)
            plan = build(B)
        else:
            plan = min(cands, key=lambda c: (c[0], c[2], c[1]))[3]
    else:
        plan = build(max(sum(b["pages"]) for b in buckets))
    _warn_if_growing_waste(plan)
    return plan


def _request_waste(plan: KVCache, max_tokens_per_request: int = 1) -> float:
    """Bytes per request a plan reserves but leaves empty, independent of the
    request's length: the window and state groups' share (``_fixed_waste``)
    plus, for each full group, half a page on average for its last, partly
    filled page."""
    half_pages = sum(g.used_bytes / 2 for g in plan.groups
                     if not g.window_size
                     and g.block_size < BOUNDED_BLOCK_SIZE)
    return _fixed_waste(plan, max_tokens_per_request) + half_pages


def _fixed_waste(plan: KVCache, max_tokens_per_request: int = 1) -> float:
    """Bytes per request that window and state groups reserve but leave
    empty: a state group holds one block, of which its states use part; a
    window group holds the pages its window and one step's tokens span, each
    a whole block. Independent of request length; full groups are left out,
    since they fill their blocks and their last page is capped separately."""
    waste = 0.0
    B = plan.block_bytes
    for g in plan.groups:
        if g.block_size >= BOUNDED_BLOCK_SIZE:
            waste += B - g.used_bytes
        elif g.window_size:
            span = 4 * (g.window_size + max_tokens_per_request) + 2 * g.block_size
            n = pages_per_request(g.block_size, g.window_size, span,
                                  max_tokens_per_request)
            waste += n * B - g.window_size * g.used_bytes / g.block_size
    return waste


def growing_waste(plan: KVCache) -> float:
    """Share of the full-lifetime groups' reserved bytes that hold no data at
    long context: 1 - sum(used/T) / sum(B/T) over those groups. This is the
    only waste that grows with request length; window and bounded groups
    hold a fixed amount per request."""
    used = res = 0.0
    for g in plan.groups:
        if g.window_size or g.block_size >= BOUNDED_BLOCK_SIZE:
            continue
        used += g.used_bytes / g.block_size
        res += plan.block_bytes / g.block_size
    return 1.0 - used / res if res else 0.0


def _warn_if_growing_waste(plan: KVCache):
    rho = growing_waste(plan)
    if rho > GROWING_WASTE_WARN:
        warnings.warn(
            f"KV plan: the full-lifetime groups leave {100 * rho:.1f}% of "
            f"their blocks unused, at every context length", stacklevel=3)


class KVEventLog:
    """Record-and-verify instrumentation for the runtime page allocator.

    Wires a ``kv_event_log`` meta tensor into the kernel before compile;
    ``verify()`` replays it after the run and asserts allocator invariants.

    Format: log[0] = event count; event i is 4 ints at [4i+1..4i+4] =
    (type, group_id, request_slot, page_id), type 1=ALLOC 2=FREE 3=ITER
    4=MOVE. MOVE carries no group and reuses the last two fields for the
    request's old/new batch slot.
    """

    def __init__(self, pk, plan: KVCache, capacity: int = 65536,
                 device: str = "cuda"):
        self.num_groups = len(plan.groups)
        self.log = torch.zeros(capacity, dtype=torch.int32, device=device)
        pk.meta_tensors["kv_event_log"] = self.log

    def verify(self):
        return self.replay(self.log, self.num_groups)

    @staticmethod
    def replay(log: torch.Tensor, num_groups: int):
        """Replay the log; assert no double-alloc, no free of an unowned
        page, and nothing live at the end. Pages are also tracked per batch
        slot: a FREE must come from the slot that holds the page, and a MOVE
        carries every group's pages from the old slot into an empty new one.
        Returns {"iterations", "compactions", "per_group": [{"allocs",
        "frees"}]}."""
        events = log.cpu().tolist()
        count = events[0]
        # The kernel stops appending once the buffer is full; a truncated log
        # would hide both leaks and double allocations.
        assert 4 * count + 4 < len(events), (
            f"event log full ({count} events): enlarge it, the replay would "
            "be incomplete")
        live = [set() for _ in range(num_groups)]
        owner = {}   # page -> group: every group draws from one shared pool
        slot_pages = {}  # (group, slot) -> pages that slot holds
        stats = [{"allocs": 0, "frees": 0} for _ in range(num_groups)]
        iterations = 0
        compactions = 0
        for i in range(count):
            etype, g, _req, page = events[4 * i + 1: 4 * i + 5]
            if etype == 3:
                iterations += 1
                continue
            if etype == 4:
                src, dst = _req, page
                for gg in range(num_groups):
                    assert not slot_pages.get((gg, dst)), (
                        f"event {i}: slot {src} moved into slot {dst}, which "
                        f"still holds group {gg} pages "
                        f"{sorted(slot_pages[(gg, dst)])}")
                    slot_pages[(gg, dst)] = slot_pages.pop((gg, src), set())
                compactions += 1
                continue
            assert 0 <= g < num_groups, f"event {i}: group_id {g} out of range"
            if etype == 1:
                assert page not in owner, (
                    f"group {g}: page {page} allocated while group "
                    f"{owner.get(page)} still holds it")
                owner[page] = g
                live[g].add(page)
                slot_pages.setdefault((g, _req), set()).add(page)
                stats[g]["allocs"] += 1
            elif etype == 2:
                assert page in live[g], (
                    f"group {g}: page {page} freed but was never allocated "
                    "(or already freed)")
                held = slot_pages.get((g, _req), set())
                assert page in held, (
                    f"group {g}: slot {_req} freed page {page}, which it "
                    "does not hold")
                held.discard(page)
                live[g].discard(page)
                del owner[page]
                stats[g]["frees"] += 1
            else:
                raise ValueError(f"event {i}: unknown event type {etype}")
        leaked = {g: sorted(pages) for g, pages in enumerate(live) if pages}
        assert not leaked, f"pages leaked at end of log: {leaked}"
        return {"iterations": iterations, "compactions": compactions,
                "per_group": stats}
