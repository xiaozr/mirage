"""Block-major KV planner and pool: CPU-only checks.

Run: python -m pytest tests/runtime_python/test_mode/test_kv_block_major.py
"""

import warnings

import torch

from mirage.mpk.kvcache import (KVSpec, KVStream, KVMode, build_kv_cache,
                                plan_kv_groups, pages_per_request)
from mirage.mpk.kvcache.kv_planner import _request_waste, BOUNDED_BLOCK_SIZE, growing_waste


class _StubMPK:
    def __init__(self):
        self.attached = {}

    def attach_input(self, torch_tensor, name):
        assert name not in self.attached
        self.attached[name] = torch_tensor
        return torch_tensor


def _kv(heads=8, dim=64):
    return [("k", (heads, dim), torch.bfloat16),
            ("v", (heads, dim), torch.bfloat16)]


def _gpt_oss_streams():
    sliding = tuple(range(0, 24, 2))
    full = tuple(range(1, 24, 2))
    return [KVStream("sliding_attention", layers=sliding, components=_kv(),
                     window=128),
            KVStream("full_attention", layers=full, components=_kv())]


def _plan(streams, pages=8, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_kv_cache(streams, max_num_pages=pages, device="cpu",
                              verbose=False, **kw)


def test_uniform_model_holds_the_same_bytes_as_slot_major():
    """gpt-oss: two buckets (window differs), 12 members each, no padding.
    Slot-major had 12 slots x 128 KiB = 1.5 MiB per page id; so does this."""
    plan = _plan(_gpt_oss_streams(), block_size=64)
    assert len(plan.groups) == 2
    assert plan.block_bytes == 12 * 64 * 2 * 8 * 64 * 2 == 1536 * 1024
    for g in plan.groups:
        assert len(g.members) == 12 and g.used_bytes == plan.block_bytes
        assert g.block_size == 64


def test_single_stream_is_one_group():
    plan = _plan([KVStream("attention", layers=tuple(range(36)),
                           components=_kv())], block_size=64)
    assert len(plan.groups) == 1
    assert plan.block_bytes == 36 * 64 * 2048


def test_views_are_disjoint_and_strided_by_the_block():
    """Within one group, member pages never overlap. Across groups they DO
    share bytes: a page id belongs to one group at a time (coupled blocks)."""
    plan = _plan(_gpt_oss_streams(), pages=4, block_size=64)
    stub = _StubMPK()
    by_group = {}
    for layer in range(24):
        got = plan.attach(stub, layer)
        for key in ("k_cache", "v_cache"):
            view = got[key]
            assert view.stride(0) == plan.block_bytes // 2
            # kernel row stride = page stride / row elements, an integer
            row = view.shape[2] * view.shape[3]
            assert view.stride(0) % row == 0
            by_group.setdefault(got["group_id"], []).append(view)
    for gid, views in by_group.items():
        for i, v in enumerate(views):
            v.fill_(i + 1)
        for i, v in enumerate(views):
            assert torch.all(v == i + 1), f"group {gid}: view {i} overwritten"
        # the group's members tile its block exactly: every byte written once
        pool = plan._pool.view(torch.bfloat16)
        assert torch.all(pool != 0)


def test_attach_returns_every_cache_of_a_multi_cache_layer():
    streams = [
        KVStream("swa", layers=(0, 1), window=128, components=_kv()),
        KVStream("c4", layers=(0, 1), compress_ratio=4,
                 components=[("kv", (576,), torch.bfloat16)]),
        KVStream("indexer", layers=(0, 1), compress_ratio=4,
                 components=[("kv", (132,), torch.uint8)]),
    ]
    plan = _plan(streams, block_size=256)
    got = plan.attach(_StubMPK(), 0)
    assert {"swa_k_cache", "swa_v_cache", "c4_kv_cache", "indexer_kv_cache",
            "swa_group_id", "c4_group_id", "indexer_group_id",
            "swa_window_size"} <= set(got)
    # c4 and its indexer MAY share a page table (same tokens per page at the
    # base block size, same lifetime); the planner splits them, and scales
    # each group's tokens per page, only where that reserves fewer bytes.
    # The window cache never shares a page table with either.
    assert got["swa_group_id"] not in (got["c4_group_id"],
                                       got["indexer_group_id"])
    for g in plan.groups:
        assert g.used_bytes <= plan.block_bytes


def test_coarse_caches_share_a_block_with_different_page_sizes():
    """DeepSeek-V4-shaped: c4 (585 B), c128 (584 B) and the indexer (135 B)
    share a lifetime, so the planner may give them one common tokens per
    page; with that they fit ONE page table and fill its block, the way
    vLLM's 256-token full group does. Entry sizes are mutually prime, which
    used to force a huge row-aligned block; with an element page stride the
    block only needs 16-byte alignment."""
    specs = [
        KVSpec("swa", per_entry_bytes=585, layer_ids=tuple(range(43)),
               window_size=128),
        KVSpec("c4", per_entry_bytes=585, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
        KVSpec("c128", per_entry_bytes=584, layer_ids=tuple(range(21, 41)),
               compress_ratio=128),
        KVSpec("idx", per_entry_bytes=135, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(specs, block_size=64)
    group_of = {}
    for g in plan.groups:
        for m in g.members:
            group_of.setdefault(m.stream_name, set()).add(g.group_id)
            assert m.offset % 16 == 0
            assert m.offset + m.page_bytes <= plan.block_bytes
    # the three full-lifetime caches share one page table
    assert group_of["c4"] == group_of["c128"] == group_of["idx"]
    assert len(group_of["c4"]) == 1
    g = plan.groups[next(iter(group_of["c4"]))]
    ents = {m.stream_name: m.entries_per_page for m in g.members}
    assert ents["c4"] * 4 == ents["c128"] * 128 == g.block_size
    # the window cache never shares a table with them
    assert not (group_of["swa"] & group_of["c4"])
    assert plan.block_bytes % 16 == 0


def test_bounded_is_one_page_per_request():
    specs = [KVSpec("state", per_entry_bytes=8192, layer_ids=(0,),
                    bounded=True),
             KVSpec("attn", per_entry_bytes=2048, layer_ids=(1,))]
    plan = plan_kv_groups(specs, block_size=64)
    g = next(g for g in plan.groups if g.stream_name == "state")
    for n in (1, 64, 65, 131072):
        assert pages_per_request(g.block_size, g.window_size, n) == 1


def test_budget_sizing_uses_the_block():
    plan = _plan(_gpt_oss_streams(), pages=8, block_size=64)
    assert plan.page_id_bytes == plan.block_bytes
    assert plan.budget_bytes(8) == 8 * plan.block_bytes


def test_stacked_views_alias_the_attached_caches():
    """stacked_views()[c][i] must be the very memory attach() hands layer i."""
    plan = _plan([KVStream("attention", layers=tuple(range(4)),
                           components=_kv())], pages=3, block_size=64)
    stacked = plan.stacked_views(0)
    stub = _StubMPK()
    for layer in range(4):
        got = plan.attach(stub, layer)
        for c in ("k", "v"):
            a, b = stacked[c][layer], got[f"{c}_cache"]
            assert a.data_ptr() == b.data_ptr() and a.stride() == b.stride()
    stacked["k"][2, 1, 5].fill_(7)
    assert torch.all(plan.attach(_StubMPK(), 2)["k_cache"][1, 5] == 7)


# ── unpaged (FLAT) models: Inkling, the DFlash draft ──────────────────────

def _inkling_like():
    kv = _kv(heads=4, dim=128)
    return [KVStream("local_attention", layers=(0, 1, 3), components=kv,
                     kind=KVMode.FLAT),
            KVStream("global_attention", layers=(2,), components=_kv(8, 128),
                     kind=KVMode.FLAT)]


def test_all_flat_model_has_zero_groups_and_flat_storage():
    """Inkling: every stream FLAT -> no group, no page table, no pool bytes,
    but each layer still gets its [capacity, *entry] cache from the plan."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = build_kv_cache(_inkling_like(), kv_budget="64MiB",
                              max_seq_length=256, device="cpu", verbose=False)
    assert plan.groups == () and plan.page_id_bytes == 0
    got = plan.attach(_StubMPK(), 2)
    assert "group_id" in got and got["group_id"] is None
    assert tuple(got["k_cache"].shape) == (256, 8, 128)
    assert plan.describe().startswith("KV cache: no paged stream")


def test_flat_draft_beside_a_paged_target():
    """DFlash: a FLAT draft next to a paged target; the target is planned
    exactly as without the draft, and the draft lives outside the pool."""
    target = [KVStream("attention", layers=tuple(range(4)), components=_kv())]
    draft = [KVStream("dflash_draft", layers=(4, 5), components=_kv(),
                      kind=KVMode.FLAT)]
    alone = _plan(target, pages=8, block_size=64, max_seq_length=256)
    both = _plan(target + draft, pages=8, block_size=64, max_seq_length=256)
    assert both.block_bytes == alone.block_bytes
    assert len(both.groups) == len(alone.groups) == 1
    assert both.flat_bytes == 2 * 256 * 2048
    stub = _StubMPK()
    assert both.attach(stub, 4)["group_id"] is None
    assert both.attach(stub, 0)["group_id"] == 0


def test_three_buckets_and_a_split_state_class():
    """Three buckets (bounded state, window, full): every one is planned.
    Under a block that holds only part of the states, the state bucket is
    packed greedily by layer: as few groups as fit, every state once."""
    specs = [KVSpec("state", per_entry_bytes=1 << 20,
                    layer_ids=tuple(range(0, 24, 2)), bounded=True),
             KVSpec("swa", per_entry_bytes=2048,
                    layer_ids=tuple(range(1, 17, 2)), window_size=4096),
             KVSpec("full", per_entry_bytes=2048, layer_ids=(17, 19, 21, 23))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = plan_kv_groups(specs, block_size=64)
        plan = plan_kv_groups(specs, block_size=64, block_bytes=8 << 20)
    assert {g.stream_name for g in default.groups} == {"state", "swa", "full"}
    states = [g for g in plan.groups if g.stream_name == "state"]
    assert len(states) == 2          # 12 MiB of state in 8 MiB blocks
    assert sorted(m.layer_id for g in states for m in g.members) == \
        list(range(0, 24, 2))
    for g in plan.groups:
        assert g.used_bytes <= plan.block_bytes


def test_full_caches_set_the_block_and_fill_it():
    """The full-lifetime class decides the block: B is a multiple of the full
    caches' page, so they waste nothing at any context length, and they
    always form one group. DeepSeek-V4-shaped: among the multiples, the one
    that wastes least per request is the full caches' smallest legal page
    (128 tokens, as the c128 cache requires), with the window cache split
    into blocks of that size; it beats the old cap-driven choice (one window
    group beside the full caches at 512 tokens)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(_dsv4_specs(), block_size=64)
        old = plan_kv_groups(_dsv4_specs(), block_size=64,
                             block_bytes=4 * plan.block_bytes)
    full = [g for g in plan.groups if g.window_size == 0]
    assert len(full) == 1
    assert full[0].block_size == 128 and full[0].used_bytes == plan.block_bytes
    assert growing_waste(plan) == 0.0
    assert _request_waste(plan) < _request_waste(old)


def test_least_waste_block_splits_a_large_state_class():
    """Kimi-Linear (HF config: 20 KDA layers, 7 MLA layers at 4, 8, ..., 27,
    1-indexed): states of 2.07 MiB beside MLA pages of 1,152 B per token. A
    block holding all states would need thousands of MLA tokens per page,
    whose last page costs far more than it saves; one state per block (320
    tokens) makes 21 groups and wastes more. The least waste is four states
    per block: 1,088 MLA tokens per page and 6 groups."""
    mla_layers = (3, 7, 11, 15, 19, 23, 26)
    kda_layers = tuple(i for i in range(27) if i not in mla_layers)
    specs = [KVSpec("kda", per_entry_bytes=2170880, layer_ids=kda_layers, bounded=True),
             KVSpec("mla", per_entry_bytes=1152, layer_ids=mla_layers)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(specs, block_size=64)
        one_state = plan_kv_groups(specs, block_size=64, block_bytes=5 * 7 * 64 * 1152)
        capped = plan_kv_groups(specs, block_size=64, max_tokens_per_page=256)
    mla = next(g for g in plan.groups if g.stream_name == "mla")
    assert mla.block_size == 1088 and mla.used_bytes == plan.block_bytes
    kda = [g for g in plan.groups if g.stream_name == "kda"]
    assert [len(g.members) for g in kda] == [4] * 5
    assert sorted(m.layer_id for g in kda for m in g.members) == list(kda_layers)
    assert len(one_state.groups) == 21
    assert _request_waste(plan) < _request_waste(one_state)
    # a caller's cap still bounds the full pages
    assert all(g.block_size <= 256 for g in capped.groups
               if g.block_size < BOUNDED_BLOCK_SIZE)


def test_min_tokens_per_page_raises_the_full_page():
    """gpt-oss-shaped: 12 window layers (128 tokens) and 12 full layers of
    equal entries. The window class is no larger than the full class, so the
    only candidate is the smallest block (64-token full pages). A floor of
    256 tokens moves the full caches to 256-token pages, still filling every
    block exactly, and the window group scales with them."""
    win = tuple(range(0, 24, 2))
    full = tuple(range(1, 24, 2))
    specs = [KVSpec("sliding", per_entry_bytes=4096, layer_ids=win, window_size=128),
             KVSpec("full", per_entry_bytes=4096, layer_ids=full)]
    base = plan_kv_groups(specs, block_size=64)
    big = plan_kv_groups(specs, block_size=64, min_tokens_per_page=256)
    t_full = lambda p: next(g.block_size for g in p.groups if not g.window_size)
    assert t_full(base) == 64 and t_full(big) == 256
    assert big.block_bytes == 4 * base.block_bytes
    assert growing_waste(big) == 0.0
    assert all(g.used_bytes == big.block_bytes for g in big.groups)
    # unset is the default plan; a floor above the cap or with block_bytes is refused
    assert plan_kv_groups(specs, block_size=64, min_tokens_per_page=None) == base
    for kw in (dict(min_tokens_per_page=512, max_tokens_per_page=256),
               dict(min_tokens_per_page=256, block_bytes=base.block_bytes)):
        try:
            plan_kv_groups(specs, block_size=64, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")


def test_window_class_larger_than_the_full_class():
    """Gemma-3-shaped: 52 window layers (1,024 tokens) and 10 full layers of
    equal entries. Fitting the whole window class in one block needs 5.2 full
    pages, rounded up to 6, leaving 13% of every window block empty; the
    planner instead keeps the full caches' smallest page and packs the window
    layers ten to a block, which wastes far less per request."""
    loc = tuple(i for i in range(62) if i % 6 != 5)
    glob = tuple(i for i in range(62) if i % 6 == 5)
    specs = [KVSpec("local", per_entry_bytes=8192, layer_ids=loc, window_size=1024),
             KVSpec("global", per_entry_bytes=8192, layer_ids=glob)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(specs, block_size=64)
        one_group = plan_kv_groups(specs, block_size=64,
                                   block_bytes=6 * 10 * 64 * 8192)
    full = [g for g in plan.groups if g.window_size == 0]
    assert len(full) == 1 and full[0].block_size == 64
    assert _request_waste(plan) < 0.5 * _request_waste(one_group)


def test_block_bytes_override():
    specs = _dsv4_specs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(specs, block_size=64, block_bytes=1 << 20)
    assert plan.block_bytes == 1 << 20
    for g in plan.groups:
        assert g.used_bytes <= plan.block_bytes
    try:
        plan_kv_groups(specs, block_size=64, block_bytes=20000)
    except ValueError:
        pass
    else:
        raise AssertionError("a block below the largest page must be refused")


def test_layer_larger_than_block_is_packed_cache_by_cache():
    """A Mamba-like layer (1 MiB SSM state + 64 KiB conv state) under a
    block that holds the SSM state but not both: the bucket is packed per
    cache, so the three small conv states share one block."""
    specs = [KVSpec("ssm", per_entry_bytes=1 << 20, layer_ids=(0, 1, 2),
                    bounded=True),
             KVSpec("conv", per_entry_bytes=1 << 16, layer_ids=(0, 1, 2),
                    bounded=True),
             KVSpec("attn", per_entry_bytes=2048, layer_ids=(3,))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = plan_kv_groups(specs, block_size=64,
                              block_bytes=int(1.03 * (1 << 20)))
    conv = [g for g in plan.groups if g.stream_name == "conv"]
    assert len(conv) == 1 and len(conv[0].members) == 3


def _dsv4_specs():
    return [
        KVSpec("swa", per_entry_bytes=585, layer_ids=tuple(range(43)),
               window_size=128),
        KVSpec("c4", per_entry_bytes=585, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
        KVSpec("c128", per_entry_bytes=584, layer_ids=tuple(range(21, 41)),
               compress_ratio=128),
        KVSpec("idx", per_entry_bytes=135, layer_ids=tuple(range(0, 21)),
               compress_ratio=4),
    ]
