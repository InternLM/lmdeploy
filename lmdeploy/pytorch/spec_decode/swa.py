# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 local-only prefill windows.

Absolute token positions never wrap.
"""

from dataclasses import dataclass

import torch

PAGE = 64
WINDOW = 2048
PAGES = 34  # unaligned window + current verifier and next query


@dataclass(frozen=True)
class Ring:
    """Draft ring geometry.

    The constants above are the default geometry and the fallback for code paths that have no cache config, such as
    focused unit tests. Runtime consumers take the ring from the cache config so the scheduler, every worker and the
    executor address the same pages, including in a separate process.
    """
    page: int = PAGE
    window: int = WINDOW
    pages: int = PAGES


DEFAULT_RING = Ring()


def pool_from(cache_config):
    """Return the admitted pool published with the cache config, if any."""
    return getattr(cache_config, 'draft_swa', None)


def ring_from(cache_config) -> Ring:
    """Return the geometry published with the cache config."""
    pool = pool_from(cache_config)
    return pool.ring() if pool is not None else DEFAULT_RING


@dataclass(frozen=True)
class Pool:
    """Draft ring geometry and slot count admitted by ``validate``."""
    slots: int
    page: int
    window: int
    pages: int

    def ring(self) -> Ring:
        return Ring(self.page, self.window, self.pages)


@dataclass(frozen=True)
class WindowRow:
    runtime: int
    start: int
    end: int
    source: int = -1
    destination: int = -1
    boundary: int = 0
    aliases: tuple | None = None
    copies: tuple = ()
    writes: tuple = ()
    snapshot: tuple = ()
    window: int = WINDOW

    def __post_init__(self):
        if not (self.runtime > 0 and 0 <= self.start < self.end):
            raise ValueError('Invalid draft runtime window')
        if self.destination >= 0 and not self.start < self.boundary <= self.end:
            raise ValueError('Checkpoint outside submitted prefill')
        if self.destination >= 0 and self.destination in (self.runtime, self.source):
            raise ValueError('Cannot overwrite a bound source')

    def intervals(self):
        """Disjoint ranges to project, in input order."""
        tail = max(self.start, self.end - self.window)
        if self.destination < 0:
            return [(tail, self.end)]
        left = max(self.start, self.boundary - self.window)
        if self.boundary >= tail:
            return [(left, self.end)]
        return [(left, self.boundary), (tail, self.end)]


def bind_rows(owner, banks, histories, lengths, sources, checkpoints, ring=None):
    """IDs come from the final compact transaction.

    Slots follow its physical holds, never trie nodes.
    """
    if ring is None:
        ring = owner.draft_pages.ring if owner.draft_pages is not None else DEFAULT_RING
    rows = []
    for bank, h, n, src, ref in zip(banks, histories, lengths, sources, checkpoints, strict=True):
        if src >= 0 and (bank.input_ref is None or bank.input_ref.unit_id != src or bank.input_ref.boundary != h):
            raise ValueError('Draft restore must match compact input identity')
        offset = owner.capacity.request_slots
        rows.append(
            WindowRow(
                bank.auxiliary_id,
                h,
                h + n,
                offset + owner.draft_window_id(bank.input_ref) if src >= 0 else -1,
                offset + owner.draft_window_id(ref) if ref else -1,
                ref.boundary if ref else 0,
                window=ring.window,
            )
        )
        if owner.draft_pages is not None:
            source = owner._check_reference(bank.input_ref) if src >= 0 else None
            target = owner._check_reference(ref) if ref else None
            rows[-1] = plan_cow(rows[-1], owner.draft_pages, bank, source, target)
    return tuple(rows)


def remap(inputs, slots, aliases=None, ring=DEFAULT_RING):
    """Translate only draft paged history; RoPE positions are absolute and
    explicit."""
    pages, page = ring.pages, ring.page
    h = inputs.history_lengths
    first = (h - ring.window).clamp_min(0) // page
    table = (first[:, None] + torch.arange(pages, device=h.device)) % pages
    table = (table + slots.long()[:, None] * pages).to(torch.int32)
    if aliases is not None:
        logical = first[:, None] + torch.arange(pages, device=h.device)
        tags, pages_ = aliases[slots.long()[:, None], logical % pages].unbind(-1)
        table = torch.where(tags == logical, pages_.int(), table)
    positions = inputs.target_position_ids
    if positions is None:
        width = getattr(inputs, 'max_q_seqlen', 8)
        seq_lens = getattr(inputs, 'seq_length', None)
        input_ids = getattr(inputs, 'input_ids', None)
        if input_ids is not None and seq_lens is not None and input_ids.numel() != h.numel() * width:
            from ..model_inputs import StepContext
            _, positions = StepContext.get_mask_and_position_ids(inputs)
        else:
            positions = (h[:, None] + torch.arange(width, device=h.device)).reshape(1, -1)
    return inputs.clone(
        history_lengths=h - first * page,
        block_offsets=table,
        target_position_ids=positions,
        max_kv_seqlen=pages * page,
        sum_kv_seqlen=h.numel() * pages * page,
        draft_windows=None,
    )


def _indices(slot, positions, ring=DEFAULT_RING):
    return slot * ring.pages + (positions // ring.page) % ring.pages, positions % ring.page


def materialize(model, cache, hidden, positions, rows, ring=DEFAULT_RING):
    """Project union once.

    Copy old rows before overwriting any runtime pages.
    """
    page, window = ring.page, ring.window
    if not rows or sum(r.end - r.start for r in rows) != hidden.size(0):
        raise ValueError('A host prefill plan is required for every real draft row')
    take, writes, copies = [], [], []
    cursor = selected = 0
    for row in rows:
        a, b, c = row.start, row.end, row.boundary
        old = row.source if row.source >= 0 else row.runtime
        for slot, end in ((row.destination, c), (row.runtime, b)):
            if slot >= 0 and slot != old and end - window < a:
                copies.append((old, slot, max(0, end - window), a))
        for lo, hi in row.intervals():
            take.append((cursor + lo - a, cursor + hi - a))
            for slot, end in ((row.destination, c), (row.runtime, b)):
                left, right = max(lo, end - window), min(hi, end)
                if slot >= 0 and left < right:
                    writes.append((slot, left, right, selected + left - lo))
            selected += hi - lo
        cursor += b - a

    def span(lo, hi):
        return torch.arange(lo, hi, device=hidden.device)

    idx = torch.cat([span(lo, hi) for lo, hi in take])
    # The model owns projection and RoPE; the plan only binds pages.
    kv, rope = model.context_kv_project(hidden.index_select(0, idx), positions.flatten().index_select(0, idx))
    head_dim = cache[0][0].size(-1)
    kv = kv.view(selected, len(cache), 2, -1, head_dim)
    # All source reads precede fresh writes, including an interior checkpoint
    # whose left context would be overwritten by the final window.
    if rows[0].aliases is not None:
        single = len(rows) == 1 and len(rows[0].copies) == 1
        if single:
            from ..kernels.cuda.swa_tail import copy_tail
            copy_tail(cache, rows[0].copies[0])
        row = rows[0]
        direct = len(rows) == 1 and row.destination < 0 and row.end - row.start <= window
        if direct:
            # All newly projected rows belong to the private ring, even across wrap.
            copy_idx = None
            if not single and row.copies:
                copy_idx, _ = cow_indices(rows, hidden.device, ring=ring)
            targets = [(_indices(row.runtime, span(row.start, row.end), ring), slice(None))]
        else:
            copy_idx, write_idx = cow_indices(rows, hidden.device, single, ring)
        if copy_idx is not None:
            src, dst = copy_idx
            old, new = (src // page, src % page), (dst // page, dst % page)
            for pair in cache:
                for data in pair:
                    data[new] = data[old]
        if not direct:
            src, dst = write_idx
            targets = [((dst // page, dst % page), src)]
        copies = []
    else:
        targets = [(_indices(slot, span(lo, hi), ring), slice(start, start + hi - lo))
                   for slot, lo, hi, start in writes]
    for src, dst, lo, hi in copies:
        pos = span(lo, hi)
        old, new = _indices(src, pos, ring), _indices(dst, pos, ring)
        for pair in cache:
            for data in pair:
                data[new] = data[old]
    for i, ((kc, vc), layer) in enumerate(zip(cache, model.layers, strict=True)):
        attn = layer.self_attn
        k, v = kv[:, i].unbind(1)
        k = attn.apply_k_rope(attn.apply_k_norm(k), rope)
        for target, source in targets:
            kc[target] = k[source]
            vc[target] = v[source]
    return selected


def validate(cache, target, spec):
    """Accept any all-sliding draft stack; the pool geometry comes from the
    model and cache, not from a checkpoint identity.

    Returns the admitted pool. Callers publish ``Pool.page/window/pages`` in the cache config so every process consumes
    the same ring instead of a process-global default.
    """
    from ..disagg.config import EngineRole
    from .dflash_utils import supports_draft_decode

    cap = cache.compact_state_capacity
    if (
        spec is None
        or spec.method != 'dflash'
        or not cache.enable_prefix_caching
        or (cache.kv_transfer_config is not None and not getattr(cache, 'use_mooncake_store', False))
        or cache.role != EngineRole.Hybrid
        or cache.dcp != 1
        or cache.num_cpu_blocks
        or cache.kernel_block_size != cache.block_size
        or ((cache.prefix_cache_decode_save_first or cache.prefix_cache_decode_state_interval)
            and not supports_draft_decode(cache, spec))
        or cap is None
        or cap.runtime_is_auxiliary
        or cap.checkpoint_budget <= 0
    ):
        raise ValueError('Draft SWA needs an all-sliding compact draft with fused KV')
    cfg = spec.model_config.hf_config
    layers = list(getattr(cfg, 'layer_types', ()) or ())
    page = int(cache.block_size)
    window = int(getattr(cfg, 'sliding_window', 0) or 0)
    if (
        not layers
        or any(name != 'sliding_attention' for name in layers)
        or page <= 0
        or window <= 0
        or window % page
        or not 1 < spec.num_speculative_tokens + 1 <= page
    ):
        raise ValueError('Unsupported SWA layer layout')
    # Request banks own slots [0, request_slots); paired draft windows are the
    # checkpoint budget, so the pool covers request_slots + checkpoint_budget.
    slots = cap.request_slots + cap.checkpoint_budget
    return Pool(slots, page, window, window // page + 2)


def page_layout(boundary, aliases, ring=DEFAULT_RING):
    """Immutable full pages to reuse for one checkpoint boundary.

    A checkpoint's partial last page is never shared.
    """
    first = max(0, boundary - ring.window) // ring.page
    stop = (boundary + ring.page - 1) // ring.page
    return {i: aliases.get(i) if (i + 1) * ring.page <= boundary else None for i in range(first, stop)}


def decode_plan(pages, unit, bank, ring=None):
    """Share inherited immutable pages and freeze only mutable ring pages."""
    ring = ring or pages.ring
    if unit.boundary % ring.page:
        raise ValueError('Decode checkpoint must be page aligned')
    source, dest = [], []
    for logical, dst in unit.pages.items():
        shared = bank.aliases.get(logical)
        if shared is not None:
            if dst != shared:
                pages.drop((dst, ))
                unit.pages[logical] = shared
                pages.retain((shared, ))
        else:
            source.append(bank.auxiliary_id * ring.pages + logical % ring.pages)
            dest.append(dst)
    pad = [-1] * (ring.window // ring.page - len(dest))
    return tuple(source + pad + dest + pad)


def plan_cow(row, pool, bank, source, target, ring=None):
    """Assign full pages once.

    A checkpoint's partial last page is never writable.
    """
    from dataclasses import replace

    ring = ring or (pool.ring if pool is not None else DEFAULT_RING)
    page, pages, window = ring.page, ring.pages, row.window
    a, b, c = row.start, row.end, row.boundary
    old = source.pages if source else bank.aliases
    saved = target.pages if target else {}
    aliases, copies, writes = {}, [], []

    def private(p):
        return row.runtime * pages + p % pages

    def fill(p, dst, end):
        lo = max(p * page, end - window)
        hi = min((p + 1) * page, end)
        src = old.get(p, private(p))
        if lo < a and src != dst:
            if source and p not in old:
                raise ValueError('Incomplete frozen history')
            copies.append((src, dst, lo, min(hi, a)))
        if a < hi:
            writes.append((dst, max(lo, a), hi))

    for p, dst in saved.items():
        if (p + 1) * page <= a and p in old:
            if dst != old[p]:
                pool.drop((dst,))
                saved[p] = old[p]
                pool.retain((old[p],))
        else:
            fill(p, dst, c)

    for p in range(max(0, b - window) // page, (b + page - 1) // page):
        if (p + 1) * page <= c and p in saved:
            aliases[p] = saved[p]
        elif (p + 1) * page <= a and p in old:
            aliases[p] = old[p]
        else:
            fill(p, private(p), b)
    return replace(row, aliases=tuple(aliases.items()), copies=tuple(copies),
                   writes=tuple(writes), snapshot=tuple(saved.items()))


def upload(data, device):
    return torch.tensor(data, dtype=torch.long, pin_memory=device.type == 'cuda').to(device, non_blocking=True)


def install_aliases(table, rows):
    # The absolute tag prevents an old immutable page from being selected
    # on wraparound. Decode only writes private pages, including query scratch.
    count = table.size(1)
    updates = []
    for row in rows:
        tags = [[-1, 0] for _ in range(count)]
        for logical, page in row.aliases:
            tags[logical % count] = [logical, page]
        updates.append(tags)
    ids = upload([r.runtime for r in rows], table.device)
    table.index_copy_(0, ids, upload(updates, table.device))


def cow_indices(rows, device, skip_copy=False, ring=DEFAULT_RING):
    # Compress each partial or complete page to a single host descriptor.
    # Expansion stays on device; no masked_select or variable-length readback.
    page = ring.page
    copies, writes, cursor = [], [], 0
    for row in rows:
        for src, dst, lo, hi in row.copies:
            copies.append((src * page + lo % page, dst * page + lo % page, hi - lo))
        intervals = row.intervals()
        for dst, lo, hi in row.writes:
            offset = cursor
            for left, right in intervals:
                if left <= lo and hi <= right:
                    writes.append((offset + lo - left, dst * page + lo % page, hi - lo))
                    break
                offset += right - left
            else:
                raise ValueError('SWA write outside projection')
        cursor += sum(right - left for left, right in intervals)

    def expand(plans):
        if not plans:
            return None
        # Fixed-size output even for partial pages.
        flat = []
        count = 0
        for src, dst, n in plans:
            flat.append((src - count, dst - count, n))
            count += n
        offsets = upload(flat, device)
        ids = torch.repeat_interleave(offsets[:, 2], output_size=count)
        pos = torch.arange(count, device=device)
        src, dst = (offsets[ids, :2] + pos[:, None]).unbind(-1)
        return src, dst

    return None if skip_copy else expand(copies), expand(writes)


def freeze_decode(cache, plan, accepted, ring=DEFAULT_RING):
    """Same GPU mask, stream and completion ticket as the linear-state copy."""
    from ..kernels.cuda.copy_cache import _copy_cache_blocks_kernel
    count = ring.window // ring.page
    if plan.shape[0] != 4 + 2 * count:
        raise ValueError('Missing paired SWA decode pages')
    src, dst = plan[4:].chunk(2)
    mask = ((dst >= 0) & accepted[None, :]).flatten()
    src, dst = src.flatten(), dst.flatten()
    for pair in cache:
        for data in pair:
            # The allocator interleaves pages across K/V and layers.
            # Copy the page payload only, not the gap to the next page.
            if not data[0].is_contiguous():
                raise ValueError('Expected dense SWA page payload')
            size = data[0].numel() * data.element_size()
            stride = data.stride(0) * data.element_size()
            _copy_cache_blocks_kernel[((size + 4095) // 4096, 1, src.numel())](
                data.view(torch.uint8), src, dst, mask, 0, stride, size, True, 4096, num_warps=8)
