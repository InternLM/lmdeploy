# Copyright (c) OpenMMLab. All rights reserved.
"""Host-side immutable SWA page leases.

No GPU length queries.
"""
from collections import Counter

from ..spec_decode.swa import DEFAULT_RING


class DraftPages:
    def __init__(self, start, count, ring=DEFAULT_RING):
        self.ring = ring
        self.free = list(reversed(range(start, start + count)))
        self.refs = Counter()
        self.pending = {}

    def retain(self, pages):
        self.refs.update(pages)

    def drop(self, pages):
        for p in pages:
            assert self.refs[p] > 0
            self.refs[p] -= 1
            if not self.refs[p]:
                del self.refs[p]
                self.free.append(p)

    def pages_needed(self, boundary, aliases=None):
        """New free pages required for one checkpoint after reusing aliases."""
        from ..spec_decode.swa import page_layout

        layout = page_layout(boundary, aliases or {}, self.ring)
        return sum(p is None for p in layout.values())

    def reserve(self, unit, boundary, aliases=None):
        """Lease pages for one checkpoint; the SWA planner picks the range."""
        from ..spec_decode.swa import page_layout

        layout = page_layout(boundary, aliases or {}, self.ring)
        if sum(p is None for p in layout.values()) > len(self.free):
            raise RuntimeError('Insufficient SWA page credits')
        unit.pages = {i: self.free.pop() if p is None else p for i, p in layout.items()}
        self.retain(unit.pages.values())

    def commit(self, access, banks, rows):
        # Transfer old bank pins to the submitted ticket. A bank can be
        # detached while a dependent consumer is still in flight.
        retired = []
        for bank, row in zip(banks, rows, strict=True):
            retired.extend(bank.aliases.values())
            bank.aliases = dict(row.aliases)
            self.retain(bank.aliases.values())
        self.pending[access.access_id] = retired

    def expire(self, access, banks, histories):
        """Retire bank aliases behind confirmed decode history.

        Pages drop immediately when no earlier access is in flight on that bank;
        otherwise they stay pinned on ``access`` until it completes in stream order.
        """
        immediate, deferred = [], []
        for bank, history in zip(banks, histories, strict=True):
            if not bank.aliases:
                continue
            first = max(0, int(history) - self.ring.window) // self.ring.page
            expired = [logical for logical in bank.aliases if logical < first]
            if not expired:
                continue
            in_flight = any(other is not access for other in bank.accesses)
            if in_flight and access is None:
                continue
            target = deferred if in_flight else immediate
            for logical in expired:
                target.append(bank.aliases.pop(logical))
        if immediate:
            self.drop(immediate)
        if deferred:
            self.pending.setdefault(access.access_id, []).extend(deferred)

    def complete(self, ticket):
        self.drop(self.pending.pop(ticket, ()))
