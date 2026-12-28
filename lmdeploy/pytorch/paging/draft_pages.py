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

    def complete(self, ticket):
        self.drop(self.pending.pop(ticket, ()))
