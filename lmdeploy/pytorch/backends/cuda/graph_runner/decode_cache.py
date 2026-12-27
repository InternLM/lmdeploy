# Copyright (c) OpenMMLab. All rights reserved.
from collections import OrderedDict, deque


class DecodeGraphCachePolicy:
    """Bound candidate history and admit recurring decode shapes into a
    worker's graph cache."""

    def __init__(self, capacity: int, min_uses: int):
        self.capacity = capacity
        self.min_uses = max(1, min_uses)
        # Only serving-time captures are evictable. Warmup graphs stay resident.
        self._resident: OrderedDict[tuple, int] = OrderedDict()
        self._candidates: OrderedDict[tuple, deque[int]] = OrderedDict()
        self._step = 0

    def hit(self, key: tuple):
        self._step += 1
        if key in self._resident:
            self._resident[key] = self._step
            self._resident.move_to_end(key)

    def admit(self, key: tuple, num_resident: int, warmup: bool) -> tuple[bool, tuple | None]:
        """Return whether to capture a miss and which resident graph it may
        replace."""
        self._step += 1
        if warmup or self.capacity <= 0:
            return num_resident < self.capacity, None

        history = self._candidates.get(key)
        if history is None:
            if len(self._candidates) == self.capacity:
                self._candidates.popitem(last=False)
            history = deque(maxlen=self.min_uses)
            self._candidates[key] = history
        self._candidates.move_to_end(key)
        history.append(self._step)
        if len(history) < self.min_uses:
            return False, None
        if num_resident < self.capacity:
            return True, None
        oldest = next(iter(self._resident), None)
        if oldest is not None and self._resident[oldest] < history[0]:
            return True, oldest
        return False, None

    def captured(self, key: tuple, warmup: bool):
        self._candidates.pop(key, None)
        if not warmup:
            self._resident[key] = self._step

    def evicted(self, key: tuple):
        del self._resident[key]

    def clear(self):
        self._resident.clear()
        self._candidates.clear()
        self._step = 0
