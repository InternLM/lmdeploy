# Copyright (c) OpenMMLab. All rights reserved.
"""Weight update status shared across worker RPCs and the scheduler."""
from typing import NamedTuple


class WeightUpdateRejected(NamedTuple):
    """A normal (success, message) response with proof that no write
    started."""
    success: bool
    message: str


def reduce_worker_status(results, op_name):
    """Aggregate per-worker boolean status and error messages across ranks."""
    successes, messages = zip(*results)
    if all(successes):
        if all(isinstance(result, WeightUpdateRejected) for result in results):
            return WeightUpdateRejected(True, messages[0])
        return True, messages[0]
    message = ' | '.join(f'rank{idx}: {message}' for idx, message in enumerate(messages))
    message = f'{op_name}: {message}'
    # A single writer (or a legacy worker without a proof) invalidates the
    # old model even when another rank rejected before loading its bucket.
    if all(isinstance(result, WeightUpdateRejected) for result in results):
        return WeightUpdateRejected(False, message)
    return False, message
