# Copyright (c) OpenMMLab. All rights reserved.
"""Partition ReplaySSM request slots for direct Mooncake prompt transfer."""
from lmdeploy.pytorch.consts import (
    GDN_CONV_STATE_CACHE_NAME,
    GDN_REPLAY_CHECKPOINT_CACHE_NAME,
    GDN_REPLAY_CURSOR_CACHE_NAME,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)

_REQUIRED = {GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME}
_TAILS = {GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE}


def split_replay_state(specs):
    """Group prompt-end fields together, keeping all replay history and cursors
    local."""
    names = {spec.name for spec in specs}
    if not _REQUIRED.issubset(names) or GDN_REPLAY_CURSOR_CACHE_NAME not in names:
        raise ValueError('ReplaySSM PD requires convolution, recurrent checkpoint and cursor state.')
    if names & _TAILS and not _TAILS.issubset(names):
        raise ValueError('ReplaySSM PD requires both KPool tails.')
    prompt = _REQUIRED | _TAILS
    return (tuple(spec for spec in specs if spec.name in prompt),
            tuple(spec for spec in specs if spec.name not in prompt))
