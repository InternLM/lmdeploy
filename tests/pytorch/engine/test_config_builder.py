# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
from lmdeploy.pytorch.disagg.config import EngineRole

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerConfig


def _build_configs(**kwargs):
    config = ConfigBuilder.update_engine_config(PytorchEngineConfig(
        max_batch_size=8, enable_prefill_delayer=True, **kwargs))
    misc = ConfigBuilder.build_misc_config(config)
    engine = SimpleNamespace(engine_config=config, cache_config=ConfigBuilder.build_cache_config(config),
                             misc_config=misc, specdecode_config=None,
                             dist_config=ConfigBuilder.build_dist_config(config),
                             model_config=SimpleNamespace(use_mrope=False, enable_replayssm=False))
    return misc, InputsMakerConfig.from_engine(engine)


@pytest.mark.parametrize('ranks,ratio,expected', [
    (None, None, 8), (None, 0.26, 3), (None, 0.01, 1), (None, 1.0, 8), (2, 0.75, 2), (10, None, 8),
])
def test_prefill_delayer_resolution(ranks, ratio, expected):
    misc, inputs = _build_configs(dp=8, ep=8, prefill_delayer_min_trigger_ranks=ranks,
                                  prefill_delayer_queue_min_ratio=ratio, prefill_delayer_max_delay_passes=9,
                                  prefill_delayer_token_usage_low_watermark=0.25)
    assert inputs.dp == 8
    assert misc.enable_prefill_delayer and inputs.enable_prefill_delayer
    assert misc.prefill_delayer_min_trigger_ranks == inputs.prefill_delayer_min_trigger_ranks == expected
    assert inputs.prefill_delayer_max_delay_passes == 9
    assert inputs.prefill_delayer_token_usage_low_watermark == 0.25
    assert inputs.prefill_delayer_queue_min_ratio == ratio


@pytest.mark.parametrize('dp,ep,role', [(1, 1, EngineRole.Hybrid), (8, 1, EngineRole.Hybrid),
                                        (8, 8, EngineRole.Prefill), (8, 8, EngineRole.Decode)])
def test_prefill_delayer_disabled_after_topology_resolution(dp, ep, role):
    misc, inputs = _build_configs(dp=dp, ep=ep, role=role)
    assert inputs.dp == (1 if ep == 1 else dp)
    assert not misc.enable_prefill_delayer
    assert not inputs.enable_prefill_delayer
