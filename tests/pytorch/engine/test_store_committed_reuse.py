import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.engine.model_agent import agent as m
from lmdeploy.serve.openai.protocol import UpdateWeightsFromDistributedRequest


class TestCommittedStoreReuse:
    @staticmethod
    def agent():
        a = m.BaseModelAgent.__new__(m.BaseModelAgent)
        extra = {'rl_weight_versioning': True, 'rl_share_across_engines': True, 'weight_version': 'committed-v1'}
        a.cache_config = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector='MooncakeStoreConnector', kv_role='kv_both', kv_connector_extra_config=extra
            )
        )
        a.kv_connector = None
        a.pd_runtime = None
        a.memdecode_agent = None
        a._rl_store_needs_commit = False
        a.dist_config = SimpleNamespace(world_size=1, dp=1)
        a.dist_ctx = SimpleNamespace(rank=0, cpu_group=None)
        a.state = SimpleNamespace(is_sleeping=False, to_sleep=asyncio.Event())
        model = torch.nn.Linear(2, 2)
        a.patched_model = SimpleNamespace(get_model=lambda: model)
        a.spec_agent = SimpleNamespace(get_model=lambda: None)
        a.shutdown_kv_connector = Mock()
        a.reset_graph_runner = Mock()
        a.reset_runtime_state = Mock()
        a.all_context = nullcontext
        return a, extra

    def test_level1_reuse_keeps_committed_version_then_refresh_advances(self, monkeypatch):
        a, extra = self.agent()
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        before = {k: v.clone() for k, v in a.patched_model.get_model().state_dict().items()}
        runtime = a.pd_runtime = Mock()
        asyncio.run(a.sleep(1, weight_version='committed-v1'))
        runtime.close.assert_called_once_with()
        assert a.pd_runtime is None
        assert extra['weight_version'] == 'committed-v1' and not a._rl_store_needs_commit
        assert all(torch.equal(v, a.patched_model.get_model().state_dict()[k]) for k, v in before.items())
        a._advance_rl_store_weight_version(version='refresh-v2')
        assert extra['weight_version'] == 'refresh-v2'

    @pytest.mark.parametrize('level,pending', [(2, False), (1, True)])
    def test_reuse_rejects_discarded_or_uncommitted_weights(self, level, pending):
        a, extra = self.agent()
        a._rl_store_needs_commit = pending
        with pytest.raises((ValueError, RuntimeError)):
            asyncio.run(a.sleep(level, weight_version='committed-v1'))
        a.shutdown_kv_connector.assert_not_called()
        assert extra['weight_version'] == 'committed-v1'

    def test_nccl_schema_keeps_final_version(self):
        req = UpdateWeightsFromDistributedRequest(
            names=[], dtypes=[], shapes=[], group_name='g', finished=True, weight_version='v2'
        )
        assert req.weight_version == 'v2' and req.model_dump()['weight_version'] == 'v2'

    @pytest.mark.parametrize('version', ['wrong-version', ''])
    def test_mismatched_version_does_not_change_weights_or_namespace(self, version):
        a, extra = self.agent()
        with pytest.raises((ValueError, RuntimeError)):
            asyncio.run(a.sleep(1, weight_version=version))
        a.shutdown_kv_connector.assert_not_called()
        assert extra['weight_version'] == 'committed-v1'


def _exercise_live_receiver(rank, rendezvous):
    """Use a real CPU broadcast with the same sender/receiver ordering as
    NCCL."""
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        a, extra = TestCommittedStoreReuse.agent()
        extra['rl_share_across_engines'] = False
        model = a.patched_model.get_model()
        model.weight.data.fill_(1.)
        model.load_weights = lambda weights: model.weight.data.copy_(dict(weights)['weight'])
        a._split_updated_weights = lambda weights: (weights, [])
        a._model_update_group = {'g': dist.group.WORLD}
        a.state.is_sleeping = True
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
            patch.setattr(torch.cuda, 'synchronize', lambda: None)
            for fmt, active, finished in [(None, True, True), ('flattened_bucket', True, True),
                                          (None, False, False), (None, False, True)]:
                if rank == 0:
                    value = torch.full((2, 2), 7.)
                    if fmt:
                        value = m.FlattenedTensorBucket(named_tensors=[('weight', value)]).get_flattened_tensor()
                    dist.broadcast(value, src=0)
                else:
                    a.kv_connector = object() if active else None
                    req = UpdateWeightsFromDistributedRequest(names=['weight'], dtypes=['float32'], shapes=[[2, 2]],
                                                              group_name='g', load_format=fmt, finished=finished,
                                                              weight_version='v2' if finished else None)
                    ok, msg = a.update_weights_from_distributed(req)
                    assert ok == (not active), msg
                    assert (model.weight == (1. if active else 7.)).all()
                    assert a.can_reuse_weight_version('committed-v1') == active
                    assert a.can_reuse_weight_version('v2') == (not active and finished)
                    if not active and not finished:
                        with pytest.raises(RuntimeError, match='successful Store weight commit'):
                            asyncio.run(a.sleep(1, 'committed-v1'))
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_live_store_drains_broadcast_without_writing_and_partial_update_blocks_reuse(tmp_path):
    """Both trainer and receiver finish even when the Store rejects the
    update."""
    if not torch.distributed.is_gloo_available():
        pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_exercise_live_receiver, args=((tmp_path / 'gloo').as_uri(),), nprocs=2)
