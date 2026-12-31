from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer


class _Buffer:

    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


def test_destroy_frees_every_buffer(monkeypatch):
    buffers = {name: _Buffer() for name in ('_buffer_common', '_buffer_low_latency', '_buffer_normal')}
    monkeypatch.setattr(DeepEPBuffer, '_explicitly_destroy', True)
    for name, buffer in buffers.items():
        monkeypatch.setattr(DeepEPBuffer, name, buffer)

    assert DeepEPBuffer.destroy()
    assert all(b.destroyed for b in buffers.values())
    assert all(getattr(DeepEPBuffer, name) is None for name in buffers)
    assert not DeepEPBuffer.destroy()
