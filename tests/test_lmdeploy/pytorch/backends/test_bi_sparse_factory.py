"""Execute the actual factory AST with CPU-only constructor sentinels."""

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

NEW = Path(__file__).resolve().parents[4]


class Base:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class Infer(Base):
    pass


def invoke(backend, policy):
    p = NEW / 'lmdeploy/pytorch/backends/cuda/attention/sparse_mla.py'
    fn = next(
        n
        for n in ast.parse(p.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'build_sparse_decode_impl'
    )
    globals_ = {
        '__name__': 'lmdeploy.pytorch.backends.cuda.attention.sparse_mla',
        '__package__': 'lmdeploy.pytorch.backends.cuda.attention',
        'FlashMLASparseImpl': Base,
        'is_batch_invariant_policy_enabled': lambda: policy,
    }
    module = types.ModuleType('lmdeploy')
    module.__path__ = []
    pytorch = types.ModuleType('lmdeploy.pytorch')
    pytorch.envs = types.SimpleNamespace(sparse_mla_backend=backend)
    derived = types.ModuleType('lmdeploy.pytorch.backends.cuda.attention.flashinfer_sparse')
    derived.FlashInferSparseMLAImpl = Infer
    with patch.dict(sys.modules, {'lmdeploy': module, 'lmdeploy.pytorch': pytorch, derived.__name__: derived}):
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(p), 'exec'), globals_)
        marker = object()
        result = globals_['build_sparse_decode_impl'](num_heads=8, head_size=576, scale=0.125, marker=marker)
        assert result.kwargs == dict(num_heads=8, head_size=576, scale=0.125, marker=marker)
        return type(result)


class FactoryPolicy(unittest.TestCase):
    def test_default_path_unchanged(self):
        for enabled in [False, True]:
            self.assertIs(invoke('flashmla', enabled), Base)

    def test_off_optin_preserved(self):
        self.assertIs(invoke('flashinfer', False), Infer)

    def test_bi_optin_keeps_verified_math(self):
        self.assertIs(invoke('flashinfer', True), Base)

    def test_tilelang_decode_unchanged(self):
        for enabled in [False, True]:
            self.assertIs(invoke('tilelang', enabled), Base)


if __name__ == '__main__':
    unittest.main()
