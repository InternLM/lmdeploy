"""CPU dispatch tests; GPU visual/model numerics are a separate required
gate."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def visual_forward():
    import lmdeploy

    path = Path(lmdeploy.__file__).parent / 'pytorch/models/glm5_next.py'
    cls = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'Glm5NextVisionModel'
    )
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    ns = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(path), 'exec'), ns)
    return ns['forward']


@pytest.mark.parametrize('order', [[0, 1, 2], [2, 0, 1], [1, 2, 0]])
def test_visual_item_shapes_values_and_output_order_are_batch_independent(order):
    images = [torch.arange(8).reshape(4, 2), torch.arange(16).reshape(8, 2), torch.arange(24).reshape(12, 2)]
    grids = [torch.tensor([[1, 2, 2]]), torch.tensor([[2, 2, 2]]), torch.tensor([[1, 2, 6]])]
    calls = []

    def encode(pixels, grid):
        calls.append((pixels.clone(), grid.clone()))
        # Deliberately batch-shape dependent leaf, to expose packed execution.
        return pixels + pixels.shape[0]

    model = SimpleNamespace(enable_batch_invariant=True, _forward_image=encode)
    fn = visual_forward()
    reference = [fn(model, p, g) for p, g in zip(images, grids)]
    calls.clear()
    actual = fn(model, torch.cat([images[i] for i in order]), torch.cat([grids[i] for i in order]))
    assert torch.equal(actual, torch.cat([reference[i] for i in order]))
    assert len(calls) == 3
    for (pixels, grid), i in zip(calls, order):
        assert torch.equal(pixels, images[i]) and torch.equal(grid, grids[i])


def test_bi_off_retains_original_packed_call():
    calls = []
    model = SimpleNamespace(enable_batch_invariant=False, _forward_image=lambda p, g: calls.append((p, g)))
    pixels = torch.ones(8, 2)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]])
    visual_forward()(model, pixels, grid)
    assert len(calls) == 1 and calls[0][0] is pixels and calls[0][1] is grid


@pytest.mark.parametrize(
    'grid,patches',
    [
        (torch.empty(0, 3, dtype=torch.long), 0),
        (torch.tensor([[1, 0, 2]]), 0),
        (torch.tensor([[1, 2, 2]]), 3),
        (torch.tensor([1, 2, 2]), 4),
    ],
)
def test_invalid_grids_are_rejected_before_collectives(grid, patches):
    def fail(*args):
        pytest.fail('invalid grid reached visual collective')

    model = SimpleNamespace(enable_batch_invariant=True, _forward_image=fail)
    with pytest.raises(ValueError):
        visual_forward()(model, torch.ones(patches, 2), grid)


def test_full_vlm_constructor_no_longer_requires_language_only():
    import lmdeploy

    path = Path(lmdeploy.__file__).parent / 'pytorch/models/glm5_next.py'
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == 'Glm5NextForConditionalGeneration'
    )
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    assert not any(isinstance(n, ast.Attribute) and n.attr == 'language_model_only' for n in ast.walk(fn))
    assert 'dtype != torch.bfloat16' in ast.unparse(fn)
