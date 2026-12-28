# Copyright (c) OpenMMLab. All rights reserved.
"""Small canonical V4.1 checkpoints for CPU loader and transaction tests."""
import torch


def checkpoint_tensors(model, *, dense=False):
    """Create every logical field, including unpacked merged projections and
    packed FP4 experts."""
    params = dict(model.named_parameters())
    args = model.args
    block = getattr(model.layers[0].attn.wq_a_wkv, 'block_size', 1)
    for name in sorted(model.expected_checkpoint_weight_names()):
        key = name
        if key.startswith('mtp.'):
            _, stage, rest = key.split('.', 2)
            key = f'layers.{stage}.{rest}'
            if rest.startswith(('main_norm.', 'main_proj.', 'norm.', 'markov_head.', 'confidence_head.')):
                key = rest.replace('markov_head.embed.', 'markov_head.markov_w1.').replace(
                    'markov_head.head.', 'markov_head.markov_w2.')
        if '.ffn.experts.' in key:
            rows, cols = ((args.dim, args.moe_inter_dim) if '.w2.' in key else (args.moe_inter_dim, args.dim))
            if key.endswith('.weight'):
                yield name, torch.full((rows, cols // 2), 17, dtype=torch.int8)
            else:
                yield name, torch.full((rows, cols // 32), 127, dtype=torch.uint8)
            continue
        scale = key.endswith('.scale')
        if scale and dense:
            continue
        field = key.rsplit('.', 1)[0]
        if field.endswith('.attn.wo_a'):
            shape = (args.o_groups * args.o_lora_rank, args.n_heads * args.head_dim // args.o_groups)
        elif field.endswith('.attn.wq_a'):
            shape = (args.q_lora_rank, args.dim)
        elif field.endswith('.attn.wkv'):
            shape = (args.head_dim, args.dim)
        elif '.shared_experts.' in field:
            shape = (args.dim, args.moe_inter_dim) if field.endswith('.w2') else (args.moe_inter_dim, args.dim)
        else:
            param = params[field + '.weight_scale_inv' if scale else key]
            dtype = torch.bfloat16 if dense and param.dtype == torch.float8_e4m3fn else param.dtype
            yield name, torch.ones_like(param, dtype=dtype)
            continue
        if scale:
            yield name, torch.ones(tuple(n // block for n in shape))
        else:
            dtype = torch.bfloat16 if dense or not model._is_quantized() else torch.float8_e4m3fn
            yield name, torch.ones(shape, dtype=dtype)


def build_tiny_model(draft, *, quantized=True):
    from lmdeploy.pytorch.models.patch import build_model_context

    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel, prepare_v41_dspark_hf_config
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from tests.pytorch.model.test_deepseek_v41_dspark import _make_tiny_v41_bundled_hf_config
    from tests.pytorch.models.test_deepseek_v41_model import _build_ctx_for_config, _make_tiny_v41_config

    if draft:
        cfg = prepare_v41_dspark_hf_config(_make_tiny_v41_bundled_hf_config(dspark_n_routed_experts=4,
                                                                           quantized=quantized))
    else:
        cfg = _make_tiny_v41_config(num_layers=2, quantized=quantized)
    ctx = _build_ctx_for_config(cfg, enable_deterministic=True)
    if draft:
        ctx.spec_model_ctx = SpecModelBuildContext(target_aux_hidden_state_layers=(5, 6, 7),
                                                   speculative_mask_token_id=254)
    cls = DeepseekV41DSparkModel if draft else DeepseekV41ForCausalLM
    with build_model_context(ctx):
        return cls(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
