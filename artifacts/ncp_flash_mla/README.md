# NCP scaled FlashMLA wheel

The checked-in binary targets Hopper SM90a and BF16 dense paged attention on Linux x86-64 (single-token decode and multi-query append).
Tested with Python 3.12, torch 2.10.0+cu128 and nvcc 12.8. Upstream FlashMLA is
`0397728d511c4e3d94ea3a01d8dda8654525a611` and its CUTLASS submodule is
`147f5673d0c1c3dcf66f78d677fd647e4a020219`. The patch includes the dispatch,
per-head key scale, 16/32/64-position pages, package namespace and regression tests.
The model also uses 128/256-position physical payloads as contiguous 64-position
subpages. Existing FlashMLA installations use a different extension namespace.

The scaled interface accepts BF16 queries shaped `[batch, queries, heads, 576]`, one block table per request, and an optional contiguous CUDA int32 `query_lengths[batch]`. Valid queries are left-packed. With causal attention their right edge aligns to the visible KV length. To compute only the cached-prefix partial, supply the history lengths with `causal=False`. The output is a 512-dimensional weighted latent per query/head; LSE is FP32 in natural-log units. Padded and entirely masked scaled rows return zero and negative infinity. Reuse scheduling metadata across layers only for the same request ordering and KV lengths.

For scaled singleton decode, `prepare_ncp_decode_metadata(block_table, cache_seqlens, page_block_size)` returns a schedule shared by layers using the same page map. Supply the plan to `flash_mla_with_kvcache` with both page arguments set to None. Prepare separately for text and concept on every step. Under CUDA Graph, capture preparation and the consuming layers together so updated page IDs and lengths take effect on replay.

For a scaled append to one request, callers with a host-side visible KV length can pass `get_mla_metadata(kv_length_hint=visible_length)`. Include the suffix if it is part of the supplied KV. The hint selects split parallelism and its partial-result workspace. Device lengths determine the causal bound and outputs. Omit the hint to use the original split budget.

To rebuild in the target Python environment, run from the LMDeploy checkout:

```bash
lmdeploy_checkout="$PWD"
build_dir="$(mktemp -d)"
git clone --no-checkout https://github.com/vllm-project/FlashMLA.git "$build_dir/flashmla"
cd "$build_dir/flashmla"
git checkout --detach 0397728d511c4e3d94ea3a01d8dda8654525a611
git submodule update --init csrc/cutlass
test "$(git -C csrc/cutlass rev-parse HEAD)" = 147f5673d0c1c3dcf66f78d677fd647e4a020219
git apply "$lmdeploy_checkout/artifacts/ncp_flash_mla/scaled-decode.patch"
git apply "$lmdeploy_checkout/artifacts/ncp_flash_mla/hopper-operators.patch"
FLASH_MLA_DENSE_DECODE_ONLY=1 MAX_JOBS=3 NVCC_THREADS=2 python setup.py bdist_wheel
python -m pip install --no-index --no-deps --force-reinstall dist/ncp_flash_mla-*.whl
(cd "$build_dir" && python -I -m pytest -q --import-mode=importlib flashmla/tests/test_ncp_{dense_decode,multi_query,decode_metadata,schedule_hint,long_paged_decode,cached_projection_launch}.py flashmla/tests/test_joined_compact_history.py)
```

The SHA256 of the shipped wheel is `b4513bba3c26b3c02c687a42af1b8809bc79752d50081fca03deeb18cf743315`.

Use the [engine installation instructions](../../docs/en/advance/ncp.md#hopper-scaled-flashmla) to install the shipped wheel from the selected engine revision.
