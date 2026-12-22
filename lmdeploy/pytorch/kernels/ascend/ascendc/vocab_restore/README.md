# Ascend 910C vocabulary restore

From the repository root with the CANN environment active, run

```sh
bash lmdeploy/pytorch/kernels/ascend/ascendc/vocab_restore/build.sh
```

Place `libvocab_restore.so` next to `__init__.py`. Build before starting the server. The library is cached for the lifetime of the worker. The tested target is Ascend910_93, CANN 9.2.1, dav-2201.

Set `LMDEPLOY_ASCEND_VOCAB_MASK_SORT=1` to opt in. Use LMDEPLOY_ASCEND_VOCAB_RESTORE=auto (default) for the native path with a sort fallback. Set it to ascendc to require the library on eligible 154880-wide NPU batches or sort to force the previous implementation. LMDEPLOY_ASCEND_VOCAB_MASK_SORT=0 disables both optimized paths. Explicitly bounded Top-k batches keep the sparse writeback.

Only call this kernel from the full-sort path. Each row of int64 indices must be a complete permutation produced by sorting the original FP32 logits on the current stream. The filtered scores may replace elements with negative infinity. Arbitrary indices or modifications to other scores are unsupported. No global index validation is performed. There is no second sort and no external workspace.

Each AIV owns one row at a time. The 190624-byte unified buffer holds 154880 byte flags, 19360 packed mask bytes, and 16384 bytes for reused DMA tiles. The midpoint is only a fill heuristic. Each differing group is always applied. The final pass repurposes the packed area as comparison and select scratch. No inter-core or inter-rank communication is needed.

Run the regression suite on a 910C after building.

```sh
python3 -m pytest -q tests/pytorch/ascend/test_vocab_mask_sort.py tests/pytorch/ascend/hardware/test_ascend_vocab*.py --run-ascend-hardware
```
