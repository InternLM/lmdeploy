# Load S3 safetensors with Run:ai Model Streamer 0.17.0

LMDeploy's PyTorch engine streams safetensors weights from `s3://` paths with the
official `runai-model-streamer[s3]==0.17.0` release. Install the optional extra:

```bash
pip install 'lmdeploy[runai-streamer]'
```

The CUDA and Ascend A3 release images install the Run:ai dependencies from
`requirements/runai_streamer.txt`. For a custom S3 serving image, install the
PyTorch build for your device before installing the serving and Run:ai requirements:

```bash
pip install -r requirements/serve.txt -r requirements/runai_streamer.txt
pip install --no-deps /path/to/lmdeploy.whl
```

Run:ai loads weights at startup. [Checkpoint Engine](checkpoint_engine.md)
receives weight updates while a service is running. This feature adds no model
architecture or speculative decoding method.

| Item                       | Support                                                                                               |
| -------------------------- | ----------------------------------------------------------------------------------------------------- |
| Backend                    | PyTorch                                                                                               |
| Source                     | S3-compatible object storage, `s3://` URI                                                             |
| Format                     | Single-file or indexed sharded safetensors; PyTorch `.bin` is unsupported                             |
| Multi-GPU                  | Each rank reads its own required tensors; 4-GPU GLM-5.3-Flash serving was verified                    |
| Multi-node                 | Ray workers cache metadata on their own node; end-to-end serving is not yet verified                  |
| Run:ai distributed loading | `false`: each rank reads weights; `true`: Run:ai shares reads across GPU ranks; TP=2 serving verified |

## S3 configuration

Use the normal AWS credential chain for private buckets. For an anonymous
S3-compatible endpoint, for example:

```bash
export RUNAI_STREAMER_S3_ENDPOINT=https://s3.example.com
export AWS_DEFAULT_REGION=us-east-1
export RUNAI_STREAMER_S3_UNSIGNED=1
export RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0
export AWS_EC2_METADATA_DISABLED=true

lmdeploy serve api_server s3://my-bucket/my-model \
  --backend pytorch \
  --load-format runai_streamer \
  --model-loader-extra-config '{"distributed":false,"concurrency":4,"memory_limit":0}'
```

Omit `RUNAI_STREAMER_S3_UNSIGNED` for a private bucket. Ray forwards endpoint,
region, and Run:ai settings, but does not copy AK/SK or session tokens into its
runtime environment. For multi-GPU or multi-node private buckets, make a role or
credential file available to every worker. Keep credentials out of model paths
and launch commands. `AWS_ENDPOINT_URL_S3` and `AWS_ENDPOINT_URL` are also
accepted as endpoint settings. `RUNAI_STREAMER_S3_ENDPOINT` is mapped only to
`AWS_ENDPOINT_URL_S3` for boto3 metadata requests, leaving STS unaffected.
Metadata discovery requires `ListBucket` and `GetObject`. Cache freshness
checks require `ListBucket` even on a cache hit. Indexed weight loading uses
the shard names in `model.safetensors.index.json` without a separate weight listing.
Unindexed weight loading reads only the root `model.safetensors`. Choose
concurrency for your S3 endpoint and workload; `4` above is an example, not a
limit. For anonymous access outside EC2,
`AWS_EC2_METADATA_DISABLED=true` avoids unnecessary instance-metadata probes;
omit it when credentials come from an instance role.

S3 paths select the PyTorch Run:ai loader automatically, so `--load-format` is
optional. LMDeploy defaults to `distributed=false` when it is omitted. With
`distributed=false`, each rank streams to CPU. With
`distributed=true`, Run:ai streams to CUDA and shares reads across ranks in
the GPU process group. Both modes pass `owned=True`, so model loaders can
retain or modify yielded tensors. The `concurrency` and `memory_limit`
options are applied to the loading worker only for that stream, then its prior
environment is restored. TP=2 S3 serving with
`distributed=true` was verified with Qwen3-1.7B and concurrency 8. All ranks
must submit the same shard order; the loader preserves that order in this mode.
The same options are available in Python:

```python
from lmdeploy import PytorchEngineConfig, pipeline

pipe = pipeline('s3://my-bucket/my-model', backend_config=PytorchEngineConfig(
    model_loader_extra_config={'distributed': False, 'concurrency': 4, 'memory_limit': 0}))
```

## Metadata cache and draft weights

LMDeploy caches configuration, tokenizer files, and the safetensors index in
`<system temporary directory>/lmdeploy_runai` by default. Set
`LMDEPLOY_RUNAI_CACHE_DIR` to choose another location. The cache key uses the
effective S3 endpoint, URI, and a signature of the remote metadata objects;
the directory keeps the model name for chat-template matching. Each S3 startup
checks object ETags, sizes, and modification times without downloading weights.
If metadata changes at the same URI, LMDeploy creates a new cache directory and
retains the old one for running services. Old versions can be removed when no
service uses them. Use versioned or immutable model prefixes to avoid reading
weights from different revisions during a concurrent update. Passing a cache
directory directly skips the S3 freshness check and requires the recorded S3
endpoint to match the current endpoint. If you change endpoints or have an older
cache without a recorded endpoint, pass the original `s3://` URI to prepare a
cache for the current endpoint. Ray workers prepare metadata
in their own cache; a shared cache is optional.

For indexed checkpoints, built-in DeepSeek, GLM, Qwen3.5, and Hy3 MTP drafts
select their own tensors and indexed shards instead of reading all target
weights again. An unindexed single-file checkpoint cannot use this selection.
DeepSeek-V4.1-Flash and its bundled DSpark draft are not added by this PR.

Run:ai 0.17.0 has an [upstream-reported rank-discovery deadlock](https://github.com/dsx-ai-factory/model-streamer/pull/303):
in a distributed process group, a non-distributed read can hang if only some
ranks call `stream_files` while others wait elsewhere. This is independent of
the `concurrency` setting; a single-rank S3 read with `concurrency=1` completed
in our H200 test. This PR pins the requested official 0.17.0 release; validate
any asymmetric multi-rank loading before production use. A separate S3 draft
with TP=1 and target TP>1 is rejected before worker startup because only the
target leader would load it.
