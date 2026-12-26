# Copyright (c) OpenMMLab. All rights reserved.
"""Resolve test models from the shared Hugging Face cache before going online."""

import os

import huggingface_hub as hub
from huggingface_hub import constants
from huggingface_hub.errors import LocalEntryNotFoundError

_METADATA = ['*.json', '*.py', '*.txt', '*.model', '*.jinja', '*.tiktoken', '*.vocab', '*.bpe']


def _snapshot(repo_id: str, **filters) -> str:
    # A local snapshot directory can contain just a tokenizer or an interrupted
    # download. The Hub checks the requested files only when it has a cached tree.
    if constants.HF_HUB_OFFLINE:
        return hub.snapshot_download(repo_id, local_files_only=True, **filters)
    if hasattr(hub, 'get_cached_repo_tree'):
        try:
            hub.get_cached_repo_tree(repo_id)
            return hub.snapshot_download(repo_id, local_files_only=True, **filters)
        except (hub.errors.CachedRepoTreeNotFoundError, LocalEntryNotFoundError):
            pass
    return hub.snapshot_download(repo_id, **filters)


def cached_metadata(repo_id: str) -> str:
    """Fetch tokenizer, processor and configuration files without model weights."""
    return _snapshot(repo_id, allow_patterns=_METADATA, ignore_patterns=['*.index.json'])


def cached_model(repo_id: str) -> str:
    """Apply the same weight selection as lmdeploy.utils.get_model."""
    if any(os.getenv(key, '').lower() == 'true' for key in ('LMDEPLOY_USE_MODELSCOPE', 'LMDEPLOY_USE_OPENMIND_HUB')):
        return repo_id
    return _snapshot(repo_id, ignore_patterns=['*.pth'])


def vl_metadata(repo_id: str) -> str:
    """Keep the VL template tests' optional model hubs."""
    if os.getenv('LMDEPLOY_USE_MODELSCOPE', 'False').lower() == 'true':
        from modelscope import snapshot_download
    elif os.getenv('LMDEPLOY_USE_OPENMIND_HUB', 'False').lower() == 'true':
        from openmind_hub import snapshot_download
    else:
        return cached_metadata(repo_id)
    return snapshot_download(repo_id, allow_patterns=['*.json', '*.py', '*.txt', '*.model', '*.jinja'])
