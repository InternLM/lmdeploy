"""Shared model-hub resolver for opt-in W4A16 golden-gate suites."""

from __future__ import annotations


def model_dir(repo_id: str) -> str:
    """Resolve ``repo_id`` through the model hub selected by the
    environment."""
    from lmdeploy.utils import get_model

    return get_model(repo_id)
