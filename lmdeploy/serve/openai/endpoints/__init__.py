# Copyright (c) OpenMMLab. All rights reserved.
"""OpenAI and LMDeploy endpoint router assembly."""
from __future__ import annotations

from .router import MANAGEMENT_API_MODES, create_openai_router

__all__ = ['MANAGEMENT_API_MODES', 'create_openai_router']
