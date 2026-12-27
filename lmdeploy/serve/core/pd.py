# Copyright (c) OpenMMLab. All rights reserved.
"""Internal HTTP contract between the PD router and serving endpoints."""

from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool, ValidationError

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.serve.core.async_engine import AsyncEngine
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError


class PDRequest(BaseModel):
    with_cache: StrictBool = False
    preserve_cache: StrictBool = False
    pd_prefill: StrictBool = False
    migration_request: MigrationRequest | None = None


def parse_pd_request(body: dict, engine: AsyncEngine, *, allow_legacy: bool = False,
                     expanded_image_ids: list[int] | None = None) -> dict:
    """Validate PD admission before creating a session.

    Only Chat and Completions expose the legacy cache ownership contract.
    """
    try:
        request = PDRequest.model_validate(body)
    except ValidationError as error:
        raise RequestError(ErrorCode.INVALID_REQUEST, str(error)) from error
    migration = request.migration_request
    if request.pd_prefill and (not request.with_cache or not request.preserve_cache
                               or migration is not None or body.get('stream')):
        raise RequestError(ErrorCode.INVALID_REQUEST,
                           'pd_prefill requires with_cache=true, preserve_cache=true, stream=false and no migration.')
    if not allow_legacy:
        if not request.pd_prefill and (request.with_cache or request.preserve_cache):
            raise RequestError(ErrorCode.INVALID_REQUEST,
                               'with_cache and preserve_cache require pd_prefill on this endpoint.')
        if migration is not None and migration.handoff is None and not migration.is_dummy_prefill:
            raise RequestError(ErrorCode.INVALID_REQUEST, 'Migration requires a v4 PD handoff on this endpoint.')
    if request.pd_prefill or migration is not None:
        role = EngineRole.Prefill if request.pd_prefill else EngineRole.Decode
        engine_config = engine.backend_config
        if not isinstance(engine_config, PytorchEngineConfig) or engine_config.role != role:
            raise RequestError(ErrorCode.INVALID_REQUEST, f'This PD request requires a PyTorch {role.name} worker.')
    # The legacy path supplies only the first token, even for dummy prefill.
    if migration is not None and migration.handoff is None and engine.speculative_config is not None:
        raise RequestError(ErrorCode.INVALID_REQUEST,
                           'Speculative decoding requires a v4 PD handoff with draft token IDs.')
    if migration is not None and migration.handoff is not None:
        if expanded_image_ids is not None:
            spans = migration.handoff.multimodal_spans
            if not spans or expanded_image_ids != migration.prompt_token_ids:
                raise RequestError(ErrorCode.INVALID_REQUEST,
                                   'Expanded input_ids must match the multimodal Prefill handoff prompt_token_ids.')
            images = body.get('image_data')
            image_count = len(images) if isinstance(images, list) else int(images is not None)
            if len(spans) != image_count or any(span.modality != 'image' for span in spans):
                raise RequestError(ErrorCode.INVALID_REQUEST,
                                   'Expanded image_data requires one Prefill image span per submitted image.')
        if (migration.prompt_token_ids is not None
                and len(migration.prompt_token_ids) != migration.handoff.prompt_token_count):
            raise RequestError(ErrorCode.INVALID_REQUEST,
                               'prompt_token_ids must match the handoff prompt_token_count.')
        if migration.handoff.multimodal_spans and migration.prompt_token_ids is None:
            raise RequestError(ErrorCode.INVALID_REQUEST,
                               'Multimodal PD requires the expanded prompt_token_ids from Prefill.')
    return dict(request)


def prefill_response(handoff: dict | None, prompt_token_ids: list[int], prompt_text: str | None = None) -> JSONResponse:
    """Return router-only metadata without interpreting a partial model
    answer."""
    if handoff is None:
        raise RequestError(ErrorCode.INTERNAL_ERROR, 'Prefill did not publish a PD handoff.')
    response = dict(pd_handoff=handoff, prompt_token_ids=prompt_token_ids)
    if prompt_text is not None:
        response['prompt_text'] = prompt_text
    # Avoid FastAPI traversing the expanded prompt a second time.
    return JSONResponse(response)
