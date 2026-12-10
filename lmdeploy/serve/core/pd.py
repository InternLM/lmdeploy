# Copyright (c) OpenMMLab. All rights reserved.
"""Internal HTTP contract between the PD router and serving endpoints."""

from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool, ValidationError

from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError


class PDRequest(BaseModel):
    with_cache: StrictBool = False
    preserve_cache: StrictBool = False
    pd_prefill: StrictBool = False
    migration_request: MigrationRequest | None = None


def parse_pd_request(body: dict) -> dict:
    """Validate control fields and retain the typed migration for
    GenerationConfig."""
    try:
        request = PDRequest.model_validate(body)
    except ValidationError as error:
        raise RequestError(ErrorCode.INVALID_REQUEST, str(error)) from error
    migration = request.migration_request
    if request.pd_prefill and (not request.with_cache or not request.preserve_cache
                               or migration is not None or body.get('stream')):
        raise RequestError(ErrorCode.INVALID_REQUEST,
                           'pd_prefill requires with_cache=true, preserve_cache=true, stream=false and no migration.')
    if migration is not None and migration.handoff is not None:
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
