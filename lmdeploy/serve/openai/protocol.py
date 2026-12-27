# Copyright (c) OpenMMLab. All rights reserved.
# Modified from
# https://github.com/lm-sys/FastChat/blob/168ccc29d3f7edc50823016105c024fe2282732a/fastchat/protocol/openai_api_protocol.py
import time
from typing import Any, Literal

import shortuuid
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, SerializeAsAny


class ErrorResponse(BaseModel):
    """Error responses."""
    message: str
    type: str
    code: int
    param: str | None = None
    object: str = 'error'


class ModelPermission(BaseModel):
    """Model permissions."""
    id: str = Field(default_factory=lambda: f'modelperm-{shortuuid.random()}')
    object: str = 'model_permission'
    created: int = Field(default_factory=lambda: int(time.time()))
    allow_create_engine: bool = False
    allow_sampling: bool = True
    allow_logprobs: bool = True
    allow_search_indices: bool = True
    allow_view: bool = True
    allow_fine_tuning: bool = False
    organization: str = '*'
    group: str | None = None
    is_blocking: bool = False


class ModelCard(BaseModel):
    """Model cards."""
    id: str
    object: str = 'model'
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = 'lmdeploy'
    root: str | None = None
    parent: str | None = None
    permission: list[ModelPermission] = []


class ModelList(BaseModel):
    """Model list consists of model cards."""
    object: str = 'list'
    data: list[ModelCard] = []


class PromptTokensDetails(BaseModel):
    """Prompt token usage details."""

    cached_tokens: int = 0


class CompletionTokensDetails(BaseModel):
    """Completion token usage details.

    Mirrors the OpenAI ``completion_tokens_details`` object. ``reasoning_tokens``
    counts tokens generated as part of the model's reasoning process. The
    remaining fields are reserved OpenAI slots for future use and default to
    ``None`` (not populated by lmdeploy today).
    """

    reasoning_tokens: int = 0
    accepted_prediction_tokens: int | None = None
    rejected_prediction_tokens: int | None = None
    audio_tokens: int | None = None


class UsageInfo(BaseModel):
    """Usage information."""
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: int | None = 0
    prompt_tokens_details: PromptTokensDetails | None = None
    completion_tokens_details: CompletionTokensDetails | None = None

    @classmethod
    def build(cls,
              prompt_tokens: int,
              completion_tokens: int,
              cached_tokens: int = 0,
              reasoning_tokens: int | None = None) -> 'UsageInfo':
        """Build OpenAI-compatible usage with prefix-cache details.

        ``reasoning_tokens`` is only populated when the engine exposes a
        reasoning token count; otherwise ``completion_tokens_details`` is left
        ``None``. Individual endpoints determine whether ``None`` fields are
        serialized as ``null`` or omitted.
        """
        completion_tokens_details = (CompletionTokensDetails(
            reasoning_tokens=reasoning_tokens) if reasoning_tokens is not None else None)
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
            completion_tokens_details=completion_tokens_details,
        )


class Function(BaseModel):
    """Function descriptions."""
    description: str | None = Field(default=None, examples=[None])
    name: str
    parameters: dict[str, Any] | None = None


class Tool(BaseModel):
    """Function wrapper."""
    type: str = Field(default='function', examples=['function'])
    function: Function


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""
    name: str


class ToolChoice(BaseModel):
    """The tool choice definition."""
    function: ToolChoiceFuncName
    type: Literal['function'] = Field(default='function', examples=['function'])


class AllowedTools(BaseModel):
    """Constrains the tools available to the model to a pre-defined set."""
    mode: Literal['auto', 'required']
    tools: list[dict[str, Any]]


class AllowedToolChoice(BaseModel):
    """Allowed tool choice definition."""
    type: Literal['allowed_tools'] = 'allowed_tools'
    allowed_tools: AllowedTools


class StreamOptions(BaseModel):
    """The stream options."""
    include_usage: bool | None = False


class JsonSchema(BaseModel):
    name: str
    # description is not used since it depends on model
    description: str | None = None
    # `schema` is a reserved field in Pydantic BaseModel
    # use alias since pydantic does not support the OpenAI key `schema`
    json_schema: dict[str, Any] | None = Field(default=None, alias='schema', examples=[None])
    # strict is not used
    strict: bool | None = False
    model_config = ConfigDict(serialize_by_alias=True)


class ResponseFormat(BaseModel):
    # regex_schema is extended by lmdeploy to support regex output
    type: Literal['text', 'json_object', 'json_schema', 'regex_schema']
    json_schema: JsonSchema | None = None
    regex_schema: str | None = None


# str for url/base64, base64 should be data:image/jpeg;base64, dict should be {'url': url/base64, 'options': ...}
ImageDataInputItem = str | dict
ImageDataFormat = ImageDataInputItem | list[ImageDataInputItem]


class ChatCompletionRequest(BaseModel):
    """Chat completion request."""
    model: str

    messages: list[dict[str, Any]] = Field(examples=[[{'role': 'user', 'content': 'hi'}]])
    temperature: float | None = None
    top_p: float | None = None
    tools: list[Tool] | None = Field(default=None, examples=[None])
    tool_choice: ToolChoice | AllowedToolChoice | Literal['auto', 'required', 'none'] = Field(
        default_factory=lambda data: 'auto' if data.get('tools') else 'none',
        examples=['none'],
        description='Defaults to auto when tools are present, otherwise none.',
    )
    parallel_tool_calls: bool | None = True
    logprobs: bool | None = False
    top_logprobs: int | None = None
    n: int | None = 1
    logit_bias: dict[str, float] | None = Field(default=None, examples=[None])
    max_completion_tokens: int | None = Field(
        default=None,
        examples=[None],
        description=('An upper bound for the number of tokens that can be generated for a completion, '
                     'including visible output tokens and reasoning tokens'),
    )
    max_tokens: int | None = Field(
        default=None,
        examples=[None],
        deprecated='max_tokens is deprecated in favor of the max_completion_tokens field',
    )
    stop: str | list[str] | None = Field(
        default=None,
        description=('Single-token stop strings are handled by the engine. The GLM token-ID chat parser also '
                     'supports multi-token stops in assistant content.'),
        examples=[None])

    stream: bool | None = False
    stream_options: StreamOptions | None = Field(default=None, examples=[None])
    presence_penalty: float | None = 0.0
    frequency_penalty: float | None = 0.0
    user: str | None = None
    reasoning_effort: Literal['low', 'medium', 'high', 'max'] | None = None
    response_format: ResponseFormat | None = Field(default=None, examples=[None])
    # additional argument of lmdeploy
    repetition_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    repetition_ngram_size: int = Field(default=0, ge=0)
    repetition_ngram_threshold: int = Field(default=0, ge=0)
    session_id: int | None = -1
    ignore_eos: bool | None = False
    skip_special_tokens: bool | None = True
    spaces_between_special_tokens: bool | None = True
    top_k: int | None = None
    seed: int | None = None
    min_new_tokens: int | None = Field(default=None, examples=[None])
    min_p: float | None = None
    enable_thinking: bool | None = Field(  # will be deprecated in the future
        default=None,
        validation_alias=AliasChoices('enable_thinking', AliasPath('extra_body', 'enable_thinking')),
    )
    return_token_ids: bool | None = Field(
        default=False,
        validation_alias=AliasChoices('return_token_ids', AliasPath('extra_body', 'return_token_ids')),
        description=('Return prompt_token_ids and generated output_ids. Streaming includes the complete prompt IDs '
                     'on each choice\'s first chunk and incremental output IDs on each chunk.'),
    )
    return_prompt_text: bool = Field(
        default=False,
        validation_alias=AliasChoices('return_prompt_text', AliasPath('extra_body', 'return_prompt_text')),
        description='Return the rendered prompt text used for generation.',
    )
    return_logprob: bool | None = False
    include_stop_str_in_output: bool | None = False
    # kwargs for chat template renderer
    chat_template_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=('Additional keyword args to pass to the template renderer. '
                     'Will be accessible by the chat template.'),
    )
    # kwargs for media IO
    media_io_kwargs: dict[str, Any] | None = Field(
        default=None,
        validation_alias=AliasChoices('media_io_kwargs', AliasPath('extra_body', 'media_io_kwargs')),
        description=('Additional kwargs to pass to the media IO processing, keyed by modality.'),
    )
    # kwargs for hf processor
    mm_processor_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=('Additional kwargs to pass to the HF processor'),
    )
    # Extended input fields from /generate endpoint.
    # input_ids and image_data are fallback inputs — they are only used when
    # messages is empty. When messages is non-empty, it takes priority.
    input_ids: list[int] | None = Field(
        default=None,
        description=('Token IDs as input. Only used when messages is empty. '
                     'Mutually exclusive with non-empty messages.'),
    )
    image_tokens_expanded: bool = Field(default=False, strict=True)
    image_data: ImageDataFormat | None = Field(
        default=None,
        examples=[None],
        description=('Image data for multimodal input. Only used alongside input_ids '
                     'when messages is empty. Mutually exclusive with non-empty messages. '
                     'Can be a URL/base64 string, a dict, or a list of these.'),
    )
    return_routed_experts: bool | None = Field(
        default=False,
        description=('Whether to return MoE routed expert indices in the response.'),
    )
    routed_experts_start_len: int = Field(
        default=0, ge=0, strict=True,
        validation_alias=AliasChoices('routed_experts_start_len', AliasPath('extra_body', 'routed_experts_start_len')),
        description='Absolute start position of returned routing rows; does not limit prefix caching.',
    )


class FunctionCall(BaseModel):
    """Function response."""
    name: str
    arguments: str


class ToolCall(BaseModel):
    """Tool call response."""
    id: str = Field(default_factory=lambda: f'chatcmpl-{shortuuid.random()}')
    type: Literal['function'] = 'function'
    function: FunctionCall


class ExtractedToolCallInformation(BaseModel):
    # modified from https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/entrypoints/openai/protocol.py#L1199
    # indicate if tools were called
    tools_called: bool
    # extracted tool calls
    tool_calls: list[ToolCall] | None = None
    # content - per OpenAI spec, content AND tool calls can be returned rarely
    # But some models will do this intentionally
    content: str | None = None


class ChatMessage(BaseModel):
    """Chat messages."""
    role: str
    content: str | None = None
    reasoning_content: str | None = Field(default=None, examples=[None])
    tool_calls: list[ToolCall] | None = Field(default=None, examples=[None])


class LogProbs(BaseModel):
    text_offset: list[int] = Field(default_factory=list)
    token_logprobs: list[float | None] = Field(default_factory=list)
    tokens: list[str] = Field(default_factory=list)
    top_logprobs: list[dict[str, float] | None] | None = None


class TopLogprob(BaseModel):
    token: str
    bytes: list[int] | None = None
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: list[int] | None = None
    logprob: float
    top_logprobs: list[TopLogprob]


class ChoiceLogprobs(BaseModel):
    content: list[ChatCompletionTokenLogprob] | None = None


class ChatCompletionResponseChoice(BaseModel):
    """Chat completion response choices."""
    index: int
    message: ChatMessage
    logprobs: ChoiceLogprobs | None = None
    output_token_logprobs: list[tuple[float, int]] | None = None
    finish_reason: Literal['stop', 'length', 'tool_calls', 'parse_error', 'error', 'abort'] | None = None
    output_ids: list[int] | None = None
    routed_experts: list[list[list[int]]] | str | None = None


class ChatCompletionResponse(BaseModel):
    """Chat completion response."""
    id: str = Field(default_factory=lambda: f'chatcmpl-{shortuuid.random()}')
    object: str = 'chat.completion'
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseChoice]
    prompt_token_ids: list[int] | None = None
    usage: UsageInfo
    # OpenAI shape placeholder. Request-side tier scheduling is not implemented;
    # the response reports ``None`` until scheduling is added.
    service_tier: str | None = None


class DeltaFunctionCall(BaseModel):
    name: str | None = None
    arguments: str | None = None


# a tool call delta where everything is optional
class DeltaToolCall(BaseModel):
    id: str | None = None
    type: Literal['function'] | None = 'function'
    index: int
    function: DeltaFunctionCall | None = None


class DeltaMessage(BaseModel):
    """Delta messages."""
    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[DeltaToolCall] | None = None


class ChatCompletionResponseStreamChoice(BaseModel):
    """Chat completion response stream choice."""
    index: int
    delta: DeltaMessage
    logprobs: ChoiceLogprobs | None = None
    output_token_logprobs: list[tuple[float, int]] | None = None
    output_ids: list[int] | None = None
    finish_reason: Literal['stop', 'length', 'tool_calls', 'parse_error', 'error', 'abort'] | None = None
    routed_experts: list[list[list[int]]] | str | None = None


class ChatCompletionStreamResponse(BaseModel):
    """Chat completion stream response."""
    id: str = Field(default_factory=lambda: f'chatcmpl-{shortuuid.random()}')
    object: str = 'chat.completion.chunk'
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseStreamChoice]
    prompt_token_ids: list[int] | None = None
    usage: UsageInfo | None = None


class CompletionRequest(BaseModel):
    """Completion request."""
    model: str
    prompt: str | list[Any]
    suffix: str | None = None
    temperature: float | None = None
    n: int | None = 1
    logprobs: int | None = None
    max_completion_tokens: int | None = Field(
        default=None,
        examples=[None],
        description=('An upper bound for the number of tokens that can be generated for a completion, '
                     'including visible output tokens and reasoning tokens'),
    )
    max_tokens: int | None = Field(
        default=None,
        examples=[None],
        deprecated='max_tokens is deprecated in favor of the max_completion_tokens field',
    )
    stop: str | list[str] | None = Field(default=None, examples=[None])
    stream: bool | None = False
    stream_options: StreamOptions | None = Field(default=None, examples=[None])
    top_p: float | None = None
    echo: bool | None = False
    presence_penalty: float | None = 0.0
    frequency_penalty: float | None = 0.0
    user: str | None = None
    # additional argument of lmdeploy
    repetition_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    repetition_ngram_size: int = Field(default=0, ge=0)
    repetition_ngram_threshold: int = Field(default=0, ge=0)
    session_id: int | None = -1
    ignore_eos: bool | None = False
    skip_special_tokens: bool | None = True
    spaces_between_special_tokens: bool | None = True
    top_k: int | None = None  # for opencompass
    seed: int | None = None
    min_p: float | None = None


class CompletionResponseChoice(BaseModel):
    """Completion response choices."""
    index: int
    text: str
    logprobs: LogProbs | None = None
    finish_reason: Literal['stop', 'length', 'tool_calls', 'error', 'abort'] | None = None


class CompletionResponse(BaseModel):
    """Completion response."""
    id: str = Field(default_factory=lambda: f'cmpl-{shortuuid.random()}')
    object: str = 'text_completion'
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionResponseChoice]
    usage: UsageInfo


class CompletionResponseStreamChoice(BaseModel):
    """Completion response stream choice."""
    index: int
    text: str
    logprobs: LogProbs | None = None
    finish_reason: Literal['stop', 'length', 'tool_calls', 'error', 'abort'] | None = None


class CompletionStreamResponse(BaseModel):
    """Completion stream response."""
    id: str = Field(default_factory=lambda: f'cmpl-{shortuuid.random()}')
    object: str = 'text_completion'
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionResponseStreamChoice]
    usage: UsageInfo | None = None


class EmbeddingsRequest(BaseModel):
    """Embedding request."""
    model: str = None
    input: str | list[str]
    user: str | None = None


class EmbeddingsResponse(BaseModel):
    """Embedding response."""
    object: str = 'list'
    data: list[dict[str, Any]]
    model: str
    usage: UsageInfo


class PoolingRequest(BaseModel):
    """Pooling request.

    Currently we follow vLLM API protocol,
    https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/protocol.py#L1174

    Notice that ideally we should reuse the input format of embedding API
    https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/protocol.py#L1174
    https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py#L383
    """
    model: str | None = None
    input: list[int] | list[list[int]] | str | list[str]
    encoding_format: Literal['float', 'base64'] = 'float'
    dimensions: int | None = None
    user: str | None = None


class PoolingResponse(BaseModel):
    """Pooling response."""
    id: str = Field(default_factory=lambda: f'pool-{shortuuid.random()}')
    object: str = 'list'
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = None
    data: list[dict[str, Any]]
    usage: UsageInfo


class PPLRequest(BaseModel):
    """Get perplexity request.

    The input may be raw text or token ids. Text is tokenized with
    ``tokenizer.encode`` (no chat template applied).
    """
    input: str | list[int]


class PPLResponse(BaseModel):
    """Get perplexity response.

    ``ppl`` is the perplexity (mean cross-entropy loss) of the input.
    """
    ppl: float


class EncodeRequest(BaseModel):
    """Encode request."""
    input: str | list[str]
    do_preprocess: bool | None = False
    add_bos: bool | None = True


class EncodeResponse(BaseModel):
    """Encode response."""
    input_ids: list[int] | list[list[int]]
    length: int | list[int]


class GenerateResponse(BaseModel):
    """Generate response."""
    text: str
    tokens: int
    input_tokens: int
    history_tokens: int
    finish_reason: Literal['stop', 'length', 'tool_calls', 'error', 'abort'] | None = None


class UpdateParamsRequest(BaseModel):
    """Update weights request."""
    serialized_named_tensors: str | list[str] | dict
    load_format: str | None = None  # 'flattened_bucket' or None
    finished: bool = False
    weight_version: str | None = Field(default=None, min_length=1)


class UpdateWeightsFromIPCRequest(BaseModel):
    """Receive checkpoint-engine CUDA IPC handles keyed by device UUID."""
    zmq_handles: dict[str, str]
    weight_version: str | None = Field(default=None, min_length=1)


class UpdateWeightsFromIPCStatus(BaseModel):
    """Readiness of the checkpoint-engine weight-update receiver."""
    ready: bool
    message: str
    backend: str | None = None
    device_type: str | None = None
    checkpoint_engine_version: str | None = None
    is_sleeping: bool = False
    sleeping_tags: list[str] = Field(default_factory=list)
    device_uuids: list[str] = Field(default_factory=list)
    worker_ranks: list[int] = Field(default_factory=list)


class InitWeightsUpdateGroupRequest(BaseModel):
    """Initialize a torch.distributed process group used to broadcast weights
    from an external trainer into the rollout engine."""
    master_address: str
    master_port: int
    rank_offset: int
    world_size: int
    group_name: str
    backend: str = 'nccl'


class UpdateWeightsFromDistributedRequest(BaseModel):
    """Receive weights through a previously initialized distributed group and
    load them into the running model."""
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    group_name: str
    load_format: str | None = None  # 'flattened_bucket' or None
    finished: bool = False  # trigger mod.update_weights() finalization when True

    # The trainer can already be broadcasting. Validate after receiving the bucket.
    weight_version: str | None = None


class DestroyWeightsUpdateGroupRequest(BaseModel):
    """Tear down a previously initialized weights-update process group."""
    group_name: str


# /generate input
class GenerateReqInput(BaseModel):
    session_id: int | None = -1
    prompt: str | None = None
    input_ids: list[int] | None = None
    image_tokens_expanded: bool = Field(default=False, strict=True)
    image_data: ImageDataFormat | None = None
    return_logprob: bool | None = None
    top_logprobs_num: int | None = None
    # 'flat' returns output top logprobs as base64 arrays, see GenerateReqFlatMetaOutput.
    top_logprobs_format: Literal['nested', 'flat'] = 'nested'
    logprob_start_len: int = Field(default=-1, ge=-1)
    max_tokens: int = 128
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None
    stream: bool | None = False
    temperature: float | None = None
    repetition_penalty: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    ignore_eos: bool | None = False
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    skip_special_tokens: bool | None = True
    spaces_between_special_tokens: bool | None = True
    include_stop_str_in_output: bool | None = False
    return_routed_experts: bool | None = False
    routed_experts_start_len: int = Field(default=0, ge=0, strict=True)
    repetition_ngram_size: int = Field(default=0, ge=0)
    repetition_ngram_threshold: int = Field(default=0, ge=0)
    # kwargs for media IO
    media_io_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=('Additional kwargs to pass to the media IO processing, keyed by modality.'),
    )
    # kwargs for hf processor
    mm_processor_kwargs: dict[str, Any] | None = Field(
        default=None,
        description=('Additional kwargs to pass to the HF processor'),
    )


class GenerateReqMetaOutput(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: dict[str, Any] | None = None
    output_token_logprobs: list[tuple[float, int]] | None = None  # (logprob, token_id)
    input_token_logprobs: list[tuple[float, int]] | None = None  # (logprob, token_id)
    output_top_logprobs: list[list[tuple[float, int]]] | None = None  # per-output-token top (logprob, token_id)
    input_top_logprobs: list[list[tuple[float, int]]] | None = None  # per-input-token top (logprob, token_id)
    routed_experts: list[list[list[int]]] | str | None = None  # (num_token, num_layer, topk_expert)


class GenerateReqFlatMetaOutput(GenerateReqMetaOutput):
    """Meta info of a ``top_logprobs_format='flat'`` request.

    With ``top_logprobs_num=k > 0``, the output top-k comes as base64 of
    little-endian ``[n, k]`` arrays instead of ``output_top_logprobs``. Row
    ``i`` belongs to entry ``i`` of ``output_token_logprobs`` and lists the k
    candidates in descending logprob order. The sampled token is not a column
    of its own (it is in ``output_token_logprobs``); it is also in its row when
    it ranks within the top k. The fields are null exactly when
    ``output_token_logprobs`` is. Each streamed chunk carries the rows of its
    own ``output_token_logprobs``, so concatenating chunks gives the full array.
    """
    output_top_logprobs_shape: list[int] | None = None  # [n, k]
    output_top_logprobs_ids_b64: str | None = None  # int32 '<i4'
    output_top_logprobs_b64: str | None = None  # float32 '<f4'


# /generate output
class GenerateReqOutput(BaseModel):
    text: str
    output_ids: list[int]
    # SerializeAsAny keeps the fields of GenerateReqFlatMetaOutput.
    meta_info: SerializeAsAny[GenerateReqMetaOutput]
    prompt_token_ids: list[int] | None = None

    def to_wire_json(self) -> str:
        # Exclude only the absent extension; serialize large scoring arrays directly to JSON.
        return self.model_dump_json(exclude={'prompt_token_ids'} if self.prompt_token_ids is None else None)


class AbortRequest(BaseModel):
    # Whether to abort all requests
    abort_all: bool = False
    # The finished reason data
    finished_reason: dict[str, Any] | None = None
    abort_message: str | None = None
    # The session ID to abort. If `abort_all` is True, this field is ignored.
    session_id: int | None = -1
