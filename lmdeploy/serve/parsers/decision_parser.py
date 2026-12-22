# Copyright (c) OpenMMLab. All rights reserved.
"""Intern-Decision request adaptation using the engine's existing model
resources."""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from lmdeploy.intern_decision_encoding import (
    ANSWER_SYMBOLS,
    DECISION_TOKEN,
    OPTION_TOKEN,
    DecisionOutputError,
    build_answer_symbols,
    compile_row,
    decode_answers,
    noncausal_attention_policy,
    resolve_temperature,
    validate_noncausal_backend,
)
from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
from lmdeploy.model import HFChatTemplate
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.openai.decision_protocol import (
    MAX_CHOICES,
    DecisionInputImage,
    DecisionInputJSON,
    DecisionInputMessage,
    OpenAIDecisionRequest,
    OpenAIDecisionResponse,
    SystemoneRequest,
    SystemoneResponse,
)
from lmdeploy.serve.parsers.decision_assets import (
    image_content,
    image_sentinels,
    prepare_assets,
    prepare_decision_images,
    prepare_evidence,
)
from lmdeploy.serve.parsers.decision_limits import validate_limits

TASK_NAME = 'intern-decision'


def _systemone_confidence(answer: dict) -> float:
    probabilities = list(answer['probabilities'].values())
    count = len(probabilities)
    if count == 1:
        return 1.0
    maximum = max(probabilities)
    if answer['type'] == 'choice':
        confidence = (maximum - 1 / count) / (1 - 1 / count)
    else:
        # Score probabilities follow the zero-based criteria array order.
        mode = probabilities.index(maximum)
        spread = sum(probability * abs(index - mode) for index, probability in enumerate(probabilities))
        uniform_spread = sum(abs(index - (count - 1) / 2) for index in range(count)) / count
        confidence = 1 - spread / uniform_spread
    return max(0.0, min(1.0, confidence))


@dataclass(frozen=True)
class DecisionInput:
    """Engine input compiled from one decision request."""

    messages: list[dict]
    gen_config: GenerationConfig
    preprocess_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionContext:
    """Small immutable model metadata; tokenizer/processor ownership stays with
    the engine."""

    marker_id: int
    symbol_ids: Mapping[str, int]
    image_token_id: int | None
    temperature: float
    image_token: str | None = None
    symbols: tuple[str, ...] = tuple(ANSWER_SYMBOLS)
    max_noncausal_tokens: int | None = None
    reserve_option_token: bool = False


def validate_decision_config(backend_config, speculative_config=None) -> None:
    """Reject unsupported task settings before loading model resources."""
    validate_limits()
    if not isinstance(backend_config, PytorchEngineConfig):
        raise ValueError(f'{TASK_NAME} requires the PyTorch backend')
    if speculative_config is not None:
        raise ValueError(f'{TASK_NAME} does not support speculative decoding')
    if backend_config.role != EngineRole.Hybrid:
        raise ValueError(f'{TASK_NAME} requires the hybrid engine role')
    if backend_config.logprobs_mode not in (None, 'raw_logits'):
        raise ValueError(f'{TASK_NAME} requires logprobs_mode=None or "raw_logits"; '
                         'raw_logprobs can round away candidate score differences')


def _noncausal_token_limit(engine) -> int | None:
    """Apply the model's attention policy to the expanded prompt, including HF
    overrides."""
    runtime = getattr(engine, 'engine', None)
    model = getattr(runtime, 'model_config', None)
    config = model.hf_config if model is not None else engine.hf_cfg
    backend = engine.backend_config
    overrides = backend.hf_overrides or {}
    # MP engine proxies do not expose the resolved model configuration.
    if model is None and ('sage_decision_attention' in overrides or 'intern_decision_attention' in overrides):
        from lmdeploy.pytorch.config import override_hf_config
        config = deepcopy(config)
        override_hf_config(config, overrides)
    if noncausal_attention_policy(config) is None:
        return None
    validate_noncausal_backend(backend, device_type=backend.device_type, dcp=backend.dcp)
    return getattr(runtime, 'cache_config', backend).max_prefill_token_num


def create_decision_context(engine, model_path: str, *, temperature: float | None = None,
                            original_model_path: str | None = None) -> DecisionContext:
    """Check task capabilities once without loading another tokenizer or
    processor."""
    if engine.backend != 'pytorch':
        raise ValueError(f'{TASK_NAME} requires the PyTorch backend')
    validate_decision_config(engine.backend_config, engine.speculative_config)

    tokenizer = engine.tokenizer.model.model
    added_vocab = tokenizer.get_added_vocab()
    if DECISION_TOKEN not in added_vocab:
        raise ValueError('Checkpoint must include its trained decision tokenizer')
    if not tokenizer.chat_template:
        raise ValueError('Decision checkpoint must supply its trained chat template')

    marker_id = tokenizer.convert_tokens_to_ids(DECISION_TOKEN)
    if tokenizer.encode(DECISION_TOKEN, add_special_tokens=False) != [marker_id]:
        raise ValueError('Decision marker must encode to exactly one registered token')

    max_noncausal_tokens = _noncausal_token_limit(engine)
    if max_noncausal_tokens is not None:
        template = engine.prompt_processor.chat_template
        if not isinstance(template, HFChatTemplate) or template.tokenizer.chat_template != tokenizer.chat_template:
            raise ValueError('Bidirectional Decision requires the checkpoint HF chat template. Remove --chat-template.')
    active_symbols = build_answer_symbols(tokenizer, MAX_CHOICES)
    symbol_ids = {}
    for symbol in active_symbols:
        ids = tokenizer.encode(symbol, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'Answer symbol {symbol!r} must encode to exactly one token')
        symbol_ids[symbol] = ids[0]
    if len(set(symbol_ids.values())) != len(active_symbols) or marker_id in symbol_ids.values():
        raise ValueError('Answer symbols must have distinct token IDs, separate from the decision marker')

    vocab_size = getattr(engine.hf_cfg, 'text_config', engine.hf_cfg).vocab_size
    if any(not 0 <= token < vocab_size for token in [marker_id, *symbol_ids.values()]):
        raise ValueError('Decision tokenizer ids exceed the model vocabulary')

    vision = getattr(engine, 'vl_encoder', None)
    image_token = None
    if vision is not None:
        processor = vision.model.processor
        if not getattr(processor, 'chat_template', None):
            raise ValueError('Decision checkpoint must supply its trained processor chat template')
        # The visual processor tokenizes the rendered image prompt. Do not replace
        # its tokenizer while other requests may be using it.
        visual_tokenizer = processor.tokenizer
        for text, token in [(DECISION_TOKEN, marker_id), *symbol_ids.items()]:
            if visual_tokenizer.encode(text, add_special_tokens=False) != [token]:
                raise ValueError('Decision text and visual tokenizer mappings disagree')
        image_token = getattr(processor, 'image_token', None)
    elif '<|image_pad|>' in tokenizer.get_vocab():
        image_token = '<|image_pad|>'
    return DecisionContext(
        marker_id=marker_id,
        symbol_ids=MappingProxyType(symbol_ids),
        image_token_id=tokenizer.convert_tokens_to_ids(image_token) if image_token else None,
        temperature=resolve_temperature(model_path, temperature=temperature, original_model_path=original_model_path),
        image_token=image_token,
        symbols=active_symbols,
        max_noncausal_tokens=max_noncausal_tokens,
        reserve_option_token=OPTION_TOKEN in added_vocab,
    )


@dataclass(frozen=True)
class _QuestionMapping:
    """Request-owned wire values, separate from the checkpoint's string
    keys."""

    field: str
    kind: str
    name: str | None
    choice_keys: tuple[str, ...] = ()
    choice_values: tuple[str | bool, ...] = ()
    level_labels: tuple[str, ...] = ()


@dataclass
class _DecisionRow:
    """Compiler input adapted from validated OpenAI requests, not a wire
    schema."""

    state: Any
    questions: dict[str, dict[str, Any]]
    images: list[str]


class DecisionParser:
    """Per-request task input/output conversion without owning engine
    resources."""

    def __init__(self, request, context: DecisionContext):
        self._question_mappings = None
        self.systemone = isinstance(request, SystemoneRequest)
        self._assistant_output_tokens = None
        self._images_by_ref = {}
        self._image_inputs = ()
        if isinstance(request, Mapping):
            request = OpenAIDecisionRequest.model_validate(request)
        if isinstance(request, OpenAIDecisionRequest):
            self.request = self._adapt_openai_request(request)
        elif self.systemone:
            self.request = request
        else:
            raise TypeError('Expected OpenAIDecisionRequest, SystemoneRequest or an OpenAI request mapping')
        self.context = context
        self.compiled = None
        self.candidate_ids = ()
        self.score_row_indices = ()
        self.expected_score_rows = 0

    @staticmethod
    def _extract_state_and_images(value: str | list[DecisionInputMessage]) -> tuple[Any, list[str]]:
        """Extract images in encounter order and retain one-based references in
        state."""
        if isinstance(value, str):
            return value, []
        if len(value) == 1 and isinstance(value[0].content, str):
            return value[0].content, []
        state, images = [], []
        for message in value:
            if isinstance(message.content, str):
                content = message.content
            else:
                content = []
                for part in message.content:
                    if isinstance(part, DecisionInputImage):
                        images.append(part.image_url)
                        content.append(dict(type='image', image_index=len(images)))
                    elif isinstance(part, DecisionInputJSON):
                        content.append(dict(type='text', text=json.dumps(
                            part.data, ensure_ascii=False, separators=(',', ':'))))
                    else:
                        content.append(dict(type='text', text=part.text))
            state.append(dict(role=message.role, content=content))
        return state, images

    def _adapt_openai_request(self, request: OpenAIDecisionRequest) -> _DecisionRow:
        """Normalize wire questions once and retain their inverse mapping.

        Input normalization and typed choice encoding follow intern-decision-inference's decisions_api (Apache-2.0,
        a8fe089); model identity is checked by the HTTP endpoint.
        """
        reserved = {question.name for question in request.questions if question.name is not None}
        questions = {}
        mappings = []
        for index, question in enumerate(request.questions):
            key = question.name
            if not key or key in questions:
                key = f'question_{index}'
                while key in reserved or key in questions:
                    key = '_' + key
            instructions = question.instructions
            item = dict(type=question.type, instructions=instructions if isinstance(instructions, str)
                        else [part.model_dump() for part in instructions])
            choice_keys, choice_values, labels = (), (), ()
            if question.type == 'predicate':
                item['type'] = 'noul'
            elif question.type == 'choice':
                choice_values = tuple(choice.value for choice in question.choices)
                typed = any(isinstance(value, bool) for value in choice_values)
                choice_keys = tuple(json.dumps(value, ensure_ascii=False) if typed else value
                                    for value in choice_values)
                item['criteria'] = dict(zip(choice_keys, (choice.description for choice in question.choices),
                                            strict=True))
            else:
                labels = tuple(level.label for level in question.levels)
                item['criteria'] = [f'{level.label}: {level.description}' if level.description else level.label
                                    for level in question.levels]
            questions[key] = item
            mappings.append(_QuestionMapping(key, question.type, question.name, choice_keys, choice_values, labels))
        state, images = self._extract_state_and_images(request.input)
        self._image_inputs = tuple(request.image_inputs())
        internal = _DecisionRow(state=state, questions=questions, images=images)
        self._question_mappings = tuple(mappings)
        return internal

    @property
    def has_images(self) -> bool:
        return bool(self.request.assets) if self.systemone else bool(self._image_inputs)

    @staticmethod
    def _prepare_instructions(row):
        """Lower typed content into compiler text, preserving image positions
        and literal JSON."""
        refs = [part['image_url'] for question in row['questions'].values()
                if isinstance(question['instructions'], list) for part in question['instructions']
                if part['type'] == 'input_image']
        # Adjacent text parts concatenate; a reserved prefix may span their boundary.
        literal_text = ''.join(part['text'] for question in row['questions'].values()
                               if isinstance(question['instructions'], list) for part in question['instructions']
                               if part['type'] == 'input_text')
        tokens = image_sentinels(refs, json.dumps(row, ensure_ascii=False) + literal_text) if refs else {}
        questions = {}
        for key, question in row['questions'].items():
            instruction = question['instructions']
            if isinstance(instruction, list):
                chunks = []
                for part in instruction:
                    if part['type'] == 'input_image':
                        chunks.append(tokens[part['image_url']])
                    elif part['type'] == 'input_json':
                        chunks.append(json.dumps(part['data'], ensure_ascii=False, separators=(',', ':')))
                    else:
                        chunks.append(part['text'])
                question = {**question, 'instructions': ''.join(chunks)}
            questions[key] = question
        return {**row, 'questions': questions}, {token: ref for ref, token in tokens.items()}

    def prepare_input(self, *, tokenizer, allowed_media_domains=None) -> DecisionInput:
        """Prepare the compiled prompt and the Systemone usage count."""
        if tokenizer is None:
            raise ValueError('Decision wire protocols require a tokenizer to prepare input and usage')
        row = (self.request.model_dump(exclude={'model'}, exclude_unset=True) if self.systemone
               else dict(state=self.request.state, questions=self.request.questions, images=self.request.images))
        sentinels = {}
        if self.systemone:
            self._images_by_ref = prepare_assets(row)
            row, sentinels = prepare_evidence(row)
            # Normalize a working copy; response legends retain the original request.
            for question in row['questions'].values():
                if question.get('instructions') is None:
                    question['instructions'] = ''
                if isinstance(question.get('criteria'), Mapping):
                    question['criteria'] = {
                        key: '' if value is None else value for key, value in question['criteria'].items()
                        if question['type'] != 'noul' or value is not None}
        else:
            row, sentinels = self._prepare_instructions(row)
        self.compiled = compile_row(row, answer_symbols=self.context.symbols,
                                    reserve_option_token=self.context.reserve_option_token)
        # Inspect user text before legitimate image placeholders are inserted by the processor.
        content = self.compiled.messages[1]['content']
        text_parts = [content] if isinstance(content, str) else [part['text'] for part in content
                                                               if part['type'] == 'text']
        if self.context.image_token and any(self.context.image_token in text for text in text_parts):
            raise RequestError(ErrorCode.INVALID_REQUEST, 'Reserved image marker appears in input evidence')
        if self._image_inputs:
            self._images_by_ref = prepare_decision_images(
                self._image_inputs, allowed_media_domains=allowed_media_domains)
        if sentinels or self._image_inputs:
            message = self.compiled.messages[1]
            message['content'] = image_content(message['content'], sentinels, self._images_by_ref)
        if self.systemone:
            self._assistant_output_tokens = sum(
                len(tokenizer.encode(message['content'], add_bos=False, add_special_tokens=False))
                for message in self.compiled.messages if message['role'] == 'assistant')
        self.candidate_ids = tuple(
            tuple(self.context.symbol_ids[symbol] for symbol in self.compiled.symbols[field])
            for field in self.compiled.fields)
        template = dict(enable_thinking=False, add_vision_id=True)
        if self.context.max_noncausal_tokens is not None:
            # Bidirectional scoring sees the entire assistant turn, including its terminator.
            template['preserve_assistant_end'] = True
        preprocess = dict(do_preprocess=True, chat_template_kwargs=template)
        if self.has_images:
            # The Decision image policy already resized and aligned each occurrence.
            preprocess['mm_processor_kwargs'] = dict(image=dict(do_resize=False))
        candidates = sorted({token for ids in self.candidate_ids for token in ids})
        return DecisionInput(
            messages=self.compiled.messages,
            gen_config=GenerationConfig(max_new_tokens=0, logprobs=0, logprob_start_len=0,
                                        logprob_extra_token_ids=candidates),
            preprocess_kwargs=preprocess,
        )

    def finalize_input(self, prepared) -> None:
        ids = prepared.inputs['input_ids']
        limit = self.context.max_noncausal_tokens
        if limit is not None and len(ids) > limit:
            raise RequestError(ErrorCode.INVALID_REQUEST,
                               f'Noncausal Decision requires a single prefill. Expanded input has {len(ids)} tokens, '
                               f'exceeding max_prefill_token_num={limit}.')
        markers = [i for i, token in enumerate(ids) if token == self.context.marker_id]
        if len(markers) != len(self.compiled.fields) or markers[0] < 1:
            raise ValueError('Decision marker count or position mismatch')
        if self.context.image_token_id is not None:
            slots = [i for i, token in enumerate(ids) if token == self.context.image_token_id]
            if (not self.has_images and slots) or any(i >= markers[0] for i in slots):
                raise ValueError('Image placeholder count or position mismatch')
        # Scoring row 0 predicts the token at start + 1 in the expanded input.
        start = markers[0] - 1
        self.score_row_indices = tuple(position - (start + 1) for position in markers)
        self.expected_score_rows = len(ids) - (start + 1)
        prepared.gen_config.logprob_start_len = start

    def parse_output(self, output, *, model_name: str) -> dict:
        if output.finish_reason == 'abort':
            raise RequestError(ErrorCode.ENGINE_UNAVAILABLE, 'The decision request was aborted by the engine')
        if output.logprobs is None:
            raise RequestError(ErrorCode.INTERNAL_ERROR,
                               f'Scoring returned no input logprobs (finish_reason={output.finish_reason})')
        if len(output.logprobs) != self.expected_score_rows:
            raise RequestError(ErrorCode.INTERNAL_ERROR,
                               f'Expected {self.expected_score_rows} scoring rows, got {len(output.logprobs)}')
        rows = [output.logprobs[i] for i in self.score_row_indices]
        try:
            logits = [[row[token] for token in ids] for row, ids in zip(rows, self.candidate_ids)]
        except KeyError as exc:
            raise RequestError(ErrorCode.INTERNAL_ERROR, 'Scoring rows lack a requested candidate token') from exc
        questions = (self.request.model_dump(exclude_unset=True)['questions']
                     if self.systemone else self.request.questions)
        try:
            answers = decode_answers(questions, self.compiled.fields, logits,
                                     temperature=self.context.temperature)
        except DecisionOutputError as exc:
            raise RequestError(ErrorCode.INTERNAL_ERROR, str(exc)) from exc
        if self._question_mappings is not None:
            return self._format_openai_response(answers, output, model_name=model_name)
        for name, answer in answers.items():
            answer.pop('source')
            answer.pop('decision')
            if answer['type'] in ('choice', 'score'):
                answer['confidence'] = _systemone_confidence(answer)
            if answer['type'] == 'noul':
                answer.pop('probabilities')
                answer.pop('confidence')
            elif answer['type'] == 'score':
                criteria = questions[name]['criteria']
                answer['legend'] = ({str(i): value for i, value in enumerate(criteria)}
                                    if isinstance(criteria, list) else dict(criteria))
        return SystemoneResponse(model=model_name, answers=answers,
                                 usage=dict(input_tokens=output.input_token_len,
                                            output_tokens=self._assistant_output_tokens)).model_dump()

    def _format_openai_response(self, answers, output, *, model_name: str) -> dict:
        results = []
        for mapping in self._question_mappings:
            source = answers[mapping.field]
            answer = dict(type=mapping.kind, name=mapping.name)
            if mapping.kind == 'predicate':
                answer['probability'] = source['noul']
            elif mapping.kind == 'choice':
                answer.update(
                    choice=mapping.choice_values[mapping.choice_keys.index(source['choice'])],
                    confidence=source['confidence'],
                    probabilities=[dict(value=value, probability=source['probabilities'][key])
                                   for key, value in zip(mapping.choice_keys, mapping.choice_values, strict=True)],
                )
            else:
                answer.update(
                    score=source['score'], confidence=source['confidence'],
                    probabilities=[dict(value=index, label=label, probability=source['probabilities'][str(index)])
                                   for index, label in enumerate(mapping.level_labels)],
                )
            results.append(answer)
        return OpenAIDecisionResponse(
            model=model_name, answers=results,
            usage=dict(input_tokens=output.input_token_len, output_tokens=output.generate_token_len,
                       total_tokens=output.input_token_len + output.generate_token_len,
                       # Cache writes are not exposed by GenOut. Zero is a documented
                       # SDK compatibility placeholder, not a measured write count.
                       input_tokens_details=dict(cached_tokens=output.cached_tokens, cache_write_tokens=0),
                       output_tokens_details=dict(reasoning_tokens=0)),
        ).model_dump()
