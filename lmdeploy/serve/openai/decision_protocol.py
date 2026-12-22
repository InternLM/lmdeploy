# Copyright (c) OpenMMLab. All rights reserved.
"""Systemone and OpenAI Decisions HTTP request/response schemas."""
import json
import os
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from lmdeploy.intern_decision_encoding import ANSWER_SYMBOLS
from lmdeploy.serve.parsers.decision_assets import ImageAsset


def _choice_limit() -> int:
    """Use one limit for both schemas and prompt encoding, including legacy
    deployments."""
    capacity = os.getenv('INTERN_DECISION_CAPACITY')
    default = capacity if capacity is not None else str(len(ANSWER_SYMBOLS))
    limit = int(os.getenv('INTERN_DECISION_MAX_CHOICES', default))
    if not 2 <= limit <= 1203:
        raise ValueError('INTERN_DECISION_MAX_CHOICES must be between 2 and 1203')
    if capacity is not None and limit > int(capacity):
        raise ValueError('INTERN_DECISION_MAX_CHOICES cannot exceed INTERN_DECISION_CAPACITY')
    return limit


# Pydantic freezes these limits at class definition, so the parser uses the same snapshot.
MAX_QUESTIONS = int(os.environ.get('INTERN_DECISION_MAX_QUESTIONS', '32'))
if MAX_QUESTIONS < 1:
    raise ValueError('INTERN_DECISION_MAX_QUESTIONS must be positive')
MAX_CHOICES = _choice_limit()


def _validate_unicode(value):
    """Reject unpaired surrogates before tokenization or response rendering."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            try:
                item.encode('utf-8')
            except UnicodeEncodeError:
                raise ValueError('Text must contain valid Unicode characters.') from None
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


# Systemone schemas follow intern-decision-inference a8fe089/request_validation.py.
def _systemone_content(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    text.encode('utf-8')
    if '<decision>' in text:
        raise ValueError('Reserved decision marker is not allowed.')
    return value


def _systemone_name(value):
    if not value.strip():
        raise ValueError('Must not be blank.')
    return _systemone_content(value)


_SystemoneContent = Annotated[str | dict[str, JsonValue] | list[JsonValue], AfterValidator(_systemone_content)]
_SystemoneName = Annotated[str, AfterValidator(_systemone_name)]


class _SystemoneQuestion(BaseModel):
    model_config = ConfigDict(strict=True, extra='ignore', allow_inf_nan=False)
    instructions: _SystemoneContent | None = None


class SystemoneChoiceQuestion(_SystemoneQuestion):
    type: Literal['choice']
    criteria: dict[_SystemoneName, _SystemoneContent | None] = Field(min_length=1, max_length=MAX_CHOICES)


class SystemoneScoreQuestion(_SystemoneQuestion):
    type: Literal['score']
    criteria: list[_SystemoneContent] = Field(min_length=1, max_length=MAX_CHOICES)


class SystemoneNoulQuestion(_SystemoneQuestion):
    type: Literal['noul']
    criteria: dict[str, _SystemoneContent | None] | None = None

    @field_validator('criteria')
    @classmethod
    def outcome_names(cls, value):
        if value is None:
            return value
        aliases = {'yes': True, 'true': True, '1': True, 'no': False, 'false': False, '0': False}
        keys = [key.lower() for key in value]
        if any(key not in aliases for key in keys):
            raise ValueError('Use yes/no, true/false, or 1/0 keys.')
        if len({aliases[key] for key in keys}) != len(keys):
            raise ValueError('Supply at most one description for each yes/no outcome.')
        return value

    @model_validator(mode='after')
    def described_question(self):
        if self.instructions is None and not any(v is not None for v in (self.criteria or {}).values()):
            raise ValidationError.from_exception_data(type(self).__name__, [{
                'type': 'value_error', 'loc': ('instructions',), 'input': None,
                'ctx': {'error': ValueError('Provide instructions or at least one non-null outcome description.')}}])
        return self


class SystemoneRequest(BaseModel):
    """Systemone assets protocol; model identity is checked against the loaded
    engine."""

    model_config = ConfigDict(strict=True, extra='ignore', allow_inf_nan=False)
    state: _SystemoneContent
    questions: dict[_SystemoneName, Annotated[
        SystemoneChoiceQuestion | SystemoneScoreQuestion | SystemoneNoulQuestion,
        Field(discriminator='type'),
    ]] = Field(min_length=1, max_length=MAX_QUESTIONS)
    assets: dict[str, ImageAsset] | None = None
    model: str = ''

    @model_validator(mode='before')
    @classmethod
    def reject_removed_images(cls, value):
        if isinstance(value, dict) and 'images' in value:
            raise ValidationError.from_exception_data(cls.__name__, [dict(
                type='extra_forbidden', loc=('images',), input=value['images'])])
        return value

    @model_validator(mode='before')
    @classmethod
    def valid_unicode(cls, value):
        if isinstance(value, dict):
            # Keep these fields in sync with the Systemone schema; unknown fields are ignored.
            _validate_unicode({key: value[key] for key in ('state', 'model', 'assets') if key in value})
            questions = value.get('questions')
            if isinstance(questions, dict):
                for name, question in questions.items():
                    _validate_unicode(name)
                    if isinstance(question, dict):
                        _validate_unicode({key: question[key] for key in ('type', 'instructions', 'criteria')
                                           if key in question})
        return value


class SystemoneResponse(BaseModel):
    model: str
    answers: dict[str, dict[str, Any]]
    usage: dict[str, int]


class _OpenAIDecisionSchema(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class DecisionInputText(_OpenAIDecisionSchema):
    type: Literal['input_text']
    text: str


class DecisionInputImage(_OpenAIDecisionSchema):
    type: Literal['input_image']
    image_url: str
    # Use the local processor's default policy; other detail profiles are not mapped.
    detail: Literal['auto'] | None = None

    @field_validator('image_url')
    @classmethod
    def supported_reference(cls, value):
        url = urlsplit(value)
        if url.scheme in ('http', 'https') and url.netloc:
            return value
        if value.lower().startswith('data:image/') and 'base64' in value.partition(',')[0].lower().split(';'):
            return value
        raise ValueError('image_url must be an HTTP(S) URL or an inline base64 image data URL')


class DecisionInputJSON(_OpenAIDecisionSchema):
    """Structured evidence rendered as compact JSON text, never as image
    references."""

    type: Literal['input_json']
    data: dict[str, JsonValue] | list[dict[str, JsonValue]]

    @field_validator('data')
    @classmethod
    def bounded_json(cls, value):
        pending, count = [(value, 1)], 0
        while pending:
            item, depth = pending.pop()
            count += 1
            if count > 10_000:
                raise ValueError('JSON evidence must contain at most 10000 values.')
            if isinstance(item, (dict, list)):
                if depth > 32:
                    raise ValueError('JSON evidence must contain at most 32 container levels.')
                children = item.values() if isinstance(item, dict) else item
                pending.extend((child, depth + 1) for child in children)
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(encoded) > 256 * 1024:
            raise ValueError('JSON evidence must not exceed 256 KiB of compact UTF-8 JSON.')
        return value


DecisionContentPart = Annotated[DecisionInputText | DecisionInputImage | DecisionInputJSON,
                                Field(discriminator='type')]


class DecisionQuestionBase(_OpenAIDecisionSchema):
    name: str | None = None
    instructions: str | Annotated[list[DecisionContentPart], Field(min_length=1)]

    @field_validator('name')
    @classmethod
    def nonblank_name(cls, value):
        if value is not None and not value.strip():
            raise ValueError('Question names must not be blank')
        return value


class DecisionPredicateQuestion(DecisionQuestionBase):
    type: Literal['predicate']


class DecisionChoiceOption(_OpenAIDecisionSchema):
    value: str | bool
    description: str = ''

    @field_validator('value')
    @classmethod
    def nonblank_value(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError('Choice values must not be blank')
        return value


class DecisionChoiceQuestion(DecisionQuestionBase):
    type: Literal['choice']
    choices: list[DecisionChoiceOption] = Field(min_length=2, max_length=MAX_CHOICES)

    @field_validator('choices')
    @classmethod
    def unique_choices(cls, choices):
        # JSON strings and booleans are distinct choices, including true and "true".
        if len({(type(choice.value), choice.value) for choice in choices}) != len(choices):
            raise ValueError('Choice values must be unique')
        return choices


class DecisionScoreLevel(_OpenAIDecisionSchema):
    label: str
    description: str = ''


class DecisionScoreQuestion(DecisionQuestionBase):
    type: Literal['score']
    levels: list[DecisionScoreLevel] = Field(min_length=2, max_length=MAX_CHOICES)


class DecisionInputMessage(_OpenAIDecisionSchema):
    type: Literal['message'] = 'message'
    role: Literal['user']
    content: str | list[DecisionContentPart] = Field(min_length=1)


class OpenAIDecisionRequest(_OpenAIDecisionSchema):
    """OpenAI Decisions text/image input, subject to the local checkpoint's
    limits."""

    model: str
    input: Annotated[str, Field(min_length=1)] | Annotated[list[DecisionInputMessage], Field(min_length=1)]
    questions: list[Annotated[
        DecisionPredicateQuestion | DecisionChoiceQuestion | DecisionScoreQuestion,
        Field(discriminator='type'),
    ]] = Field(min_length=1, max_length=MAX_QUESTIONS)
    # Caller-supplied metadata; excluded from the scoring prompt by the parser.
    safety_identifier: str | None = Field(default=None, max_length=64)

    @model_validator(mode='before')
    @classmethod
    def valid_unicode(cls, value):
        _validate_unicode(value)
        return value

    def image_inputs(self):
        """Yield every image occurrence and its wire location in input/question
        order."""
        contents = []
        if not isinstance(self.input, str):
            contents.extend((message.content, ('input', i, 'content')) for i, message in enumerate(self.input))
        contents.extend((question.instructions, ('questions', i, 'instructions'))
                        for i, question in enumerate(self.questions))
        for content, location in contents:
            if not isinstance(content, str):
                for index, part in enumerate(content):
                    if isinstance(part, DecisionInputImage):
                        yield part.image_url, (*location, index, 'image_url')

    @model_validator(mode='after')
    def image_count(self):
        for index, (_, location) in enumerate(self.image_inputs()):
            if index == 8:
                raise ValidationError.from_exception_data(type(self).__name__, [dict(
                    type='value_error', loc=location,
                    ctx={'error': ValueError('At most 8 images are supported per request, including instructions.')})])
        return self

    @field_validator('questions')
    @classmethod
    def unique_names(cls, questions):
        seen, errors = set(), []
        for index, question in enumerate(questions):
            if question.name is None:
                continue
            if question.name in seen:
                errors.append(dict(type='value_error', loc=(index, 'name'), input=question.name,
                                   ctx={'error': ValueError('Supplied question names must be unique')}))
            seen.add(question.name)
        if errors:
            raise ValidationError.from_exception_data(cls.__name__, errors)
        return questions


class DecisionPredicateAnswer(_OpenAIDecisionSchema):
    type: Literal['predicate']
    name: str | None
    probability: float


class DecisionChoiceProbability(_OpenAIDecisionSchema):
    value: str | bool
    probability: float


class DecisionChoiceAnswer(_OpenAIDecisionSchema):
    type: Literal['choice']
    name: str | None
    choice: str | bool
    confidence: float
    probabilities: list[DecisionChoiceProbability]


class DecisionScoreProbability(_OpenAIDecisionSchema):
    value: int
    label: str
    probability: float


class DecisionScoreAnswer(_OpenAIDecisionSchema):
    type: Literal['score']
    name: str | None
    score: float
    confidence: float
    probabilities: list[DecisionScoreProbability]


class DecisionInputTokensDetails(_OpenAIDecisionSchema):
    cached_tokens: int
    cache_write_tokens: int


class DecisionOutputTokensDetails(_OpenAIDecisionSchema):
    reasoning_tokens: int


class DecisionTokenUsage(_OpenAIDecisionSchema):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_tokens_details: DecisionInputTokensDetails
    output_tokens_details: DecisionOutputTokensDetails


class OpenAIDecisionResponse(_OpenAIDecisionSchema):
    model: str
    answers: list[Annotated[
        DecisionPredicateAnswer | DecisionChoiceAnswer | DecisionScoreAnswer,
        Field(discriminator='type'),
    ]]
    usage: DecisionTokenUsage
