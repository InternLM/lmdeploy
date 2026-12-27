# Copyright (c) OpenMMLab. All rights reserved.
"""Shared startup limits for the Decision schemas and image processor."""
import os
import sys
from dataclasses import dataclass

from lmdeploy.intern_decision_encoding import ANSWER_SYMBOLS

FACTOR = 32  # patch size 16 times merge size 2
MAX_OCCURRENCES = 8


def _limit(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    key = f'INTERN_DECISION_{name}'
    raw = os.getenv(key, '').strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ValueError(f'{key} must be an integer') from None
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f'between {minimum} and {maximum}' if maximum is not None else f'at least {minimum}'
        raise ValueError(f'{key} must be {bounds}')
    return value


def _choice_limit() -> int:
    capacity = _limit('CAPACITY', 1203, 2, 1203)
    default = capacity if os.getenv('INTERN_DECISION_CAPACITY', '').strip() else len(ANSWER_SYMBOLS)
    choices = _limit('MAX_CHOICES', default, 2, 1203)
    if choices > capacity:
        raise ValueError('INTERN_DECISION_MAX_CHOICES cannot exceed INTERN_DECISION_CAPACITY')
    return choices


@dataclass(frozen=True)
class DecisionLimits:
    choices: int = len(ANSWER_SYMBOLS)
    questions: int = 32
    min_pixels: int = 64 * FACTOR**2
    image_pixels: int = 1024 * FACTOR**2
    request_pixels: int = 4096 * FACTOR**2
    image_bytes: int = 10 * 1024**2

    @classmethod
    def from_env(cls):
        limits = cls(choices=_choice_limit(),
                     questions=_limit('MAX_QUESTIONS', cls.questions, maximum=sys.maxsize),
                     min_pixels=_limit('MIN_PIXELS', cls.min_pixels, FACTOR**2),
                     image_pixels=_limit('MAX_PIXELS_PER_IMAGE', cls.image_pixels),
                     request_pixels=_limit('MAX_PIXELS_PER_REQUEST', cls.request_pixels),
                     image_bytes=_limit('MAX_IMAGE_BYTES', cls.image_bytes))
        minimum = (limits.min_pixels + FACTOR**2 - 1) // FACTOR**2 * FACTOR**2
        if minimum > min(limits.image_pixels, limits.request_pixels // MAX_OCCURRENCES):
            raise ValueError('INTERN_DECISION_MIN_PIXELS must fit both pixel budgets for up to 8 images')
        return limits


# Pydantic freezes field bounds at import. Defer configuration errors until
# Decision startup so unrelated servers can still import the shared router.
try:
    LIMITS = DecisionLimits.from_env()
    _error = None
except ValueError as exc:
    LIMITS = DecisionLimits()
    _error = str(exc)


def validate_limits() -> None:
    if _error is not None:
        raise ValueError(_error)
