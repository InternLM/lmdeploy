# Copyright (c) OpenMMLab. All rights reserved.
"""Request-local stop strings for parsed assistant content."""

from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable

from lmdeploy.messages import EngineOutput, ResponseType
from lmdeploy.serve.openai.protocol import DeltaMessage


class BufferedEngineStream:
    """Peek at backend tokens without committing them to the response or
    metrics."""

    def __init__(self, source: AsyncIterator[EngineOutput]):
        self.source = aiter(source)
        self.buffer: deque[EngineOutput] = deque()
        self.hit_suspended = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.buffer:
            return self.buffer.popleft()
        return await anext(self.source)

    async def resolve(
        self,
        resolve_separator: Callable[[AsyncIterator[int | None]], Awaitable[None]],
        batch: EngineOutput,
        offset: int,
        stop_ids: list[int],
    ) -> bool:
        """Resolve separator lookahead and report whether SUSPENDED was hit."""
        self.hit_suspended = False
        await resolve_separator(self.following_ids(batch, offset, stop_ids))
        return self.hit_suspended

    async def following_ids(self, batch: EngineOutput, offset: int, stop_ids: list[int]) -> AsyncIterator[int | None]:
        """Yield visible IDs after offset, preserving batch boundaries for
        normal consumption."""
        self.hit_suspended = False
        buffered = iter(tuple(self.buffer))
        while True:
            if batch.status not in (ResponseType.SUCCESS, ResponseType.FINISH, ResponseType.SUSPENDED):
                yield None  # Leave an aborted or failed stream to normal processing.
                return
            native_stop = bool(batch.token_ids and batch.token_ids[-1] in stop_ids)
            end = len(batch.token_ids) - native_stop
            for index in range(offset, end):
                yield batch.token_ids[index]
            if native_stop or batch.status == ResponseType.FINISH:
                return
            if batch.status == ResponseType.SUSPENDED:
                self.hit_suspended = True
                yield None
                return
            batch = next(buffered, None)
            if batch is None:
                batch = await anext(self.source, None)
                if batch is None:
                    return
                self.buffer.append(batch)
            offset = 0


class _StopWord:
    """Incremental prefix matching with a KMP failure table for overlapping
    stops."""

    def __init__(self, word: str):
        self.word = word
        self.length = 0
        self.failure = [0] * len(word)
        for i in range(1, len(word)):
            self.failure[i] = self._advance(self.failure[i - 1], word[i])

    def _advance(self, length: int, char: str) -> int:
        while length and char != self.word[length]:
            length = self.failure[length - 1]
        return length + (char == self.word[length])

    def scan(self, text: str, can_stop: bool = True, *, preview: bool = False) -> int | None:
        """Return the first match end in this delta.

        Preview leaves the cursor intact.
        """
        length = self.length
        if not length and self.word[0] not in text:
            return None
        for end, char in enumerate(text, 1):
            length = self._advance(length, char)
            if length == len(self.word):
                if can_stop:
                    return end
                length = self.failure[length - 1]
        if not preview:
            self.length = length
        return None


class ChatContentStop:
    """Match request stop strings across content deltas, after channel
    parsing."""

    def __init__(self, words: list[str], include_stop: bool,
                 preview_text: Callable[[list[int]], str | None] | None = None,
                 resolve_separator: Callable[[AsyncIterator[int | None]], Awaitable[None]] | None = None):
        self.separator_stops = [(word.rstrip('\n'), len(word) - len(word.rstrip('\n')))
                                for word in words if word.endswith('\n')]
        self.resolve_separator = resolve_separator if self.separator_stops else None
        self.preview_text = preview_text
        self.words = words
        self.include_stop = include_stop
        self._patterns = [_StopWord(word) for word in words if word]
        self._longest: _StopWord | None = None
        self.matched: str | None = None

    @property
    def pending(self) -> str:
        # A pending suffix is always a prefix of a stop word. Materialize it
        # only on flush, never copy a growing prefix on each sampled token.
        return self._longest.word[:self._longest.length] if self._longest else ''

    def _flush(self) -> DeltaMessage:
        message = DeltaMessage(content=self.pending)
        for pattern in self._patterns:
            pattern.length = 0
        self._longest = None
        return message

    def can_match_separator(self) -> bool:
        """Can more newlines complete a stop using the pending content
        suffix?"""
        pending = self.pending
        stem = pending.rstrip('\n')
        newlines = len(pending) - len(stem)
        return any(not prefix or (stem.endswith(prefix) and newlines < count)
                   for prefix, count in self.separator_stops)

    def can_skip_token_steps(self, ids: list[int]) -> bool:
        """Keep this engine batch intact only if no stop can complete in it."""
        if self.preview_text is None:
            return False
        text = self.preview_text(ids)
        if text is None:
            return False
        return not any(p.scan(text, preview=True) is not None for p in self._patterns)

    def _consume(self, content: str, can_stop: bool) -> str:
        previous = self._longest
        pending_len = previous.length if previous else 0
        self._longest = None
        best_end = len(content) + 1
        for pattern in self._patterns:
            end = pattern.scan(content, can_stop)
            if end is not None and end < best_end:
                self.matched = pattern.word
                best_end = end
            if pattern.length and (self._longest is None or pattern.length > self._longest.length):
                self._longest = pattern

        if self.matched is not None:
            self._longest = None
            emit = pending_len + best_end - (0 if self.include_stop else len(self.matched))
        else:
            emit = pending_len + len(content) - (self._longest.length if self._longest else 0)
        prefix = previous.word[:min(emit, pending_len)] if previous else ''
        return prefix + content[:max(0, emit - pending_len)]

    def filter_deltas(self,
                      deltas: list[tuple[DeltaMessage, bool]],
                      final: bool,
                      *,
                      can_stop: bool = True) -> list[tuple[DeltaMessage, bool]]:
        if self.matched is not None:
            return []
        result = []
        for message, tool_emitted in deltas:
            if self._longest and (message.reasoning_content or message.tool_calls):
                result.append((self._flush(), False))
            if message.content:
                content = self._consume(message.content, can_stop)
                message = message.model_copy(update={'content': content or None})
                if content or message.reasoning_content or message.tool_calls:
                    result.append((message, tool_emitted))
                if self.matched is not None:
                    break
            else:
                result.append((message, tool_emitted))
        if final and self._longest:
            result.append((self._flush(), False))
        return result
