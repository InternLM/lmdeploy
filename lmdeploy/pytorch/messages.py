# Copyright (c) OpenMMLab. All rights reserved.
import enum
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from lmdeploy.messages import EngineEvent, EventType, GenerationConfig, LogitsProcessor
from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.pytorch.multimodal.data_type import MultiModalInputs, make_multimodal_content_hash

# Re-export prefix-cache state types from their state-only owner.
from lmdeploy.pytorch.prefix_cache_state import (  # noqa: F401
    MultimodalSpan,
    PrefixCacheBlockExtraIdentity,
    PrefixCacheExtraIdentity,
    PrefixCacheState,
    PrefixRecomputeOverlap,
    StateCheckpointProducerPin,
    StateCheckpointRestore,
    StateCheckpointSaveReservation,
    TokenLookahead,
)
from lmdeploy.trace import ENABLED as TRACE_ENABLED
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality

from .block import LogicalTokenBlocks

if TYPE_CHECKING:
    from lmdeploy.pytorch.paging.seq_states.states import SequenceLifecycle, StateBase
    from lmdeploy.pytorch.strategies.base.sampling import SamplingStrategy
    from lmdeploy.pytorch.strategies.base.sequence import SequenceStrategy
    from lmdeploy.pytorch.trace import PrefillTrace

logger = get_logger('lmdeploy')

# vlm input type from pipeline
InputEmbeddingType = list[np.ndarray]
InputEmbeddingRangeType = list[list[int]]


@dataclass
class InputEmbeddings:
    """InputEmbeddings."""
    embeddings: np.ndarray
    start: int
    end: int

    def move_position(self, offset: int = 0):
        if offset != 0:
            self.start += offset
            self.end += offset
        return self


@dataclass
class SamplingParam:
    """Sampling parameter."""
    top_p: float = 1.0
    top_k: int = 1
    min_p: float = 0.0
    temperature: float = 1.0
    repetition_penalty: float = 1.0
    ignore_eos: bool = False
    random_seed: int = None
    stop_words: list[int] = field(default_factory=list)
    bad_words: list[int] = field(default_factory=list)
    max_new_tokens: int = 512
    min_new_tokens: int = 0
    response_format: None | str = None
    logits_processors: None | list[LogitsProcessor] = None
    out_logits: bool = False
    out_last_hidden_states: bool = False
    out_ce_loss: bool = False
    num_logprobs: int = -1
    logprob_start_len: int = -1
    # Token IDs whose scores must be returned regardless of top-k selection.
    logprob_extra_token_ids: tuple[int, ...] | None = None
    return_routed_experts: bool = False

    # ngram
    repetition_ngram_size: int = 0
    repetition_ngram_threshold: int = 0

    @classmethod
    def from_gen_config(cls, gen_config: GenerationConfig):
        """From gen config."""
        min_new_tokens = gen_config.min_new_tokens or 0

        stop_words = gen_config.stop_token_ids or []
        bad_words = gen_config.bad_token_ids or []
        if gen_config.ignore_eos:
            bad_words += stop_words
            stop_words = []

        top_k = gen_config.top_k
        top_p = gen_config.top_p
        min_p = gen_config.min_p
        temperature = gen_config.temperature
        repetition_penalty = gen_config.repetition_penalty
        max_new_tokens = gen_config.max_new_tokens
        response_format = gen_config.response_format

        output_logits = gen_config.output_logits
        if output_logits:
            if (output_logits != 'all' or gen_config.max_new_tokens > 0):
                output_logits = None
                logger.warning('Pytorch Engine only support output_logits="all"'
                               ' with max_new_tokens=0')
        if gen_config.output_last_hidden_state is not None:
            logger.warning('Pytorch Engine does not support output last hidden states.')
        if top_p < 0 or top_p > 1.0:
            logger.warning('`top_p` has to be a float > 0 and < 1'
                           f' but is {top_p}')
            top_p = 1.0
        if min_p < 0 or min_p > 1.0:
            logger.warning('`min_p` has to be a float > 0 and < 1'
                           f' but is {min_p}')
            min_p = 0.0
        if temperature == 0:
            logger.warning('`temperature` is 0, set top_k=1.')
            temperature = 1.0
            top_k = 1
        if temperature < 0:
            logger.warning('`temperature` has to be a strictly'
                           f' positive value, but is {temperature}')
            temperature = 1.0
        if repetition_penalty <= 0:
            logger.warning('`repetition_penalty` has to be a strictly'
                           f' positive value, but is {repetition_penalty}')
            repetition_penalty = 1.0
        if max_new_tokens < 0:
            logger.warning('`max_new_tokens` has to be a strictly'
                           f' positive value, but is {max_new_tokens}')
            max_new_tokens = 512
        if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
            logger.warning('`min_new_tokens` has to be '
                           'a int >=0 and <= `max_new_tokens`,'
                           f' but is {min_new_tokens}')
            min_new_tokens = 0
        repetition_ngram_size = gen_config.repetition_ngram_size
        repetition_ngram_threshold = gen_config.repetition_ngram_threshold
        if repetition_ngram_size < 0:
            logger.warning('`repetition_ngram_size` must be >= 0, got %s; using 0.',
                           repetition_ngram_size)
            repetition_ngram_size = 0
        if repetition_ngram_threshold < 0:
            logger.warning('`repetition_ngram_threshold` must be >= 0, got %s; using 0.',
                           repetition_ngram_threshold)
            repetition_ngram_threshold = 0
        logprobs = gen_config.logprobs
        if logprobs is None:
            logprobs = -1

        random_seed = gen_config.random_seed
        if random_seed is None:
            import random
            random_seed = random.getrandbits(64)
        return SamplingParam(
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            ignore_eos=gen_config.ignore_eos,
            random_seed=random_seed,
            stop_words=stop_words,
            bad_words=bad_words,
            response_format=response_format,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            logits_processors=gen_config.logits_processors,
            out_logits=(output_logits is not None),
            out_ce_loss=gen_config.return_ppl,
            num_logprobs=logprobs,
            logprob_start_len=gen_config.logprob_start_len,
            logprob_extra_token_ids=(tuple(gen_config.logprob_extra_token_ids)
                               if gen_config.logprob_extra_token_ids is not None else None),
            return_routed_experts=gen_config.return_routed_experts,
            repetition_ngram_size=repetition_ngram_size,
            repetition_ngram_threshold=repetition_ngram_threshold,
        )


class MessageStatus(enum.Enum):
    """Status of a sequence."""

    WAITING = enum.auto()
    WAITING_FOR_REMOTE_KVS = enum.auto()
    WAITING_FOR_MULTIMODALS = enum.auto()
    READY = enum.auto()
    STOPPED = enum.auto()
    RUNNING = enum.auto()

    # PD Disaggregation
    # MIGRATION_WAITING: state of Unmigrated Requests
    # in both prefill and decode engines are tagged by
    # MIGRATION_READY: state of Migrating Requests
    # in decode engine
    TO_BE_MIGRATED = enum.auto()
    MIGRATION_WAITING = enum.auto()
    MIGRATION_READY = enum.auto()
    MIGRATION_RUNNING = enum.auto()
    MIGRATION_DONE = enum.auto()


PD_RECEIVING_STATES = (MessageStatus.MIGRATION_READY, MessageStatus.MIGRATION_RUNNING)
_TIMED_QUEUES = (MessageStatus.WAITING, MessageStatus.MIGRATION_WAITING, *PD_RECEIVING_STATES,
                 MessageStatus.MIGRATION_DONE)

SeqMap = dict[int, 'SchedulerSequence']


@dataclass
class SequenceMeta:
    """Meta data shared by all sequence."""
    block_size: int
    strategy: 'SequenceStrategy' = None
    sampling_strategy: 'SamplingStrategy' = None
    use_mrope: bool = False
    enable_prefix_caching: bool = False
    enable_mooncake_store: bool = False
    # Zero disables state-checkpoint chunking, including for full-attention-only models.
    prefill_save_alignment: int = 0
    prefill_save_last_only: bool = False
    prefix_cache_decode_save_first: bool = False
    prefix_cache_decode_state_interval: int = 0
    # Zero uses checkpoint-cut scheduling; positive enables direct internal
    # exports at this relative chunk stride (final boundaries always work).
    compact_prefill_checkpoint_stride: int = 0
    # Non-compact model-supported internal prefill checkpoint export stride (0 keeps legacy cuts).
    internal_prefill_checkpoint_stride: int = 0
    prefix_reuse_alignment: int = 0
    prefix_replay_tail: int = 1
    # Max unaligned tail length allowed past an internal prefill checkpoint boundary before cutting.
    internal_prefill_checkpoint_max_tail: int = 128
    store_checkpoint_interval: int = 0
    prefix_cache_checkpoint_block_size: int = 0
    prefix_cache_token_lookahead: int = 0
    enable_metrics: bool = False


class SequenceManager:
    """Sequence manager."""

    def __init__(self, seq_meta: SequenceMeta) -> None:
        self._seq_map: SeqMap = dict()
        self._status_seq_map: dict[MessageStatus, SeqMap] = defaultdict(dict)

        self.seq_meta = seq_meta
        self._seq_count = 0

    def new_sequence_id(self):
        seq_id = self._seq_count
        self._seq_count += 1
        return seq_id

    def get_all_sequences(self):
        """Get all sequences."""
        return self._seq_map.values()

    def get_sequences(self, states: MessageStatus):
        """Get sequences."""
        return self._status_seq_map[states]

    def num_sequences(self, status: MessageStatus):
        """Num sequences."""
        return len(self.get_sequences(status))

    def register_sequence(self, seq: 'SchedulerSequence'):
        """Register a sequence in the global and status indexes."""
        seq_id = seq.seq_id
        status = seq.status
        status_map = self._status_seq_map[status]
        self._seq_map[seq_id] = seq
        status_map[seq_id] = seq
        if status in _TIMED_QUEUES:
            seq.waiting_since = time.monotonic()

    def unregister_sequence(self, seq: 'SchedulerSequence'):
        """Remove a sequence from the global and status indexes."""
        seq_id = seq.seq_id
        status = seq.status
        status_map = self._status_seq_map[status]
        self._seq_map.pop(seq_id)
        status_map.pop(seq_id)

    def update_sequence_status(self, seq: 'SchedulerSequence', new_status: MessageStatus):
        """Update status."""
        old_status = seq.status
        if new_status == old_status:
            return
        seq_id = seq.seq_id
        old_status_map = self._status_seq_map[old_status]
        new_status_map = self._status_seq_map[new_status]
        # may be remove by async_end
        if seq_id in old_status_map:
            old_status_map.pop(seq_id)
            new_status_map[seq_id] = seq
            # Preparation and transfer form one receiving stage, including in the existing counts.
            if new_status in _TIMED_QUEUES and not (old_status in PD_RECEIVING_STATES
                                                    and new_status in PD_RECEIVING_STATES):
                seq.waiting_since = time.monotonic()


def _to_ndarray(token_ids) -> np.ndarray:
    """To ndarray."""
    if isinstance(token_ids, Tensor):
        token_ids = token_ids.numpy()
    elif not isinstance(token_ids, np.ndarray):
        token_ids = np.array(token_ids)
    if token_ids.ndim == 0:
        token_ids = token_ids[None]
    return token_ids


class SchedulerSession:
    """Scheduler session."""

    def __init__(self, session_id: int, seq_meta: SequenceMeta, lifecycle: 'SequenceLifecycle') -> None:
        self.session_id = session_id
        self.seq_meta = seq_meta
        self.sequences: SeqMap = dict()
        self._lifecycle = lifecycle

    def add_sequence(self,
                     token_ids: Tensor,
                     sampling_param: SamplingParam = None,
                     adapter_name: str = None,
                     multimodals: MultiModalInputs = None,
                     input_embeddings: list[InputEmbeddings] = None,
                     migration_request: None | MigrationRequest = None,
                     resp_cache: bool = False,
                     preserve_cache: bool = False) -> 'SchedulerSequence':
        """Add a new message."""
        if sampling_param is None:
            sampling_param = SamplingParam()

        seq_id = self._lifecycle.new_sequence_id()
        seq = self.seq_meta.strategy.make_sequence(seq_id=seq_id,
                                                   session=self,
                                                   sampling_param=sampling_param,
                                                   adapter_name=adapter_name,
                                                   migration_request=migration_request,
                                                   resp_cache=resp_cache,
                                                   preserve_cache=preserve_cache)
        seq.update_token_ids(
            token_ids,
            multimodals=multimodals,
            embeddings=input_embeddings,
            mode=UpdateTokenMode.INPUTS,
        )
        if migration_request is not None and migration_request.handoff is not None and multimodals is None:
            # Restore before prefix matching or connector lookup; image placeholders alone are not cache identities.
            seq.prefix_cache.multimodal_spans = list(migration_request.handoff.multimodal_spans)
            seq.pd_metadata_only = bool(seq.prefix_cache.multimodal_spans)
        status = MessageStatus.WAITING if migration_request is None else MessageStatus.MIGRATION_WAITING
        self._lifecycle.add_sequence(seq, status)

        # metrics
        seq.record_event(EventType.QUEUED)

        return seq

    def remove_sequence(self, seq: 'SchedulerSequence'):
        """Remove sequence."""
        self._lifecycle.remove_sequence(seq)

    def end_sequence(self, seq: 'SchedulerSequence') -> None:
        """Notify terminal completion and release the sequence."""
        self._lifecycle.end_sequence(seq)


def _div_up(x, n):
    """Perform div up."""
    return (x + n - 1) // n


def _round_up(x, n):
    """Perform round up."""
    return _div_up(x, n) * n


class HistoryEmbeddings:
    """History embeddings."""

    def __init__(self, embeddings: list[InputEmbeddings] = None):
        self._embeddings: list[InputEmbeddings] = []
        if embeddings is not None:
            self._embeddings.extend(embeddings)

    def append(self, embeddings: list[InputEmbeddings]):
        self._embeddings.extend(embeddings)

    def clone(self):
        ret = HistoryEmbeddings(self._embeddings)
        return ret

    def copy(self):
        return self.clone()

    def get_step(self, step: int) -> int:
        """Get step before a whole image."""
        real_step = step
        num_all_images = len(self._embeddings)
        history_image_num = 0
        if num_all_images > 0:
            history_image_num = sum([1 for emb in self._embeddings if emb.end <= step])
            if history_image_num < num_all_images:
                emb = self._embeddings[history_image_num]
                # for case step in middle of an image
                if emb.start < step:
                    real_step = emb.start
        num_images = num_all_images - history_image_num
        return real_step, history_image_num, num_images

    @property
    def embeddings(self):
        """embeddings."""
        return self._embeddings

    def __len__(self):
        """Get num images."""
        return len(self._embeddings)

    def __getitem__(self, *args, **kwargs):
        """Get values."""
        return self._embeddings.__getitem__(*args, **kwargs)


class _HistoryDataBase:
    """Base class for history data storage."""
    ALLOC_SIZE = 512
    COPY_ON_RESIZE = False

    def __init__(self, data: np.ndarray = None, dtype: np.dtype = np.int64):
        self.dtype = dtype
        self._data = None
        self._num_real = 0

        if data is None:
            self._data = self._create_empty_array(dtype)
        else:
            self._data = data.astype(dtype) if hasattr(data, 'astype') else data
            self._num_real = len(data)

    def _create_empty_array(self, dtype):
        """Create empty array.

        Override in subclass for different shapes.
        """
        return np.empty((self.ALLOC_SIZE, ), dtype=dtype)

    def _get_pad_width(self, reserve_size: int):
        """Get pad width for np.pad.

        Override for multi-dimensional arrays.
        """
        return (0, reserve_size)

    def reserve(self, size: int):
        """Reserve cache."""
        if self._data is None:
            return
        num_tokens = len(self._data)
        if num_tokens >= size:
            return
        reserve_size = _round_up(size - num_tokens, self.ALLOC_SIZE)
        pad_width = self._get_pad_width(reserve_size)
        self._data = np.pad(self._data, pad_width)

    def get_real(self):
        """Get real data."""
        if self._data is None:
            return None
        return self._data[:self._num_real]

    def resize(self, size: int):
        """Set size."""
        assert size <= self._num_real
        self._num_real = size
        if self.COPY_ON_RESIZE and self._data is not None:
            self._data = self._data[:size].copy()

    def append(self, new_data: np.ndarray):
        """Append data."""
        if self._data is None:
            self._data = new_data.astype(self.dtype)
            self._num_real = len(new_data)
            return
        num_tokens = len(new_data)
        self.reserve(num_tokens + self._num_real)
        slice_start = self._num_real
        slice_end = slice_start + num_tokens
        self._num_real += num_tokens
        self._data[slice_start:slice_end] = new_data

    def __setitem__(self, *args, **kwargs):
        """Set values."""
        return self.get_real().__setitem__(*args, **kwargs)

    def __getitem__(self, *args, **kwargs):
        """Get values."""
        return self.get_real().__getitem__(*args, **kwargs)

    def __len__(self):
        """Get length."""
        return self._num_real

    def clone(self):
        """clone."""
        data = None if self._data is None else self.get_real().copy()
        ret = type(self)(data, dtype=self.dtype)
        return ret

    def copy(self):
        """copy."""
        return self.clone()


class HistoryTokenIds(_HistoryDataBase):
    """History token ids."""
    ALLOC_SIZE = 512

    def __init__(self, token_ids: np.ndarray = None, dtype: np.dtype = np.int64):
        super().__init__(token_ids, dtype)

    @property
    def _token_ids(self):
        """For backward compatibility."""
        return self._data

    @_token_ids.setter
    def _token_ids(self, value):
        """For backward compatibility."""
        self._data = value


class HistoryRouterExperts(_HistoryDataBase):
    """History router experts."""
    ALLOC_SIZE = 64
    COPY_ON_RESIZE = True

    def __init__(self, expert_ids: np.ndarray = None, dtype: np.dtype = np.uint16):
        super().__init__(expert_ids, dtype)

    def _create_empty_array(self, dtype):
        """Create empty array.

        Override in subclass for different shapes.
        """
        return None

    def _get_pad_width(self, reserve_size: int):
        """Get pad width for multi-dimensional array."""
        return ((0, reserve_size), (0, 0), (0, 0))


class HistoryLogits(_HistoryDataBase):
    """History logits."""
    ALLOC_SIZE = 64
    COPY_ON_RESIZE = True

    def __init__(self, logits: np.ndarray = None, dtype: np.dtype = np.int16):
        super().__init__(logits, dtype)
        self._torch_dtype = None

    def _create_empty_array(self, dtype):
        """Create empty array.

        Override in subclass for different shapes.
        """
        return None

    def _get_pad_width(self, reserve_size: int):
        """Get pad width for multi-dimensional array."""
        return ((0, reserve_size), (0, 0))

    def set_torch_dtype(self, torch_dtype):
        """Set torch dtype."""
        self._torch_dtype = torch_dtype

    def get_logits(self):
        """Get logits as torch tensor."""
        if self._data is None:
            return None
        if self._torch_dtype is None:
            return None

        logits_np = self.get_real()
        return torch.from_numpy(np.ascontiguousarray(logits_np)).view(self._torch_dtype)

    def clone(self):
        """clone."""
        ret = super().clone()
        ret.set_torch_dtype(self._torch_dtype)
        return ret


class HistoryMropePosIds(_HistoryDataBase):
    """History mrope position ids."""
    ALLOC_SIZE = 64

    def __init__(self, pos_ids: np.ndarray | None = None, dtype: np.dtype = np.int64):
        super().__init__(pos_ids, dtype)

    def _create_empty_array(self, dtype):
        """Create empty array.

        Override in subclass for different shapes.
        """
        return np.empty((self.ALLOC_SIZE, 3), dtype=dtype)

    def _get_pad_width(self, reserve_size: int):
        """Get pad width for multi-dimensional array."""
        return ((0, reserve_size), (0, 0))


class HistoryMultiModals:

    def __init__(self, multimodals: MultiModalInputs = None):
        if multimodals is None:
            multimodals = dict()
        self.multimodals = multimodals

    def get_datas(self, start=0, end=-1):
        """Get multimodals from prompts position [start, end)."""
        outs: MultiModalInputs = dict()
        test_range = range(start, end)
        for modal_type, modal_datas in self.multimodals.items():
            data = []
            for modal_data in modal_datas:
                if (modal_data.start not in test_range or modal_data.end - 1 not in test_range):
                    continue
                data.append(modal_data)
            if len(data) > 0:
                outs[modal_type] = data
        return outs

    def add_inputs(self, input_mms: MultiModalInputs):
        """Add new inputs."""
        for modal_type, vals in input_mms.items():
            if modal_type in self.multimodals:
                self.multimodals[modal_type] += vals
            else:
                self.multimodals[modal_type] = vals

    def empty(self):
        if len(self.multimodals) == 0:
            return True

        return all(len(vals) == 0 for vals in self.multimodals)

    @staticmethod
    def update_multimodals(input_mms: MultiModalInputs, prev_len: int):
        """Update multimodals."""
        for vals in input_mms.values():
            for val in vals:
                val.start += prev_len
                val.end += prev_len
        return input_mms


class UpdateTokenMode(enum.Enum):
    """Update token mode."""
    INPUTS = enum.auto()
    PREFILL = enum.auto()
    DECODE = enum.auto()


@dataclass
class SchedulerSequence:
    """Scheduler message."""
    seq_id: int
    session: SchedulerSession
    history_cache: HistoryTokenIds = field(default_factory=HistoryTokenIds)
    history_embeddings: HistoryEmbeddings = field(default_factory=HistoryEmbeddings)
    history_multimodals: HistoryMultiModals = field(default_factory=HistoryMultiModals)
    prefix_cache: PrefixCacheState = field(default_factory=PrefixCacheState)
    num_new_tokens: int = 0
    sampling_param: SamplingParam = field(default_factory=SamplingParam)
    logical_blocks: LogicalTokenBlocks = field(default_factory=LogicalTokenBlocks)
    logical_state: int = -1
    replayssm_recompute_pending: bool = False
    adapter_name: str = None
    arrive_time: float = 0.0
    input_start_pos: int = 0
    input_end_pos: int = 0
    output_start_pos: int = 0
    meta: Any = None
    num_ignored_history: int = 0
    model_meta: dict[str, Any] = None
    # Exclusive absolute token limit for temporary KV ownership. Non-final
    # long-context chunks use this to allocate only the computed prefix.
    kv_token_limit: int | None = None

    # For Disaggregation
    migration_request: None | MigrationRequest = None
    resp_cache: bool = False
    preserve_cache: bool = False
    pd_prompt_tokens: np.ndarray | None = None
    pd_decode_pending: bool = False
    pd_metadata_only: bool = False
    # Last submitted Decode forward that may still access this block table.
    pd_forward_id: int = 0

    # For logging
    engine_events: list[EngineEvent] = field(default_factory=list)

    # for router replay
    all_routed_experts: HistoryRouterExperts = field(default_factory=HistoryRouterExperts)

    # logits
    all_logits: HistoryLogits = field(default_factory=HistoryLogits)

    # accumulated, unnormalized cross-entropy (NLL) of the input prompt
    ce_loss: float = 0.0
    ce_loss_finished: bool = False

    # mrope
    history_mrope_pos_ids: HistoryMropePosIds = field(default_factory=HistoryMropePosIds)

    # Prefix-cache tokens accepted by the scheduler that are present in the current request prompt.
    cached_tokens: int = 0
    # API usage follows P's cache reuse; D's local paging statistics stay separate.
    remote_prefill_cached_tokens: int | None = None
    # Keep usage stable across later chunks and replays even without a trace.
    prompt_cache_pending: bool = False
    prefill_trace: 'PrefillTrace | None' = None
    waiting_since: float = 0.0

    def reset_prefill_trace(self):
        """Start independent cache usage and an optional summary for each input
        turn."""
        self.prompt_cache_pending = True
        if TRACE_ENABLED or self._seq_meta.enable_metrics:
            from lmdeploy.pytorch.trace import PrefillTrace
            self.prefill_trace = PrefillTrace()
        else:
            self.prefill_trace = None

    def __post_init__(self):
        """Post init."""
        self._seq_meta: SequenceMeta = self.session.seq_meta
        self._num_history_images: int = 0
        self._num_history_ids: int = 0
        self._num_token_ids: int = len(self.history_cache)

        # vlm
        self._num_images: int = len(self.history_embeddings)
        self._state = None

    @property
    def block_size(self) -> int:
        """Block size."""
        return self._seq_meta.block_size

    @property
    def prefill_input_shift(self) -> int:
        """Draft input lookahead that prefill chunk boundaries must support."""
        return self._seq_meta.strategy.prefill_input_shift

    @property
    def history_image_num(self) -> int:
        """Get history image number."""
        return self._num_history_images

    @property
    def history_image_token_len(self) -> int:
        """Get history image token length."""
        return sum([emb.end - emb.start for emb in self.history_embeddings[:self._num_history_images]])

    @property
    def session_id(self) -> int:
        """Get session id."""
        return self.session.session_id

    @property
    def token_ids(self) -> np.ndarray:
        """Token ids."""
        start = self.num_history_ids
        end = start + self._num_token_ids
        return self.history_cache[start:end]

    @property
    def input_embeddings(self) -> list[InputEmbeddings]:
        """Get current embeddings."""
        start = self.history_image_num
        end = start + self._num_images
        return self.history_embeddings[start:end]

    @property
    def history_ids(self) -> np.ndarray:
        """History ids."""
        return self.history_cache[:self.num_history_ids]

    @property
    def all_ids(self) -> np.ndarray:
        """Full token ids."""
        return self.history_cache[:self.num_all_ids]

    @property
    def valid_ids(self) -> np.ndarray:
        """Valid token ids."""
        return self.history_cache[:self.num_valid_ids]

    def prepare_pd_prefill(self) -> None:
        """Keep the complete prompt, including any trailing multimodal span."""
        self.pd_prompt_tokens = self.valid_ids.copy()

    @property
    def generated_ids(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_cache[start:end]

    @property
    def return_routed_experts(self) -> bool:
        return self.sampling_param.return_routed_experts

    @property
    def routed_experts(self) -> np.ndarray:
        if (not self.return_routed_experts) or self.all_routed_experts is None:
            return None

        end = max(0, self.num_valid_ids - 1)
        if 0 < end <= len(self.all_routed_experts):
            return self.all_routed_experts.get_real()[:end]
        else:
            return None

    def append_routed_experts(self, routed_experts: Tensor | np.ndarray):
        """Append routed experts."""
        if not self.return_routed_experts:
            return
        if routed_experts is None:
            return
        if isinstance(routed_experts, Tensor):
            routed_experts = routed_experts.cpu().numpy()
        self.all_routed_experts.append(routed_experts)

    @property
    def num_history_ids(self):
        """Num history ids."""
        return self._num_history_ids

    @property
    def num_token_ids(self):
        return self._num_token_ids

    @property
    def num_valid_ids(self):
        return self._num_history_ids + self._num_token_ids

    @property
    def logprob_start_pos(self) -> int:
        """Absolute source-token boundary for current-input scoring."""
        start = self.sampling_param.logprob_start_len
        if self.sampling_param.num_logprobs < 0 or start < 0:
            return -1
        return self.input_start_pos + start

    @property
    def num_images(self):
        return self._num_images

    @property
    def num_all_ids(self):
        """Num all tokens."""
        return self._num_history_ids + self._num_token_ids

    @property
    def num_blocks(self):
        """Num blocks."""
        return len(self.logical_blocks)

    @property
    def state(self) -> 'StateBase':
        return self._state

    def set_state(self, state: 'StateBase'):
        """Set state."""
        self._state = state

    @property
    def status(self):
        return self.state.status

    def activate(self) -> None:
        """Advance the sequence from its current resumable state."""
        self.state.activate()

    def finish(self) -> None:
        """Finish the sequence's current running lifecycle."""
        self.state.finish()

    @property
    def return_logits(self):
        return self.sampling_param.out_logits

    @property
    def logits(self):
        """Get logits."""
        return self.all_logits.get_logits()

    @property
    def mrope_pos_ids(self):
        """Get mrope pos ids."""
        start = self.num_history_ids
        end = start + self._num_token_ids
        return self.history_mrope_pos_ids[start:end]

    def append_logits(self, logits: Tensor | np.ndarray):
        """Append logits."""
        if not self.return_logits:
            return
        if logits is None:
            return
        if isinstance(logits, Tensor):
            self.all_logits.set_torch_dtype(logits.dtype)
            logits = logits.view(torch.int16).numpy()
        self.all_logits.append(logits)

    @property
    def return_ce_loss(self):
        return self.sampling_param.out_ce_loss

    def append_ce_loss(self, ce_loss, finish: bool = False):
        """Accumulate the summed cross-entropy (NLL) of the input prompt."""
        if not self.return_ce_loss or self.ce_loss_finished or ce_loss is None:
            return
        if isinstance(ce_loss, Tensor):
            ce_loss = ce_loss.item()
        self.ce_loss += float(ce_loss)
        self.ce_loss_finished = finish

    def get_input_multimodals(self):
        """Get input multimodals."""
        start = self.num_history_ids
        end = self.num_all_ids
        return self.history_multimodals.get_datas(start, end)

    def get_chunk_limit_multimodals(self):
        """Get multimodals that should affect long-context chunk size."""
        input_multimodals = self.get_input_multimodals()
        match_start = self.prefix_cache.match_start_step
        if match_start >= 0 and self.num_history_ids > match_start:
            return self.history_multimodals.get_datas(match_start, self.num_all_ids)
        return input_multimodals

    def get_prefix_cache_token_dependency(self, end: int) -> PrefixCacheExtraIdentity:
        """Exact next-token dependency of a shifted draft prefix [0, end)."""
        count = self._seq_meta.prefix_cache_token_lookahead
        if not count:
            return ()
        return (TokenLookahead(end, tuple(int(x) for x in self.valid_ids[end:end + count])),)

    def get_prefix_cache_extra_identity(self, start: int, end: int) -> PrefixCacheExtraIdentity:
        count = self._seq_meta.prefix_cache_token_lookahead
        return (self.get_prefix_cache_multimodal_identity(start, end + count)
                + self.get_prefix_cache_token_dependency(end))

    def get_prefix_cache_multimodal_identity(self, start: int, end: int) -> tuple[MultimodalSpan, ...]:
        """Get canonical multimodal identity entries for a token range.

        The common caller asks for a full block, but partial ranges are used when verifying sparse SSM checkpoint
        candidates.  Returning only overlapping spans keeps text-only blocks unchanged while making blocks that touch
        multimodal placeholders content-aware.
        """
        prefix_cache = self.prefix_cache
        if len(prefix_cache.multimodal_spans) == 0:
            return ()

        if prefix_cache.num_indexed_spans != len(prefix_cache.multimodal_spans):
            self._index_prefix_cache_spans()
        start_block_idx = start // self.block_size
        end_block_idx = (max(start, end - 1)) // self.block_size
        if start_block_idx == end_block_idx:
            extras = prefix_cache.block_extra_identity.get(start_block_idx, ())
            if start % self.block_size == 0 and end - start == self.block_size:
                # Full-block lookup is the hot path; the indexed tuple already
                # contains exactly the spans that overlap this block.
                return extras
            return tuple(extra for extra in extras if extra.start < end and start < extra.end)

        extras = []
        for block_idx in range(start_block_idx, end_block_idx + 1):
            extras.extend(prefix_cache.block_extra_identity.get(block_idx, ()))
        extras = [extra for extra in set(extras) if extra.start < end and start < extra.end]
        return tuple(sorted(extras))

    def clamp_prefix_cache_match_step(self, step: int, *, block_size: int | None = None):
        """Clamp a prefix-cache match so forward never starts inside a span.

        Multimodal processors expect an image/video span to be consumed as a whole.  If a candidate cache hit would stop
        in the middle of such a span, rewind to the span start and then to a block boundary.  Rounding a later span
        start down can itself land inside an earlier span when multimodal spans are close together, so keep rewinding
        until the final block boundary is outside every span. Full-frontier
        draft state also depends on lookahead tokens: include those preceding
        rows so a match never resumes at an image's vocabulary-only boundary.
        """
        if step <= 0:
            return step

        block_size = self.block_size if block_size is None else block_size
        lookahead = self._seq_meta.prefix_cache_token_lookahead
        alignment = self._seq_meta.prefix_reuse_alignment
        if alignment:
            from math import lcm
            block_size = lcm(block_size, alignment)
            step = min(step, max(0, self.num_valid_ids - max(lookahead, self._seq_meta.prefix_replay_tail)))
        spans = [(max(0, span.start - lookahead), span.end) for span in self.prefix_cache.multimodal_spans]
        spans.extend((max(0, emb.start - lookahead), emb.end) for emb in self.history_embeddings.embeddings)
        if len(spans) == 0:
            return (step // block_size) * block_size

        clamped = step
        while clamped > 0:
            next_step = clamped
            for start, end in spans:
                if start < next_step < end:
                    next_step = min(next_step, start)
            next_step = (next_step // block_size) * block_size
            if next_step == clamped:
                break
            clamped = next_step
        return clamped

    def get_prefix_cache_max_candidate_step(self):
        """Get the exclusive raw prefix-reuse limit before safety rewinds."""
        if self.return_ce_loss or self.return_logits:
            # Neither owner blocks nor an exact checkpoint contain prompt scores.
            return 0
        max_step = self.num_valid_ids - 1
        logprob_start = self.logprob_start_pos
        if logprob_start >= 0:
            max_step = min(max_step, logprob_start)
        return max(0, max_step)

    def is_prefix_cache_boundary_safe(self, step: int):
        """Keep both target and shifted draft dependencies outside spans."""
        lookahead = self._seq_meta.prefix_cache_token_lookahead
        if any(max(0, span.start - lookahead) < step < span.end for span in self.prefix_cache.multimodal_spans):
            return False
        return not any(max(0, emb.start - lookahead) < step < emb.end
                       for emb in self.history_embeddings.embeddings)

    def get_prefix_cache_max_match_step(self, *, block_size: int | None = None):
        """Clamp reuse and rewind whole cache pages."""
        block_size = self.block_size if block_size is None else block_size
        max_step = self.clamp_prefix_cache_match_step(self.get_prefix_cache_max_candidate_step(), block_size=block_size)
        recompute_blocks = max(0, self.prefix_cache.recompute_overlap.recompute_blocks)
        if recompute_blocks > 0:
            max_step = max(0, max_step - recompute_blocks * block_size)
        return self.clamp_prefix_cache_match_step(max_step, block_size=block_size)

    def record_event(
        self,
        event_type: EventType,
        timestamp: None | float = None,
        value: int | None = None,
    ) -> None:
        self.engine_events.append(EngineEvent.new_event(event_type, timestamp, value))

    def _update_embeddings(self, embeddings: list[InputEmbeddings]):
        """Update input embeddings."""
        self._num_history_images += self._num_images
        if embeddings is None:
            self._num_images = 0
            return
        new_embeddings = [emb.move_position(self._num_history_ids) for emb in embeddings]
        self._num_images = len(new_embeddings)
        self.history_embeddings.append(new_embeddings)

    def _update_multimodals(self, multimodals: MultiModalInputs):
        """Update input multimodals."""
        if multimodals is None:
            return
        multimodals = HistoryMultiModals.update_multimodals(multimodals, self.num_valid_ids)
        # PD handoffs must bind image content even when prefix reuse is disabled.
        if (self._seq_meta.enable_prefix_caching or self._seq_meta.enable_mooncake_store
                or self.preserve_cache or self.migration_request is not None):
            self.prefix_cache.multimodal_spans.extend(self._make_multimodal_spans(multimodals))
        self.history_multimodals.add_inputs(multimodals)
        if self._seq_meta.use_mrope:
            # Rebuild at the input boundary: old draft positions may overlap a new image.
            self.history_mrope_pos_ids.resize(0)

    def restore_pd_multimodals(self, token_ids, multimodals: MultiModalInputs):
        """Attach the original prompt's media without appending a new turn or
        resetting sampling."""
        prompt_len = self.input_end_pos
        if not np.array_equal(token_ids, self.valid_ids[:prompt_len]) or not multimodals:
            raise ValueError('PD recompute inputs do not match the original prompt.')
        expected_spans = self.prefix_cache.multimodal_spans
        expected_delta = (int(self.history_mrope_pos_ids[prompt_len - 1].max()) + 1 - prompt_len
                          if self._seq_meta.use_mrope else None)
        actual_spans = self._make_multimodal_spans(multimodals)
        if sorted(actual_spans) != sorted(expected_spans):
            raise ValueError('PD recompute image content does not match Prefill.')
        self.history_multimodals = HistoryMultiModals(multimodals)
        if self._seq_meta.use_mrope:
            self.history_mrope_pos_ids.resize(0)
            self._update_mrope_pos_ids()
            actual_delta = int(self.history_mrope_pos_ids[prompt_len - 1].max()) + 1 - prompt_len
            if actual_delta != expected_delta:
                raise ValueError('PD recompute positions do not match Prefill.')
        self.pd_metadata_only = False
        self.pd_decode_pending = False

    @staticmethod
    def _make_multimodal_spans(multimodals: MultiModalInputs):
        """Describe media independently for cache keys and deferred-input
        validation."""
        spans = []
        for modal_datas in multimodals.values():
            for modal_data in modal_datas:
                modality = modal_data.modality
                if isinstance(modality, enum.Enum):
                    modality = modality.value
                content_hash = modal_data.content_hash
                if content_hash is None:
                    # Most request paths precompute the hash after model
                    # preprocessing.  Keep this fallback for unit tests and
                    # defensive correctness if a processor omits it.
                    content_hash = make_multimodal_content_hash(modal_data.data, modal_data.meta,
                                                                modal_data.mrope_pos_ids)
                spans.append(
                    MultimodalSpan(start=modal_data.start,
                                   end=modal_data.end,
                                   modality=str(modality),
                                   content_hash=str(content_hash)))
        return spans

    def _index_prefix_cache_spans(self):
        """Build the lazy block -> multimodal identity index.

        The trie asks for block keys many times during match/allocation, so we pay the span-to-block indexing cost once
        per newly appended metadata entry instead of scanning all multimodal spans for every block.
        """
        prefix_cache = self.prefix_cache
        block_size = self.block_size
        new_spans = prefix_cache.multimodal_spans[prefix_cache.num_indexed_spans:]
        if len(new_spans) == 0:
            return

        for span in new_spans:
            if span.end <= span.start:
                continue
            start_block_idx = span.start // block_size
            end_block_idx = (span.end - 1) // block_size
            for block_idx in range(start_block_idx, end_block_idx + 1):
                extras = list(prefix_cache.block_extra_identity.get(block_idx, ()))
                extras.append(span)
                prefix_cache.block_extra_identity[block_idx] = tuple(sorted(extras))
        prefix_cache.num_indexed_spans = len(prefix_cache.multimodal_spans)

    def _update_mrope_pos_ids(self):
        """Update mrope pos ids."""
        if not self._seq_meta.use_mrope:
            return

        num_rope_pos = len(self.history_mrope_pos_ids)
        num_appends = self.num_all_ids - num_rope_pos

        if num_appends == 0:
            return

        if num_rope_pos == 0:
            next_pos = 0
            if (self.migration_request is not None and self.migration_request.handoff is not None
                    and self.history_multimodals.empty()):
                next_pos = self.migration_request.handoff.mrope_position_delta or 0
        else:
            next_pos = self.history_mrope_pos_ids[-1].max() + 1

        multimodals = self.history_multimodals.get_datas(num_rope_pos, self.num_all_ids)
        if multimodals is None or len(multimodals) == 0:
            if num_appends == 1:
                pos_ids = np.array([[next_pos] * 3], dtype=np.int64)
            else:
                pos_ids = np.arange(next_pos, next_pos + num_appends, dtype=np.int64)
                pos_ids = pos_ids[:, None].repeat(3, axis=1)
        else:
            pos_ids = []
            assert len(multimodals) == 1
            modal_datas = list(multimodals.values())[0]
            mm_offset = next_pos
            for modal_data in modal_datas:
                # InternS2Preview uses mrope for image / video, except time series
                if modal_data.modality == Modality.TIME_SERIES:
                    continue

                mm_start = modal_data.start + mm_offset

                # tokens
                if next_pos < mm_start:
                    text_pos_ids = np.arange(next_pos, mm_start, dtype=np.int64)
                    pos_ids.append(text_pos_ids[:, None].repeat(3, axis=1))

                # imgs
                mm_pos_ids = modal_data.mrope_pos_ids
                assert mm_pos_ids is not None, (
                    'MROPE position ids is required for multimodal inputs when use_mrope is True.')
                new_pos = mm_pos_ids[-1].max() + 1
                next_pos = mm_start + new_pos
                mm_offset = mm_offset + new_pos - mm_pos_ids.shape[0]
                pos_ids.append(mm_pos_ids + mm_start)

            # add final text part
            text_pos_ids = np.arange(next_pos, num_appends + mm_offset, dtype=np.int64)
            pos_ids.append(text_pos_ids[:, None].repeat(3, axis=1))
            pos_ids = np.concatenate(pos_ids, axis=0)

        # Imported prompt positions are never executed. Only their final position anchors future decode positions.
        if num_rope_pos == 0 and next_pos < 0:
            np.maximum(pos_ids, 0, out=pos_ids)
        self.history_mrope_pos_ids.append(pos_ids)

    def update_token_ids(self,
                         token_ids: Tensor,
                         multimodals: MultiModalInputs = None,
                         embeddings: list[InputEmbeddings] = None,
                         model_meta: dict[str, Any] = None,
                         mode: UpdateTokenMode = UpdateTokenMode.INPUTS,
                         **kwargs):
        """Update token ids, old token ids will be added to history."""
        raise NotImplementedError('NotImplemented')

    def set_step(self, step: int):
        """Set step."""
        raise NotImplementedError('NotImplemented')
