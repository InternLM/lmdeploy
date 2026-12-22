# Copyright (c) OpenMMLab. All rights reserved.
"""Shared data structures for the Mooncake Store connector."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, Literal

import numpy as np

from lmdeploy.pytorch.kv_connector.base import KVConnectorMetadata, KVSaveBlockLease

DEFAULT_GLOBAL_SEGMENT_SIZE = 4 * 1024 * 1024 * 1024
DEFAULT_LOCAL_BUFFER_SIZE = 4 * 1024 * 1024 * 1024
MOONCAKE_CONFIG_PATH_ENV = 'MOONCAKE_CONFIG_PATH'
MOONCAKE_BLOCK_HASH_BYTES = hashlib.sha256().digest_size

PUBLICATION_ID_BYTES = 16

_BLOCK_HASH_SCHEMA = b'lmdeploy-mooncake-prefix-block-v1\x00'

MooncakeMode = Literal['embedded']


def build_rl_store_cache_prefix(cache_prefix: str, weight_version: str) -> str:
    """Fingerprint the ordered prefix/version pair without delimiter ambiguity.

    The canonical JSON array order and encoding define the v2 namespace. Bump the tag if that contract changes; never
    fall back to ambiguous legacy keys.
    """
    if not isinstance(cache_prefix, str):
        raise TypeError('cache_prefix must be a string')
    if not isinstance(weight_version, str) or not weight_version:
        raise ValueError('RL Mooncake Store requires a non-empty weight_version')
    encoded = json.dumps([cache_prefix, weight_version], ensure_ascii=True,
                         separators=(',', ':')).encode('ascii')
    return 'rl-store-v2:' + hashlib.sha256(encoded).hexdigest()


def validate_kv_head_replica_num(
    kv_head_replica_num: int,
    tp_size: int,
) -> int:
    """Validate and return the number of TP replicas per KV-head shard."""
    if tp_size % kv_head_replica_num != 0:
        raise ValueError(
            f'tp_size ({tp_size}) must be divisible by kv_head_replica_num '
            f'({kv_head_replica_num})')
    return kv_head_replica_num


def _identity_bytes(extra_identity: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(extra_identity, str):
        return extra_identity.encode('utf-8')
    if isinstance(extra_identity, (bytes, bytearray, memoryview)):
        return bytes(extra_identity)
    raise TypeError('extra_identity must be a string or bytes-like value')


@lru_cache(maxsize=16)
def _token_block_struct(block_size: int) -> struct.Struct:
    """Return a cached encoder for one block of unsigned token IDs."""
    return struct.Struct(f'>{block_size}Q')


def _pack_python_token_block(
    token_ids: Sequence[int],
    block_struct: struct.Struct,
) -> bytes:
    """Validate and encode one generic token block."""
    values = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id < 0 or token_id >= 2**64:
            raise ValueError('token IDs must fit in an unsigned 64-bit integer')
        values.append(token_id)
    return block_struct.pack(*values)


def _pack_numpy_token_suffix(
    token_ids: np.ndarray,
    start: int,
    end: int,
) -> bytes:
    """Encode an integer ndarray suffix as contiguous big-endian uint64."""
    if token_ids.ndim != 1 or token_ids.dtype.kind not in ('i', 'u'):
        raise TypeError('token_ids must contain integers')
    suffix = token_ids[start:end]
    if suffix.dtype.itemsize > 8:
        raise ValueError('token IDs must fit in an unsigned 64-bit integer')
    if suffix.dtype.kind == 'i' and suffix.size and bool(np.any(suffix < 0)):
        raise ValueError('token IDs must fit in an unsigned 64-bit integer')
    return np.asarray(suffix, dtype='>u8', order='C').tobytes()


def build_prefix_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    *,
    extra_identity: bytes | bytearray | memoryview | str = b'',
    previous_hashes: Sequence[bytes] = (),
    block_extra_identities: Mapping[int, bytes] | None = None,
    token_lookahead: int = 0,
) -> tuple[bytes, ...]:
    """Build stable, prefix-chained hashes for complete token blocks.

    Each digest includes a versioned schema, the preceding digest, the block
    size, canonically encoded token IDs, and request attributes such as the
    active adapter from ``extra_identity``. A mutable partial tail is
    intentionally excluded. ``previous_hashes`` lets callers extend an
    append-only request without rehashing its existing prefix.
    ``token_lookahead`` includes the accepted successors consumed by shifted
    draft KV. Only blocks with all those successors present are hashed; their
    encoding is distinct from legacy target-only blocks of any size.
    """
    if token_lookahead < 0:
        raise ValueError('token_lookahead must be non-negative')
    identity = _identity_bytes(extra_identity)
    if len(identity) >= 2**32:
        raise ValueError('extra_identity is too large')

    full_block_count = max(0, len(token_ids) - token_lookahead) // block_size
    block_hashes = []
    for block_hash in previous_hashes:
        if not isinstance(block_hash, (bytes, bytearray, memoryview)):
            raise TypeError('previous_hashes must contain bytes-like values')
        block_hash = bytes(block_hash)
        if len(block_hash) != MOONCAKE_BLOCK_HASH_BYTES:
            raise ValueError(
                f'previous hashes must contain {MOONCAKE_BLOCK_HASH_BYTES} bytes')
        block_hashes.append(block_hash)
    if len(block_hashes) > full_block_count:
        raise ValueError('previous_hashes exceed the complete token blocks')

    parent_hash = block_hashes[-1] if block_hashes else None

    first_new_block = len(block_hashes)
    if first_new_block == full_block_count:
        return tuple(block_hashes)

    first_new_token = first_new_block * block_size
    complete_token_end = full_block_count * block_size + token_lookahead
    packed_numpy_tokens = None
    if (isinstance(token_ids, np.ndarray) and token_ids.ndim == 1
            and token_ids.dtype.kind in ('i', 'u')):
        packed_numpy_tokens = memoryview(
            _pack_numpy_token_suffix(
                token_ids,
                first_new_token,
                complete_token_end,
            ))

    block_struct = _token_block_struct(block_size + token_lookahead)
    hash_schema = _BLOCK_HASH_SCHEMA
    if token_lookahead:
        hash_schema = b'lmdeploy-mooncake-prefix-block-lookahead-v1\x00' + struct.pack('>I', token_lookahead)
    encoded_block_size = struct.pack('>I', block_size)
    encoded_identity = struct.pack('>I', len(identity)) + identity
    packed_block_bytes = block_size * 8
    for block_index in range(first_new_block, full_block_count):
        digest = hashlib.sha256()
        digest.update(hash_schema)
        if parent_hash is not None:
            digest.update(parent_hash)
        digest.update(encoded_block_size)
        if packed_numpy_tokens is not None:
            packed_offset = (block_index - first_new_block) * packed_block_bytes
            digest.update(
                packed_numpy_tokens[packed_offset:packed_offset + block_struct.size])
        else:
            start = block_index * block_size
            digest.update(
                _pack_python_token_block(
                    token_ids[start:start + block_size + token_lookahead],
                    block_struct,
                ))
        digest.update(encoded_identity)
        if block_extra_identities and block_index in block_extra_identities:
            # Multimodal blocks add a domain-separated, length-prefixed stable
            # identity covering both block tokens and their lookahead.
            extra = block_extra_identities[block_index]
            digest.update(b'\x00multimodal-v1\x00')
            digest.update(struct.pack('>I', len(extra)))
            digest.update(extra)
        parent_hash = digest.digest()
        block_hashes.append(parent_hash)
    return tuple(block_hashes)


def build_compact_state_schema(state_specs, *, spec_identity: str, tp_size: int) -> str:
    """Fingerprint ordered recovery fields, never addresses or local capacity.

    The fingerprint describes format compatibility, not a weight version. Callers supply retained compact tensor specs,
    whose shapes already include their ordered layer rows.
    """
    if (not isinstance(spec_identity, str) or not spec_identity
            or type(tp_size) is not int or tp_size <= 0):
        raise ValueError('Compact Store schema requires execution contract and positive TP size.')
    fields = []
    for spec in state_specs:
        if not spec.store_cacheable or spec.desc.size <= 0:
            raise ValueError('Compact Store schema contains only nonempty recovery fields.')
        fields.append(dict(name=spec.name, shape=list(spec.desc.shape), dtype=str(spec.desc.dtype),
                           layer_ids=None if spec.layer_rows is None else list(spec.layer_rows.layer_ids)))
    if not fields or len({field['name'] for field in fields}) != len(fields):
        raise ValueError('Compact Store schema requires unique ordered recovery fields.')
    payload = dict(format='compact-state-v1', recovery='recurrent-and-ordered-conv-history-v1',
                   spec_identity=spec_identity, tp_size=tp_size, fields=fields)
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return 'compact-state-v1:' + hashlib.sha256(encoded).hexdigest()


def build_compact_store_schema(state_specs, *, block_plans, spec_identity: str,
                               tp_size: int, block_size: int, quant_policy: int) -> str:
    """Bind recovery state AND the ordered target/draft KV wire layout.

    Realize one logical block on meta, never the live capacity or GPU storage. Typed field semantics distinguish equal-
    byte layouts; pool/view bindings, offsets and strides distinguish physical encodings of those same fields. Both key
    groups use this identity, so incompatible KV cannot hit merely because the state fields happen to match. Weight
    version isolation remains the caller-owned model_name/cache_prefix namespace contract.
    """
    state_schema = build_compact_state_schema(state_specs,
                                               spec_identity=spec_identity, tp_size=tp_size)
    if type(block_size) is not int or block_size <= 0:
        raise ValueError('Compact Store requires a positive logical block size.')
    layouts = []
    for plan in block_plans:
        allocation = plan.allocate(1, device='meta')
        # R3 has its own wire schema and exists only on the output rank.
        route_storage = {view.untyped_storage() for spec, view in
                         zip(plan.tensor_specs, allocation.tensor_views, strict=True)
                         if spec.name == 'routed_experts'}
        pools = tuple(pool for pool in allocation.pools if pool.tensor.untyped_storage() not in route_storage)
        fields = []
        for spec, view in zip(plan.tensor_specs, allocation.tensor_views, strict=True):
            if spec.name == 'routed_experts':
                continue
            owners = [i for i, pool in enumerate(pools) if view.untyped_storage() is pool.tensor.untyped_storage()]
            if len(owners) != 1:
                raise ValueError('Compact Store KV field must belong to exactly one retained pool.')
            fields.append(dict(name=spec.name, shape=list(spec.desc.shape), dtype=str(spec.desc.dtype),
                               alignment=spec.desc.alignment, consumer_rows=spec.consumer_rows,
                               per_row_contiguous=spec.per_row_contiguous, store_cacheable=spec.store_cacheable,
                               pool=owners[0], view_shape=list(view.shape), stride=list(view.stride()),
                               byte_offset=view.storage_offset() * view.element_size()))
        layouts.append(dict(kernel_blocks_per_logical_block=plan.kernel_blocks_per_logical_block, fields=fields,
                            pools=[dict(shape=list(pool.tensor.shape), dtype=str(pool.tensor.dtype),
                                        stride=list(pool.tensor.stride()), entry_axis=pool.entry_axis,
                                        transfer_ranges=pool.transfer_ranges) for pool in pools]))
    if not layouts:
        raise ValueError('Compact Store requires the retained target KV plan.')
    payload = dict(format='compact-store-v1', state_schema=state_schema, block_size=block_size,
                   quant_policy=int(quant_policy), layouts=layouts)
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return 'compact-state-v1:' + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class MooncakeStoreKeyMetadata:
    """Stable namespace shared by Mooncake lookup and later transfers."""

    model_name: str
    cache_prefix: str
    tp_size: int
    block_size: int
    kv_head_replica_num: int = 1
    state_schema: str | None = None
    layout_fingerprint: str = ''
    routed_experts_shape: tuple[int, int] | None = None
    tagged_shards: bool = False
    store_routed_experts: bool = False

    def __post_init__(self) -> None:
        validate_kv_head_replica_num(self.kv_head_replica_num, self.tp_size)
        if self.state_schema is not None and re.fullmatch(r'compact-state-v1:[0-9a-f]{64}', self.state_schema) is None:
            raise ValueError('Invalid compact Store state schema fingerprint.')

    @property
    def num_kv_head_shards(self) -> int:
        """Return the number of distinct KV-head namespaces."""
        return self.tp_size // self.kv_head_replica_num


def build_store_key(
    metadata: MooncakeStoreKeyMetadata,
    kv_head_rank: int,
    block_hash: bytes | bytearray | memoryview,
    *,
    group_id: int = 0,
) -> str:
    """Build a KV, state, or output-rank R3 block key."""
    block_hash = bytes(block_hash)
    if len(block_hash) != MOONCAKE_BLOCK_HASH_BYTES:
        raise ValueError(f'block_hash must contain {MOONCAKE_BLOCK_HASH_BYTES} bytes')

    prefix = f'{metadata.cache_prefix}@' if metadata.cache_prefix else ''
    layout = f'@layout:{metadata.layout_fingerprint}' if metadata.layout_fingerprint else ''
    # Compact recovery is one KV+state contract. Legacy keys remain unchanged.
    state_schema = f'@state:{metadata.state_schema}' if metadata.state_schema else ''
    route_schema = ''
    if group_id == 2:
        layers, topk = metadata.routed_experts_shape
        route_schema = f'@r3:u16-token-layer-topk-v2:{metadata.block_size}:{layers}:{topk}:tp{metadata.tp_size}'
    # R3 is part of the publication contract even on ranks without its pool.
    # Isolate every group: adding R3 to existing KV/state cannot preserve IDs.
    # v2 also avoids reusing already mixed objects from the old shared namespace.
    publication_schema = f'@publication-v2:r3:{int(metadata.store_routed_experts)}' if metadata.tagged_shards else ''
    return (
        f'{prefix}{metadata.model_name}{layout}'
        f'@tp_rank:{kv_head_rank}'
        f'@group:{group_id}{state_schema}{route_schema}{publication_schema}'
        f'@{block_hash.hex()}'
    )


class BlobBlockHashes(Sequence[bytes]):
    """Lazy fixed-width hash view over one ZMQ payload frame."""

    def __init__(self, blob: memoryview, hash_len: int) -> None:
        if hash_len < 0:
            raise ValueError('hash_len must be non-negative')
        if hash_len == 0 and len(blob) != 0:
            raise ValueError('a non-empty hash payload requires hash_len greater than 0')
        if hash_len > 0 and len(blob) % hash_len != 0:
            raise ValueError('hash payload length must be divisible by hash_len')
        self._blob = blob
        self._hash_len = hash_len
        self._length = len(blob) // hash_len if hash_len else 0

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int | slice) -> bytes | list[bytes]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(self._length))]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        offset = index * self._hash_len
        return bytes(self._blob[offset:offset + self._hash_len])


def _parse_size(value: Any) -> int:
    """Parse a byte count or a size string using binary units."""
    if isinstance(value, bool):
        raise TypeError('Mooncake size must not be a boolean')
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        raise TypeError(f'unsupported Mooncake size type: {type(value).__name__}')

    match = re.fullmatch(r'\s*(\d+(?:\.\d*)?|\.\d+)\s*(gb|mb|kb|b)?\s*', value, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f'invalid Mooncake size: {value!r}')

    multipliers = {
        'gb': 1024**3,
        'mb': 1024**2,
        'kb': 1024,
        'b': 1,
    }
    number = float(match.group(1))
    unit = (match.group(2) or 'b').lower()
    return int(number * multipliers[unit])


@dataclass(frozen=True)
class MooncakeStoreConfig:
    """Validated configuration for an embedded Mooncake Store client."""

    metadata_server: str
    master_server_address: str
    protocol: str
    device_name: str
    mode: MooncakeMode = 'embedded'
    global_segment_size: int = DEFAULT_GLOBAL_SEGMENT_SIZE
    local_buffer_size: int = DEFAULT_LOCAL_BUFFER_SIZE
    enable_offload: bool = False

    def __post_init__(self) -> None:
        required_addresses = (
            ('metadata_server', self.metadata_server),
            ('master_server_address', self.master_server_address),
        )
        for field_name, value in required_addresses:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{field_name} must be a non-empty string')
        # 'ascend' selects the Ascend unified-memory transport used by the
        # AscendTransferBackend; 'rdma'/'tcp' are the CUDA paths.
        if not isinstance(self.protocol, str) or self.protocol not in ('rdma', 'tcp', 'ascend'):
            raise ValueError("protocol must be one of 'rdma', 'tcp', or 'ascend'")
        if not isinstance(self.device_name, str):
            raise TypeError('device_name must be a string')
        if self.mode != 'embedded':
            raise ValueError('LMDeploy Mooncake Store currently supports only embedded mode')
        if self.enable_offload:
            raise ValueError('LMDeploy Mooncake Store does not support SSD offload yet')
        if isinstance(self.global_segment_size, bool) or not isinstance(self.global_segment_size, int):
            raise TypeError('global_segment_size must be an integer')
        if isinstance(self.local_buffer_size, bool) or not isinstance(self.local_buffer_size, int):
            raise TypeError('local_buffer_size must be an integer')
        if self.global_segment_size < 0:
            raise ValueError('global_segment_size must be non-negative')
        if self.local_buffer_size <= 0:
            raise ValueError('local_buffer_size must be greater than 0')

    @classmethod
    def from_file(cls, file_path: str | os.PathLike[str]) -> MooncakeStoreConfig:
        """Load and validate a Mooncake JSON configuration file."""
        with open(file_path, encoding='utf-8') as file:
            raw_config = json.load(file)
        if not isinstance(raw_config, Mapping):
            raise TypeError('Mooncake configuration must be a JSON object')

        enable_offload = raw_config.get('enable_offload', False)
        if not isinstance(enable_offload, bool):
            raise TypeError('enable_offload must be a boolean')
        enable_ssd_offload = raw_config.get('enable_ssd_offload', False)
        if not isinstance(enable_ssd_offload, bool):
            raise TypeError('enable_ssd_offload must be a boolean')
        ssd_offload_path = raw_config.get('ssd_offload_path', '')
        if not isinstance(ssd_offload_path, str):
            raise TypeError('ssd_offload_path must be a string')
        if enable_ssd_offload or ssd_offload_path:
            raise ValueError('LMDeploy Mooncake Store does not support SSD offload yet')
        return cls(
            metadata_server=raw_config.get('metadata_server', ''),
            master_server_address=raw_config.get('master_server_address', ''),
            protocol=raw_config.get('protocol', 'rdma'),
            device_name=raw_config.get('device_name', ''),
            mode=raw_config.get('mode', 'embedded'),
            global_segment_size=_parse_size(raw_config.get('global_segment_size', DEFAULT_GLOBAL_SEGMENT_SIZE)),
            local_buffer_size=_parse_size(raw_config.get('local_buffer_size', DEFAULT_LOCAL_BUFFER_SIZE)),
            enable_offload=enable_offload,
        )

    @classmethod
    def load_from_config(
        cls,
        config_path: str | os.PathLike[str] | None = None,
    ) -> MooncakeStoreConfig:
        """Load an explicit path, falling back to ``MOONCAKE_CONFIG_PATH``."""
        resolved_path = config_path or os.getenv(MOONCAKE_CONFIG_PATH_ENV)
        if not resolved_path:
            raise ValueError(
                "Mooncake config path is required: set kv_connector_extra_config['mooncake_config_path'] "
                f'or the {MOONCAKE_CONFIG_PATH_ENV} environment variable')
        return cls.from_file(resolved_path)


@dataclass(frozen=True)
class MooncakeStoreRegistration:
    """One contiguous GPU cache row registered with Mooncake Store."""

    name: str
    address: int
    size: int


@dataclass(frozen=True)
class MooncakeStoreStateRegistration:
    """One owning state-cache pool registered with Mooncake Store."""

    name: str
    address: int
    size: int
    slot_count: int
    slot_size: int
    transfer_ranges: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class MooncakeStoreLoadRequest:
    """One asynchronous load into private FA blocks and an optional runtime
    state slot at the same remote boundary."""

    request_id: int
    block_ids: tuple[int, ...]
    block_hashes: tuple[bytes, ...]
    remote_block_count: int = 0
    state_slot: int | None = None
    state_unit_id: int | None = None
    return_routed_experts: bool = False

    def __post_init__(self):
        if self.state_unit_id is not None:
            if self.state_slot is not None or type(self.state_unit_id) is not int or self.state_unit_id <= 0:
                raise ValueError('Direct compact load needs one positive unit ID, not a legacy state slot.')

    @property
    def state_destination(self) -> int | None:
        """Physical transfer destination; its mode remains explicit on the
        wire."""
        return self.state_unit_id if self.state_unit_id is not None else self.state_slot


@dataclass(frozen=True)
class MooncakeStoreStateSave:
    """An exact verified state; equal source/destination means already
    frozen."""

    source_slot: int
    snapshot_slot: int
    boundary_tokens: int


@dataclass(frozen=True)
class MooncakeStoreCompactStateSave:
    """Direct immutable unit at c, independent of forward/KV end e.

    The scheduler owns the unit lease through all-worker I/O completion. This serializable record carries no physical
    owner or Python reference handle.
    """

    unit_id: int
    boundary_tokens: int
    forward_end: int
    boundary_hash: bytes

    def __post_init__(self):
        if type(self.unit_id) is not int or self.unit_id <= 0:
            raise ValueError('Direct compact save requires a positive unit ID.')
        if (type(self.boundary_tokens) is not int or type(self.forward_end) is not int
                or not 0 < self.boundary_tokens <= self.forward_end):
            raise ValueError('Compact checkpoint boundary must be within its forward end.')
        if not isinstance(self.boundary_hash, bytes) or len(self.boundary_hash) != MOONCAKE_BLOCK_HASH_BYTES:
            raise ValueError('Compact state boundary requires an exact prefix block hash.')


@dataclass(frozen=True)
class MooncakeStoreSaveRequest:
    """One immutable full-block suffix saved after a model forward."""

    save_id: int
    request_id: int
    start_block: int
    block_ids: tuple[int, ...]
    logical_block_ids: tuple[int, ...]
    block_hashes: tuple[bytes, ...]
    state: MooncakeStoreStateSave | MooncakeStoreCompactStateSave | None = None
    # Assigned before TP fan-out; operation IDs alone repeat across producers.
    publication_id: bytes = field(default_factory=partial(os.urandom, PUBLICATION_ID_BYTES))
    # A shared checkpoint may come from a different producer than the FA/R3
    # pages. None keeps the common single-publication path.
    state_publication_id: bytes | None = None


@dataclass(frozen=True)
class MooncakeStoreConnectorMetadata(KVConnectorMetadata):
    """Serializable Mooncake work issued by one scheduler step."""

    load_requests: tuple[MooncakeStoreLoadRequest, ...] = ()
    save_requests: tuple[MooncakeStoreSaveRequest, ...] = ()

    def get_state_save_copies(self) -> tuple[tuple[int, int], ...]:
        return tuple((request.state.source_slot, request.state.snapshot_slot)
                     for request in self.save_requests if isinstance(request.state, MooncakeStoreStateSave)
                     and request.state.source_slot != request.state.snapshot_slot)

    def get_save_block_leases(self) -> tuple[KVSaveBlockLease, ...]:
        return tuple(
            KVSaveBlockLease(
                operation_id=request.save_id,
                logical_block_ids=request.logical_block_ids,
            )
            for request in self.save_requests
        )
