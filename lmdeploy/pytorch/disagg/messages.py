# Copyright (c) OpenMMLab. All rights reserved.

from typing import Literal

from pydantic import BaseModel, Field

from lmdeploy.pytorch.disagg.config import DistServeNVLinkConfig, DistServeRDMAConfig, DistServeTCPConfig
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, PDHandoff


class PDReceiveRequest(BaseModel):
    """Private destinations admitted by the receiver before any I/O."""

    remote_engine_id: str
    handoff: PDHandoff
    block_pairs: list[tuple[int, int]]
    state_id: int | None = None
    auxiliary_id: int | None = None
    legacy_state_id: int | None = None
    # Unix deadline also understood by remote executor workers. Never sent to P.
    deadline: float = 0.0


class PDTransferResult(BaseModel):
    transfer_id: str
    status: Literal['completed', 'failed_drained', 'completion_unknown']
    error: str = ''


class MigrationExecutionBatch(BaseModel):
    """Input of the Migration."""

    protocol: MigrationProtocol
    requests: list[tuple[str, list[tuple[int, int]]]] = Field(default_factory=list)
    receives: list[PDReceiveRequest] = Field(default_factory=list)


class AssignmentInstruct(BaseModel):
    """Assignment Batch."""
    mr_key: int
    target_offset: int
    source_offset: int
    length: int

    @property
    def num_segments(self) -> int:
        return 1


class EntryRuns(BaseModel, frozen=True):
    """Remote start, local start and entry count per coalesced run.

    One immutable copy per cache group, shared by all its pool descriptors.
    """

    ranges: tuple[tuple[int, int, int], ...] = Field(min_length=1)


class PoolRunAssignment(BaseModel, frozen=True):
    """Runs repeated across the leading dimensions of one registered pool."""

    mr_key: int
    rows: int = Field(gt=0)
    local_entries: int = Field(gt=0)
    remote_entries: int = Field(gt=0)
    entry_bytes: int = Field(gt=0)
    runs: EntryRuns

    @property
    def num_segments(self) -> int:
        return self.rows * len(self.runs.ranges)

    @property
    def length(self) -> int:
        return self.rows * self.entry_bytes * sum(count for _, _, count in self.runs.ranges)


class MigrationAssignment(BaseModel):
    """Migration Assignment."""
    protocol: MigrationProtocol
    remote_engine_id: str
    batch: list[AssignmentInstruct | PoolRunAssignment]
    transfer_id: str = ''
    # Internal handoff identity. Legacy block-only transfers have no epoch.
    remote_engine_epoch: str | None = None
    deadline: float = 0.0


class PDConnectionMessage(BaseModel):
    p_url: str
    d_url: str
    protocol: MigrationProtocol = MigrationProtocol.RDMA
    tcp_config: DistServeTCPConfig | None = None
    rdma_config: DistServeRDMAConfig | None = None
    nvlink_config: DistServeNVLinkConfig | None = None


class DistServeRegisterMRMessage(BaseModel):
    protocol: MigrationProtocol

    remote_engine_id: str
    mr_key: int
    addr: int
    offset: int
    length: int
