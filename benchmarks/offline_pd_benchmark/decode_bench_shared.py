#!/usr/bin/env python3
"""DecodeBenchSharedConnector: DecodeBenchConnector with intra-wave prefix
sharing for hybrid (FA + Mamba/KDA-align) KV layouts, e.g. Kimi K3.

Problem (root cause of the bs45/ISL131072 wave-split, 2026-11-25):
  DecodeBenchConnector's synchronous dummy-fill hash-registers the
  full-attention group's blocks, but the align-mode mamba (KDA) group's
  prompt blocks stay NULL and are never hash-registered. For hybrid models
  the scheduler's default lookup (get_computed_blocks) requires ALL groups
  to hit at a common boundary, so the hit collapses to
  min(FA_hit, mamba_hit=0) = 0. Identical concurrent requests therefore
  cannot share the FA prefix; each request holds a full ISL copy of the KV,
  the pool (18.59x of 132,608 tokens on the 0.91 run) cannot fit bs=45, and
  the run splits into waves -- with the tail requests preempted and then
  REALLY re-prefilled (the connector never re-fills after preemption),
  costing ~140 s of chunked prefill at 512-token chunks.

Fix:
  * supports_divergent_local_hybrid_hits = True -- the same capability
    MooncakeConnectorV2 exposes online. The scheduler then takes the
    FA-group local hit as-is (get_computed_blocks_for_connector) and lets
    this connector fill the suffix plus the (dummy) recurrent state, so
    identical requests share ONE prefix copy -- matching the online decode
    service where all requests hit the same externally-loaded prefix.
  * Re-fill (instead of really re-prefilling) requests that come back
    after preemption.
  * Fill only the blocks a step needs, once per step (see _BlockFillWorker).

Verified on a CPU scheduler repro (hybrid FA + MambaSpec align):
  without fix: 6 identical reqs -> 6 disjoint block sets, 0% hit, wave split
  with fix:    6 identical reqs -> admitted in one step, 82% hit, 9 shared
               blocks of a 15-block union (dcp=1); 1 shared of 7 (dcp=8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorWorker,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import KVCacheConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
        DecodeBenchConnectorMetadata,
    )
    from vllm.v1.request import Request

logger = init_logger(__name__)


class _BlockFillWorker(DecodeBenchConnectorWorker):
    """DecodeBenchConnectorWorker that fills only the blocks a step needs.

    The base class treats every ``list``/``tuple`` cache as state that is not
    block-indexed and fills each of its tensors in full, once per new request.
    That is expensive for hybrid models with large state tensors such as Kimi
    K3: the KDA state has shape ``(num_blocks, ...)`` and totals about 113 GiB
    per rank, so a step with 43 new requests issued 7224 whole-tensor fills
    (about 40 s) before the first decode step, and the fills also overwrote the
    live state of requests that were already decoding.

    This worker fills, once per step and per tensor, the union of the blocks
    the step's requests need, for every cache tensor whose first dimension
    is the block index. A block is one row for the KDA state and the Kimi C8
    cache, and ``shape[0] // num_blocks`` consecutive rows for an MLA layer
    that runs on kernel blocks smaller than the scheduler block (13 rows of
    128 tokens for a 1664-token block). Tensors that are not block-indexed
    keep the whole-tensor fill, but only once per step.
    """

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig):
        super().__init__(vllm_config, kv_cache_config)
        self._num_blocks = getattr(kv_cache_config, "num_blocks", None)

    def start_fill_kv(self, metadata: DecodeBenchConnectorMetadata) -> None:
        if not metadata.reqs_to_fill:
            return

        assert self.kv_caches is not None, "KV caches must be registered before filling"

        block_ids_by_group: dict[int, list[int]] = {}
        for block_ids_per_group, _num_tokens in metadata.reqs_to_fill.values():
            for group_idx, block_ids in enumerate(block_ids_per_group):
                known = block_ids_by_group.setdefault(group_idx, [])
                known.extend(block_id for block_id in block_ids if block_id not in known)

        for group_idx, block_ids in block_ids_by_group.items():
            if block_ids:
                self._fill_group(group_idx, block_ids)

    def _fill_group(self, group_idx: int, block_ids: list[int]) -> None:
        """Fill the given blocks of every layer in the group."""
        fill_mean, fill_std = (0.0, 0.0) if group_idx in self._zero_fill_group_ids else (self.fill_mean, self.fill_std)

        for layer_name in self.group_to_layers.get(group_idx, []):
            kv_cache = self.kv_caches.get(layer_name) if self.kv_caches else None
            tensors = (kv_cache,) if isinstance(kv_cache, torch.Tensor) else kv_cache
            if not isinstance(tensors, (list, tuple)) or not all(isinstance(t, torch.Tensor) for t in tensors):
                logger.warning_once(
                    "DecodeBenchConnector: skipping fill for layer %s whose KV "
                    "cache is %s, not a tensor or a list/tuple of tensors.",
                    layer_name,
                    type(kv_cache).__name__,
                )
                continue
            for tensor in tensors:
                rows_per_block = self._rows_per_block(tensor)
                if rows_per_block:
                    self._fill_block_tensor(tensor, _block_rows(block_ids, rows_per_block), fill_mean, fill_std)
                elif isinstance(kv_cache, torch.Tensor):
                    self._fill_block_tensor(tensor, block_ids, fill_mean, fill_std)
                else:
                    self._fill_state_tensor(tensor, fill_mean, fill_std)

    def _rows_per_block(self, tensor: torch.Tensor) -> int:
        """Number of consecutive rows of ``tensor`` that hold one block, 0 if unknown.

        The first dimension is the block index for the KDA state and the Kimi
        C8 cache (one row per block). vLLM-Ascend allocates
        ``num_blocks * kernel_blocks_per_manager`` rows for an MLA layer that
        runs on kernel blocks smaller than the scheduler block, so a block
        spans ``kernel_blocks_per_manager`` rows there.
        """
        num_blocks = self._num_blocks
        if not num_blocks or tensor.shape[0] % num_blocks:
            return 0
        return tensor.shape[0] // num_blocks


def _block_rows(block_ids: list[int], rows_per_block: int) -> list[int]:
    """Cache rows that hold ``block_ids`` when a block spans ``rows_per_block`` rows."""
    if rows_per_block == 1:
        return block_ids
    return [row for block_id in block_ids for row in range(block_id * rows_per_block, (block_id + 1) * rows_per_block)]


class DecodeBenchSharedConnector(DecodeBenchConnector):
    """DecodeBenchConnector that supports hybrid prefix sharing."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        if role == KVConnectorRole.WORKER:
            self.connector_worker = _BlockFillWorker(vllm_config, kv_cache_config)

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        sched = self.connector_scheduler
        if (
            sched is not None
            and num_computed_tokens == 0
            and getattr(request, "num_preemptions", 0) > 0
            and request.request_id in sched._filled_requests
        ):
            # Preempted request: its KV blocks were freed. Upstream returns 0
            # here, which forces a REAL full-length chunked prefill (~140 s
            # for ISL=131k at 512-token chunks). Drop the once-only guard so
            # the request is dummy-refilled instead.
            sched._filled_requests.discard(request.request_id)
        return super().get_num_new_matched_tokens(request, num_computed_tokens)
