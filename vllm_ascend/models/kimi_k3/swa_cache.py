# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""One padded page and BlockPool for Kimi MLA/indexer, KDA and SWA."""

import math
from dataclasses import replace

from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec, UniformTypeKVCacheSpecs

from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    is_kimi_gqa_draft_spec,
)
from vllm_ascend.models.kimi_k3.cache_config import append_kimi_gqa_draft_groups, make_kimi_cache_groups

# The shared page is subdivided at the native Ascend attention granularity.
KIMI_CACHE_KERNEL_BLOCK_SIZE = 128


def uses_kimi_swa_cache(groups):
    return any(getattr(g.kv_cache_spec, "shared_page_size", 0) for g in groups)


def _layer_spec(group, name):
    spec = group.kv_cache_spec
    return spec.kv_cache_specs[name] if isinstance(spec, UniformTypeKVCacheSpecs) else spec


def kimi_swa_cache_groups(config, specs):
    """Pair MLA/indexer before padding all physical layer pages to one size."""
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("Kimi SWA DSpark requires the hybrid KV cache manager")
    draft = {n: s for n, s in specs.items() if is_kimi_gqa_draft_spec(s)}
    main = {
        n: s for n, s in specs.items() if isinstance(s, AscendMLAAttentionSpec) and not getattr(s, "is_draft", False)
    }
    indexer = {n: s for n, s in specs.items() if isinstance(s, AscendSFAIndexerCacheSpec)}
    recurrent = {n: s for n, s in specs.items() if isinstance(s, MambaSpec)}
    if not main or not draft or len(main) + len(indexer) + len(recurrent) + len(draft) != len(specs):
        raise ValueError("Unsupported cache role in Kimi SWA DSpark")
    attention = {**main, **indexer, **draft}
    block_sizes = {s.block_size for s in attention.values()}
    if len(block_sizes) != 1 or any(s.tokens_per_state != 1 for s in attention.values()):
        raise ValueError("Kimi SWA pages require identical uncompressed attention block sizes")
    block_size = block_sizes.pop()
    if block_size % KIMI_CACHE_KERNEL_BLOCK_SIZE:
        raise ValueError("Kimi SWA cache blocks must contain whole 128-token kernel pages")
    units = block_size // KIMI_CACHE_KERNEL_BLOCK_SIZE
    by_index = {extract_layer_index(n): n for n in main}
    if len(by_index) != len(main):
        raise ValueError("Kimi target MLA layer indices must be unique")
    paired = {}
    for name, spec in indexer.items():
        owner = by_index.get(extract_layer_index(name))
        if owner is None or owner in paired or spec.sfa_dcp_replicated_indexer_size != 1:
            raise ValueError("Each Kimi indexer must have one MLA owner with the same DCP token partition")
        paired[owner] = name

    def raw(spec):
        return replace(spec, page_size_padded=None).page_size_bytes

    complete = [raw(s) + (raw(indexer[paired[n]]) if n in paired else 0) for n, s in main.items()]
    # Every kernel component begins at a DMA-aligned address. PA_NZ also
    # requires its manager stride to contain whole native C8 kernel pages.
    alignment = math.lcm(*(get_dtype_size(s.dtype) for s in attention.values()), 32) * units
    for spec in main.values():
        if spec.static_fp8_pa_nz:
            alignment = math.lcm(alignment, spec.static_fp8_kernel_block_size * spec.static_fp8_width)
    page = max(*complete, *(raw(s) for s in (*draft.values(), *recurrent.values())))
    page = cdiv(page, alignment) * alignment
    normalized = {}
    for name, spec in main.items():
        index_bytes = raw(indexer[paired[name]]) if name in paired else 0
        normalized[name] = replace(spec, page_size_padded=page - index_bytes)
    normalized.update((n, replace(s, shared_page_size=page)) for n, s in indexer.items())
    normalized.update((n, replace(s, page_size_padded=page)) for n, s in recurrent.items())
    normalized.update((n, replace(s, page_size_padded=page, shared_page_size=page)) for n, s in draft.items())
    specs.update(normalized)
    ordered_main = sorted(main, key=extract_layer_index)
    full = {}
    for name in ordered_main:
        full[name] = normalized[name]
        if name in paired:
            full[paired[name]] = normalized[paired[name]]
    groups = make_kimi_cache_groups(
        full,
        {n: normalized[n] for n in sorted(recurrent, key=extract_layer_index)},
        recurrent_group_size=len(main),
        uniform_recurrent=False,
    )
    if groups is None:
        raise ValueError("Kimi MLA/indexer components must share full-history ownership")
    groups = append_kimi_gqa_draft_groups(groups, {n: normalized[n] for n in sorted(draft)})
    logger.info(
        "Kimi SWA shared cache: block=%d, bytes/page=%d, MLA pages=%d, indexer components=%d, group layers=%s",
        block_size,
        page,
        len(main),
        len(indexer),
        [len(group.layer_names) for group in groups],
    )
    return groups


def kimi_swa_cache_layout(groups):
    """Return the common page, slot count and (slot, kernel-byte-offset) per component.

    Each manager page contains native kernel pages. Within each kernel page,
    MLA and its indexer occupy adjacent components; other groups reuse the
    entire manager page at disjoint live BlockPool IDs.
    """
    page = next(g.kv_cache_spec.shared_page_size for g in groups if getattr(g.kv_cache_spec, "shared_page_size", 0))
    placements = {}
    slots = 0
    for group in groups:
        indexer = {
            extract_layer_index(n): n
            for n in group.layer_names
            if isinstance(_layer_spec(group, n), AscendSFAIndexerCacheSpec)
        }
        owners = [n for n in group.layer_names if not isinstance(_layer_spec(group, n), AscendSFAIndexerCacheSpec)]
        slots = max(slots, len(owners))
        for slot, name in enumerate(owners):
            placements[name] = (slot, 0)
            spec = _layer_spec(group, name)
            if isinstance(spec, AscendMLAAttentionSpec):
                index_name = indexer.pop(extract_layer_index(name), None)
                if index_name is not None:
                    units = spec.block_size // KIMI_CACHE_KERNEL_BLOCK_SIZE
                    placements[index_name] = (slot, spec.real_page_size_bytes // units)
        if indexer:
            raise ValueError("Projected Kimi indexer has no local MLA owner")
    return page, slots, placements


def kimi_swa_pool_bytes(groups):
    page, slots, _ = kimi_swa_cache_layout(groups)
    return page * slots


def kimi_swa_max_memory(config, groups):
    blocks = sum(
        max(
            (
                cdiv(_layer_spec(g, n).max_memory_usage_bytes(config), _layer_spec(g, n).page_size_bytes)
                for n in g.layer_names
            ),
            default=0,
        )
        for g in groups
    )
    return blocks * kimi_swa_pool_bytes(groups)


def kimi_swa_cache_config(config, groups, available_memory):
    page, slots, placements = kimi_swa_cache_layout(groups)
    pool_bytes = slots * page
    num_blocks = config.cache_config.num_gpu_blocks_override
    if num_blocks is None:
        num_blocks = available_memory // pool_bytes if pool_bytes else 0
    size = pool_bytes * num_blocks
    logger.info(
        "Kimi SWA BlockPool: available_bytes=%d, page_bytes=%d, physical_layer_slots=%d, "
        "bytes_per_block=%d, num_blocks=%d, allocated_bytes=%d, target_dcp=%d",
        available_memory,
        page,
        slots,
        pool_bytes,
        num_blocks,
        size,
        config.parallel_config.decode_context_parallel_size,
    )
    tensors = [
        KVCacheTensor(
            size=size,
            layers=[name],
            offset=slot * num_blocks * page + offset,
            layer_stride=num_blocks * page,
            block_stride=page,
        )
        for name, (slot, offset) in placements.items()
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
    )
