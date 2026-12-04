# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared full-history and recurrent grouping for Kimi K3 and K3.1."""

from dataclasses import replace

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.core.kv_cache_interface import AscendGQADraftSlidingWindowSpec, is_kimi_gqa_draft_spec
from vllm_ascend.utils import vllm_version_is

# vLLM main moved this helper to kv_cache_planning after v0.32.0.
if vllm_version_is("0.30.0") or vllm_version_is("0.32.0"):
    from vllm.v1.core.kv_cache_utils import (
        _get_kv_cache_bytes_per_block,
        create_kv_cache_group_specs,
        may_override_num_blocks,
    )
else:
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        create_kv_cache_group_specs,
        may_override_num_blocks,
    )


_KIMI_K3_TARGET_LAYER_PREFIX = "language_model.model.layers."
_KIMI_K3_DRAFT_LAYER_PREFIX = "model.layers."


def make_kimi_cache_groups(
    full_history_specs: dict[str, KVCacheSpec],
    recurrent_specs: dict[str, MambaSpec],
    *,
    recurrent_group_size: int,
    uniform_recurrent: bool,
) -> list[KVCacheGroupSpec] | None:
    """Share full-history ownership and balance recurrent groups by slot budget.

    Callers validate roles and geometry, and supply specs in layer order with
    target attention first for scheduler conversion. The recurrent slot budget
    is explicit: SWA uses the number of complete target MLA pages, excluding
    indexer component names and independently owned draft groups. Legacy MLA
    drafts can include their full-history pages in that budget.
    """
    full_history = UniformTypeKVCacheSpecs.from_specs(full_history_specs)
    if full_history is None:
        return None
    groups = [KVCacheGroupSpec(list(full_history_specs), full_history)]
    names = list(recurrent_specs)
    count = cdiv(len(names), recurrent_group_size)
    recurrent_layers = [names[i::count] for i in range(count)]
    if uniform_recurrent:
        for layer_names in recurrent_layers:
            group_specs = {name: recurrent_specs[name] for name in layer_names}
            uniform = UniformTypeKVCacheSpecs.from_specs(group_specs)
            assert uniform is not None
            groups.append(KVCacheGroupSpec(layer_names, uniform))
    elif recurrent_layers:
        groups.extend(create_kv_cache_group_specs(recurrent_specs, recurrent_layers))
    return groups


def _get_kimi_k3_dspark_mixed_kv_cache_groups(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> list[KVCacheGroupSpec] | None:
    """Build topology-independent Kimi K3 DSpark scheduler groups.

    Target and causal draft attention layers require the same full-sequence
    block ownership. Putting them in one UniformType group lets them share one
    scheduler block table while preserving a separate physical page per layer.
    Recurrent layers are split into the fewest balanced groups whose size does
    not exceed the attention group. This minimizes scheduler groups while
    keeping the recurrent groups balanced.

    Block and page sizes are resolved by the runtime and intentionally not
    fixed here: TP8 and TP16 produce different sizes but the same ownership
    relation. An unrecognized or incompatible signature falls back to vLLM's
    generic hybrid grouping.
    """
    target_attention_specs = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if name.startswith(_KIMI_K3_TARGET_LAYER_PREFIX) and isinstance(spec, FullAttentionSpec)
    }
    draft_attention_specs = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if name.startswith(_KIMI_K3_DRAFT_LAYER_PREFIX) and isinstance(spec, FullAttentionSpec)
    }
    mamba_specs = {
        name: spec
        for name, spec in kv_cache_spec.items()
        if name.startswith(_KIMI_K3_TARGET_LAYER_PREFIX) and isinstance(spec, MambaSpec)
    }

    matched_layer_count = len(target_attention_specs) + len(draft_attention_specs) + len(mamba_specs)
    if (
        not target_attention_specs
        or not draft_attention_specs
        or not mamba_specs
        or matched_layer_count != len(kv_cache_spec)
    ):
        return None

    attention_specs = [*target_attention_specs.values(), *draft_attention_specs.values()]
    all_specs = [*attention_specs, *mamba_specs.values()]
    # Only attention layers share a scheduler block table. Mamba keeps its
    # own groups and may use max_model_len as block_size when cache_mode=none.
    if (
        len({spec.block_size for spec in attention_specs}) != 1
        or len({spec.page_size_bytes for spec in all_specs}) != 1
    ):
        return None

    first_mamba_spec = next(iter(mamba_specs.values()))
    if any(spec != first_mamba_spec for spec in mamba_specs.values()):
        return None

    # Insert target attention first. generate_scheduler_kv_cache_config unwraps a
    # UniformType group to its first spec, and this representative is registered
    # with the FullAttentionManager needed by both target and draft attention.
    mixed_attention_specs = {**target_attention_specs, **draft_attention_specs}
    groups = make_kimi_cache_groups(
        mixed_attention_specs,
        mamba_specs,
        recurrent_group_size=len(mixed_attention_specs),
        uniform_recurrent=True,
    )
    if groups is None:
        return None

    logger.info(
        "Using Kimi K3 DSpark mixed KV grouping: %d target + %d draft attention layers, followed by Mamba groups %s",
        len(target_attention_specs),
        len(draft_attention_specs),
        [len(group.layer_names) for group in groups[1:]],
    )
    return groups


def append_kimi_gqa_draft_groups(groups, draft):
    """Keep each native GQA geometry separate from target and recurrent ownership."""
    by_spec = {}
    for name, spec in draft.items():
        if not is_kimi_gqa_draft_spec(spec):
            raise ValueError(f"Kimi GQA draft layer {name} has an unmarked cache spec")
        by_spec.setdefault(spec, []).append(name)
    groups.extend(KVCacheGroupSpec(names, spec, is_eagle_group=True) for spec, names in by_spec.items())
    return groups


def get_kimi_gqa_draft_layout(groups, num_indexer_slots, indexer_page):
    """Offsets in the indexer/draft region, in bytes per manager block ID."""
    region_size = num_indexer_slots * indexer_page
    layers = []
    for group in groups:
        group_spec = group.kv_cache_spec
        # All layers within this group hold the same IDs and need distinct
        # planes. Other groups acquire disjoint IDs from the same BlockPool.
        next_slot = 0
        for name in group.layer_names:
            spec = group_spec.kv_cache_specs[name] if isinstance(group_spec, UniformTypeKVCacheSpecs) else group_spec
            if not getattr(spec, "is_draft", False):
                continue
            if (
                isinstance(group_spec, AscendGQADraftSlidingWindowSpec)
                and group_spec.can_overlay_indexer
                and next_slot + 2 <= num_indexer_slots
            ):
                offset = next_slot * indexer_page
                next_slot += 2
            else:
                offset = region_size
                region_size += spec.page_size_bytes
            layers.append((name, spec.page_size_bytes, offset))
    return layers, region_size


def get_kimi_gqa_draft_tensors(draft_layers, num_blocks, backing_size, offset):
    """Materialize native draft planes for either Kimi target planner."""
    return [
        KVCacheTensor(
            size=backing_size,
            layers=[name],
            offset=offset + draft_offset * num_blocks,
            layer_stride=page_bytes * num_blocks,
            block_stride=page_bytes,
        )
        for name, page_bytes, draft_offset in draft_layers
    ]


def kimi_gqa_pool_bytes(groups):
    """Target groups alias native slots; draft planes occupy a private region."""
    target = [group for group in groups if group.layer_names and not is_kimi_gqa_draft_spec(group.kv_cache_spec)]
    _, draft_bytes = get_kimi_gqa_draft_layout(groups, 0, 0)
    return (_get_kv_cache_bytes_per_block(target) if target else 0) + draft_bytes


def kimi_gqa_cache_config(config, groups, available_memory, target_config_factory):
    """Append native draft planes to K3's existing target allocation.

    A private draft region is necessary: its all-K/all-V planes cannot alias
    the target's block-first pages at arbitrary manager block IDs.
    """
    target = [group for group in groups if group.layer_names and not is_kimi_gqa_draft_spec(group.kv_cache_spec)]
    draft_layers, draft_bytes = get_kimi_gqa_draft_layout(groups, 0, 0)
    target_bytes = _get_kv_cache_bytes_per_block(target) if target else 0
    bytes_per_block = target_bytes + draft_bytes
    if not draft_layers or bytes_per_block <= 0:
        raise ValueError("Kimi GQA cache layout requires materializable layers and draft groups")
    num_blocks = may_override_num_blocks(config, available_memory // bytes_per_block)
    if target_bytes:
        target_config = target_config_factory(config, target, num_blocks * target_bytes)
    else:
        # Worker projection can retain empty target groups on a draft-only rank.
        target_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=target,
            prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        )
    if target_config.num_blocks != num_blocks:
        raise ValueError("Kimi target and draft must agree on the number of shared pool IDs")
    size = bytes_per_block * num_blocks
    tensors = [replace(tensor, size=size) for tensor in target_config.kv_cache_tensors]
    tensors.extend(get_kimi_gqa_draft_tensors(draft_layers, num_blocks, size, target_bytes * num_blocks))
    return replace(target_config, kv_cache_groups=groups, kv_cache_tensors=tensors)
