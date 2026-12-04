"""Kimi K3 Decode MegaMoE integration.

The Decode kernel combines routed latent-MoE, shared dense-MoE, EP dispatch,
and dense-TP reduction in one CANNBot-DSL operation.  Imports for the DSL are
kept lazy because the feature is optional and ordinary K3 inference must still
work with a standard vLLM-Ascend installation.

Three properties of the operator package drive the structure of this module:

* ``get_symm_buffer_for_mega_moe`` and the DSL ``CommContext`` resolve an HCCL
  communicator *by name* without initialising it, so every group they touch must
  have run its communicator initialisation first.
* ``torch.distributed.get_backend(group)`` returns the backend *name* (a str),
  not the ``ProcessGroupHCCL`` object that owns ``get_hccl_comm_name``.
* ``ops.mega_moe.mega_moe`` validates a strict tensor ABI (3-D C0-16 routed
  carriers, rank-4 descale tensors, FRACTAL_NZ shared experts, a router padded
  to a multiple of 64 experts).  Everything is materialised once in
  :func:`prepare_decode_megamoe_weights`; the per-call path only launches.
"""

from __future__ import annotations

from typing import Any

import torch


EP_PROVIDER_CONTEXT_BYTES = 16_400
DECODE_TOKEN_MIN = 8
DECODE_TOKEN_MAX = 256
SUPPORTED_EP_SIZES = (2, 4, 8, 16, 32, 64, 128)
SUPPORTED_TP_SIZES = (2, 4, 8)
# ``MegaMoeKimi3DslConfig.router_experts`` pads the routed expert count to this width.
ROUTER_EXPERT_ALIGNMENT = 64
# torch_npu ACL_FORMAT_FRACTAL_NZ
ACL_FORMAT_FRACTAL_NZ = 29


def is_decode_forward() -> bool:
    """True when every attention layer of the current step is a pure decode step."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict) or not metadata:
        return False
    saw_decode = False
    for layer_metadata in metadata.values():
        if getattr(layer_metadata, "num_prefills", 0) != 0:
            return False
        if getattr(layer_metadata, "num_decode_tokens", getattr(layer_metadata, "num_decodes", 0)) > 0:
            saw_decode = True
    return saw_decode


def _provider_from_symm_buffer(sym_buffer: Any, *, ep_world_size: int, required_bytes: int):
    if int(sym_buffer.ep_world_size) != ep_world_size:
        raise ValueError("Original EP buffer does not match the Decode MegaMoE EP group")
    if int(sym_buffer.topo_type) != 0:
        raise RuntimeError(
            "Decode MegaMoE requires directly accessible UBMEM peer windows, "
            f"got topo_type={sym_buffer.topo_type}"
        )
    capacity = int(sym_buffer.ccl_buffer_size)
    if capacity < required_bytes:
        raise ValueError(
            f"Decode MegaMoE EP allocation has {capacity} bytes, "
            f"but the kernel requires {required_bytes}"
        )
    source = sym_buffer.context
    if source.dtype not in (torch.int32, torch.uint8) or not source.is_contiguous():
        raise ValueError("Original MegaMoE EP context must be contiguous int32 or uint8")
    source_bytes = source.view(torch.uint8).reshape(-1)
    if source_bytes.numel() < EP_PROVIDER_CONTEXT_BYTES:
        raise ValueError(
            f"Original EP context has {source_bytes.numel()} bytes, "
            f"need at least {EP_PROVIDER_CONTEXT_BYTES}"
        )
    provider_cpu = source_bytes[:EP_PROVIDER_CONTEXT_BYTES].cpu().clone()
    header = provider_cpu.view(torch.int32)
    if int(header[0]) != int(sym_buffer.rank_id):
        raise ValueError("Original EP descriptor rank does not match its owner")
    header[1] = ep_world_size
    addresses = provider_cpu.view(torch.int64)[2 : 2 + ep_world_size]
    if bool(((addresses <= 0) | (addresses % 512 != 0)).any()):
        raise ValueError("Decode MegaMoE EP peer buffers must be nonzero and 512-byte aligned")
    provider = provider_cpu.to(source.device)
    provider._mega_moe_provider_owner = sym_buffer
    provider._mega_moe_registered_buffer_bytes = capacity
    return provider, capacity


def _hccl_backend(device_group):
    """Return the torch_npu ``ProcessGroupHCCL`` backend of a ``torch.distributed`` group.

    ``torch.distributed.get_backend(group)`` returns the backend *name* (e.g. ``"hccl"``),
    not the backend object, so it cannot be used to reach the HCCL communicator.
    """
    backend = device_group._get_backend(torch.device("npu"))
    if not hasattr(backend, "get_hccl_comm_name"):
        raise RuntimeError("Decode MegaMoE requires the torch_npu HCCL process-group backend")
    return backend


def _init_hccl_communicator(device_group) -> str:
    """Initialise the group's HCCL communicator and return its name.

    Both ``get_symm_buffer_for_mega_moe`` and the DSL ``CommContext`` look the
    communicator up by name without initialising it; a freshly created group that has
    not run a collective yet has neither an initialised communicator nor a name.
    """
    import torch.distributed as dist

    backend = _hccl_backend(device_group)
    name = backend.get_hccl_comm_name(dist.get_rank(device_group), init_comm=True)
    torch.distributed.barrier(group=device_group, device_ids=[torch.npu.current_device()])
    return name


def create_decode_megamoe_context(ep_group, tp_group, model_config, tokens: int):
    """Allocate the unified EP and dense-TP communication carrier."""
    import torch.distributed as dist
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe
    from cannbotdsl.ops.distributed import CommContext, CommEngine, get_comm_context
    from ops.mega_moe import (
        EP_PROVIDER_CONTEXT_BYTES as DSL_EP_PROVIDER_CONTEXT_BYTES,
    )
    from ops.mega_moe import MegaMoeKimi3DslConfig, build_unified_context_carrier

    if DSL_EP_PROVIDER_CONTEXT_BYTES != EP_PROVIDER_CONTEXT_BYTES:
        raise RuntimeError(
            "Decode MegaMoE provider context size mismatch: "
            f"integration {EP_PROVIDER_CONTEXT_BYTES} bytes, operator {DSL_EP_PROVIDER_CONTEXT_BYTES} bytes"
        )
    ep_device_group = getattr(ep_group, "device_group", ep_group)
    tp_device_group = getattr(tp_group, "device_group", tp_group)
    ep_world_size = dist.get_world_size(ep_device_group)
    tp_world_size = dist.get_world_size(tp_device_group)
    if ep_world_size not in SUPPORTED_EP_SIZES:
        raise ValueError(f"Decode MegaMoE requires EP size in {SUPPORTED_EP_SIZES}, got {ep_world_size}")
    if tp_world_size not in SUPPORTED_TP_SIZES:
        raise ValueError(f"Decode MegaMoE requires dense TP size in {SUPPORTED_TP_SIZES}, got {tp_world_size}")
    if type(tokens) is not int or not DECODE_TOKEN_MIN <= tokens <= DECODE_TOKEN_MAX:
        raise ValueError(
            f"Decode MegaMoE local token capacity must be in [{DECODE_TOKEN_MIN}, {DECODE_TOKEN_MAX}], got {tokens}"
        )

    config = MegaMoeKimi3DslConfig(
        tokens=tokens,
        hidden=model_config.hidden_size,
        latent=model_config.routed_expert_hidden_size,
        intermediate=model_config.moe_intermediate_size,
        routed_experts=model_config.num_experts,
        shared_experts=model_config.num_shared_experts,
        n_activated_experts=model_config.num_experts_per_token,
        w2_layout="nk_format50",
        workspace_bytes=512,
        ep_world_size=ep_world_size,
        tp_world_size=tp_world_size,
        ep_ccl_buffer_size=1024 * 1024 * 1024,
        tp_ccl_buffer_size=128 * 1024 * 1024,
    )
    # Both communicators must exist before anything resolves them by name.
    ep_group_name = _init_hccl_communicator(ep_device_group)
    tp_group_name = _init_hccl_communicator(tp_device_group)
    ep_sym_buffer = get_symm_buffer_for_mega_moe(
        ep_device_group,
        num_experts=model_config.num_experts,
        num_max_tokens_per_rank=4 * tokens,
        num_topk=model_config.num_experts_per_token,
        hidden=model_config.routed_expert_hidden_size,
        intermediate_hidden=2 * model_config.moe_intermediate_size,
        dispatch_quant_mode=4,
        dispatch_quant_out_dtype=torch.float8_e4m3fn,
    )

    provider, ep_buffer_bytes = _provider_from_symm_buffer(
        ep_sym_buffer,
        ep_world_size=ep_world_size,
        required_bytes=config.required_ep_window_bytes,
    )

    tp_window_bytes = config.shared_tp_window_bytes
    tp_buffer_bytes = max(tp_window_bytes, 2 * 1024 * 1024)
    tp_context = get_comm_context(
        CommContext,
        tp_group_name,
        op_name="kimi_decode_megamoe_tp",
        comm_engine=CommEngine(
            protocol=CommEngine.Protocol.UBMEM,
            buffer_source=CommEngine.BufferSource.SELF_REGISTERED,
            buffer_size=tp_buffer_bytes,
        ),
    )
    tp_context._mega_moe_registered_buffer_bytes = tp_buffer_bytes
    epoch = torch.zeros(1, dtype=torch.int32, device=provider.device)
    error = torch.zeros(16, dtype=torch.int32, device=provider.device)
    context = build_unified_context_carrier(
        provider,
        tp_context,
        epoch,
        error,
        ep_world_size=ep_world_size,
        tp_world_size=tp_world_size,
        ep_buffer_bytes=ep_buffer_bytes,
        tp_buffer_bytes=tp_buffer_bytes,
        required_tp_buffer_bytes=tp_window_bytes,
    )
    context._mega_moe_context_owners = (ep_sym_buffer, tp_context, provider, epoch, error)
    # Diagnostics only; the launch kwargs below must stay exactly the operator's signature.
    context._mega_moe_group_names = (ep_group_name, tp_group_name)
    return context, {
        "ep_world_size": ep_world_size,
        "ep_ccl_buffer_size": ep_buffer_bytes,
        "tp_world_size": tp_world_size,
        "tp_ccl_buffer_size": tp_buffer_bytes,
    }


def _quantize_decode_latent(weight: torch.Tensor):
    import torch_npu

    nk_weight = torch_npu.npu_format_cast(weight, 2).t().contiguous()
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        nk_weight, dst_type=torch.float8_e4m3fn
    )
    _, k = nk_weight.shape
    packed = torch_npu.npu_format_cast(quantized.t().contiguous(), 29)
    scale = scale.view(torch.uint8).reshape(weight.shape[1], k // 64, 2).transpose(0, 1).contiguous()
    return packed, scale


def _prepare_latent_projections(layer, hidden: int, latent: int) -> None:
    for name, projection, k, n in (
        ("routed_expert_down_proj", layer.routed_expert_down_proj, hidden, latent),
        ("routed_expert_up_proj", layer.routed_expert_up_proj, latent, hidden),
    ):
        weight = projection.weight.detach()
        scale = getattr(projection, "weight_scale", None)
        if weight.dtype == torch.bfloat16 and scale is None and tuple(weight.shape) == (k, n):
            weight, scale = _quantize_decode_latent(weight)
        if weight.dtype != torch.float8_e4m3fn or tuple(weight.shape) != (k, n):
            raise ValueError(
                f"Decode MegaMoE {name} requires MXFP8 weight shape {(k, n)}, "
                f"got dtype={weight.dtype}, shape={tuple(weight.shape)}"
            )
        if scale is None or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(f"Decode MegaMoE {name} requires E8M0 weight scales")
        if scale.dim() != 3 or tuple(scale.shape) != (k // 64, n, 2):
            raise ValueError(
                f"Decode MegaMoE {name} scales must use the framework [K/64, N, 2] layout, "
                f"got {tuple(scale.shape)}"
            )
        projection.register_buffer("decode_megamoe_weight", weight, persistent=False)
        projection.register_buffer("decode_megamoe_scale", scale.detach(), persistent=False)


def _prepare_routed_experts(layer, latent: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the 3-D routed weight carriers and rank-4 descale tensors.

    The regular MC2 path keeps per-expert FRACTAL_NZ tensors in Python lists; those
    cannot be re-combined into the single contiguous C0-16 carrier the DSL kernel
    binds zero-copy, so the quant method materialises the 3-D carrier directly
    (``cann_mega_moe_decode_w13`` / ``cann_mega_moe_decode_w2``).
    """
    routed = getattr(layer.experts, "routed_experts", layer.experts)
    w1 = getattr(routed, "cann_mega_moe_decode_w13", None)
    w2 = getattr(routed, "cann_mega_moe_decode_w2", None)
    if w1 is None or w2 is None:
        raise ValueError(
            "Decode MegaMoE requires 3-D FRACTAL_NZ_C0_16 routed expert carriers "
            "(cann_mega_moe_decode_w13 / cann_mega_moe_decode_w2) from the quant method"
        )
    s1 = getattr(routed, "cann_mega_moe_w13_weight_scale_list", None)
    s2 = getattr(routed, "cann_mega_moe_w2_weight_scale_list", None)
    if not s1 or not s2 or len(s1) != len(s2):
        raise ValueError("Decode MegaMoE routed expert scales are unavailable after quantization")
    # aclnnStack has no FLOAT8_E8M0 kernel; stack the raw bytes (the operator accepts
    # E8M0 scales in uint8 storage) and keep the semantic dtype only if it stacks.
    def _stack_scales(values):
        if values[0].dtype == torch.float8_e8m0fnu:
            return torch.stack([value.detach().view(torch.uint8) for value in values], dim=0).contiguous()
        return torch.stack([value.detach() for value in values], dim=0).contiguous()

    descale_w1 = _stack_scales(s1)
    descale_w2 = _stack_scales(s2)
    local_experts = w1.shape[0]
    intermediate = descale_w1.shape[1] // 2
    expected = {
        "w1": (local_experts, 2 * intermediate, latent // 2),
        "w2": (local_experts, latent, intermediate // 2),
        "descale_w1": (local_experts, 2 * intermediate, latent // 64, 2),
        "descale_w2": (local_experts, latent, intermediate // 64, 2),
    }
    for name, tensor in (("w1", w1), ("w2", w2), ("descale_w1", descale_w1), ("descale_w2", descale_w2)):
        if tuple(tensor.shape) != expected[name]:
            raise ValueError(f"Decode MegaMoE {name} has shape {tuple(tensor.shape)}, expected {expected[name]}")
    if descale_w1.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("Decode MegaMoE routed expert scales must be E8M0 (or its uint8 storage)")
    return w1, w2, descale_w1, descale_w2


def _prepare_shared_experts(layer) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-expert weights as [in, out] BF16 FRACTAL_NZ carriers."""
    import torch_npu

    gate_up = layer.shared_experts.gate_up_proj.weight.detach()
    down = layer.shared_experts.down_proj.weight.detach()
    if gate_up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
        raise ValueError(
            f"Decode MegaMoE requires BF16 shared expert weights, got {gate_up.dtype}/{down.dtype}"
        )
    sw1 = torch_npu.npu_format_cast(gate_up.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
    sw2 = torch_npu.npu_format_cast(down.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
    return sw1, sw2


def _prepare_router(layer, hidden: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Gate weight and bias zero-padded to the hardware router width."""
    num_experts = layer.config.num_experts
    router_experts = ((num_experts + ROUTER_EXPERT_ALIGNMENT - 1) // ROUTER_EXPERT_ALIGNMENT) * (
        ROUTER_EXPERT_ALIGNMENT
    )
    gate_weight = layer.gate.weight.detach()
    if gate_weight.dim() != 2 or tuple(gate_weight.shape) != (num_experts, hidden):
        raise ValueError(f"Decode MegaMoE router weight has shape {tuple(gate_weight.shape)}")
    wg = torch.zeros((router_experts, hidden), dtype=gate_weight.dtype, device=gate_weight.device)
    wg[:num_experts].copy_(gate_weight)
    bias = torch.zeros((router_experts,), dtype=torch.float32, device=gate_weight.device)
    bias[:num_experts].copy_(layer.gate.e_score_correction_bias.detach().float())
    norm = (
        layer.routed_expert_norm.weight.detach().float().contiguous()
        if layer.routed_expert_norm is not None
        else None
    )
    return wg, bias, norm


def prepare_decode_megamoe_weights(layer, capacity: int) -> None:
    """Create graph-stable Decode MegaMoE weight views after quant finalisation."""
    if layer.shared_experts is None or layer.routed_expert_down_proj is None:
        raise ValueError("Decode MegaMoE requires Kimi latent and shared experts")
    if not DECODE_TOKEN_MIN <= capacity <= DECODE_TOKEN_MAX:
        raise ValueError(f"Decode MegaMoE capacity must be in [{DECODE_TOKEN_MIN}, {DECODE_TOKEN_MAX}]")
    hidden = layer.config.hidden_size
    latent = layer.config.routed_expert_hidden_size
    _prepare_latent_projections(layer, hidden, latent)
    w1, w2, descale_w1, descale_w2 = _prepare_routed_experts(layer, latent)
    sw1, sw2 = _prepare_shared_experts(layer)
    wg, bias, norm = _prepare_router(layer, hidden)
    layer.register_buffer("decode_megamoe_shared_gate_up", sw1, persistent=False)
    layer.register_buffer("decode_megamoe_shared_down", sw2, persistent=False)
    layer.register_buffer("decode_megamoe_router_weight", wg, persistent=False)
    layer.register_buffer("decode_megamoe_router_bias", bias, persistent=False)
    if norm is not None:
        layer.register_buffer("decode_megamoe_norm_weight", norm, persistent=False)
    layer._decode_megamoe_weight_payload = (w1, w2, descale_w1, descale_w2)
    layer._decode_megamoe_capacity = capacity


def run_decode_megamoe(layer, hidden_states: torch.Tensor, decode_context) -> torch.Tensor:
    """Run the fused K3 Decode operator for one MoE layer."""
    from ops.mega_moe import mega_moe

    context, comm_kwargs = decode_context
    w1, w2, descale_w1, descale_w2 = layer._decode_megamoe_weight_payload
    situ = layer.experts.moe_config
    result = mega_moe(
        x=hidden_states,
        wg=layer.decode_megamoe_router_weight,
        w_latent_down=layer.routed_expert_down_proj.decode_megamoe_weight,
        w_latent_down_scale=layer.routed_expert_down_proj.decode_megamoe_scale,
        w_latent_up=layer.routed_expert_up_proj.decode_megamoe_weight,
        w_latent_up_scale=layer.routed_expert_up_proj.decode_megamoe_scale,
        w1=w1,
        w2=w2,
        sw1=layer.decode_megamoe_shared_gate_up,
        sw2=layer.decode_megamoe_shared_down,
        norm_weight=layer.decode_megamoe_norm_weight,
        bias=layer.decode_megamoe_router_bias,
        descale_w1=descale_w1,
        descale_w2=descale_w2,
        context=context,
        n_activated_experts=layer.config.num_experts_per_token,
        route_scale=float(layer.config.routed_scaling_factor),
        norm_eps=float(layer.config.rms_norm_eps),
        situ_beta=float(situ.activation_situ_beta or 1.0),
        situ_linear_beta=float(situ.activation_situ_linear_beta or 0.0),
        **comm_kwargs,
    )
    return result[0] if isinstance(result, tuple) else result


class DecodeMegaMoERunner:
    """Runtime MegaMoE selection for one MoE layer.

    The selection runs inside the opaque ``ascend_kimi_moe`` custom op, i.e. when an
    ACL graph is *captured* with the real decode metadata of that batch size, instead
    of when ``torch.compile`` traces the model with profiling dummy inputs.
    """

    def __init__(self, layer, decode_context, capacity: int) -> None:
        self.layer = layer
        self.decode_context = decode_context
        self.capacity = capacity
        self.launches = 0

    def should_run(self, hidden_states: torch.Tensor, shared_experts_input: torch.Tensor | None) -> bool:
        # The kernel computes the shared experts itself; a pre-computed shared input
        # (multistream overlap) must keep the regular path.
        if shared_experts_input is not None:
            return False
        if not DECODE_TOKEN_MIN <= hidden_states.shape[0] <= self.capacity:
            return False
        return is_decode_forward()

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.launches += 1
        return run_decode_megamoe(self.layer, hidden_states, self.decode_context)
