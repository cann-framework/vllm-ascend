import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from transformers import Qwen3Config
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

from vllm_ascend.patch.platform import patch_speculative_config
from vllm_ascend.patch.platform.patch_speculative_config import (
    _ascend_verify_with_parallel_config,
    _normalize_deepseek_dspark_draft,
)


def test_legacy_qwen3_dspark_config_uses_qwen3_loader():
    config = Qwen3Config(
        architectures=["DSparkDraftModel"],
        block_size=7,
        dflash_config={
            "mask_token_id": 163824,
            "target_layer_ids": [7, 23, 51, 67, 83],
        },
    )

    normalized = SpeculativeConfig.hf_config_override(config)

    assert normalized is config
    assert normalized.architectures == ["Qwen3DSparkModel"]
    assert normalized.mask_token_id == 163824
    assert normalized.target_layer_ids == [7, 23, 51, 67, 83]
    assert getattr(normalized, "dspark_aux_hidden_state_format", None) is None
    assert normalized.block_size == 7


@pytest.mark.parametrize("non_causal", [False, True, None])
def test_speculators_dspark_loading_preserves_swa_causality(tmp_path, non_causal):
    source = {
        "architectures": ["DSparkDraftModel"],
        "speculators_model_type": "dspark",
        "aux_hidden_state_layer_ids": [24, 48, 72, 88, 92],
        "mask_token_id": 163837,
        "block_size": 8,
        "sample_from_anchor": True,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 7168,
            "use_sliding_window": True,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * 5,
        },
    }
    if non_causal is not None:
        source["sliding_window_non_causal"] = non_causal
    (tmp_path / "config.json").write_text(json.dumps(source))
    config = SpeculativeConfig.hf_config_override(SpeculatorsConfig.from_pretrained(tmp_path))
    assert config.architectures == ["Qwen3DSparkModel"]
    assert config.target_layer_ids == [23, 47, 71, 87, 91]
    assert config.eagle_aux_hidden_state_layer_ids == source["aux_hidden_state_layer_ids"]
    assert (config.hidden_size, config.sliding_window, config.block_size) == (7168, 2048, 8)
    if non_causal is None:
        assert "causal" not in getattr(config, "dflash_config", {})
    else:
        assert config.is_causal == (not non_causal)
        assert config.dflash_config["causal"] == (not non_causal)


def test_deepseek_v4_vision_dspark_restores_draft_architecture():
    hf_config = SimpleNamespace(
        model_type="deepseek_v4",
        architectures=["DeepseekV4ForConditionalGeneration"],
        dspark_target_layer_ids=[40, 41, 42],
    )
    hf_config.update = lambda values: hf_config.__dict__.update(values)
    model_arch_config = ModelArchitectureConfig(
        architectures=["DeepseekV4ForConditionalGeneration"],
        model_type="deepseek_v4",
        text_model_type=None,
        hidden_size=128,
        total_num_hidden_layers=43,
        total_num_attention_heads=8,
        head_size=16,
        vocab_size=1024,
        total_num_kv_heads=8,
        num_experts=256,
        num_experts_per_token=8,
        quantization_config=None,
        is_deepseek_mla=True,
        is_mm_prefix_lm=True,
        rswa_window=128,
        derived_max_model_len_and_key=(8192, "max_position_embeddings"),
    )
    registry = MagicMock()
    registry.inspect_model_cls.return_value = ("model-info", "DSparkDraftModel")

    class DraftModelConfig(SimpleNamespace):
        @property
        def architectures(self):
            return self.model_arch_config.architectures

    draft_model_config = DraftModelConfig(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        registry=registry,
    )

    _normalize_deepseek_dspark_draft(draft_model_config)

    assert hf_config.architectures == ["DSparkDraftModel"]
    assert draft_model_config.architectures == ["DSparkDraftModel"]
    assert draft_model_config.model_arch_config.is_mm_prefix_lm is False
    assert draft_model_config._architecture == "DSparkDraftModel"
    registry.inspect_model_cls.assert_called_once_with(["DSparkDraftModel"], draft_model_config)


def _make_k3_dspark_config(
    dcp_size: int = 8,
    method: str = "dspark",
):
    draft_hf_config = SimpleNamespace(
        ptd_token_id=163839,
        dspark_noise_token_id=163839,
        mask_token_id=None,
    )
    return SimpleNamespace(
        method=method,
        target_parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
        ),
        draft_model_config=SimpleNamespace(
            architectures=["K3DSparkModel"],
            hf_config=draft_hf_config,
        ),
        use_dspark=lambda: method == "dspark",
    )


def test_k3_dspark_dcp_is_hidden_only_during_upstream_validation(monkeypatch):
    config = _make_k3_dspark_config()
    original_parallel_config = config.target_parallel_config
    validated_parallel_configs = []

    def validate_config(validated_config):
        validated_parallel_configs.append(validated_config.target_parallel_config)
        assert validated_config.target_parallel_config.decode_context_parallel_size == 1

    monkeypatch.setattr(
        patch_speculative_config,
        "_orig_post_init",
        validate_config,
    )

    patch_speculative_config._dspark_post_init(config)

    assert len(validated_parallel_configs) == 1
    assert validated_parallel_configs[0] is not original_parallel_config
    assert config.target_parallel_config is original_parallel_config
    assert config.target_parallel_config.decode_context_parallel_size == 8


def test_k3_dspark_dcp_restores_parallel_config_when_validation_fails(
    monkeypatch,
):
    config = _make_k3_dspark_config()
    original_parallel_config = config.target_parallel_config

    def raise_validation_error(validated_config):
        assert validated_config.target_parallel_config is not original_parallel_config
        assert validated_config.target_parallel_config.decode_context_parallel_size == 1
        raise ValueError("some other speculative config error")

    monkeypatch.setattr(
        patch_speculative_config,
        "_orig_post_init",
        raise_validation_error,
    )

    with pytest.raises(ValueError, match="some other speculative config error"):
        patch_speculative_config._dspark_post_init(config)

    assert config.target_parallel_config is original_parallel_config
    assert config.target_parallel_config.decode_context_parallel_size == 8


@pytest.mark.parametrize(
    ("config", "expected_dcp_size"),
    [
        (_make_k3_dspark_config(dcp_size=1), 1),
        (_make_k3_dspark_config(method="eagle"), 8),
    ],
)
def test_non_dcp_dspark_config_is_not_replaced_during_validation(
    monkeypatch,
    config,
    expected_dcp_size,
):
    original_parallel_config = config.target_parallel_config

    def validate_config(validated_config):
        assert validated_config.target_parallel_config is original_parallel_config
        assert validated_config.target_parallel_config.decode_context_parallel_size == expected_dcp_size

    monkeypatch.setattr(
        patch_speculative_config,
        "_orig_post_init",
        validate_config,
    )

    patch_speculative_config._dspark_post_init(config)
    assert config.target_parallel_config is original_parallel_config


def test_gqa_pcp_dcp_preserves_other_upstream_checks(monkeypatch):
    model_config = SimpleNamespace(use_mla=False, is_moe=True, runner_type="generate")
    parallel_config = SimpleNamespace(
        enable_expert_parallel=True,
        tensor_parallel_size=8,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=2,
    )
    validated = []

    def validate_config(model, config):
        validated.append((model, config))
        assert config is not parallel_config
        assert config.enable_expert_parallel is True
        assert config.decode_context_parallel_size == 1

    monkeypatch.setattr(patch_speculative_config, "_orig_verify_with_parallel_config", validate_config)
    _ascend_verify_with_parallel_config(model_config, parallel_config)
    assert len(validated) == 1
    assert validated[0][0] is model_config
    assert parallel_config.decode_context_parallel_size == 2


def test_non_moe_draft_keeps_original_parallel_validation_bypass(monkeypatch):
    model_config = SimpleNamespace(use_mla=False, is_moe=False, runner_type="draft")
    parallel_config = SimpleNamespace(enable_expert_parallel=True)
    validated = []
    monkeypatch.setattr(
        patch_speculative_config, "_orig_verify_with_parallel_config", lambda *args: validated.append(args)
    )
    assert _ascend_verify_with_parallel_config(model_config, parallel_config) is None
    assert not validated


def test_ascend_parallel_validation_preserves_original_config_on_error(monkeypatch):
    model_config = SimpleNamespace(use_mla=False, is_moe=True, runner_type="generate")
    parallel_config = SimpleNamespace(
        enable_expert_parallel=True,
        tensor_parallel_size=8,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=2,
    )

    def fail(model, config):
        assert config.enable_expert_parallel is True
        assert config.decode_context_parallel_size == 1
        raise ValueError("other upstream validation failed")

    monkeypatch.setattr(patch_speculative_config, "_orig_verify_with_parallel_config", fail)
    with pytest.raises(ValueError, match="other upstream validation failed"):
        _ascend_verify_with_parallel_config(model_config, parallel_config)

    assert parallel_config.enable_expert_parallel is True
    assert parallel_config.decode_context_parallel_size == 2


def test_gqa_tp_only_dcp_keeps_upstream_validation(monkeypatch):
    model_config = SimpleNamespace(use_mla=False, is_moe=True, runner_type="generate")
    parallel_config = SimpleNamespace(
        enable_expert_parallel=True,
        tensor_parallel_size=8,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=2,
    )
    validated = []

    def validate_config(model, config):
        validated.append((model, config))

    monkeypatch.setattr(patch_speculative_config, "_orig_verify_with_parallel_config", validate_config)

    _ascend_verify_with_parallel_config(model_config, parallel_config)
    assert validated == [(model_config, parallel_config)]


@pytest.mark.parametrize("flattened", [False, True])
def test_deepseek_v41_dspark_selects_v41_drafter_and_expert_shape(flattened):
    text_config = SimpleNamespace(
        model_type="deepseek_v41_text",
        dspark_target_layer_ids=[37, 38, 39],
        dspark_n_routed_experts=128,
        num_nextn_predict_layers=3,
        dspark_num_experts_per_tok=3,
    )
    text_config.update = lambda values: text_config.__dict__.update(values)
    hf_config = SimpleNamespace(
        model_type="deepseek_v41",
        architectures=["DSparkDraftModel"],
        text_config=text_config,
    )
    hf_config.update = lambda values: hf_config.__dict__.update(values)
    if flattened:
        from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

        hf_config = DeepseekV41Config(
            text_config={
                "dspark_target_layer_ids": [37, 38, 39],
                "dspark_n_routed_experts": 128,
                "num_nextn_predict_layers": 3,
                "dspark_num_experts_per_tok": 3,
            }
        )
        hf_config.model_type = "deepseek_v4"
        hf_config.architectures = ["DSparkDraftModel"]
        text_config = hf_config
    model_arch_config = ModelArchitectureConfig(
        architectures=["DeepseekV41ForCausalLM"],
        model_type="deepseek_v41",
        text_model_type=text_config.model_type,
        hidden_size=5120,
        total_num_hidden_layers=43,
        total_num_attention_heads=64,
        head_size=512,
        vocab_size=129280,
        total_num_kv_heads=1,
        num_experts=384,
        num_experts_per_token=6,
        quantization_config=None,
        is_deepseek_mla=True,
        is_mm_prefix_lm=True,
        rswa_window=128,
        derived_max_model_len_and_key=(1048576, "max_position_embeddings"),
    )
    registry = MagicMock()
    registry.inspect_model_cls.return_value = ("model-info", "DeepseekV41DSparkModel")
    draft_model_config = SimpleNamespace(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        registry=registry,
    )

    _normalize_deepseek_dspark_draft(draft_model_config)

    assert hf_config.architectures == ["DeepseekV41DSparkModel"]
    assert hf_config.model_type == "deepseek_v41"
    assert text_config.n_routed_experts == 128
    assert text_config.num_experts_per_tok == 3
    assert text_config.n_mtp_layers == 3
    assert draft_model_config.model_arch_config.num_experts == 128
    assert draft_model_config.model_arch_config.num_experts_per_token == 3
    assert draft_model_config.model_arch_config.text_model_type == text_config.model_type
    registry.inspect_model_cls.assert_called_once_with(["DeepseekV41DSparkModel"], draft_model_config)


def test_deepseek_v41_dspark_keeps_expert_count_when_optional_field_is_absent():
    text_config = SimpleNamespace(
        model_type="deepseek_v41_text",
        dspark_target_layer_ids=[1],
        dspark_n_routed_experts=128,
        num_nextn_predict_layers=3,
    )
    text_config.update = lambda values: text_config.__dict__.update(values)
    hf_config = SimpleNamespace(model_type="deepseek_v41", text_config=text_config, architectures=["DSparkDraftModel"])
    hf_config.update = lambda values: hf_config.__dict__.update(values)
    model_arch_config = ModelArchitectureConfig(
        architectures=["DeepseekV41ForCausalLM"],
        model_type="deepseek_v41",
        text_model_type="deepseek_v41_text",
        hidden_size=5120,
        total_num_hidden_layers=43,
        total_num_attention_heads=64,
        head_size=512,
        vocab_size=129280,
        total_num_kv_heads=1,
        num_experts=384,
        num_experts_per_token=6,
        quantization_config=None,
        is_deepseek_mla=True,
        is_mm_prefix_lm=True,
        rswa_window=128,
        derived_max_model_len_and_key=(1048576, "max_position_embeddings"),
    )
    registry = MagicMock()
    registry.inspect_model_cls.return_value = ("model-info", "DeepseekV41DSparkModel")
    draft_model_config = SimpleNamespace(hf_config=hf_config, model_arch_config=model_arch_config, registry=registry)

    _normalize_deepseek_dspark_draft(draft_model_config)

    assert not hasattr(text_config, "num_experts_per_tok")
    assert draft_model_config.model_arch_config.num_experts_per_token == 6
