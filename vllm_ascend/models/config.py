# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend model config hooks, mirroring ``vllm/model_executor/models/config.py``.

Kimi K3.1 is the only family that needs a downstream override today: #66037's
``KimiK3ForConditionalGenerationConfig`` rewrites the KV-cache dtype to the
CUDA-only ``fp8_ds_mla``/``fp8_e4m3`` layouts and injects GPU draft defaults,
while Ascend selects both in ``NPUPlatform`` and its attention layers. The
override keeps explicit cache/backend settings and the inherited model-level
quantization hook. The model-level hook also validates the nested K3.1 DSA
schema and exposes the resolved index fields expected by the shared sparse path.

Registration is explicit (``register_model_config_hooks``), called from
``NPUPlatform.pre_register_and_update`` before ``VllmConfig.__post_init__``
dispatches the hooks; importing this module has no registry side effect.
"""

from typing import Any

from vllm.config import VllmConfig
from vllm.model_executor.models.config import (
    KimiK3ForConditionalGenerationConfig,
    VerifyAndUpdateConfig,
    register_model_config,
)

# Architectures whose config hook Ascend overrides.
KIMI_MODEL_CONFIG_ARCHITECTURES = (
    "KimiK3ForConditionalGeneration",
    "KimiK3MTPModel",
    "KimiK31ForConditionalGeneration",
)

# Additional Kimi architectures that only need the DSA-schema hook. The
# previous config-registry patch applied this validation while loading
# model_type="kimi_k31" configs, regardless of the architecture name.
KIMI_DSA_MODEL_CONFIG_ARCHITECTURES = (
    "KimiLinearForCausalLM",
    "KimiK3ForCausalLM",
    "K3DSparkModel",
)


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _set_config_value(config: Any, name: str, value: Any) -> None:
    if isinstance(config, dict):
        config[name] = value
    else:
        setattr(config, name, value)


def _update_kimi_dsa_config(model_config: Any) -> None:
    """Validate Kimi K3.1 DSA settings and expose them to the sparse path.

    The previous config-registry patch performed this validation in
    ``KimiK31TextConfig``. Keep its scope as well: only a K3.1 config is
    validated and gets the top-level ``index_*`` fields. A Kimi K3 config that
    happens to carry the shared ``dsa_config`` schema is left unchanged.
    """
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is None and hf_config is not None:
        hf_text_config = getattr(hf_config, "text_config", hf_config)
    if hf_text_config is None:
        return

    is_kimi_k31 = (
        _config_value(hf_config, "model_type") == "kimi_k31"
        or _config_value(hf_text_config, "model_type") == "kimi_k31"
        or _config_value(hf_config, "is_kimi_k31", False)
        or _config_value(hf_text_config, "is_kimi_k31", False)
    )
    if not is_kimi_k31:
        return

    _set_config_value(hf_text_config, "is_kimi_k31", True)
    dsa_config = _config_value(hf_text_config, "dsa_config")
    if dsa_config is None:
        return

    index_topk = int(_config_value(dsa_config, "index_topk", 2048))
    index_head_dim = int(_config_value(dsa_config, "index_head_dim", 64))
    index_n_heads = int(_config_value(dsa_config, "index_num_heads", 16))
    index_rope_dim = int(_config_value(dsa_config, "index_rope_dim", 0))
    index_topk_freq = int(_config_value(dsa_config, "index_topk_freq", 1))
    index_skip_topk_offset = int(_config_value(dsa_config, "index_skip_topk_offset", 1))
    if _config_value(dsa_config, "index_k_norm_type", "rmsnorm") != "layernorm":
        raise ValueError("Kimi K3.1 DSA requires a LayerNorm indexer key projection")
    if not 0 <= index_rope_dim <= index_head_dim:
        raise ValueError("DSA index_rope_dim must be within the indexer head dimension")

    dsa_layers = _config_value(dsa_config, "dsa_layers")
    if dsa_layers is None:
        dsa_layers = _config_value(dsa_config, "layers")
    if dsa_layers is None:
        raise ValueError("Kimi K3.1 DSA config requires dsa_layers")
    dsa_layers = set(dsa_layers)
    num_hidden_layers = int(_config_value(hf_text_config, "num_hidden_layers", 0))
    if any(layer < 1 or layer > num_hidden_layers for layer in dsa_layers):
        raise ValueError("DSA layer indices are one-based and must be inside the backbone")
    linear_attn_config = _config_value(hf_text_config, "linear_attn_config")
    if linear_attn_config is not None:
        if dsa_layers != set(_config_value(linear_attn_config, "full_attn_layers", ())):
            raise ValueError("Kimi K3.1 DSA layers must match the full attention layers")
        if dsa_layers.intersection(_config_value(linear_attn_config, "kda_layers", ())):
            raise ValueError("Kimi K3.1 KDA and DSA layers must be disjoint")

    _set_config_value(hf_text_config, "index_topk", index_topk)
    _set_config_value(hf_text_config, "index_n_heads", index_n_heads)
    _set_config_value(hf_text_config, "index_head_dim", index_head_dim)
    _set_config_value(hf_text_config, "index_rope_dim", index_rope_dim)
    _set_config_value(hf_text_config, "index_topk_freq", index_topk_freq)
    _set_config_value(hf_text_config, "index_skip_topk_offset", index_skip_topk_offset)


class AscendKimiModelConfig(KimiK3ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        # Keep upstream's native model-level quantization resolution, then
        # validate the nested K3.1 DSA schema before attention layers read it.
        KimiK3ForConditionalGenerationConfig.verify_and_update_model_config(model_config)
        _update_kimi_dsa_config(model_config)

    @classmethod
    def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # #66037's Kimi hook selects GPU sparse/dense MLA cache formats and
        # defaults MLA drafts to FLASHINFER_MLA + fp8, including on A2/A3.
        # Ascend owns backend/cache selection in NPUPlatform and its attention
        # layers. Keep explicit settings and the inherited quantization hook.
        VerifyAndUpdateConfig.verify_and_update_config(vllm_config)


class AscendKimiDSAModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        _update_kimi_dsa_config(model_config)


def register_model_config_hooks() -> None:
    """Register Ascend's per-architecture model config hooks.

    ``register_model_config`` is the public registration API on all supported
    vLLM versions (main and v0.35.0). Safe to call more than once per process.
    """
    for architecture in KIMI_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiModelConfig)
    for architecture in KIMI_DSA_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiDSAModelConfig)
