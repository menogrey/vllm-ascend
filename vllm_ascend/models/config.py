# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend model config hooks, mirroring ``vllm/model_executor/models/config.py``.

Kimi K3.1 is the only family that needs a downstream override today: #66037's
``KimiK3ForConditionalGenerationConfig`` rewrites the KV-cache dtype to the
CUDA-only ``fp8_ds_mla``/``fp8_e4m3`` layouts and injects GPU draft defaults,
while Ascend selects both in ``NPUPlatform`` and its attention layers. The
override keeps explicit cache/backend settings and the inherited model-level
quantization hook.

Registration is explicit (``register_model_config_hooks``), called from
``NPUPlatform.pre_register_and_update`` before ``VllmConfig.__post_init__``
dispatches the hooks; importing this module has no registry side effect.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models.config import (
    KimiK3ForConditionalGenerationConfig,
    VerifyAndUpdateConfig,
)

# Architectures whose config hook Ascend overrides.
KIMI_MODEL_CONFIG_ARCHITECTURES = (
    "KimiK3ForConditionalGeneration",
    "KimiK3MTPModel",
    "KimiK31ForConditionalGeneration",
)


class AscendKimiModelConfig(KimiK3ForConditionalGenerationConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # #66037's Kimi hook selects GPU sparse/dense MLA cache formats and
        # defaults MLA drafts to FLASHINFER_MLA + fp8, including on A2/A3.
        # Ascend owns backend/cache selection in NPUPlatform and its attention
        # layers. Keep explicit settings and the inherited quantization hook.
        VerifyAndUpdateConfig.verify_and_update_config(vllm_config)


def register_model_config_hooks() -> None:
    """Register Ascend's per-architecture model config hooks.

    ``register_model_config`` is the public registration API on the main pin;
    the 0.34.0 release lane predates it and still needs the plain
    ``MODELS_CONFIG_MAP`` assignment. Safe to call more than once per process.
    """
    from vllm_ascend.utils import vllm_version_is

    if vllm_version_is("0.34.0"):
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP

        for architecture in KIMI_MODEL_CONFIG_ARCHITECTURES:
            MODELS_CONFIG_MAP[architecture] = AscendKimiModelConfig
        return

    from vllm.model_executor.models.config import register_model_config

    for architecture in KIMI_MODEL_CONFIG_ARCHITECTURES:
        register_model_config(architecture, AscendKimiModelConfig)
