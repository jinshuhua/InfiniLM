# SPDX-License-Identifier: Apache-2.0
"""Consolidated user-facing switches for InfiniLM (VideoNSA).

Keep the user surface small; all legacy per-feature env names are still read by
the C++ code, but users should only need:

    VIDEONSA_MODE   official (default) | flash | faithful | dense
    VIDEONSA_ACLNN  1 (default) | 0
    INFINILM_DEBUG  1 -> enable verbose traces / dumps (default off)

Explicit legacy env values win over the presets (we only set defaults).
"""

import os

_MODE_PRESETS = {
    "official": {
        "VIDEONSA_DECODE": "varlen_paged",
        "VIDEONSA_PREFILL_NSA": "1",
        "VIDEONSA_IMAGE_NSA": "1",
        "VIDEONSA_PREFILL_IMPL": "official",
        "VIDEONSA_PREFILL_SEGMENT": "1",
        "VIDEONSA_FLASH_RESIDUAL": "0",
        "VIDEONSA_ROPE_OPS": "1",
    },
    "flash": {
        "VIDEONSA_DECODE": "flash",
        "VIDEONSA_PREFILL_NSA": "1",
        "VIDEONSA_IMAGE_NSA": "1",
        "VIDEONSA_PREFILL_IMPL": "official",
        "VIDEONSA_PREFILL_SEGMENT": "1",
        "VIDEONSA_FLASH_RESIDUAL": "0",
        "VIDEONSA_ROPE_OPS": "1",
    },
    "faithful": {
        "VIDEONSA_DECODE": "nsa_faithful",
        "VIDEONSA_PREFILL_NSA": "0",
        "VIDEONSA_IMAGE_NSA": "0",
        "VIDEONSA_PREFILL_IMPL": "official",
        "VIDEONSA_PREFILL_SEGMENT": "0",
        "VIDEONSA_FLASH_RESIDUAL": "0",
        "VIDEONSA_ROPE_OPS": "1",
    },
    "dense": {
        "VIDEONSA_DECODE": "materialize",
        "VIDEONSA_PREFILL_NSA": "0",
        "VIDEONSA_IMAGE_NSA": "0",
        "VIDEONSA_PREFILL_IMPL": "official",
        "VIDEONSA_PREFILL_SEGMENT": "0",
        "VIDEONSA_FLASH_RESIDUAL": "0",
        "VIDEONSA_ROPE_OPS": "1",
    },
}

_ACLNN_ON = {
    "VIDEONSA_ACLNN_DEVICE_GATE": "1",
    "VIDEONSA_ACLNN_DEVICE_REPACK": "1",
    "VIDEONSA_ACLNN_RESET_BUDGET_PER_REQUEST": "1",
    "VIDEONSA_ACLNN_MASK_MODE": "0",
    "VIDEONSA_ACLNN_MAX_SEQ": "8192",
}
_ACLNN_OFF = {
    "VIDEONSA_ACLNN_DEVICE_GATE": "0",
    "VIDEONSA_ACLNN_DEVICE_REPACK": "0",
    "VIDEONSA_ACLNN_RESET_BUDGET_PER_REQUEST": "0",
}

_DEBUG_VARS = (
    "INFINILM_GRAPHDBG",
    "INFINILM_SCHED_TRACE",
    "INFINILM_STEP_TRACE",
    "INFINILM_PREP_TRACE",
    "INFINILM_TOK_TRACE",
    "INFINILM_MM_DEBUG",
    "VIDEONSA_ACLNN_DBG",
    "VIDEONSA_NSA_DBG",
    "VIDEONSA_FLASHDBG",
    "VIDEONSA_BATCH_PARITY",
    "VIDEONSA_VIS_TRACE",
    "VIDEONSA_VIS_TIME",
    "VIDEONSA_VIS_BLOCK_TIME",
    "VIDEONSA_NSA_TIME",
    "VIDEONSA_BATCH_TIME",
    "VIDEONSA_PREFILL_TIME",
    "VIDEONSA_PREFILL_MODE_LOG",
    "VIDEONSA_NSA_BT",
    "VIDEONSA_ACLNN_WS_LOG",
)


def apply_env_aliases() -> None:
    """Materialise presets into the legacy env names (only when not set)."""
    mode = os.environ.get("VIDEONSA_MODE", "").strip().lower()
    rope_ops_explicit = "VIDEONSA_ROPE_OPS" in os.environ
    rope_native_explicit = "VIDEONSA_ROPE_NATIVE" in os.environ
    if mode in _MODE_PRESETS:
        for key, value in _MODE_PRESETS[mode].items():
            os.environ.setdefault(key, value)

    # On Ascend the fused RotaryEmbedding path is faster than the primitive
    # rope_ops graph once the per-model RoPE tables are shared across layers.
    # Keep it for the two production decode modes while preserving any
    # explicit legacy switch value.
    if (not rope_ops_explicit
            and os.environ.get("INFINILM_ASCEND_910C", "") == "1"
            and mode in ("official", "flash")):
        if (os.environ.get("VIDEONSA_ROPE_NATIVE", "") == "1"
                or not rope_native_explicit):
            os.environ["VIDEONSA_ROPE_OPS"] = "0"
            if not rope_native_explicit:
                os.environ["VIDEONSA_ROPE_NATIVE"] = "1"

    aclnn = os.environ.get("VIDEONSA_ACLNN", "").strip()
    if aclnn == "1":
        for key, value in _ACLNN_ON.items():
            os.environ.setdefault(key, value)
    elif aclnn == "0":
        for key, value in _ACLNN_OFF.items():
            os.environ.setdefault(key, value)

    if os.environ.get("INFINILM_DEBUG", "") == "1":
        for name in _DEBUG_VARS:
            os.environ.setdefault(name, "1")

apply_env_aliases()

from . import _core as _core  # noqa: E402
from . import base_config, cache, distributed, llm  # noqa: E402
from .llm import (
    LLM,
    AsyncLLMEngine,
    RequestOutput,
    SamplingParams,
    TokenOutput,
)

__all__ = [
    "distributed",
    "cache",
    "llm",
    "base_config",
    # LLM classes
    "LLM",
    "AsyncLLMEngine",
    "SamplingParams",
    "RequestOutput",
    "TokenOutput",
]
