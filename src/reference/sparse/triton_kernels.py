"""Triton kernels (CUDA) with native CANN/NPU dispatch on Ascend 910B2."""

import torch

from src.npu_compat import (
    is_npu_available,
    npu_adamas_distances,
    npu_attention_output_lse,
    npu_block_causal_prefill,
    npu_fused_kv_index_copy_,
    npu_losa_query_delta,
    npu_moe_infer,
    npu_rotary_embedding,
)

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def rotary_embedding(x, cos, sin):
    return npu_rotary_embedding(x, cos, sin)


def adamas_distances(query_code, key_code):
    return npu_adamas_distances(query_code, key_code)


def losa_query_delta(query, previous_query, positions, weights=None):
    return npu_losa_query_delta(query, previous_query, positions, weights)


def attention_output_lse(query, key, value, attention_mask):
    return npu_attention_output_lse(query, key, value, attention_mask)


def fused_kv_index_copy_(key_cache, value_cache, positions, key_states, value_states, prefix_len):
    return npu_fused_kv_index_copy_(key_cache, value_cache, positions, key_states, value_states, prefix_len)


def block_causal_prefill(query, key, value, block_size=32):
    return npu_block_causal_prefill(query, key, value, block_size=block_size)


def _triton_moe_infer(self, x, topk_ids, topk_weight):
    if hasattr(self, "_npu_moe_gate_up_t"):
        return npu_moe_infer(x, topk_ids, topk_weight, self._npu_moe_gate_up_t, self._npu_moe_down_t)
    raise RuntimeError("NPU MoE weights not installed on block")
