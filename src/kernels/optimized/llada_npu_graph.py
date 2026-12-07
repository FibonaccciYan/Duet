"""Full-stack static torch.npu.NPUGraph (ACLGraph) runner for LLaDA2.1-mini Dense & Duet Sparse.

Eliminates ~50+ ms/step of Python/ACL host dispatch overhead while preserving exact
algorithm semantics, KV cache updates, and token trajectories.
"""

from __future__ import annotations

import gc
import math
import os
import time
from typing import Optional

import torch

from src.npu_compat import (
    empty_cache,
    ensure_npu_ops_probed,
    is_npu_available,
    npu_add_rms_norm,
    npu_rms_norm,
    npu_rotary_embedding,
    torch_npu,
)
from src.reference.sparse.sparse_ops import _sample_with_confidence

MAX_P_BUCKETS = (512, 1088, 2112, 4224, 8448, 16640, 32768)


def _parse_sparse_buckets() -> tuple[int, ...]:
    raw = os.getenv("DUET_SPARSE_BUCKETS", "16,24,28,32")
    vals = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if not vals or vals[-1] < 32:
        vals.append(32)
    return tuple(vals)


def _choose_max_p(required_p: int) -> Optional[int]:
    for b in MAX_P_BUCKETS:
        if required_p <= b:
            return b
    return None


def _alloc_fia_buffers(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
):
    """Pre-allocate CANN FIA workspace and output buffers outside stream capture."""
    if hasattr(torch_npu, "_npu_fused_infer_attention_score_get_max_workspace"):
        ws = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            query,
            key,
            value,
            atten_mask=atten_mask,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            scale=scale,
            input_layout="BNSD",
            softmax_lse_flag=False,
        )
        out_buf, lse_buf = torch_npu._npu_fused_infer_attention_score_infer_output(
            query,
            value,
            input_layout="BNSD",
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            softmax_lse_flag=False,
        )
        return ws, out_buf, lse_buf
    return None, None, None


def _run_layer_static(
    layer,
    layer_idx: int,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    static_k: torch.Tensor,
    static_v: torch.Tensor,
    mask_view: torch.Tensor,
    max_p: int,
    fia_pack: tuple,
    dst_positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Static-shape, zero-sync LLaDA2MoeDecoderLayer execution for ACLGraph capture."""
    residual = hidden_states
    normed = npu_rms_norm(
        hidden_states,
        layer.input_layernorm.weight,
        layer.input_layernorm.variance_epsilon,
    )

    attn = layer.attention
    q_len = normed.shape[1]
    qkv = attn.query_key_value(normed).view(
        1, q_len, attn.num_heads + 2 * attn.num_key_value_heads, attn.head_dim
    )
    q, k, v = qkv.split(
        [attn.num_heads, attn.num_key_value_heads, attn.num_key_value_heads], dim=-2
    )
    q = q.transpose(1, 2).contiguous()
    k = k.transpose(1, 2).contiguous()
    v = v.transpose(1, 2).contiguous()

    if attn.config.use_qk_norm:
        q = npu_rms_norm(q, attn.query_layernorm.weight, attn.query_layernorm.variance_epsilon)
        k = npu_rms_norm(k, attn.key_layernorm.weight, attn.key_layernorm.variance_epsilon)

    q = npu_rotary_embedding(q, cos, sin)
    k = npu_rotary_embedding(k, cos, sin)

    if dst_positions is None:
        static_k[layer_idx, :, :, max_p : max_p + q_len, :].copy_(k)
        static_v[layer_idx, :, :, max_p : max_p + q_len, :].copy_(v)
    else:
        static_k[layer_idx].index_copy_(2, dst_positions, k)
        static_v[layer_idx].index_copy_(2, dst_positions, v)

    ws, out_buf, lse_buf = fia_pack
    if out_buf is not None:
        torch_npu.npu_fused_infer_attention_score.out(
            q,
            static_k[layer_idx],
            static_v[layer_idx],
            atten_mask=mask_view,
            num_heads=attn.num_heads,
            num_key_value_heads=attn.num_key_value_heads,
            scale=attn.scaling,
            input_layout="BNSD",
            softmax_lse_flag=False,
            workspace=ws,
            out=[out_buf, lse_buf],
        )
        attn_out = out_buf
    else:
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q,
            static_k[layer_idx],
            static_v[layer_idx],
            atten_mask=mask_view,
            num_heads=attn.num_heads,
            num_key_value_heads=attn.num_key_value_heads,
            scale=attn.scaling,
            input_layout="BNSD",
            softmax_lse_flag=False,
        )

    attn_proj = attn.dense(attn_out.transpose(1, 2).contiguous().view(1, q_len, -1))
    normed_mlp, residual = npu_add_rms_norm(
        residual,
        attn_proj,
        layer.post_attention_layernorm.weight,
        layer.post_attention_layernorm.variance_epsilon,
    )
    mlp_out = layer.mlp(normed_mlp)
    if isinstance(mlp_out, tuple):
        mlp_out = mlp_out[0]
    return residual + mlp_out


class _FullDenseStepGraph:
    """Captures word_embeddings + rotary_emb + all 20 layers + norm + lm_head (T=32)."""

    def __init__(self, runner: "LLaDANPUGraphRunner", block_len: int = 32):
        model = runner.model
        base = model.model
        device = runner.device
        dtype = runner.dtype
        max_p = runner.max_p
        kv_s = runner.kv_s

        self.in_ids = torch.zeros((1, block_len), dtype=torch.long, device=device)
        self.in_pos = torch.arange(block_len, dtype=torch.long, device=device).unsqueeze(0)

        # Share ONE FIA workspace across all sequential layers (saves >2 GiB at 32K)
        dummy_q = torch.zeros(
            (1, runner.num_heads, block_len, runner.head_dim), dtype=dtype, device=device
        )
        mask_view0 = runner.mask_2d[0, :block_len, :].view(1, 1, block_len, kv_s)
        fia_pack = _alloc_fia_buffers(
            dummy_q,
            runner.static_k[0],
            runner.static_v[0],
            mask_view0,
            runner.num_heads,
            runner.num_kv_heads,
            base.layers[0].attention.scaling,
        )
        self.fia_pack = fia_pack
        del dummy_q

        saved_k = runner.static_k[:, :, :, max_p : max_p + block_len, :].clone()
        saved_v = runner.static_v[:, :, :, max_p : max_p + block_len, :].clone()
        in_ids = self.in_ids
        in_pos = self.in_pos

        def _body():
            h = base.word_embeddings(in_ids)
            cos, sin = base.rotary_emb(h, in_pos)
            for l, layer in enumerate(base.layers):
                mask_view = runner.mask_2d[l, :block_len, :].view(1, 1, block_len, kv_s)
                h = _run_layer_static(
                    layer,
                    l,
                    h,
                    cos,
                    sin,
                    runner.static_k,
                    runner.static_v,
                    mask_view,
                    max_p,
                    fia_pack,
                    dst_positions=None,
                )
            h = npu_rms_norm(h, base.norm.weight, base.norm.variance_epsilon)
            return model.lm_head(h).float()

        stream = runner.capture_stream
        caller = torch.npu.current_stream(device)
        stream.wait_stream(caller)
        t0 = time.perf_counter()
        with torch.npu.stream(stream):
            for _ in range(2):
                _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, pool=runner.graph_pool, stream=stream):
            self.out_logits = _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        runner.static_k[:, :, :, max_p : max_p + block_len, :].copy_(saved_k)
        runner.static_v[:, :, :, max_p : max_p + block_len, :].copy_(saved_v)
        del saved_k, saved_v
        self._eager_body = _body
        self.capture_seconds = time.perf_counter() - t0
        self.calls = 0

    def release(self) -> None:
        self._eager_body = None
        self.graph = None
        self.out_logits = None
        self.fia_pack = None

    def __call__(self, input_ids: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        self.in_ids.copy_(input_ids)
        self.in_pos.copy_(position_ids)
        if os.getenv("DUET_NPU_GRAPH", "1") == "eager":
            return self._eager_body()
        self.graph.replay()
        self.calls += 1
        return self.out_logits


class _ShallowStackGraph:
    """Captures word_embeddings + rotary_emb + Layers 0..selection_layer (T=32)."""

    def __init__(self, runner: "LLaDANPUGraphRunner", selection_layer: int, block_len: int = 32):
        base = runner.model.model
        device = runner.device
        dtype = runner.dtype
        max_p = runner.max_p
        kv_s = runner.kv_s

        self.in_ids = torch.zeros((1, block_len), dtype=torch.long, device=device)
        self.in_pos = torch.arange(block_len, dtype=torch.long, device=device).unsqueeze(0)
        # Pre-allocate cross-graph handoff buffers OUTSIDE graph_pool to prevent pool aliasing
        self.out_h = torch.zeros((1, block_len, runner.hidden_size), dtype=dtype, device=device)
        self.out_cos = torch.ones((1, block_len, runner.rotary_dim), dtype=dtype, device=device)
        self.out_sin = torch.zeros((1, block_len, runner.rotary_dim), dtype=dtype, device=device)

        dummy_q = torch.zeros(
            (1, runner.num_heads, block_len, runner.head_dim), dtype=dtype, device=device
        )
        mask_view0 = runner.mask_2d[0, :block_len, :].view(1, 1, block_len, kv_s)
        fia_pack = _alloc_fia_buffers(
            dummy_q,
            runner.static_k[0],
            runner.static_v[0],
            mask_view0,
            runner.num_heads,
            runner.num_kv_heads,
            base.layers[0].attention.scaling,
        )
        self.fia_pack = fia_pack
        del dummy_q

        saved_k = runner.static_k[: selection_layer + 1, :, :, max_p : max_p + block_len, :].clone()
        saved_v = runner.static_v[: selection_layer + 1, :, :, max_p : max_p + block_len, :].clone()
        in_ids = self.in_ids
        in_pos = self.in_pos
        out_h = self.out_h
        out_cos = self.out_cos
        out_sin = self.out_sin

        def _body():
            h = base.word_embeddings(in_ids)
            cos, sin = base.rotary_emb(h, in_pos)
            for l in range(selection_layer + 1):
                mask_view = runner.mask_2d[l, :block_len, :].view(1, 1, block_len, kv_s)
                h = _run_layer_static(
                    base.layers[l],
                    l,
                    h,
                    cos,
                    sin,
                    runner.static_k,
                    runner.static_v,
                    mask_view,
                    max_p,
                    fia_pack,
                    dst_positions=None,
                )
            out_h.copy_(h)
            out_cos.copy_(cos)
            out_sin.copy_(sin)
            return out_h, out_cos, out_sin

        stream = runner.capture_stream
        caller = torch.npu.current_stream(device)
        stream.wait_stream(caller)
        t0 = time.perf_counter()
        with torch.npu.stream(stream):
            for _ in range(2):
                _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, pool=runner.graph_pool, stream=stream):
            _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        runner.static_k[: selection_layer + 1, :, :, max_p : max_p + block_len, :].copy_(saved_k)
        runner.static_v[: selection_layer + 1, :, :, max_p : max_p + block_len, :].copy_(saved_v)
        del saved_k, saved_v
        self._eager_body = _body
        self.capture_seconds = time.perf_counter() - t0
        self.calls = 0

    def release(self) -> None:
        self._eager_body = None
        self.graph = None
        self.fia_pack = None
        self.out_h = None
        self.out_cos = None
        self.out_sin = None

    def __call__(self, input_ids: torch.Tensor, position_ids: torch.Tensor):
        self.in_ids.copy_(input_ids)
        self.in_pos.copy_(position_ids)
        if os.getenv("DUET_NPU_GRAPH", "1") == "eager":
            return self._eager_body()
        self.graph.replay()
        self.calls += 1
        return self.out_h, self.out_cos, self.out_sin


class _DeepSparseBucketGraph:
    """Captures index_select + Layers (selection_layer+1)..(L-1) + RMSNorm + lm_head for B_q."""

    def __init__(
        self,
        runner: "LLaDANPUGraphRunner",
        selection_layer: int,
        bucket_q: int,
        shallow_graph: _ShallowStackGraph,
    ):
        model = runner.model
        base = model.model
        device = runner.device
        dtype = runner.dtype
        max_p = runner.max_p
        kv_s = runner.kv_s
        num_layers = len(base.layers)

        self.bucket_q = bucket_q
        self.max_p = max_p
        self.in_packed = torch.zeros((2, bucket_q), dtype=torch.long, device=device)
        self.in_packed[1].copy_(
            torch.arange(max_p + 32, max_p + 32 + bucket_q, dtype=torch.long, device=device)
        )
        self.in_pad_idx = self.in_packed[0]
        self.in_dst_pos = self.in_packed[1]

        dummy_q = torch.zeros(
            (1, runner.num_heads, bucket_q, runner.head_dim), dtype=dtype, device=device
        )
        first_deep = selection_layer + 1
        mask_view0 = runner.mask_2d[first_deep, :bucket_q, :].view(1, 1, bucket_q, kv_s)
        fia_pack = _alloc_fia_buffers(
            dummy_q,
            runner.static_k[first_deep],
            runner.static_v[first_deep],
            mask_view0,
            runner.num_heads,
            runner.num_kv_heads,
            base.layers[first_deep].attention.scaling,
        )
        self.fia_pack = fia_pack
        del dummy_q
        in_pad_idx = self.in_pad_idx
        in_dst_pos = self.in_dst_pos

        def _body():
            h = torch.index_select(shallow_graph.out_h, 1, in_pad_idx)
            cos = torch.index_select(shallow_graph.out_cos, 1, in_pad_idx)
            sin = torch.index_select(shallow_graph.out_sin, 1, in_pad_idx)
            for l in range(selection_layer + 1, num_layers):
                mask_view = runner.mask_2d[l, :bucket_q, :].view(1, 1, bucket_q, kv_s)
                h = _run_layer_static(
                    base.layers[l],
                    l,
                    h,
                    cos,
                    sin,
                    runner.static_k,
                    runner.static_v,
                    mask_view,
                    max_p,
                    fia_pack,
                    dst_positions=in_dst_pos,
                )
            normed = npu_rms_norm(h, base.norm.weight, base.norm.variance_epsilon)
            return model.lm_head(normed).float()

        stream = runner.capture_stream
        caller = torch.npu.current_stream(device)
        stream.wait_stream(caller)
        t0 = time.perf_counter()
        with torch.npu.stream(stream):
            for _ in range(2):
                _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, pool=runner.graph_pool, stream=stream):
            self.out_logits = _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        # Keep masked sink KV clean (zeros)
        runner.static_k[:, :, :, max_p + 32 :, :].zero_()
        runner.static_v[:, :, :, max_p + 32 :, :].zero_()
        self._eager_body = _body
        self.capture_seconds = time.perf_counter() - t0
        self.calls = 0

    def release(self) -> None:
        self._eager_body = None
        self.graph = None
        self.out_logits = None
        self.fia_pack = None

    def __call__(self, selected_cpu: list[int]) -> torch.Tensor:
        t_sel = len(selected_cpu)
        bq = self.bucket_q
        pad_fill = selected_cpu[0]
        pad_idx_cpu = selected_cpu + [pad_fill] * (bq - t_sel)
        sink_base = self.max_p + 32
        dst_pos_cpu = [p + self.max_p for p in selected_cpu] + [
            sink_base + i for i in range(bq - t_sel)
        ]
        self.in_packed.copy_(torch.tensor([pad_idx_cpu, dst_pos_cpu], dtype=torch.long))
        if os.getenv("DUET_NPU_GRAPH", "1") == "eager":
            return self._eager_body()
        self.graph.replay()
        self.calls += 1
        return self.out_logits


class _ReuseSparseStepGraph:
    """Single-graph capture of Shallow + index_select + Deep + norm + lm_head for 75% Reuse steps."""

    def __init__(
        self,
        runner: "LLaDANPUGraphRunner",
        selection_layer: int,
        shallow_graph: _ShallowStackGraph,
        deep_graph: _DeepSparseBucketGraph,
    ):
        device = runner.device
        max_p = runner.max_p
        bq = deep_graph.bucket_q
        self.shallow_graph = shallow_graph
        self.deep_graph = deep_graph
        self.bucket_q = bq
        self.max_p = max_p

        saved_k = runner.static_k[: selection_layer + 1, :, :, max_p : max_p + 32, :].clone()
        saved_v = runner.static_v[: selection_layer + 1, :, :, max_p : max_p + 32, :].clone()
        deep_graph.in_packed[0].zero_()
        deep_graph.in_packed[1].copy_(
            torch.arange(max_p + 32, max_p + 32 + bq, dtype=torch.long, device=device)
        )

        def _body():
            shallow_graph._eager_body()
            return deep_graph._eager_body()

        stream = runner.capture_stream
        caller = torch.npu.current_stream(device)
        stream.wait_stream(caller)
        t0 = time.perf_counter()
        with torch.npu.stream(stream):
            for _ in range(2):
                _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, pool=runner.graph_pool, stream=stream):
            self.out_logits = _body()
        caller.wait_stream(stream)
        torch.npu.synchronize(device)

        runner.static_k[: selection_layer + 1, :, :, max_p : max_p + 32, :].copy_(saved_k)
        runner.static_v[: selection_layer + 1, :, :, max_p : max_p + 32, :].copy_(saved_v)
        del saved_k, saved_v
        runner.static_k[:, :, :, max_p + 32 :, :].zero_()
        runner.static_v[:, :, :, max_p + 32 :, :].zero_()
        self._eager_body = _body
        self.capture_seconds = time.perf_counter() - t0
        self.calls = 0

    def release(self) -> None:
        self._eager_body = None
        self.graph = None
        self.out_logits = None
        self.shallow_graph = None
        self.deep_graph = None

    def __call__(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        selected_cpu: list[int],
    ):
        t_sel = len(selected_cpu)
        bq = self.bucket_q
        pad_fill = selected_cpu[0]
        pad_idx_cpu = selected_cpu + [pad_fill] * (bq - t_sel)
        sink_base = self.max_p + 32
        dst_pos_cpu = [p + self.max_p for p in selected_cpu] + [
            sink_base + i for i in range(bq - t_sel)
        ]
        self.shallow_graph.in_ids.copy_(input_ids)
        self.shallow_graph.in_pos.copy_(position_ids)
        self.deep_graph.in_packed.copy_(
            torch.tensor([pad_idx_cpu, dst_pos_cpu], dtype=torch.long)
        )
        if os.getenv("DUET_NPU_GRAPH", "1") == "eager":
            return self._eager_body(), self.deep_graph.in_pad_idx
        self.graph.replay()
        self.calls += 1
        return self.out_logits, self.deep_graph.in_pad_idx


class LLaDANPUGraphRunner:
    """Manages static KV workspace and ACLGraph instances for LLaDA2.1-mini."""

    def __init__(self, model):
        self.model = model
        cfg = model.config
        self.num_layers = cfg.num_hidden_layers
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", None) or (self.hidden_size // self.num_heads)
        partial_rotary = getattr(cfg, "partial_rotary_factor", 1.0)
        if getattr(cfg, "rope_scaling", None) and "partial_rotary_factor" in cfg.rope_scaling:
            partial_rotary = cfg.rope_scaling["partial_rotary_factor"]
        self.rotary_dim = int(self.head_dim * partial_rotary)

        first_param = next(model.parameters())
        self.device = first_param.device
        self.dtype = first_param.dtype
        self.sparse_buckets = _parse_sparse_buckets()

        self.max_p: Optional[int] = None
        self.kv_s: int = 0
        self.static_k: Optional[torch.Tensor] = None
        self.static_v: Optional[torch.Tensor] = None
        self.mask_2d: Optional[torch.Tensor] = None

        self.graph_pool = None
        self.capture_stream = None
        self.full_dense_graph: Optional[_FullDenseStepGraph] = None
        self.shallow_graphs: dict[int, _ShallowStackGraph] = {}
        self.deep_sparse_graphs: dict[tuple[int, int], _DeepSparseBucketGraph] = {}
        self.reuse_sparse_graphs: dict[tuple[int, int], _ReuseSparseStepGraph] = {}

        self._gen_token_id: int = 0
        self._active_gen_id: Optional[int] = None
        self._dense_cached_len: int = 0
        self.ready: bool = False

    def is_enabled(self, block_length: int) -> bool:
        if os.getenv("DUET_NPU_GRAPH", "1") == "0":
            return False
        if not is_npu_available() or self.device.type != "npu":
            return False
        if self.model.training or getattr(self.model.config, "llada_losa", False):
            return False
        if getattr(self.model, "_llada_query_losa_collector", None) is not None:
            return False
        return block_length == 32

    def _sparse_max_p_target(self) -> int:
        cfg_budget = max(1, int(getattr(self.model.config, "llada_prefix_token_budget", 256)))
        strict = bool(getattr(self.model.config, "llada_prefix_strict_budget", False))
        if strict:
            return max(512, cfg_budget)
        rows = self.num_heads * 32
        local_b = max(1, math.ceil(cfg_budget / rows))
        return max(512, cfg_budget, rows * local_b)

    def begin_generation(self, max_prefix_needed: int, prefix_sparse: bool) -> int:
        """Reserve static KV bucket at start of generate() so blocks never thrash."""
        self._gen_token_id += 1
        target_p = (
            self._sparse_max_p_target()
            if prefix_sparse
            else max(0, int(max_prefix_needed))
        )
        chosen = _choose_max_p(target_p)
        if chosen is not None and (
            self.max_p is None
            or (not prefix_sparse and chosen > self.max_p)
            or (prefix_sparse and self.max_p != chosen)
        ):
            self._ensure_workspace(chosen)
        self._active_gen_id = self._gen_token_id
        self._dense_cached_len = 0
        return self._gen_token_id

    def _ensure_workspace(self, max_p: int) -> None:
        if self.max_p == max_p and self.static_k is not None:
            return
        ensure_npu_ops_probed(self.device)
        # Explicitly break closures & release previous bucket graphs/pools before reallocating
        if self.full_dense_graph is not None:
            self.full_dense_graph.release()
            self.full_dense_graph = None
        for g in self.reuse_sparse_graphs.values():
            g.release()
        self.reuse_sparse_graphs.clear()
        for g in self.deep_sparse_graphs.values():
            g.release()
        self.deep_sparse_graphs.clear()
        for g in self.shallow_graphs.values():
            g.release()
        self.shallow_graphs.clear()
        self.static_k = None
        self.static_v = None
        self.mask_2d = None
        self.graph_pool = None
        gc.collect()
        empty_cache()

        self.graph_pool = torch.npu.graph_pool_handle()
        if self.capture_stream is None:
            self.capture_stream = torch.npu.Stream(device=self.device)

        kv_s = max_p + 64
        self.max_p = max_p
        self.kv_s = kv_s
        self.static_k = torch.zeros(
            (self.num_layers, 1, self.num_kv_heads, kv_s, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.static_v = torch.zeros(
            (self.num_layers, 1, self.num_kv_heads, kv_s, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.mask_2d = torch.ones(
            (self.num_layers, 32, kv_s),
            dtype=torch.bool,
            device=self.device,
        )
        self._dense_cached_len = 0

    def prepare_block(
        self,
        prefix_cache: tuple,
        dense_past_kv,
        block_start: int,
        block_end: int,
        *,
        prefix_sparse: bool,
        query_sparse: bool,
        gen_id: int,
    ) -> bool:
        """Populate static KV + bool attention mask once per generation block."""
        self.ready = False
        block_len = block_end - block_start
        if not self.is_enabled(block_len):
            return False

        max_p_cur = max((k.shape[2] for k, _ in prefix_cache), default=0) if prefix_cache else 0
        target_cur = (
            max(max_p_cur, self._sparse_max_p_target()) if prefix_sparse else max_p_cur
        )
        chosen_p = _choose_max_p(target_cur)
        if chosen_p is None:
            return False
        if (
            self.max_p is None
            or chosen_p > self.max_p
            or (prefix_sparse and self.max_p > chosen_p)
        ):
            self._ensure_workspace(chosen_p)

        max_p = self.max_p
        has_static_view = query_sparse and dense_past_kv is not None and hasattr(dense_past_kv, "parent")
        legacy_dense = (
            dense_past_kv.to_legacy_cache()
            if (query_sparse and dense_past_kv is not None and not has_static_view)
            else None
        )

        # Incremental append fast path for Dense mode across blocks 1..7 of the same sample!
        if (
            not prefix_sparse
            and gen_id == self._active_gen_id
            and self._dense_cached_len > 0
            and max_p_cur >= self._dense_cached_len
            and prefix_cache
        ):
            prev_len = self._dense_cached_len
            if max_p_cur > prev_len:
                if dense_past_kv is not None and hasattr(dense_past_kv, "parent"):
                    p = dense_past_kv.parent
                    self.static_k[:, :, :, prev_len:max_p_cur, :].copy_(
                        p.k_buf[:, :, :, prev_len:max_p_cur, :]
                    )
                    self.static_v[:, :, :, prev_len:max_p_cur, :].copy_(
                        p.v_buf[:, :, :, prev_len:max_p_cur, :]
                    )
                else:
                    for l, (pk, pv) in enumerate(prefix_cache):
                        self.static_k[l, :, :, prev_len:max_p_cur, :].copy_(pk[:, :, prev_len:max_p_cur, :])
                        self.static_v[l, :, :, prev_len:max_p_cur, :].copy_(pv[:, :, prev_len:max_p_cur, :])
                self.mask_2d[:, :, prev_len:max_p_cur] = False
            if has_static_view:
                p = dense_past_kv.parent
                e = dense_past_kv.end_len
                self.static_k[:, :, :, max_p : max_p + block_len, :].copy_(
                    p.k_buf[:, :, :, e - block_len : e, :]
                )
                self.static_v[:, :, :, max_p : max_p + block_len, :].copy_(
                    p.v_buf[:, :, :, e - block_len : e, :]
                )
            elif legacy_dense is not None:
                for l, (dk, dv) in enumerate(legacy_dense):
                    self.static_k[l, :, :, max_p : max_p + block_len, :].copy_(dk[:, :, -block_len:, :])
                    self.static_v[l, :, :, max_p : max_p + block_len, :].copy_(dv[:, :, -block_len:, :])
            self._dense_cached_len = max_p_cur
            self.ready = True
            return True

        # Full per-block load (Sparse mode P_l <= 512: ~23MB total, or Dense Block 0)
        self.mask_2d.fill_(True)
        self.mask_2d[:, :, max_p : max_p + block_len] = False
        if prefix_cache:
            all_same_p = len({k.shape[2] for k, _ in prefix_cache}) == 1
            if all_same_p and max_p_cur > 0:
                if not prefix_sparse and dense_past_kv is not None and hasattr(dense_past_kv, "parent"):
                    p = dense_past_kv.parent
                    self.static_k[:, :, :, :max_p_cur, :].copy_(p.k_buf[:, :, :, :max_p_cur, :])
                    self.static_v[:, :, :, :max_p_cur, :].copy_(p.v_buf[:, :, :, :max_p_cur, :])
                else:
                    self.static_k[:, :, :, :max_p_cur, :].copy_(
                        torch.stack([pk for pk, _ in prefix_cache], dim=0)
                    )
                    self.static_v[:, :, :, :max_p_cur, :].copy_(
                        torch.stack([pv for _, pv in prefix_cache], dim=0)
                    )
                self.mask_2d[:, :, :max_p_cur] = False
            else:
                for l, (pk, pv) in enumerate(prefix_cache):
                    pl = pk.shape[2]
                    if pl > 0:
                        self.static_k[l, :, :, :pl, :].copy_(pk)
                        self.static_v[l, :, :, :pl, :].copy_(pv)
                        self.mask_2d[l, :, :pl] = False

        if has_static_view:
            p = dense_past_kv.parent
            e = dense_past_kv.end_len
            self.static_k[:, :, :, max_p : max_p + block_len, :].copy_(
                p.k_buf[:, :, :, e - block_len : e, :]
            )
            self.static_v[:, :, :, max_p : max_p + block_len, :].copy_(
                p.v_buf[:, :, :, e - block_len : e, :]
            )
        elif legacy_dense is not None:
            for l, (dk, dv) in enumerate(legacy_dense):
                self.static_k[l, :, :, max_p : max_p + block_len, :].copy_(dk[:, :, -block_len:, :])
                self.static_v[l, :, :, max_p : max_p + block_len, :].copy_(dv[:, :, -block_len:, :])

        self._dense_cached_len = max_p_cur if not prefix_sparse else 0
        self.ready = True
        return True

    def _get_full_dense_graph(self) -> _FullDenseStepGraph:
        if self.full_dense_graph is None:
            self.full_dense_graph = _FullDenseStepGraph(self, 32)
        return self.full_dense_graph

    def _get_shallow_graph(self, selection_layer: int) -> _ShallowStackGraph:
        g = self.shallow_graphs.get(selection_layer)
        if g is None:
            g = _ShallowStackGraph(self, selection_layer, 32)
            self.shallow_graphs[selection_layer] = g
        return g

    def _get_deep_sparse_graph(self, selection_layer: int, t_sel: int) -> _DeepSparseBucketGraph:
        bucket_q = 32
        for b in self.sparse_buckets:
            if b >= t_sel:
                bucket_q = b
                break
        key = (selection_layer, bucket_q)
        g = self.deep_sparse_graphs.get(key)
        if g is None:
            shallow_g = self._get_shallow_graph(selection_layer)
            g = _DeepSparseBucketGraph(self, selection_layer, bucket_q, shallow_g)
            self.deep_sparse_graphs[key] = g
        return g

    def _get_reuse_sparse_graph(self, selection_layer: int, t_sel: int) -> _ReuseSparseStepGraph:
        bucket_q = 32
        for b in self.sparse_buckets:
            if b >= t_sel:
                bucket_q = b
                break
        key = (selection_layer, bucket_q)
        g = self.reuse_sparse_graphs.get(key)
        if g is None:
            shallow_g = self._get_shallow_graph(selection_layer)
            deep_g = self._get_deep_sparse_graph(selection_layer, bucket_q)
            g = _ReuseSparseStepGraph(self, selection_layer, shallow_g, deep_g)
            self.reuse_sparse_graphs[key] = g
        return g

    def step_forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        selection_state: dict,
        *,
        mask_id: int,
        ratio: float,
        top_k: int,
        selection_interval: int,
        query_dense_threshold: int,
        temperature: float,
        top_p: Optional[float],
        query_sparse: bool,
        selection_layer: int,
        threshold: float,
    ):
        if not self.ready or not self.is_enabled(input_ids.shape[1]):
            return None

        # 1. Pure Dense Mode: single 20-layer + norm + lm_head NPUGraph replay!
        if not query_sparse or selection_layer >= self.num_layers - 1:
            logits = self._get_full_dense_graph()(input_ids, position_ids)
            return logits, None, None

        tokens_cpu = selection_state.get("tokens_cpu")
        if tokens_cpu is None:
            tokens_cpu = input_ids[0].tolist()
            selection_state["tokens_cpu"] = tokens_cpu

        mask_pos_cpu = [i for i, t in enumerate(tokens_cpu) if t == mask_id]
        mask_count = len(mask_pos_cpu)

        # 2. Query-Sparse Dense Fallback (e.g. mask_count <= 4): single 20-layer NPUGraph replay!
        if ratio >= 1.0 or mask_count <= query_dense_threshold:
            selection_state["positions"] = None
            selection_state["positions_cpu"] = None
            logits = self._get_full_dense_graph()(input_ids, position_ids)
            return logits, None, None

        candidate_count = min(max(1, math.ceil(mask_count * ratio)), mask_count)
        decoded_cpu = [i for i, t in enumerate(tokens_cpu) if t != mask_id]
        selection_step = selection_state["step"]
        cached_pos_cpu = selection_state.get("positions_cpu")

        # 3. Query-Sparse Reuse Step (75% of steps): single combined NPUGraph replay, zero mid-step sync!
        if (
            cached_pos_cpu is not None
            and selection_interval > 1
            and selection_step % selection_interval != 0
        ):
            old_masks_cpu = [p for p in cached_pos_cpu if tokens_cpu[p] == mask_id]
            if len(old_masks_cpu) >= candidate_count:
                selected_cpu = decoded_cpu + old_masks_cpu
                selection_state["positions_cpu"] = selected_cpu
                n_dec = len(decoded_cpu)
                n_sel = len(selected_cpu)
                deep_logits, pad_idx_dev = self._get_reuse_sparse_graph(
                    selection_layer, n_sel
                )(input_ids, position_ids, selected_cpu)
                selected_positions = pad_idx_dev[:n_sel]
                selection_state["positions"] = selected_positions
                selected_mask_positions = pad_idx_dev[n_dec:n_sel]
                return deep_logits[:, n_dec:n_sel, :], selected_positions, selected_mask_positions

        # 4. Query-Sparse Fresh Selection Step: Shallow NPUGraph -> shallow lm_head -> Deep NPUGraph!
        shallow_h, _, _ = self._get_shallow_graph(selection_layer)(
            input_ids, position_ids
        )
        mask_pos_t = torch.tensor(mask_pos_cpu, dtype=torch.long, device=self.device)
        mask_logits = self.model.lm_head(shallow_h.index_select(1, mask_pos_t)).float()
        _, confidence = _sample_with_confidence(
            self.model,
            mask_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        conf_cpu = confidence[0].tolist()
        high_idx = [i for i, c in enumerate(conf_cpu) if c > threshold]
        if len(high_idx) >= candidate_count:
            selected_masks_cpu = [mask_pos_cpu[i] for i in high_idx]
        else:
            topk_local = torch.topk(confidence[0], k=candidate_count).indices.tolist()
            selected_masks_cpu = [mask_pos_cpu[i] for i in topk_local]

        selected_cpu = decoded_cpu + selected_masks_cpu
        selection_state["positions_cpu"] = selected_cpu
        n_dec = len(decoded_cpu)
        n_sel = len(selected_cpu)
        deep_g = self._get_deep_sparse_graph(selection_layer, n_sel)
        deep_logits = deep_g(selected_cpu)
        selected_positions = deep_g.in_pad_idx[:n_sel]
        selection_state["positions"] = selected_positions
        selected_mask_positions = deep_g.in_pad_idx[n_dec:n_sel]
        return deep_logits[:, n_dec:n_sel, :], selected_positions, selected_mask_positions

    def stats(self) -> dict:
        graphs = []
        if self.full_dense_graph is not None:
            graphs.append(self.full_dense_graph)
        graphs.extend(self.shallow_graphs.values())
        graphs.extend(self.deep_sparse_graphs.values())
        graphs.extend(self.reuse_sparse_graphs.values())
        return {
            "max_p": self.max_p,
            "graph_count": len(graphs),
            "calls": sum(g.calls for g in graphs),
            "capture_seconds": sum(g.capture_seconds for g in graphs),
        }


def install_llada_npu_graph(model) -> Optional[LLaDANPUGraphRunner]:
    if not is_npu_available():
        return None
    if getattr(model.config, "model_type", None) != "llada2_moe":
        return None
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device.type != "npu":
        return None
    runner = getattr(model, "_npu_graph_runner_instance", None)
    if runner is None:
        runner = LLaDANPUGraphRunner(model)
        model._npu_graph_runner_instance = runner
    model._npu_graph_runner = runner
    return runner
