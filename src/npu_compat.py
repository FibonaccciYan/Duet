"""Ascend 910B2 / CANN 9.0.0 compatibility and native fused kernels for Duet."""

from __future__ import annotations

import math
import os
import types
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:
    torch_npu = None


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def is_accelerator_tensor(t: torch.Tensor) -> bool:
    return t.device.type in ("cuda", "npu")


def is_stream_capturing(device: Optional[torch.device] = None) -> bool:
    dev_type = device.type if isinstance(device, torch.device) else None
    if dev_type == "npu" or (dev_type is None and is_npu_available()):
        if hasattr(torch, "npu") and hasattr(torch.npu, "is_current_stream_capturing"):
            return bool(torch.npu.is_current_stream_capturing())
        return False
    if dev_type == "cuda" or (dev_type is None and torch.cuda.is_available()):
        return bool(torch.cuda.is_current_stream_capturing())
    return False


def default_device() -> torch.device:
    if is_npu_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def synchronize(device=None) -> None:
    if is_npu_available():
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize(device)


def empty_cache() -> None:
    if is_npu_available():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_name() -> str:
    if is_npu_available():
        return torch.npu.get_device_name(0)
    if torch.cuda.is_available():
        return torch.cuda.get_device_name()
    return "cpu"


def make_event():
    if is_npu_available():
        return torch.npu.Event(enable_timing=True)
    return torch.cuda.Event(enable_timing=True)


# ---------------------------------------------------------------------------
# 0. Native CANN RMSNorm & AddRMSNorm
# ---------------------------------------------------------------------------

_ADD_RMS_NORM_MODE: Optional[int] = None  # 1 = CANN fused, 0 = fallback


def _probe_add_rms_norm(device: torch.device) -> int:
    global _ADD_RMS_NORM_MODE
    if _ADD_RMS_NORM_MODE is not None:
        return _ADD_RMS_NORM_MODE
    if os.getenv("DUET_NPU_ADD_RMS_NORM", "1") == "0" or torch_npu is None or not hasattr(torch_npu, "npu_add_rms_norm"):
        _ADD_RMS_NORM_MODE = 0
        return 0
    if is_stream_capturing(device):
        return 0
    try:
        with torch.no_grad():
            r = torch.randn((2, 64), device=device, dtype=torch.bfloat16)
            x = torch.randn((2, 64), device=device, dtype=torch.bfloat16)
            w = torch.ones((64,), device=device, dtype=torch.bfloat16)
            ref_sum = r + x
            ref_norm = torch_npu.npu_rms_norm(ref_sum, w, epsilon=1e-6)[0]
            out = torch_npu.npu_add_rms_norm(r, x, w, 1e-6)
            if (
                isinstance(out, (tuple, list))
                and len(out) >= 3
                and out[0].shape == r.shape
                and out[2].shape == r.shape
                and (out[0].float() - ref_norm.float()).abs().max().item() <= 1e-2
                and (out[2].float() - ref_sum.float()).abs().max().item() <= 1e-3
            ):
                _ADD_RMS_NORM_MODE = 1
            else:
                _ADD_RMS_NORM_MODE = 0
    except Exception:
        _ADD_RMS_NORM_MODE = 0
    return _ADD_RMS_NORM_MODE


def npu_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hidden_states.device.type == "npu" and torch_npu is not None:
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        return torch_npu.npu_rms_norm(x, w, epsilon=float(eps))[0]
    input_dtype = hidden_states.dtype
    x_fp32 = hidden_states.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    x_fp32 = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_fp32.to(input_dtype)


def npu_add_rms_norm(
    residual: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normed_hidden_states, new_residual) with fused CANN AddRMSNorm when available."""
    if residual.device.type == "npu" and torch_npu is not None:
        mode = _ADD_RMS_NORM_MODE if _ADD_RMS_NORM_MODE is not None else _probe_add_rms_norm(residual.device)
        if mode == 1:
            r = residual if residual.is_contiguous() else residual.contiguous()
            x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            w = weight if weight.dtype == r.dtype else weight.to(r.dtype)
            y, _, sum_out = torch_npu.npu_add_rms_norm(r, x, w, float(eps))
            return y, sum_out
        sum_out = residual + hidden_states
        return npu_rms_norm(sum_out, weight, eps), sum_out
    sum_out = residual + hidden_states.to(residual.device)
    return npu_rms_norm(sum_out, weight, eps), sum_out


# ---------------------------------------------------------------------------
# 1. Exact Rotary Embedding (supports partial rotary R <= D)
# ---------------------------------------------------------------------------

def npu_rotary_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact replacement for Duet's _rotary_kernel, supporting partial rotary R <= D."""
    R = cos.shape[-1]
    D = x.shape[-1]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    if x.device.type == "npu" and torch_npu is not None:
        if c.dtype != x.dtype:
            c = c.to(x.dtype)
            s = s.to(x.dtype)
        if not c.is_contiguous():
            c = c.contiguous()
        if not s.is_contiguous():
            s = s.contiguous()
        if R == D:
            xc = x if x.is_contiguous() else x.contiguous()
            return torch_npu.npu_rotary_mul(xc, c, s)
        yr = torch_npu.npu_rotary_mul(x[..., :R].contiguous(), c, s)
        return torch.cat((yr, x[..., R:]), dim=-1)

    if R == D:
        x1, x2 = x[..., : R // 2], x[..., R // 2 :]
        rot = torch.cat((-x2, x1), dim=-1)
        return (x.float() * c.float() + rot.float() * s.float()).to(x.dtype)
    xr = x[..., :R]
    x1, x2 = xr[..., : R // 2], xr[..., R // 2 :]
    rot = torch.cat((-x2, x1), dim=-1)
    yr = (xr.float() * c.float() + rot.float() * s.float()).to(x.dtype)
    return torch.cat((yr, x[..., R:]), dim=-1)


# ---------------------------------------------------------------------------
# 2. Exact Chunked L1 Distances & Fast Raw-L1 Prefix Selection
# ---------------------------------------------------------------------------

_RAW_L1_CHUNK = int(os.getenv("DUET_RAW_L1_CHUNK", "1024"))
_RAW_L1_EXT = None
_RAW_L1_EXT_PROBED = False


def _get_raw_l1_ext():
    global _RAW_L1_EXT, _RAW_L1_EXT_PROBED
    if _RAW_L1_EXT_PROBED:
        return _RAW_L1_EXT
    _RAW_L1_EXT_PROBED = True
    if os.getenv("DUET_RAW_L1_ASCENDC", "1") == "0":
        return None
    try:
        import importlib.util
        from pathlib import Path

        so_path = Path(__file__).resolve().parent / "csrc" / "duet_raw_l1_ext.so"
        if not so_path.is_file():
            return None
        spec = importlib.util.spec_from_file_location("duet_raw_l1_ext", str(so_path))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RAW_L1_EXT = mod
    except Exception:
        _RAW_L1_EXT = None
    return _RAW_L1_EXT


def npu_adamas_distances(query_code: torch.Tensor, key_code: torch.Tensor) -> torch.Tensor:
    """Compute exact L1 distances [Hq*Q, prefix_len] in memory-safe chunks."""
    _, q_heads, q_len, head_dim = query_code.shape
    _, k_heads, prefix_len, _ = key_code.shape
    if q_heads % k_heads != 0:
        raise ValueError("query heads must be divisible by key heads")
    groups = q_heads // k_heads
    out_dtype = torch.int32 if query_code.dtype == torch.int32 else torch.float32
    out = torch.empty((q_heads * q_len, prefix_len), dtype=out_dtype, device=query_code.device)

    q_g = query_code[0].reshape(k_heads, groups * q_len, head_dim)
    k_g = key_code[0]  # [k_heads, prefix_len, head_dim]
    chunk_n = max(1, min(prefix_len, _RAW_L1_CHUNK))
    for start in range(0, prefix_len, chunk_n):
        end = min(start + chunk_n, prefix_len)
        kc = k_g[:, start:end, :]  # [k_heads, c, D]
        if out_dtype == torch.int32:
            d = (q_g[:, :, None, :] - kc[:, None, :, :]).abs().sum(dim=-1, dtype=torch.int32)
        else:
            d = (q_g[:, :, None, :].float() - kc[:, None, :, :].float()).abs().sum(dim=-1)
        out[:, start:end] = d.reshape(q_heads * q_len, end - start)
    return out


def npu_raw_l1_prefix_indices(
    query: torch.Tensor,
    key: torch.Tensor,
    token_budget: int,
    *,
    strict_budget: bool = False,
    selection_stats: Optional[dict] = None,
) -> torch.Tensor:
    """High-throughput exact raw-L1 prefix selection on Ascend 910B2.

    Uses 48-AIV-core AscendC kernel (duet_raw_l1_ext) when available, matching
    src.reference.sparse.sparse_ops._raw_l1_prefix_indices bit-for-bit.
    """
    from src.reference.sparse.sparse_ops import _selection_stats, _distance_prefix_indices

    length = key.shape[-2]
    budget = max(0, min(int(token_budget), length))
    if selection_stats is not None:
        selection_stats.update(selector="raw_l1", score_definition="raw_l1_legacy")
    if budget == 0 or budget >= length:
        indices = torch.arange(budget, device=key.device)
        _selection_stats(
            selection_stats, length, budget, 0, budget, budget, strict_budget, bypassed=True
        )
        return indices

    _, q_heads, q_len, head_dim = query.shape
    _, k_heads, _, _ = key.shape
    rows = q_heads * q_len
    local_budget = max(1, math.ceil(budget / rows))
    chunk_n = max(256, _RAW_L1_CHUNK)
    if local_budget not in (1, 2):
        return _distance_prefix_indices(
            query, key, budget, min(chunk_n, length),
            strict_budget=strict_budget, selection_stats=selection_stats
        )

    groups = q_heads // k_heads
    q_g = query[0].reshape(k_heads, groups * q_len, head_dim)
    k_g = key[0]

    # 48-AIV-core AscendC kernel fast path (exact FP32 L1 over BF16 Q/K, local_budget in {1, 2})
    if (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and k_heads == 4
        and rows == 512
        and head_dim == 128
    ):
        ext = _get_raw_l1_ext()
        if ext is not None:
            bd, bi, ts = ext.raw_l1_bf16_npu(q_g.contiguous(), k_g.contiguous(), local_budget)
            if local_budget == 1:
                _, min_sub = bd.view(4, 12, 128).min(dim=1, keepdim=True)
                best_idx = bi.view(4, 12, 128).gather(1, min_sub).reshape(512).to(torch.long)
            else:
                _, top_sub = bd.view(4, 12 * local_budget, 128).topk(
                    local_budget, dim=1, largest=False
                )
                best_idx = (
                    bi.view(4, 12 * local_budget, 128)
                    .gather(1, top_sub)
                    .reshape(512 * local_budget)
                    .to(torch.long)
                )
            selected = torch.unique(best_idx)
            union_size = selected.numel()
            if union_size < budget:
                token_scores = ts[:, :length].amin(dim=0)
                token_scores[selected] = float("inf")
                fill = torch.topk(token_scores, budget - union_size, largest=False).indices
                selected = torch.cat((selected, fill)).sort().values
            elif strict_budget and union_size > budget:
                token_scores = ts[:, :length].amin(dim=0)
                keep = token_scores.index_select(0, selected).topk(budget, largest=False).indices
                selected = selected.index_select(0, keep).sort().values
            _selection_stats(
                selection_stats, length, budget, local_budget, union_size, selected.numel(), strict_budget
            )
            return selected

    if local_budget != 1:
        return _distance_prefix_indices(
            query, key, budget, min(chunk_n, length),
            strict_budget=strict_budget, selection_stats=selection_stats
        )

    # Fast single-pass PyTorch fallback when candidate length <= chunk_n
    if length <= chunk_n:
        flat_d = (
            (q_g[:, :, None, :].float() - k_g[:, None, :, :].float())
            .abs_()
            .sum(dim=-1)
            .reshape(rows, length)
        )
        best_idx = flat_d.argmin(dim=1)
        selected = torch.unique(best_idx)
        union_size = selected.numel()
        if union_size < budget:
            remaining = flat_d.amin(dim=0)
            remaining[selected] = float("inf")
            fill = torch.topk(remaining, budget - union_size, largest=False).indices
            selected = torch.cat((selected, fill))
        elif strict_budget and union_size > budget:
            token_scores = flat_d.amin(dim=0)
            keep = token_scores.index_select(0, selected).topk(budget, largest=False).indices
            selected = selected.index_select(0, keep)
        _selection_stats(
            selection_stats, length, budget, 1, union_size, selected.numel(), strict_budget
        )
        return selected.sort().values

    best_dist = torch.full((rows,), float("inf"), dtype=torch.float32, device=query.device)
    best_idx = torch.zeros((rows,), dtype=torch.long, device=query.device)
    token_scores = torch.empty((length,), dtype=torch.float32, device=query.device)

    for start in range(0, length, chunk_n):
        end = min(start + chunk_n, length)
        kc = k_g[:, start:end, :]  # [k_heads, c, D]
        flat_d = (
            (q_g[:, :, None, :].float() - kc[:, None, :, :].float())
            .abs_()
            .sum(dim=-1)
            .reshape(rows, end - start)
        )
        token_scores[start:end] = flat_d.amin(dim=0)
        c_min, c_idx = flat_d.min(dim=1)
        if start:
            c_idx = c_idx + start
        better = c_min < best_dist
        best_dist = torch.where(better, c_min, best_dist)
        best_idx = torch.where(better, c_idx, best_idx)

    selected = torch.unique(best_idx)
    union_size = selected.numel()
    if union_size < budget:
        token_scores[selected] = float("inf")
        fill = torch.topk(token_scores, budget - union_size, largest=False).indices
        selected = torch.cat((selected, fill))
    elif strict_budget and union_size > budget:
        keep = token_scores.index_select(0, selected).topk(budget, largest=False).indices
        selected = selected.index_select(0, keep)
    _selection_stats(
        selection_stats, length, budget, 1, union_size, selected.numel(), strict_budget
    )
    return selected.sort().values


_QK_TC_WORKSPACE: dict[int, list] = {}
_QK_TC_MAX_SINGLE_NUMEL = 512 * 32768  # 64 MiB fp32 workspace


def _get_qk_tc_workspace(device: torch.device, required_numel: int) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    idx = device.index if device.index is not None else 0
    entry = _QK_TC_WORKSPACE.get(idx)
    if entry is None or entry[0].device != device:
        z = torch.zeros((1,), dtype=torch.float32, device=device)
        buf = (
            torch.empty((max(required_numel, _QK_TC_MAX_SINGLE_NUMEL),), dtype=torch.float32, device=device)
            if required_numel > 0
            else None
        )
        entry = [z, buf]
        _QK_TC_WORKSPACE[idx] = entry
    elif required_numel > 0 and (entry[1] is None or entry[1].numel() < required_numel):
        entry[1] = torch.empty((required_numel,), dtype=torch.float32, device=device)
    return entry[0], entry[1]


def _qk_tc_top_local_indices_inplace(sc_2d: torch.Tensor, keep: int) -> torch.Tensor:
    """Extract per-row top-`keep` smallest-score column indices (tie -> smaller index) on AICore."""
    if keep == 1:
        return sc_2d.min(dim=1).indices.to(torch.int32)
    parts = []
    for slot in range(keep):
        idx_s = sc_2d.min(dim=1, keepdim=True).indices
        parts.append(idx_s)
        if slot + 1 < keep:
            sc_2d.scatter_(1, idx_s, float("inf"))
    return torch.cat(parts, dim=1).reshape(-1).to(torch.int32)


def npu_qk_tc_summaries(
    query: torch.Tensor,
    key: torch.Tensor,
    local_budget: int = 1,
    *,
    return_scores: bool = False,
):
    """Ascend 910B2 Cube FP32-accum implementation of qk_tc_prefix.summaries."""
    hq, qlen, _ = query.shape[1:]
    hkv, length, _ = key.shape[1:]
    group = hq // hkv
    rows_per_kv = group * qlen
    rows = hq * qlen

    q_3d = query[0].contiguous().reshape(hkv, rows_per_kv, 128)
    k_3d = key[0].contiguous()
    zero_1, _ = _get_qk_tc_workspace(query.device, 0)
    full_3d = torch.baddbmm(zero_1, q_3d, k_3d.transpose(1, 2), beta=0.0, alpha=-1.0)
    full = full_3d.reshape(rows, length)

    qtiles = (rows_per_kv + 15) // 16
    chunks = (length + 63) // 64

    if rows_per_kv == qtiles * 16:
        s = full_3d.view(hkv * qtiles, 16, length).amin(dim=1)
    else:
        pad_q = torch.full(
            (hkv, qtiles * 16 - rows_per_kv, length),
            float("inf"),
            device=query.device,
            dtype=torch.float32,
        )
        s = torch.cat((full_3d, pad_q), dim=1).view(hkv * qtiles, 16, length).amin(dim=1)

    if length == chunks * 64:
        work = full.view(rows, chunks, 64).clone()
    else:
        pad_n = torch.full(
            (rows, chunks * 64 - length),
            float("inf"),
            device=query.device,
            dtype=torch.float32,
        )
        work = torch.cat((full, pad_n), dim=1).view(rows, chunks, 64).clone()

    base_offsets = (torch.arange(chunks, device=query.device, dtype=torch.int64) * 64).view(1, chunks, 1)
    m_slots = []
    i_slots = []
    for slot in range(local_budget):
        vals, rel_idx = work.min(dim=-1, keepdim=True)
        abs_idx = rel_idx + base_offsets
        abs_idx = torch.where(
            torch.isfinite(vals),
            abs_idx,
            torch.full_like(abs_idx, 2147483647),
        )
        m_slots.append(vals)
        i_slots.append(abs_idx)
        if slot + 1 < local_budget:
            work.scatter_(2, rel_idx, float("inf"))

    m = torch.cat(m_slots, dim=2).reshape(rows, chunks * local_budget)
    i = torch.cat(i_slots, dim=2).reshape(rows, chunks * local_budget)
    return m, i, s, (full if return_scores else None), None


def npu_qk_tc_prefix_indices(
    query: torch.Tensor,
    key: torch.Tensor,
    budget: int,
    *,
    strict_budget: bool = False,
    selection_stats: Optional[dict] = None,
) -> torch.Tensor:
    """Native Ascend 910B2 Cube FP32-accum qk_tc prefix selector (zero AICPU ops)."""
    hq, qlen, _ = query.shape[1:]
    hkv, length, _ = key.shape[1:]
    group = hq // hkv
    rows_per_kv = group * qlen
    rows = hq * qlen
    local = max(1, math.ceil(budget / rows))
    keep = min(local, length)

    q_3d = (query[0] if query[0].is_contiguous() else query[0].contiguous()).reshape(hkv, rows_per_kv, 128)
    k_3d = key[0] if key[0].is_contiguous() else key[0].contiguous()

    numel = rows * length
    if numel <= _QK_TC_MAX_SINGLE_NUMEL:
        zero_1, buf = _get_qk_tc_workspace(query.device, numel)
        sc_3d = buf[:numel].view(hkv, rows_per_kv, length)
        torch.baddbmm(zero_1, q_3d, k_3d.transpose(1, 2), beta=0.0, alpha=-1.0, out=sc_3d)
        sc_2d = sc_3d.view(rows, length)
        token_scores = sc_2d.amin(dim=0)
        cand_i32 = _qk_tc_top_local_indices_inplace(sc_2d, keep)
    else:
        chunk_len = max(64, _QK_TC_MAX_SINGLE_NUMEL // max(rows, 1))
        chunk_len = (chunk_len // 64) * 64
        zero_1, buf = _get_qk_tc_workspace(query.device, rows * chunk_len)
        token_scores = torch.empty((length,), dtype=torch.float32, device=query.device)
        best_vals = None
        best_idxs = None
        for start in range(0, length, chunk_len):
            end = min(start + chunk_len, length)
            c_len = end - start
            sc_3d = buf[: rows * c_len].view(hkv, rows_per_kv, c_len)
            torch.baddbmm(zero_1, q_3d, k_3d[:, start:end, :].transpose(1, 2), beta=0.0, alpha=-1.0, out=sc_3d)
            sc_2d = sc_3d.view(rows, c_len)
            token_scores[start:end] = sc_2d.amin(dim=0)
            c_keep = min(keep, c_len)
            c_v_parts = []
            c_i_parts = []
            for slot in range(c_keep):
                v_s, i_s = sc_2d.min(dim=1, keepdim=True)
                c_v_parts.append(v_s)
                c_i_parts.append(i_s + start)
                if slot + 1 < c_keep:
                    sc_2d.scatter_(1, i_s, float("inf"))
            cv = torch.cat(c_v_parts, dim=1)
            ci = torch.cat(c_i_parts, dim=1)
            if best_vals is None:
                best_vals, best_idxs = cv, ci
            else:
                merged_v = torch.cat((best_vals, cv), dim=1)
                merged_i = torch.cat((best_idxs, ci), dim=1)
                m_keep = min(keep, merged_v.shape[1])
                mv_parts = []
                mi_parts = []
                for slot in range(m_keep):
                    v_s, pos_s = merged_v.min(dim=1, keepdim=True)
                    mv_parts.append(v_s)
                    mi_parts.append(merged_i.gather(1, pos_s))
                    if slot + 1 < m_keep:
                        merged_v.scatter_(1, pos_s, float("inf"))
                best_vals = torch.cat(mv_parts, dim=1)
                best_idxs = torch.cat(mi_parts, dim=1)
        cand_i32 = best_idxs.reshape(-1).to(torch.int32)

    uniq = sorted(set(cand_i32.cpu().tolist()))
    union_size = len(uniq)
    dev = query.device
    if union_size < budget:
        sel_u = torch.tensor(uniq, dtype=torch.long, device=dev)
        token_scores.index_fill_(0, sel_u, float("inf"))
        fill_cpu = (
            torch.topk(token_scores, budget - union_size, largest=False, sorted=True)
            .indices.to(torch.int32)
            .cpu()
            .tolist()
        )
        selected = torch.tensor(sorted(uniq + fill_cpu), dtype=torch.long, device=dev)
    elif strict_budget and union_size > budget:
        sel_u = torch.tensor(uniq, dtype=torch.long, device=dev)
        keep_cpu = (
            token_scores.index_select(0, sel_u)
            .topk(budget, largest=False, sorted=True)
            .indices.to(torch.int32)
            .cpu()
            .tolist()
        )
        selected = torch.tensor(sorted(uniq[i] for i in keep_cpu), dtype=torch.long, device=dev)
    else:
        selected = torch.tensor(uniq, dtype=torch.long, device=dev)

    if selection_stats is not None:
        selection_stats.update(
            candidate_length=int(length),
            budget=int(budget),
            local_budget=int(local),
            union_size=int(union_size),
            selected_size=int(selected.numel()),
            strict_budget=bool(strict_budget),
            bypassed=False,
            selector="qk_tc",
            score_definition="negative_unscaled_dot_tensorcore_fp32_accum",
            execution_backend="tensorcore_fp32_accum",
        )
    return selected


def npu_batch_compact_prefix_cache(
    model,
    prefix_cache: tuple,
    prefix_length: int,
    captured_queries: list,
    block_position_ids: torch.Tensor,
    token_budget: int,
    previous_indices: Optional[tuple] = None,
    previous_length: int = 0,
    *,
    strict_budget: bool = False,
    queries_already_rotated: bool = False,
    selector: str = "raw_l1",
):
    """Pipelined 20-layer Ascend raw_l1 / Cube qk_tc prefix compaction with single host sync (zero AICPU unique)."""
    if not prefix_cache:
        return None
    q0 = captured_queries[0]
    if q0 is None or q0.device.type != "npu":
        return None
    _, q_heads, q_len, head_dim = q0.shape
    k0 = prefix_cache[0][0]
    k_heads = k0.shape[1]
    rows = q_heads * q_len
    budget = min(int(token_budget), prefix_length)
    local_budget = max(1, math.ceil(budget / rows))

    ext = None
    if selector == "raw_l1":
        ext = _get_raw_l1_ext()
        if ext is None or q0.dtype != torch.bfloat16 or k0.dtype != torch.bfloat16:
            return None
        if k_heads != 4 or rows != 512 or head_dim != 128 or local_budget not in (1, 2):
            return None
    elif selector == "qk_tc":
        if (
            q0.dtype not in (torch.bfloat16, torch.float16)
            or k0.dtype != q0.dtype
            or q_heads % k_heads != 0
            or head_dim != 128
            or prefix_length > 32768
            or not (1 <= local_budget <= 8)
            or rows * prefix_length > _QK_TC_MAX_SINGLE_NUMEL
        ):
            return None
    else:
        return None

    dev = q0.device
    num_layers = len(prefix_cache)
    rows_per_kv = (q_heads // k_heads) * q_len
    q_stack = torch.cat(captured_queries, dim=0)
    if not queries_already_rotated:
        cos, sin = model.model.rotary_emb(q0, block_position_ids)
        q_stack = npu_rotary_embedding(q_stack, cos, sin)
    q_reshaped = q_stack.reshape(num_layers, k_heads, rows_per_kv, head_dim).contiguous()

    use_prev = previous_indices is not None and previous_length < prefix_length
    tail_range_cpu = list(range(previous_length, prefix_length)) if use_prev else None
    has_all_cpu_prev = use_prev and all(hasattr(p, "_cpu_list") for p in previous_indices)
    tail_arange = (
        torch.arange(previous_length, prefix_length, device=dev)
        if (use_prev and not has_all_cpu_prev)
        else None
    )

    cand_list = []
    cand_cpu_list = []
    ts_list = []
    len_list = []
    bd_list = []
    bi_list = []

    if has_all_cpu_prev:
        cand_cpu_list = [p._cpu_list + tail_range_cpu for p in previous_indices]
        max_c = max(len(c) for c in cand_cpu_list)
        padded_cand_cpu = [c + [c[0]] * (max_c - len(c)) for c in cand_cpu_list]
        cand_dev_pad = torch.tensor(padded_cand_cpu, dtype=torch.long, device=dev)
    else:
        cand_dev_pad = None

    zero_1, qk_buf = (
        _get_qk_tc_workspace(dev, rows * prefix_length)
        if selector == "qk_tc"
        else (None, None)
    )

    # Stage 1: Enqueue all 20 layers asynchronously without AICPU stalls
    for l in range(num_layers):
        key_l = prefix_cache[l][0]
        if cand_dev_pad is not None:
            L_l = len(cand_cpu_list[l])
            k_l = key_l.index_select(2, cand_dev_pad[l, :L_l])[0].contiguous()
            cand_list.append(None)
        elif use_prev:
            cand_l = torch.cat((previous_indices[l], tail_arange))
            k_l = key_l.index_select(2, cand_l)[0].contiguous()
            cand_list.append(cand_l)
        else:
            k_l = key_l[0, :, :prefix_length, :].contiguous()
            cand_list.append(None)
        L_l = k_l.shape[1]
        len_list.append(L_l)
        if selector == "raw_l1":
            bd, bi, ts = ext.raw_l1_bf16_npu(q_reshaped[l], k_l, local_budget)
            bd_list.append(bd)
            bi_list.append(bi)
            ts_list.append(ts)
        else:
            sc_3d = qk_buf[: rows * L_l].view(k_heads, rows_per_kv, L_l)
            torch.baddbmm(zero_1, q_reshaped[l], k_l.transpose(1, 2), beta=0.0, alpha=-1.0, out=sc_3d)
            sc_2d = sc_3d.view(rows, L_l)
            ts_list.append(sc_2d.amin(dim=0))
            bi_list.append(_qk_tc_top_local_indices_inplace(sc_2d, min(local_budget, L_l)))

    # Vectorized 20-layer reduction + single D2H transfer
    if selector == "raw_l1":
        bd_all = torch.stack(bd_list, dim=0).view(num_layers, 4, 12 * local_budget, 128)
        bi_all = torch.stack(bi_list, dim=0).view(num_layers, 4, 12 * local_budget, 128)
        if local_budget == 1:
            _, ms_all = bd_all.min(dim=2, keepdim=True)
        else:
            _, ms_all = bd_all.topk(local_budget, dim=2, largest=False)
        all_b_cpu = bi_all.gather(2, ms_all).reshape(num_layers, 512 * local_budget).cpu().tolist()
    elif len({b.numel() for b in bi_list}) == 1:
        all_b_cpu = torch.stack(bi_list, dim=0).cpu().tolist()
    else:
        all_b_cpu = [b.cpu().tolist() for b in bi_list]
    uniq_per_layer = [sorted(set(row)) for row in all_b_cpu]

    ts_ready = {}
    small_cpu_Queue = []
    for l in range(num_layers):
        u = len(uniq_per_layer[l])
        L_l = len_list[l]
        b_l = min(budget, L_l)
        if b_l < L_l and (u < b_l or (strict_budget and u > b_l)):
            t_sc = ts_list[l] if ts_list[l].ndim == 1 else ts_list[l][:, :L_l].amin(dim=0)
            if L_l <= 2048 and not strict_budget:
                small_cpu_Queue.append((l, t_sc))
            else:
                ts_ready[l] = t_sc

    if small_cpu_Queue:
        same_len = len({t.shape[0] for _, t in small_cpu_Queue}) == 1
        if same_len and len(small_cpu_Queue) > 1:
            stacked_cpu = torch.stack([t for _, t in small_cpu_Queue], dim=0).cpu()
            for idx_q, (l, _) in enumerate(small_cpu_Queue):
                ts_ready[l] = stacked_cpu[idx_q]
        else:
            for l, t in small_cpu_Queue:
                ts_ready[l] = t.cpu()

    # Pre-enqueue AICore topk for any NPU-side fill / strict-trim layers, then transfer in ONE D2H copy (zero AICPU sort!)
    npu_extra_tasks = []  # (l, mode, tensor_i32)
    need_dev_uniq = [
        l
        for l in range(num_layers)
        if min(budget, len_list[l]) < len_list[l]
        and (
            (len(uniq_per_layer[l]) < min(budget, len_list[l]) and ts_ready[l].device.type != "cpu")
            or (strict_budget and len(uniq_per_layer[l]) > min(budget, len_list[l]))
        )
    ]
    if need_dev_uniq:
        max_u = max(len(uniq_per_layer[l]) for l in need_dev_uniq)
        pad_u = [
            uniq_per_layer[l] + [uniq_per_layer[l][0]] * (max_u - len(uniq_per_layer[l]))
            for l in need_dev_uniq
        ]
        u_dev_batch = torch.tensor(pad_u, dtype=torch.long, device=dev)
        for idx_u_b, l in enumerate(need_dev_uniq):
            uniq = uniq_per_layer[l]
            u = len(uniq)
            b_l = min(budget, len_list[l])
            sel_u = u_dev_batch[idx_u_b, :u]
            sc = ts_ready[l]
            if u < b_l:
                sc.index_fill_(0, sel_u, float("inf"))
                fill_i32 = torch.topk(sc, b_l - u, largest=False, sorted=True).indices.to(torch.int32)
                npu_extra_tasks.append((l, "fill", fill_i32))
            else:
                keep_i32 = sc.index_select(0, sel_u).topk(b_l, largest=False, sorted=True).indices.to(torch.int32)
                npu_extra_tasks.append((l, "strict", keep_i32))

    extra_cpu_map = {}
    if npu_extra_tasks:
        lens_e = [t.numel() for _, _, t in npu_extra_tasks]
        cat_e = torch.cat([t for _, _, t in npu_extra_tasks], dim=0).cpu().tolist()
        off_e = 0
        for (l, mode, _), ln_e in zip(npu_extra_tasks, lens_e):
            extra_cpu_map[l] = (mode, cat_e[off_e : off_e + ln_e])
            off_e += ln_e

    # Compute local/global selection lists on CPU so all 20 layers do ONE H2D transfer & populate _cpu_list!
    cpu_sel_lists: list[Optional[list[int]]] = [None] * num_layers
    dev_sel_map: dict[int, torch.Tensor] = {}
    for l in range(num_layers):
        uniq = uniq_per_layer[l]
        u = len(uniq)
        L_l = len_list[l]
        b_l = min(budget, L_l)
        local_cpu = None
        if b_l >= L_l:
            local_cpu = list(range(L_l))
        elif l in extra_cpu_map:
            mode, arr = extra_cpu_map[l]
            if mode == "fill":
                local_cpu = sorted(uniq + arr)
            else:
                local_cpu = sorted(uniq[i] for i in arr)
        elif u < b_l:
            sc_list = ts_ready[l].tolist()
            for idx_u in uniq:
                sc_list[idx_u] = float("inf")
            fill = sorted(range(L_l), key=sc_list.__getitem__)[: b_l - u]
            local_cpu = sorted(uniq + fill)
        else:
            local_cpu = uniq

        if local_cpu is not None:
            if cand_dev_pad is not None:
                c_map = cand_cpu_list[l]
                cpu_sel_lists[l] = [c_map[i] for i in local_cpu]
            elif cand_list[l] is None:
                cpu_sel_lists[l] = local_cpu
            else:
                dev_sel_map[l] = cand_list[l].index_select(
                    0, torch.tensor(local_cpu, dtype=torch.long, device=dev)
                )
        elif cand_dev_pad is not None:
            c_t = cand_dev_pad[l, : len(cand_cpu_list[l])]
            dev_sel_map[l] = c_t.index_select(0, dev_sel_map[l])
        elif cand_list[l] is not None:
            dev_sel_map[l] = cand_list[l].index_select(0, dev_sel_map[l])

    # Batch H2D transfer for all CPU-resolved layers in a single copy
    cpu_layers = [l for l in range(num_layers) if cpu_sel_lists[l] is not None]
    if cpu_layers:
        max_sel = max(len(cpu_sel_lists[l]) for l in cpu_layers)
        padded_sel = [
            cpu_sel_lists[l] + [cpu_sel_lists[l][0]] * (max_sel - len(cpu_sel_lists[l]))
            for l in cpu_layers
        ]
        sel_dev_batch = torch.tensor(padded_sel, dtype=torch.long, device=dev)
        for idx_b, l in enumerate(cpu_layers):
            s_t = sel_dev_batch[idx_b, : len(cpu_sel_lists[l])]
            s_t._cpu_list = cpu_sel_lists[l]
            dev_sel_map[l] = s_t

    compact_cache = []
    out_indices = []
    for l in range(num_layers):
        sel = dev_sel_map[l]
        pk, pv = prefix_cache[l]
        compact_cache.append(
            (pk.index_select(2, sel).contiguous(), pv.index_select(2, sel).contiguous())
        )
        out_indices.append(sel)

    return tuple(compact_cache), tuple(out_indices)


# ---------------------------------------------------------------------------
# 3. LoSA Query Delta & Fused KV Index Copy
# ---------------------------------------------------------------------------

def npu_losa_query_delta(query, previous_query, positions, weights=None):
    prev_sel = previous_query[:, :, positions, :]
    diff = (query.float() - prev_sel.float()).square()
    if weights is not None:
        diff = diff * weights.float()[None, :, None, :]
    return diff.sum(dim=(0, 1, 3)).sqrt()


def npu_fused_kv_index_copy_(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    positions: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    prefix_len: int,
):
    dst = positions.to(device=key_cache.device, dtype=torch.long) + int(prefix_len)
    key_cache.index_copy_(2, dst, key_states)
    value_cache.index_copy_(2, dst, value_states)


# ---------------------------------------------------------------------------
# 4. Exact Attention Output + LSE via CANN npu_fused_infer_attention_score
# ---------------------------------------------------------------------------

def npu_attention_output_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
):
    """Return (output [B, Hq, Q, D], lse [B, Hq, Q] float32) using CANN FlashAttention."""
    B, Hq, Q, D = query.shape
    Hkv = key.shape[1]
    scale = D ** -0.5

    if query.device.type == "npu" and torch_npu is not None:
        atten_mask = None
        if attention_mask is not None and not getattr(attention_mask, "_all_visible", False):
            if attention_mask.dtype == torch.bool:
                inv = ~attention_mask
                if inv.any():
                    atten_mask = inv.contiguous()
            else:
                inv = attention_mask < -1e4
                if inv.any():
                    atten_mask = inv.contiguous()
        out, lse = torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            num_heads=Hq,
            num_key_value_heads=Hkv,
            scale=scale,
            input_layout="BNSD",
            atten_mask=atten_mask,
            softmax_lse_flag=True,
        )
        return out, lse.squeeze(-1).float()

    groups = Hq // Hkv
    k_rep = key.repeat_interleave(groups, dim=1) if groups > 1 else key
    v_rep = value.repeat_interleave(groups, dim=1) if groups > 1 else value
    scores = torch.matmul(query.float(), k_rep.float().transpose(-2, -1)) * scale
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, -torch.inf)
        else:
            scores = scores + attention_mask.float()
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep.float()).to(query.dtype)
    return out, lse


# ---------------------------------------------------------------------------
# 5. Exact Block-Causal Prefill via CANN FIA Chunked LSE Merge (supports past_len >= 0)
# ---------------------------------------------------------------------------

_DIAG_MASK_CACHE = {}


def _get_block_causal_diag_mask(c_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    key = (c_len, block_size, device)
    m = _DIAG_MASK_CACHE.get(key)
    if m is None:
        pos = torch.arange(c_len, device=device) // block_size
        # CANN FIA mask: True = masked out (future blocks)
        m = (pos[:, None] < pos[None, :]).contiguous()
        _DIAG_MASK_CACHE[key] = m
    return m


def npu_block_causal_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_size: int = 32,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Exact block-causal prefill on Ascend 910B2 supporting cached prefix (S_kv >= S_q)."""
    B, Hq, S_q, D = query.shape
    Hkv = key.shape[1]
    S_kv = key.shape[2]
    past_len = S_kv - S_q
    if past_len < 0:
        raise ValueError(f"key length ({S_kv}) must be >= query length ({S_q})")
    scale = D ** -0.5

    if query.device.type != "npu" or torch_npu is None:
        q_blocks = torch.arange(past_len, S_kv, device=query.device) // block_size
        k_blocks = torch.arange(S_kv, device=query.device) // block_size
        allowed = q_blocks[:, None] >= k_blocks[None, :]
        groups = Hq // Hkv
        k_rep = key.repeat_interleave(groups, dim=1) if groups > 1 else key
        v_rep = value.repeat_interleave(groups, dim=1) if groups > 1 else value
        return F.scaled_dot_product_attention(query, k_rep, v_rep, attn_mask=allowed)

    # Single-block fast path: every query belongs to the final block, so all S_kv keys are visible!
    if S_q <= block_size and (past_len % block_size) == 0:
        out, _ = torch_npu.npu_fused_infer_attention_score(
            query if query.is_contiguous() else query.contiguous(),
            key if key.is_contiguous() else key.contiguous(),
            value if value.is_contiguous() else value.contiguous(),
            num_heads=Hq,
            num_key_value_heads=Hkv,
            scale=scale,
            input_layout="BNSD",
            softmax_lse_flag=False,
        )
        return out

    chunk_size = max(block_size, (chunk_size // block_size) * block_size)
    out = torch.empty_like(query)
    aligned_past = (past_len % block_size) == 0
    diag_full = (
        _get_block_causal_diag_mask(min(chunk_size, S_q), block_size, query.device)
        if aligned_past
        else None
    )

    for start in range(0, S_q, chunk_size):
        end = min(start + chunk_size, S_q)
        cl = end - start
        p_end = past_len + start
        d_end = past_len + end

        q_c = query[:, :, start:end, :].contiguous()
        k_d = key[:, :, p_end:d_end, :].contiguous()
        v_d = value[:, :, p_end:d_end, :].contiguous()
        if aligned_past:
            d_mask = diag_full[:cl, :cl].contiguous()
        else:
            pos = torch.arange(p_end, d_end, device=query.device) // block_size
            d_mask = (pos[:, None] < pos[None, :]).contiguous()

        o_d, lse_d = torch_npu.npu_fused_infer_attention_score(
            q_c, k_d, v_d,
            num_heads=Hq, num_key_value_heads=Hkv,
            scale=scale, input_layout="BNSD",
            atten_mask=d_mask, softmax_lse_flag=True,
        )
        if p_end == 0:
            out[:, :, start:end, :] = o_d
        else:
            k_p = key[:, :, :p_end, :].contiguous()
            v_p = value[:, :, :p_end, :].contiguous()
            o_p, lse_p = torch_npu.npu_fused_infer_attention_score(
                q_c, k_p, v_p,
                num_heads=Hq, num_key_value_heads=Hkv,
                scale=scale, input_layout="BNSD",
                softmax_lse_flag=True,
            )
            m = torch.maximum(lse_p, lse_d)
            w_p = torch.exp(lse_p - m)
            w_d = torch.exp(lse_d - m)
            merged = (o_p.float() * w_p + o_d.float() * w_d) / (w_p + w_d)
            out[:, :, start:end, :] = merged.to(query.dtype)
    return out


# ---------------------------------------------------------------------------
# 6. Native CANN Fused MoE & Router & SwiGLU for LLaDA2.1-mini (256e, top-8)
# ---------------------------------------------------------------------------

# _MOE_INFER_MODE:
#   3 = npu_moe_init_routing_v2 + gmm(count) + npu_swiglu + gmm(count) + npu_moe_token_unpermute(int64)
#   2 = npu_moe_init_routing_v2 + gmm(count) + npu_swiglu + gmm(count) + npu_moe_token_unpermute(int32)
#   1 = npu_moe_init_routing_v2 + gmm(count) + npu_swiglu + gmm(count) + index_select fp32 reduce
#   0 = legacy argsort + bincount + cumsum fallback
_MOE_INFER_MODE: Optional[int] = None
_MOE_GATE_MODE: Optional[int] = None  # 1 = npu_moe_gating_top_k, 0 = cached-fp32 PyTorch gate


def _reference_moe_small(x, ids, weights, gate_up_t, down_t):
    tokens, top_k = ids.shape
    num_experts = gate_up_t.shape[0]
    flat_ids = ids.reshape(-1)
    order = torch.argsort(flat_ids.float())
    counts = torch.bincount(flat_ids.to(torch.int64), minlength=num_experts)
    group_list = counts.cumsum(0).to(torch.int64)
    sorted_x = x.index_select(0, order // top_k)
    gu = torch_npu.npu_grouped_matmul(
        [sorted_x], [gate_up_t], group_list=group_list, split_item=3, group_type=0
    )[0]
    g, u = gu.chunk(2, dim=-1)
    act = (F.silu(g.float()) * u.float()).to(x.dtype)
    out_sorted = torch_npu.npu_grouped_matmul(
        [act], [down_t], group_list=group_list, split_item=3, group_type=0
    )[0]
    out_flat = torch.empty_like(out_sorted)
    out_flat.index_copy_(0, order, out_sorted)
    return (
        out_flat.view(tokens, top_k, x.shape[-1])
        .to(weights.dtype)
        .mul_(weights.unsqueeze(-1))
        .sum(dim=1)
        .to(x.dtype)
    )


def _probe_npu_moe(device: torch.device) -> tuple[int, int]:
    global _MOE_INFER_MODE, _MOE_GATE_MODE
    if _MOE_INFER_MODE is not None and _MOE_GATE_MODE is not None:
        return _MOE_INFER_MODE, _MOE_GATE_MODE
    if torch_npu is None or device.type != "npu" or is_stream_capturing(device):
        return _MOE_INFER_MODE or 0, _MOE_GATE_MODE or 0

    env_moe = os.getenv("DUET_MOE_MODE")
    if env_moe is not None:
        _MOE_INFER_MODE = int(env_moe)
    else:
        _MOE_INFER_MODE = 0
        try:
            with torch.no_grad():
                gen = torch.Generator(device="cpu").manual_seed(1234)
                T, K, E, H, I = 8, 4, 16, 64, 32
                x = (torch.randn((T, H), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
                gu_t = (torch.randn((E, H, 2 * I), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
                dn_t = (torch.randn((E, I, H), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
                scores = torch.rand((T, E), generator=gen).to(device=device, dtype=torch.float32)
                vals, ids = torch.topk(scores, k=K, dim=-1)
                weights = vals / vals.sum(dim=-1, keepdim=True) * 2.5
                ref = _reference_moe_small(x, ids, weights, gu_t, dn_t)

                ids_i32 = ids.to(torch.int32).contiguous()
                expanded_x, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
                    x,
                    ids_i32,
                    active_num=T * K,
                    expert_capacity=-1,
                    expert_num=E,
                    drop_pad_mode=0,
                    expert_tokens_num_type=1,
                    expert_tokens_num_flag=True,
                    quant_mode=-1,
                    active_expert_range=[0, E],
                    row_idx_type=0,
                )
                gu = torch_npu.npu_grouped_matmul(
                    [expanded_x], [gu_t],
                    group_list=expert_tokens, split_item=2, group_type=0, group_list_type=1
                )[0]
                act = torch_npu.npu_swiglu(gu, dim=-1)
                out_p = torch_npu.npu_grouped_matmul(
                    [act], [dn_t],
                    group_list=expert_tokens, split_item=2, group_type=0, group_list_type=1
                )[0]

                # Check Mode 2 (token_unpermute with int32 sorted_indices)
                chosen = 0
                if os.getenv("DUET_MOE_FP32_COMBINE", "0") != "1" and hasattr(torch_npu, "npu_moe_token_unpermute"):
                    for mode_id, idx_tensor in ((2, expanded_row_idx), (3, expanded_row_idx.to(torch.int64))):
                        try:
                            cand = torch_npu.npu_moe_token_unpermute(
                                out_p, idx_tensor, probs=weights.to(x.dtype)
                            )
                            diff = (cand.float() - ref.float()).abs().max().item()
                            if diff <= 1e-2:
                                chosen = mode_id
                                break
                        except Exception:
                            continue
                if chosen == 0:
                    cand1 = (
                        out_p.index_select(0, expanded_row_idx.to(torch.int64))
                        .view(T, K, H)
                        .to(weights.dtype)
                        .mul_(weights.unsqueeze(-1))
                        .sum(dim=1)
                        .to(x.dtype)
                    )
                    if (cand1.float() - ref.float()).abs().max().item() <= 1e-2:
                        chosen = 1
                _MOE_INFER_MODE = chosen
        except Exception:
            _MOE_INFER_MODE = 0

    env_gate = os.getenv("DUET_NPU_FUSED_GATE")
    if env_gate is not None:
        _MOE_GATE_MODE = int(env_gate)
    else:
        _MOE_GATE_MODE = 0
        if hasattr(torch_npu, "npu_moe_gating_top_k"):
            try:
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(5678)
                    logits = torch.randn((8, 256), generator=gen).to(device=device, dtype=torch.float32)
                    bias = (torch.randn((256,), generator=gen) * 0.05).to(device=device, dtype=torch.float32)
                    # Reference LLaDA2MoeGate
                    sc = torch.sigmoid(logits)
                    sc_r = sc + bias
                    g_sc = sc_r.view(8, 8, 32).topk(2, dim=-1)[0].sum(dim=-1)
                    g_idx = torch.topk(g_sc, k=4, dim=-1, sorted=False)[1]
                    g_mask = torch.zeros_like(g_sc).scatter_(1, g_idx, 1.0)
                    s_mask = g_mask.unsqueeze(-1).expand(8, 8, 32).reshape(8, 256)
                    _, ref_idx = torch.topk(sc_r.masked_fill(~s_mask.bool(), float("-inf")), k=8, dim=-1)
                    ref_s = torch.gather(sc, 1, ref_idx)
                    ref_w = (ref_s / (ref_s.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5

                    cand_w, cand_idx, _ = torch_npu.npu_moe_gating_top_k(
                        logits,
                        8,
                        bias=bias,
                        k_group=4,
                        group_count=8,
                        group_select_mode=1,
                        renorm=0,
                        norm_type=1,
                        out_flag=False,
                        routed_scaling_factor=2.5,
                        eps=1e-20,
                    )
                    r_idx_s, r_ord = ref_idx.sort(dim=-1)
                    c_idx_s, c_ord = cand_idx.to(torch.int64).sort(dim=-1)
                    r_w_s = ref_w.gather(1, r_ord)
                    c_w_s = cand_w.float().gather(1, c_ord)
                    if torch.equal(r_idx_s, c_idx_s) and (r_w_s - c_w_s).abs().max().item() <= 1e-5:
                        _MOE_GATE_MODE = 1
            except Exception:
                _MOE_GATE_MODE = 0

    return _MOE_INFER_MODE, _MOE_GATE_MODE


def ensure_npu_ops_probed(device: Optional[torch.device] = None) -> dict:
    """Warm up and verify CANN fused RMSNorm/MoE/Gate modes before NPUGraph capture."""
    dev = device or default_device()
    if dev.type != "npu" or torch_npu is None:
        return {"add_rms_norm": 0, "moe_infer": 0, "moe_gate": 0}
    add_norm = _probe_add_rms_norm(dev)
    moe_mode, gate_mode = _probe_npu_moe(dev)
    return {"add_rms_norm": add_norm, "moe_infer": moe_mode, "moe_gate": gate_mode}


def npu_moe_infer(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weight: torch.Tensor,
    gate_up_t: torch.Tensor,
    down_t: torch.Tensor,
) -> torch.Tensor:
    """Fused CANN 9.0.0 routed MoE inference (100% NPUGraph-safe, zero host syncs)."""
    ids = topk_ids.reshape(-1, topk_ids.shape[-1])
    weights = topk_weight.reshape_as(ids)
    tokens, top_k = ids.shape
    if tokens == 0:
        return torch.empty_like(x)
    hidden_size = x.shape[-1]
    num_experts = gate_up_t.shape[0]

    mode = _MOE_INFER_MODE
    if mode is None:
        mode, _ = _probe_npu_moe(x.device)

    if mode in (1, 2, 3):
        x_2d = x if x.is_contiguous() else x.contiguous()
        ids_i32 = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
        expanded_x, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            x_2d,
            ids_i32,
            active_num=tokens * top_k,
            expert_capacity=-1,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=[0, num_experts],
            row_idx_type=0,
        )
        gu = torch_npu.npu_grouped_matmul(
            [expanded_x],
            [gate_up_t],
            group_list=expert_tokens,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        act = torch_npu.npu_swiglu(gu, dim=-1)
        out_permuted = torch_npu.npu_grouped_matmul(
            [act],
            [down_t],
            group_list=expert_tokens,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        if mode == 2:
            return torch_npu.npu_moe_token_unpermute(
                out_permuted, expanded_row_idx, probs=weights.to(x.dtype)
            )
        if mode == 3:
            return torch_npu.npu_moe_token_unpermute(
                out_permuted, expanded_row_idx.to(torch.int64), probs=weights.to(x.dtype)
            )
        return (
            out_permuted.index_select(0, expanded_row_idx.to(torch.int64))
            .view(tokens, top_k, hidden_size)
            .to(weights.dtype)
            .mul_(weights.unsqueeze(-1))
            .sum(dim=1)
            .to(x.dtype)
        )

    flat_ids = ids.reshape(-1)
    order = torch.argsort(flat_ids.float())
    counts = torch.bincount(flat_ids.to(torch.int64), minlength=num_experts)
    group_list = counts.cumsum(0).to(torch.int64)
    token_idx = order // top_k
    sorted_x = x.index_select(0, token_idx)
    gu = torch_npu.npu_grouped_matmul(
        [sorted_x], [gate_up_t], group_list=group_list, split_item=3, group_type=0
    )[0]
    g, u = gu.chunk(2, dim=-1)
    act = (F.silu(g.float()) * u.float()).to(x.dtype)
    out_sorted = torch_npu.npu_grouped_matmul(
        [act], [down_t], group_list=group_list, split_item=3, group_type=0
    )[0]
    out_flat = torch.empty_like(out_sorted)
    out_flat.index_copy_(0, order, out_sorted)
    return (
        out_flat.view(tokens, top_k, hidden_size)
        .to(weights.dtype)
        .mul_(weights.unsqueeze(-1))
        .sum(dim=1)
        .to(x.dtype)
    )


def _npu_gate_forward(self, hidden_states: torch.Tensor):
    x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = F.linear(x_2d.to(torch.float32), self._npu_gate_weight_fp32)
    gate_mode = _MOE_GATE_MODE
    if gate_mode is None:
        _, gate_mode = _probe_npu_moe(logits.device)
    if gate_mode == 1 and self.top_k > 1:
        topk_weight, topk_idx, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            self.top_k,
            bias=self._npu_expert_bias_fp32,
            k_group=self.topk_group,
            group_count=self.n_group,
            group_select_mode=1,
            renorm=0,
            norm_type=1,
            out_flag=False,
            routed_scaling_factor=float(self.routed_scaling_factor),
            eps=1e-20,
        )
        return topk_idx, topk_weight, logits

    scores = torch.sigmoid(logits)
    scores_for_routing = scores + self._npu_expert_bias_fp32
    _, topk_idx = self.group_limited_topk(scores_for_routing)
    scores = torch.gather(scores, dim=1, index=topk_idx)
    topk_weight = (
        scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        if self.top_k > 1
        else scores
    )
    topk_weight = topk_weight * self.routed_scaling_factor
    return topk_idx, topk_weight, logits


def _npu_swiglu_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    gu = F.linear(x, self._npu_gate_up_weight)
    return self.down_proj(torch_npu.npu_swiglu(gu, dim=-1))


def _install_fused_swiglu_mlp(mlp_module) -> bool:
    if getattr(mlp_module, "_npu_swiglu_installed", False):
        return True
    if not (
        hasattr(mlp_module, "gate_proj")
        and hasattr(mlp_module, "up_proj")
        and hasattr(mlp_module, "down_proj")
    ):
        return False
    gw = getattr(mlp_module.gate_proj, "weight", None)
    uw = getattr(mlp_module.up_proj, "weight", None)
    if gw is None or uw is None or gw.device.type != "npu":
        return False
    if getattr(mlp_module.gate_proj, "bias", None) is not None or getattr(mlp_module.up_proj, "bias", None) is not None:
        return False
    gate_up = torch.cat([gw.detach(), uw.detach()], dim=0).contiguous()
    mlp_module.register_buffer("_npu_gate_up_weight", gate_up, persistent=False)
    mlp_module.gate_proj.weight = None
    mlp_module.up_proj.weight = None
    mlp_module._npu_swiglu_original = mlp_module.forward
    mlp_module.forward = types.MethodType(_npu_swiglu_mlp_forward, mlp_module)
    mlp_module._npu_swiglu_installed = True
    return True


def npu_install_moe(model) -> int:
    """Pack LLaDA2.x MoE experts, shared experts, dense MLPs, and fp32 gates in-place for CANN 9.0.0."""
    count = 0
    for module in model.modules():
        # Dense MLP (e.g. Layer 0) - skip expert MLPs inside MoE ModuleList (handled below)
        if (
            hasattr(module, "gate_proj")
            and hasattr(module, "up_proj")
            and hasattr(module, "down_proj")
            and not hasattr(module, "_is_routed_expert_mlp")
        ):
            pass

        if not (hasattr(module, "experts") and hasattr(module, "moe_infer")):
            continue
        if getattr(module, "_npu_moe_installed", False):
            count += 1
            continue
        experts = module.experts
        if not isinstance(experts, torch.nn.ModuleList) or len(experts) == 0:
            continue
        for e in experts:
            e._is_routed_expert_mlp = True
        gate_w = getattr(module, "_llada_moe_gate_weight", getattr(module, "_paper_losa_moe_gate_weight", None))
        up_w = getattr(module, "_llada_moe_up_weight", getattr(module, "_paper_losa_moe_up_weight", None))
        down_w = getattr(module, "_llada_moe_down_weight", getattr(module, "_paper_losa_moe_down_weight", None))
        if gate_w is None:
            weights_g = [e.gate_proj.weight for e in experts]
            if any(w is None for w in weights_g):
                continue
            gate_w = torch.stack([w.detach() for w in weights_g], dim=0)
            up_w = torch.stack([e.up_proj.weight.detach() for e in experts], dim=0)
            down_w = torch.stack([e.down_proj.weight.detach() for e in experts], dim=0)
            for e in experts:
                e.gate_proj.weight = None
                e.up_proj.weight = None
                e.down_proj.weight = None
        device = gate_w.device
        module.register_buffer(
            "_npu_moe_gate_up_t",
            torch.cat([gate_w, up_w], dim=1).transpose(1, 2).contiguous(),
            persistent=False,
        )
        del gate_w, up_w
        module.register_buffer(
            "_npu_moe_down_t",
            down_w.transpose(1, 2).contiguous(),
            persistent=False,
        )
        del down_w
        for attr in (
            "_llada_moe_gate_weight", "_llada_moe_up_weight", "_llada_moe_down_weight",
            "_paper_losa_moe_gate_weight", "_paper_losa_moe_up_weight", "_paper_losa_moe_down_weight",
        ):
            if hasattr(module, attr):
                delattr(module, attr)

        # Install pre-converted FP32 gate weights + fused CANN npu_moe_gating_top_k
        gate_mod = getattr(module, "gate", None)
        if gate_mod is not None and hasattr(gate_mod, "weight") and hasattr(gate_mod, "expert_bias"):
            if not getattr(gate_mod, "_npu_gate_installed", False):
                gate_mod.register_buffer(
                    "_npu_gate_weight_fp32",
                    gate_mod.weight.detach().to(torch.float32).contiguous(),
                    persistent=False,
                )
                gate_mod.register_buffer(
                    "_npu_expert_bias_fp32",
                    gate_mod.expert_bias.detach().to(torch.float32).contiguous(),
                    persistent=False,
                )
                gate_mod._npu_gate_original = gate_mod.forward
                gate_mod.forward = types.MethodType(_npu_gate_forward, gate_mod)
                gate_mod._npu_gate_installed = True

        # Fuse shared_experts gate_proj + up_proj + npu_swiglu
        shared_mod = getattr(module, "shared_experts", None)
        if shared_mod is not None:
            _install_fused_swiglu_mlp(shared_mod)

        def _npu_moe_method(self, x, topk_ids, topk_weight):
            return npu_moe_infer(
                x, topk_ids, topk_weight, self._npu_moe_gate_up_t, self._npu_moe_down_t
            )

        def _npu_sparse_moe_block_forward(self, hidden_states):
            if self.training:
                return self._npu_block_forward_original(hidden_states)
            identity = hidden_states
            bsz, seq_len, h = hidden_states.shape
            topk_idx, topk_weight, router_logits = self.gate(hidden_states)
            y = npu_moe_infer(
                hidden_states.reshape(-1, h),
                topk_idx,
                topk_weight,
                self._npu_moe_gate_up_t,
                self._npu_moe_down_t,
            ).view(bsz, seq_len, h)
            if self.config.num_shared_experts is not None:
                y = y + self.shared_experts(identity)
            return y, (
                router_logits.view(bsz, seq_len, -1),
                topk_idx.view(bsz, seq_len, -1),
            )

        module._npu_moe_original = module.moe_infer
        module.moe_infer = types.MethodType(_npu_moe_method, module)
        if not hasattr(module, "_npu_block_forward_original"):
            module._npu_block_forward_original = module.forward
            module.forward = types.MethodType(_npu_sparse_moe_block_forward, module)
        module._npu_moe_installed = True
        module._llada_moe_expert_patched = True
        if device.type == "npu":
            ensure_npu_ops_probed(device)
        count += 1

    # Also fuse dense MLP layers (e.g., Layer 0 on LLaDA2.1-mini)
    base_layers = getattr(getattr(model, "model", None), "layers", ())
    for layer in base_layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and not hasattr(mlp, "experts"):
            _install_fused_swiglu_mlp(mlp)

    empty_cache()
    return count
