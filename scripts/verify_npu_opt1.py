"""Phase 1 NPU verification and micro-benchmark suite for Duet on Ascend 910B2.

DO NOT RUN WITHOUT NPU 0 LOCK FROM COORDINATOR.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model.llada2_1.configuration import LLaDA2MoeConfig
from src.model.llada2_1.modeling import LLaDA2MoeGate, LLaDA2MoeRMSNorm
from src.npu_compat import (
    default_device,
    ensure_npu_ops_probed,
    npu_add_rms_norm,
    npu_attention_output_lse,
    npu_block_causal_prefill,
    npu_moe_infer,
    npu_raw_l1_prefix_indices,
    npu_rms_norm,
    synchronize,
)
from src.reference.losa.generation import load_model_and_tokenizer
from src.reference.sparse.sparse_ops import _raw_l1_prefix_indices
from src.runtime import patch_method


def _time_npu(fn, warmups=5, iters=30):
    for _ in range(warmups):
        fn()
    synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def check_kernels(device: torch.device) -> dict:
    modes = ensure_npu_ops_probed(device)
    print("PROBED_MODES:", json.dumps(modes), flush=True)
    report = {"modes": modes}

    # 1. RMSNorm & AddRMSNorm
    torch.manual_seed(42)
    norm_ref = LLaDA2MoeRMSNorm(2048, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    x = torch.randn((1, 32, 2048), device=device, dtype=torch.bfloat16)
    r = torch.randn((1, 32, 2048), device=device, dtype=torch.bfloat16)
    y_ref = norm_ref.__class__.forward(norm_ref, x)  # already uses npu_rms_norm on npu
    # Compare against pure fp32 math
    y_fp32_ref = (
        norm_ref.weight * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    )
    rms_diff = (y_ref.float() - y_fp32_ref.float()).abs().max().item()
    assert rms_diff <= 1e-2, f"RMSNorm diff too high: {rms_diff}"

    sum_ref = r + x
    norm_sum_ref = npu_rms_norm(sum_ref, norm_ref.weight, 1e-6)
    y_add, sum_out = npu_add_rms_norm(r, x, norm_ref.weight, 1e-6)
    add_rms_diff = (y_add.float() - norm_sum_ref.float()).abs().max().item()
    sum_diff = (sum_out.float() - sum_ref.float()).abs().max().item()
    assert add_rms_diff <= 1e-2 and sum_diff <= 1e-3, f"AddRMSNorm diff: {add_rms_diff}, {sum_diff}"
    report["rms_norm_max_diff"] = rms_diff
    report["add_rms_norm_max_diff"] = add_rms_diff

    # 2. MoE 256e top-8 I=512 H=2048
    torch.manual_seed(7)
    E, H, I, K = 256, 2048, 512, 8
    gate_w = (torch.randn((E, I, H), device=device, dtype=torch.bfloat16) * 0.02)
    up_w = (torch.randn((E, I, H), device=device, dtype=torch.bfloat16) * 0.02)
    down_w = (torch.randn((E, H, I), device=device, dtype=torch.bfloat16) * 0.02)
    gate_up_t = torch.cat([gate_w, up_w], dim=1).transpose(1, 2).contiguous()
    down_t = down_w.transpose(1, 2).contiguous()

    def _ref_moe(x_in, ids_in, w_in):
        out = torch.zeros_like(x_in, dtype=torch.float32)
        for tok in range(x_in.shape[0]):
            xt = x_in[tok : tok + 1]
            for slot in range(K):
                eid = int(ids_in[tok, slot].item())
                wt = w_in[tok, slot]
                g = F.linear(xt, gate_w[eid])
                u = F.linear(xt, up_w[eid])
                act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
                d = F.linear(act, down_w[eid])
                out[tok] += d[0].float() * wt
        return out.to(torch.bfloat16)

    for T in (10, 32):
        x_t = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.2
        scores = torch.rand((T, E), device=device, dtype=torch.float32)
        vals, topk_ids = torch.topk(scores, k=K, dim=-1)
        topk_w = (vals / vals.sum(dim=-1, keepdim=True)) * 2.5
        ref_y = _ref_moe(x_t, topk_ids, topk_w)
        act_y = npu_moe_infer(x_t, topk_ids, topk_w, gate_up_t, down_t)
        diff = (act_y.float() - ref_y.float()).abs().max().item()
        ms_x20 = _time_npu(lambda: npu_moe_infer(x_t, topk_ids, topk_w, gate_up_t, down_t), warmups=5, iters=40) * 20.0
        print(f"MOE T={T}: max_diff={diff:.6f}, x20_ms={ms_x20:.3f}", flush=True)
        assert diff <= 1e-2, f"MoE T={T} max_diff {diff} > 1e-2"
        report[f"moe_T{T}_max_diff"] = diff
        report[f"moe_T{T}_x20_ms"] = ms_x20

    del gate_w, up_w, down_w, gate_up_t, down_t

    # 3. raw_l1 prefix selection exactness & latency
    for L in (288, 8192, 32512):
        q = torch.randn((1, 16, 32, 128), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, 4, L, 128), device=device, dtype=torch.bfloat16)
        for strict in (False, True):
            s_ref, s_opt = {}, {}
            idx_ref = _raw_l1_prefix_indices(q, k, 256, strict_budget=strict, selection_stats=s_ref)
            idx_opt = npu_raw_l1_prefix_indices(q, k, 256, strict_budget=strict, selection_stats=s_opt)
            assert torch.equal(idx_ref, idx_opt), f"raw_l1 mismatch at L={L}, strict={strict}"
            assert s_ref["union_size"] == s_opt["union_size"]
        ms_l1 = _time_npu(lambda: npu_raw_l1_prefix_indices(q, k, 256), warmups=3, iters=10)
        print(f"RAW_L1 L={L}: 1-layer={ms_l1:.3f} ms, x20={ms_l1*20:.3f} ms", flush=True)
        report[f"raw_l1_L{L}_x20_ms"] = ms_l1 * 20.0
        del q, k

    # 3b. Batched 20-layer prefix compaction exactness & latency (Block 0 L=8192 & Block 1 L=288+)
    from src.npu_compat import npu_batch_compact_prefix_cache, npu_rotary_embedding

    class _DummyRotary(torch.nn.Module):
        def forward(self, q_in, pos_in):
            r = 64
            t = pos_in.float().unsqueeze(-1) * 0.01
            return torch.cos(t.expand(1, pos_in.shape[1], r)).to(q_in.dtype), torch.sin(
                t.expand(1, pos_in.shape[1], r)
            ).to(q_in.dtype)

    dummy_m = type("DummyM", (), {"model": type("B", (), {"rotary_emb": _DummyRotary().to(device)})()})()
    pos_blk = torch.arange(8192, 8224, device=device).unsqueeze(0)
    cos_b, sin_b = dummy_m.model.rotary_emb(torch.empty(1, device=device, dtype=torch.bfloat16), pos_blk)
    qs_20 = [torch.randn((1, 16, 32, 128), device=device, dtype=torch.bfloat16) for _ in range(20)]
    qs_rot_20 = [npu_rotary_embedding(q_i, cos_b, sin_b) for q_i in qs_20]
    pc_8k = tuple(
        (
            torch.randn((1, 4, 8224, 128), device=device, dtype=torch.bfloat16),
            torch.randn((1, 4, 8224, 128), device=device, dtype=torch.bfloat16),
        )
        for _ in range(20)
    )
    _, idx_b0 = npu_batch_compact_prefix_cache(
        dummy_m, tuple((k[:, :, :8192], v[:, :, :8192]) for k, v in pc_8k),
        8192, qs_rot_20, pos_blk, 256, queries_already_rotated=True
    )
    for l in range(20):
        ref_i = _raw_l1_prefix_indices(qs_rot_20[l], pc_8k[l][0][:, :, :8192], 256)
        assert torch.equal(idx_b0[l], ref_i), f"Batch compact B0 mismatch at layer {l}"
    _, idx_b1 = npu_batch_compact_prefix_cache(
        dummy_m, pc_8k, 8224, qs_rot_20, pos_blk, 256, idx_b0, 8192, queries_already_rotated=True
    )
    tail_a = torch.arange(8192, 8224, device=device)
    for l in range(20):
        cand_l = torch.cat((idx_b0[l], tail_a))
        ref_local = _raw_l1_prefix_indices(qs_rot_20[l], pc_8k[l][0].index_select(2, cand_l), 256)
        assert torch.equal(idx_b1[l], cand_l.index_select(0, ref_local)), f"Batch compact B1 mismatch at layer {l}"
    ms_b0 = _time_npu(
        lambda: npu_batch_compact_prefix_cache(
            dummy_m, tuple((k[:, :, :8192], v[:, :, :8192]) for k, v in pc_8k),
            8192, qs_rot_20, pos_blk, 256, queries_already_rotated=True
        ),
        warmups=3, iters=10,
    )
    ms_b1 = _time_npu(
        lambda: npu_batch_compact_prefix_cache(
            dummy_m, pc_8k, 8224, qs_rot_20, pos_blk, 256, idx_b0, 8192, queries_already_rotated=True
        ),
        warmups=3, iters=15,
    )
    print(f"BATCH_COMPACT_20L: B0(L=8192)={ms_b0:.2f} ms, B1(L=288+)={ms_b1:.2f} ms", flush=True)
    report["batch_compact_b0_8k_ms"] = ms_b0
    report["batch_compact_b1_ms"] = ms_b1
    del qs_20, qs_rot_20, pc_8k, idx_b0, idx_b1

    # 4. Block-causal prefill with past_len > 0
    q_pf = torch.randn((1, 16, 64, 128), device=device, dtype=torch.bfloat16)
    k_pf = torch.randn((1, 4, 192, 128), device=device, dtype=torch.bfloat16)
    v_pf = torch.randn_like(k_pf)
    q_blk = torch.arange(128, 192, device=device) // 32
    k_blk = torch.arange(0, 192, device=device) // 32
    mask_pf = (k_blk[None, :] <= q_blk[:, None])[None, None]
    exp_pf, _ = npu_attention_output_lse(q_pf, k_pf, v_pf, mask_pf)
    act_pf = npu_block_causal_prefill(q_pf, k_pf, v_pf, block_size=32)
    pf_diff = (act_pf.float() - exp_pf.float()).abs().max().item()
    print(f"BLOCK_CAUSAL_PREFILL past=128 S_q=64: max_diff={pf_diff:.6f}", flush=True)
    assert pf_diff <= 1e-2, f"block_causal_prefill diff {pf_diff} > 1e-2"
    report["block_causal_prefill_max_diff"] = pf_diff
    return report


def check_e2e_graph_vs_eager(model_path: str, data_dir: str) -> dict:
    samples = [
        json.loads(line)
        for line in (Path(data_dir) / "llada21" / "8192.jsonl").read_text().splitlines()[:1]
    ]
    ids = torch.tensor([samples[0]["input_ids"][:1024]], dtype=torch.long, device=default_device())
    gen_opts = dict(
        gen_length=64,
        block_length=32,
        steps=32,
        temperature=0.0,
        threshold=0.7,
        editing_threshold=0.5,
        num_to_transfer=1,
        eos_early_stop=False,
    )

    model, _ = load_model_and_tokenizer("llada", model_path=model_path)
    out = {}
    for method in ("dense_optimized", "sparse_optimized"):
        patch_kw = dict(moe_expert_patch=True)
        if method == "sparse_optimized":
            patch_kw.update(query_sparse=True, prefix_sparse=True, prefix_token_budget=256)
        patch_method(model, method, model_name="llada", **patch_kw)

        # 1. Unpadded baseline eager (DUET_NPU_GRAPH=0) for E2E timing reference
        os.environ["DUET_NPU_GRAPH"] = "0"
        torch.manual_seed(42)
        synchronize()
        t0 = time.perf_counter()
        tok_unpadded = model.generate(inputs=ids, **gen_opts).cpu().tolist()[0]
        synchronize()
        eager_s = time.perf_counter() - t0

        # 2. NPUGraph warmup + capture + replay (DUET_NPU_GRAPH=1)
        os.environ["DUET_NPU_GRAPH"] = "1"
        torch.manual_seed(42)
        _ = model.generate(inputs=ids, **gen_opts)  # warmup + capture
        synchronize()

        torch.manual_seed(42)
        t0 = time.perf_counter()
        tok_graph = model.generate(inputs=ids, **gen_opts).cpu().tolist()[0]
        synchronize()
        graph_s = time.perf_counter() - t0

        # 3. Static-buffer eager (DUET_NPU_GRAPH=eager) -> must match NPUGraph 100% bit-for-bit!
        os.environ["DUET_NPU_GRAPH"] = "eager"
        torch.manual_seed(42)
        tok_static_eager = model.generate(inputs=ids, **gen_opts).cpu().tolist()[0]
        synchronize()
        os.environ["DUET_NPU_GRAPH"] = "1"

        exact_match = tok_static_eager == tok_graph
        match_ratio = sum(a == b for a, b in zip(tok_static_eager, tok_graph)) / len(tok_graph)
        unpadded_agree = sum(a == b for a, b in zip(tok_unpadded, tok_graph)) / len(tok_graph)
        stats = model._npu_graph_runner.stats() if getattr(model, "_npu_graph_runner", None) else {}
        print(
            f"E2E {method}: eager={eager_s:.3f}s, graph={graph_s:.3f}s "
            f"({eager_s/max(graph_s,1e-6):.2f}x), graph_vs_static_eager_exact={exact_match} "
            f"({match_ratio:.4f}), unpadded_agree={unpadded_agree:.4f}, graph_stats={stats}",
            flush=True,
        )
        assert exact_match, f"{method} NPUGraph vs static-eager mismatch: {match_ratio}"
        out[method] = {
            "eager_s": eager_s,
            "graph_s": graph_s,
            "speedup": eager_s / max(graph_s, 1e-6),
            "exact_match_static_eager": exact_match,
            "unpadded_token_agreement": unpadded_agree,
            "graph_stats": stats,
        }
    return out


def main():
    dev = default_device()
    assert dev.type == "npu", f"Expected NPU device, got {dev}"
    k_rep = check_kernels(dev)
    e2e_rep = check_e2e_graph_vs_eager(
        "/data/models/LLaDA2.1-mini",
        "/data/Duet/data/narrativeqa_speed80",
    )
    summary = {"kernels": k_rep, "e2e_graph_vs_eager": e2e_rep}
    Path("/tmp/duet_opt_verify_report.json").write_text(json.dumps(summary, indent=2))
    print("VERIFY_ALL_PASSED")


if __name__ == "__main__":
    main()
