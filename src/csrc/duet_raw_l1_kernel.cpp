#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t NUM_KH = 4;
constexpr int32_t SUB_PER_KH = 12;
constexpr int32_t TOTAL_CORES = NUM_KH * SUB_PER_KH; // 48 AIV cores on Ascend 910B2
constexpr int32_t ROWS_PER_KH = 128;
constexpr int32_t HEAD_DIM = 128;
constexpr int32_t TILE_K = 8;

extern "C" __global__ __aicore__ void duet_raw_l1_bf16_kernel(
    GM_ADDR q_gm,          // [4, 128, 128] bfloat16_t
    GM_ADDR k_gm,          // [4, L, 128] bfloat16_t
    GM_ADDR best_dist_gm,  // [48, local_budget, 128] float
    GM_ADDR best_idx_gm,   // [48, local_budget, 128] int32_t
    GM_ADDR tok_score_gm,  // [4, L_pad] float
    int32_t L,
    int32_t chunk_len,     // multiple of 8
    int32_t L_pad,         // >= 12 * chunk_len
    int32_t local_budget   // 1 (budget <= 512) or 2 (512 < budget <= 1024)
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t core_id = GetBlockIdx();
    if (core_id >= TOTAL_CORES) {
        return;
    }
    int32_t kh = core_id / SUB_PER_KH;
    int32_t sub = core_id % SUB_PER_KH;
    int32_t k_start = sub * chunk_len;

    GlobalTensor<bfloat16_t> qGm;
    GlobalTensor<bfloat16_t> kGm;
    GlobalTensor<float> bestDistGm;
    GlobalTensor<int32_t> bestIdxGm;
    GlobalTensor<float> tokScoreGm;

    qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_gm + (int64_t)kh * ROWS_PER_KH * HEAD_DIM, ROWS_PER_KH * HEAD_DIM);
    kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_gm + (int64_t)kh * L * HEAD_DIM, (int64_t)L * HEAD_DIM);
    bestDistGm.SetGlobalBuffer(
        (__gm__ float*)best_dist_gm + (int64_t)core_id * local_budget * ROWS_PER_KH,
        local_budget * ROWS_PER_KH
    );
    bestIdxGm.SetGlobalBuffer(
        (__gm__ int32_t*)best_idx_gm + (int64_t)core_id * local_budget * ROWS_PER_KH,
        local_budget * ROWS_PER_KH
    );
    tokScoreGm.SetGlobalBuffer((__gm__ float*)tok_score_gm + (int64_t)kh * L_pad, L_pad);

    TPipe pipe;
    TBuf<TPosition::VECCALC> qFp32Buf, workBuf, kBf16Buf, kFp32Buf, stateBuf;
    pipe.InitBuffer(qFp32Buf, ROWS_PER_KH * HEAD_DIM * sizeof(float)); // 64 KB
    pipe.InitBuffer(workBuf, ROWS_PER_KH * HEAD_DIM * sizeof(float));  // 64 KB
    pipe.InitBuffer(kBf16Buf, TILE_K * HEAD_DIM * sizeof(bfloat16_t)); // 2 KB
    pipe.InitBuffer(kFp32Buf, TILE_K * HEAD_DIM * sizeof(float));      // 4 KB
    pipe.InitBuffer(stateBuf, 16 * 1024);                              // 16 KB

    LocalTensor<float> qFp32 = qFp32Buf.Get<float>();
    LocalTensor<bfloat16_t> qBf16Tmp = workBuf.Get<bfloat16_t>();
    LocalTensor<float> diff = workBuf.Get<float>();
    LocalTensor<bfloat16_t> kBf16 = kBf16Buf.Get<bfloat16_t>();
    LocalTensor<float> kFp32 = kFp32Buf.Get<float>();

    LocalTensor<float> stateBase = stateBuf.Get<float>();
    LocalTensor<float> dist128 = stateBase[0];          // [128]
    LocalTensor<float> bestDist = stateBase[128];       // [128]
    LocalTensor<float> bestIdxFp = stateBase[256];      // [128]
    LocalTensor<float> curIdxFp = stateBase[384];       // [128]
    LocalTensor<float> bestDist2 = stateBase[512];      // [128]
    LocalTensor<float> bestIdx2Fp = stateBase[640];     // [128]
    LocalTensor<float> candDist2 = stateBase[768];      // [128]
    LocalTensor<float> candIdx2Fp = stateBase[896];     // [128]
    LocalTensor<float> tokOut8 = stateBase[1024];       // [8]
    LocalTensor<float> minWork = stateBase[1088];       // [64]
    LocalTensor<uint8_t> cmpMask = stateBuf.Get<uint8_t>()[4608];  // 256B-aligned
    LocalTensor<uint8_t> cmpMask2 = stateBuf.Get<uint8_t>()[4864]; // 256B-aligned
    LocalTensor<int32_t> bestIdxI32 = stateBuf.Get<int32_t>()[1280];  // 5120B offset
    LocalTensor<int32_t> bestIdx2I32 = stateBuf.Get<int32_t>()[1408]; // 5632B offset

    PipeBarrier<PIPE_ALL>();
    DataCopy(qBf16Tmp, qGm, ROWS_PER_KH * HEAD_DIM);
    PipeBarrier<PIPE_ALL>();
    Cast(qFp32, qBf16Tmp, RoundMode::CAST_NONE, ROWS_PER_KH * HEAD_DIM);
    Duplicate(bestDist, 3.402823e38f, ROWS_PER_KH);
    Duplicate(bestIdxFp, 0.0f, ROWS_PER_KH);
    if (local_budget > 1) {
        Duplicate(bestDist2, 3.402823e38f, ROWS_PER_KH);
        Duplicate(bestIdx2Fp, 0.0f, ROWS_PER_KH);
    }
    PipeBarrier<PIPE_ALL>();

    BinaryRepeatParams subParams;
    subParams.dstBlkStride = 1;
    subParams.src0BlkStride = 1;
    subParams.src1BlkStride = 1;
    subParams.dstRepStride = 16;
    subParams.src0RepStride = 16;
    subParams.src1RepStride = 0;

    BinaryRepeatParams foldParams;
    foldParams.dstBlkStride = 1;
    foldParams.src0BlkStride = 1;
    foldParams.src1BlkStride = 1;
    foldParams.dstRepStride = 8;
    foldParams.src0RepStride = 16;
    foldParams.src1RepStride = 16;

    for (int32_t offset = 0; offset < chunk_len; offset += TILE_K) {
        int32_t t_base = k_start + offset;
        int32_t valid = L - t_base;
        if (valid <= 0) {
            Duplicate(tokOut8, 3.402823e38f, TILE_K);
            PipeBarrier<PIPE_ALL>();
            DataCopy(tokScoreGm[t_base], tokOut8, TILE_K);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        if (valid > TILE_K) {
            valid = TILE_K;
        }

        PipeBarrier<PIPE_ALL>();
        DataCopy(kBf16, kGm[(int64_t)t_base * HEAD_DIM], valid * HEAD_DIM);
        PipeBarrier<PIPE_ALL>();
        Cast(kFp32, kBf16, RoundMode::CAST_NONE, valid * HEAD_DIM);
        Duplicate(tokOut8, 3.402823e38f, TILE_K);
        PipeBarrier<PIPE_ALL>();

        for (int32_t j = 0; j < valid; ++j) {
            int32_t t_idx = t_base + j;
            LocalTensor<float> kj = kFp32[j * HEAD_DIM];

            Sub(diff, qFp32, kj, 64, ROWS_PER_KH, subParams);
            Sub(diff[64], qFp32[64], kj[64], 64, ROWS_PER_KH, subParams);
            PipeBarrier<PIPE_V>();

            Abs(diff, diff, ROWS_PER_KH * HEAD_DIM);
            PipeBarrier<PIPE_V>();

            Add(diff, diff, diff[64], 64, ROWS_PER_KH, foldParams);
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(dist128, diff, 64, ROWS_PER_KH, 1, 1, 8);
            PipeBarrier<PIPE_V>();

            Min(minWork, dist128, dist128[64], 64);
            PipeBarrier<PIPE_V>();
            WholeReduceMin<float>(minWork, minWork, 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            tokOut8.SetValue(j, minWork.GetValue(0));

            Duplicate(curIdxFp, (float)t_idx, ROWS_PER_KH);
            PipeBarrier<PIPE_V>();
            Compare(cmpMask, dist128, bestDist, CMPMODE::LT, ROWS_PER_KH);
            if (local_budget == 1) {
                PipeBarrier<PIPE_V>();
                Select(bestDist, cmpMask, dist128, bestDist, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                Select(bestIdxFp, cmpMask, curIdxFp, bestIdxFp, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                PipeBarrier<PIPE_V>();
            } else {
                Compare(cmpMask2, dist128, bestDist2, CMPMODE::LT, ROWS_PER_KH);
                PipeBarrier<PIPE_V>();
                Select(candDist2, cmpMask2, dist128, bestDist2, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                Select(candIdx2Fp, cmpMask2, curIdxFp, bestIdx2Fp, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                PipeBarrier<PIPE_V>();
                Select(bestDist2, cmpMask, bestDist, candDist2, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                Select(bestIdx2Fp, cmpMask, bestIdxFp, candIdx2Fp, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                Select(bestDist, cmpMask, dist128, bestDist, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                Select(bestIdxFp, cmpMask, curIdxFp, bestIdxFp, SELMODE::VSEL_TENSOR_TENSOR_MODE, ROWS_PER_KH);
                PipeBarrier<PIPE_V>();
            }
        }

        PipeBarrier<PIPE_ALL>();
        DataCopy(tokScoreGm[t_base], tokOut8, TILE_K);
        PipeBarrier<PIPE_ALL>();
    }

    Cast(bestIdxI32, bestIdxFp, RoundMode::CAST_RINT, ROWS_PER_KH);
    if (local_budget > 1) {
        Cast(bestIdx2I32, bestIdx2Fp, RoundMode::CAST_RINT, ROWS_PER_KH);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(bestDistGm[0], bestDist, ROWS_PER_KH);
    DataCopy(bestIdxGm[0], bestIdxI32, ROWS_PER_KH);
    if (local_budget > 1) {
        DataCopy(bestDistGm[ROWS_PER_KH], bestDist2, ROWS_PER_KH);
        DataCopy(bestIdxGm[ROWS_PER_KH], bestIdx2I32, ROWS_PER_KH);
    }
    PipeBarrier<PIPE_ALL>();
}

extern "C" void launch_duet_raw_l1_bf16(
    void* stream,
    void* q_gm,
    void* k_gm,
    void* best_dist_gm,
    void* best_idx_gm,
    void* tok_score_gm,
    int32_t L,
    int32_t chunk_len,
    int32_t L_pad,
    int32_t local_budget
) {
    duet_raw_l1_bf16_kernel<<<48, nullptr, stream>>>(
        (uint8_t*)q_gm,
        (uint8_t*)k_gm,
        (uint8_t*)best_dist_gm,
        (uint8_t*)best_idx_gm,
        (uint8_t*)tok_score_gm,
        L,
        chunk_len,
        L_pad,
        local_budget
    );
}
