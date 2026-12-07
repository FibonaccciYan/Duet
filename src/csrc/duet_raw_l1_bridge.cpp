#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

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
);

std::tuple<at::Tensor, at::Tensor, at::Tensor> raw_l1_bf16_npu(
    const at::Tensor& q,       // [4, 128, 128] bf16 contiguous
    const at::Tensor& k,       // [4, L, 128] bf16 contiguous
    int64_t local_budget = 1   // 1 or 2
) {
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous(), "q and k must be contiguous");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16, "bf16 required");
    TORCH_CHECK(q.size(0) == 4 && q.size(1) == 128 && q.size(2) == 128, "q must be [4, 128, 128]");
    TORCH_CHECK(k.size(0) == 4 && k.size(2) == 128, "k must be [4, L, 128]");
    TORCH_CHECK(local_budget == 1 || local_budget == 2, "local_budget must be 1 or 2");

    int32_t L = static_cast<int32_t>(k.size(1));
    int32_t lb = static_cast<int32_t>(local_budget);
    int32_t groups_of_8 = (L + 12 * 8 - 1) / (12 * 8);
    if (groups_of_8 < 1) groups_of_8 = 1;
    int32_t chunk_len = groups_of_8 * 8;
    int32_t L_pad = chunk_len * 12;

    auto opts_f32 = q.options().dtype(at::kFloat);
    auto opts_i32 = q.options().dtype(at::kInt);
    at::Tensor best_dist = (lb == 1) ? at::empty({48, 128}, opts_f32) : at::empty({48, lb, 128}, opts_f32);
    at::Tensor best_idx = (lb == 1) ? at::empty({48, 128}, opts_i32) : at::empty({48, lb, 128}, opts_i32);
    at::Tensor tok_scores = at::empty({4, L_pad}, opts_f32);

    auto npu_stream = c10_npu::getCurrentNPUStream(q.device().index());
    at_npu::native::OpCommand::RunOpApiV2("duet_raw_l1_bf16", [=]() -> int {
        aclrtStream stream = npu_stream.stream(false);
        launch_duet_raw_l1_bf16(
            stream,
            q.data_ptr(),
            k.data_ptr(),
            best_dist.data_ptr(),
            best_idx.data_ptr(),
            tok_scores.data_ptr(),
            L,
            chunk_len,
            L_pad,
            lb
        );
        return 0;
    });

    return std::make_tuple(best_dist, best_idx, tok_scores);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "raw_l1_bf16_npu",
        &raw_l1_bf16_npu,
        "Duet AscendC Raw L1 BF16 Kernel (local_budget=1 or 2)",
        py::arg("q"),
        py::arg("k"),
        py::arg("local_budget") = 1
    );
}
