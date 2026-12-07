"""Small-token MoE adapter dispatching to CANN npu_grouped_matmul on Ascend NPU."""
from src.npu_compat import npu_install_moe, is_npu_available


def install_small_moe(model):
    if is_npu_available():
        return npu_install_moe(model)
    return 0


def restore_small_moe(model):
    for module in model.modules():
        if hasattr(module, "_npu_moe_original"):
            module.moe_infer = module._npu_moe_original
