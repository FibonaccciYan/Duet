"""Routed-MoE expert inference patch for LLaDA2.x (CANN npu_grouped_matmul on Ascend NPU)."""
from __future__ import annotations
from dataclasses import dataclass
from src.npu_compat import is_npu_available, npu_install_moe


@dataclass(frozen=True)
class MoEPatchReport:
    requested: bool
    patched_blocks: int
    backend: str


def install_paper_losa_moe_patch(model, *, enabled: bool = True) -> MoEPatchReport:
    if not enabled:
        return MoEPatchReport(requested=False, patched_blocks=0, backend="native")
    if is_npu_available():
        n = npu_install_moe(model)
        return MoEPatchReport(requested=True, patched_blocks=n, backend="cann_grouped_matmul")
    return MoEPatchReport(requested=True, patched_blocks=0, backend="native")
