"""Opt-in exact-shape FFN graph replay with dynamic GPU/NPU routing.

Routing runs inside the graph on every call. Outputs are copied before returning
so the next replay cannot overwrite a tensor retained by another caller.
"""
import time
import types
import torch


def copy_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(copy_tree(x) for x in value)
    if isinstance(value, list):
        return [copy_tree(x) for x in value]
    if value is None:
        return None
    raise TypeError(f"unsupported graph output: {type(value)}")


def _device_backend(device: torch.device):
    if device.type == "npu":
        return torch.npu, torch.npu.NPUGraph
    return torch.cuda, torch.cuda.CUDAGraph


def _is_capturing(device: torch.device) -> bool:
    if device.type == "npu":
        return hasattr(torch.npu, "is_current_stream_capturing") and bool(
            torch.npu.is_current_stream_capturing()
        )
    if device.type == "cuda":
        return bool(torch.cuda.is_current_stream_capturing())
    return False


class ExactShapeGraph:
    def __init__(self, function, example, pool=None):
        self.function = function
        self.input = torch.empty_like(example, memory_format=torch.contiguous_format)
        self.input.copy_(example)
        dev_mod, GraphCls = _device_backend(example.device)
        self.graph = GraphCls()
        stream = dev_mod.Stream(device=example.device)
        stream.wait_stream(dev_mod.current_stream(example.device))
        start = time.perf_counter()
        with dev_mod.stream(stream):
            for _ in range(2):
                function(self.input)
        dev_mod.current_stream(example.device).wait_stream(stream)
        dev_mod.synchronize(example.device)
        with dev_mod.graph(self.graph, pool=pool, stream=stream):
            self.output = function(self.input)
        dev_mod.current_stream(example.device).wait_stream(stream)
        dev_mod.synchronize(example.device)
        self.capture_seconds = time.perf_counter() - start
        self.calls = 0

    def __call__(self, value):
        if value.shape != self.input.shape or value.dtype != self.input.dtype or value.device != self.input.device:
            raise ValueError("exact graph shape/dtype/device changed")
        self.input.copy_(value)
        self.graph.replay()
        self.calls += 1
        return copy_tree(self.output)


def _forward(self, hidden_states, *args, **kwargs):
    original = self._exact_graph_original
    eligible = (
        self._exact_graph_enabled
        and not self.training
        and not args
        and not kwargs
        and hidden_states.device.type in ("cuda", "npu")
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] in self._exact_graph_rows
        and not torch.is_grad_enabled()
    )
    if not eligible or _is_capturing(hidden_states.device):
        return original(hidden_states, *args, **kwargs)
    key = (hidden_states.device, hidden_states.dtype, tuple(hidden_states.shape))
    graphs = self._exact_graph_cache
    if key not in graphs:
        graphs[key] = ExactShapeGraph(original, hidden_states, pool=getattr(self, "_exact_graph_pool", None))
    return graphs[key](hidden_states)


def install(model, rows=(32,)):
    """Call only after installing the graph-safe MoE backend."""
    pool = None
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device.type == "npu":
        pool = torch.npu.graph_pool_handle()
    elif first_param is not None and first_param.device.type == "cuda":
        pool = torch.cuda.graph_pool_handle()
    patched = 0
    for layer in model.model.layers:
        module = layer.mlp
        if (
            hasattr(module, "moe_infer")
            and not hasattr(module, "_versioned_moe_original")
            and not getattr(module, "_npu_moe_installed", False)
        ):
            raise ValueError("routed MoE requires small_moe / npu_moe before graph capture")
        if not hasattr(module, "_exact_graph_original"):
            module._exact_graph_original = module.forward
            module._exact_graph_cache = {}
            module.forward = types.MethodType(_forward, module)
        module._exact_graph_pool = pool
        module._exact_graph_rows = tuple(rows)
        module._exact_graph_enabled = True
        patched += 1
    return patched


def enable(model, enabled):
    for layer in model.model.layers:
        if hasattr(layer.mlp, "_exact_graph_enabled"):
            layer.mlp._exact_graph_enabled = enabled


def stats(model):
    graphs = [graph for layer in model.model.layers
              for graph in getattr(layer.mlp, "_exact_graph_cache", {}).values()]
    return dict(graphs=len(graphs), calls=sum(g.calls for g in graphs),
                capture_seconds=sum(g.capture_seconds for g in graphs))
