import logging
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import List, Optional, Union

import torch
import transformers
from accelerate import Accelerator, InitProcessGroupKwargs
from tqdm import tqdm

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import get_dtype


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src.runtime import patch_method
from src.reference.sparse import resolve_model_family
from src.reference.sparse.llada_patch import patch_moe_experts


eval_logger = logging.getLogger(__name__)


def _optional_number(value, cast):
    if value is None or str(value).lower() == "none":
        return None
    return cast(value)


def _as_bool(value):
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


@register_model("llada")
class LLaDA(LM):
    """Generation-only lm-eval adapter for LLaDA2.1."""

    MODEL_NAME = "llada"

    def __init__(
        self,
        pretrained: str,
        batch_size: Union[int, str] = 1,
        device: str = "cuda",
        dtype: Union[str, torch.dtype] = "bfloat16",
        trust_remote_code: bool = True,
        attn_implementation: str = "sdpa",
        max_prompt_len: int = 32768,
        gen_length: int = 128,
        max_new_tokens: Optional[int] = None,
        block_length: int = 32,
        steps: int = 32,
        diffusion_steps: Optional[int] = None,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        editing_threshold: Optional[float] = None,
        max_post_steps: int = 16,
        minimal_topk: int = 1,
        num_to_transfer: int = 1,
        mask_id: int = 156895,
        eos_id: Optional[int] = None,
        method: Optional[str] = None,
        implementation: str = "reference",
        runtime_mode: Optional[str] = None,
        sparse_dlm: bool = True,
        sparse_dlm_ratio: Optional[float] = None,
        sparse_dlm_top_k: Optional[int] = None,
        sparse_dlm_selection_interval: int = 4,
        query_dense_threshold: int = 4,
        query_min_prefix_length: int = 0,
        sparse_dlm_refresh_step: int = 2,
        sparse_dlm_selection_layer: Optional[int] = None,
        sparse_dlm_deep_only_transfer: Optional[bool] = None,
        sparse_dlm_block_length: Optional[int] = None,
        query_sparse: bool = True,
        prefix_sparse: Optional[bool] = None,
        prefix_min_prefix_length: Optional[int] = None,
        prefix_token_budget: int = 256,
        prefix_strict_budget: bool = False,
        prefix_chunk_size: Optional[int] = None,
        prefix_share_layer_pairs: bool = False,
        prefix_selector: str = "raw_l1",
        prefix_dense_before_query_selection: bool = False,
        prefix_rescreen_full_kv: bool = False,
        losa: bool = False,
        losa_active_topk: int = 5,
        losa_score_mode: str = "query",
        losa_key_samples: int = 32,
        query_losa_union: bool = False,
        focus_alpha: float = 1.5,
        paper_losa_page_size: int = 16,
        paper_losa_token_budget: int = 256,
        paper_losa_active_topk: int = 5,
        paper_losa_gqa_mode: str = "per_query_head",
        paper_losa_backend: str = "auto",
        paper_losa_kv_stats: bool = False,
        paper_losa_kv_stats_chunk_size: int = 1024,
        paper_losa_kv_stats_output_dir: Optional[str] = None,
        paper_losa_kv_stats_include_heads: bool = False,
        paper_losa_kv_stats_compact: bool = False,
        moe_expert_patch: bool = True,
        show_samples: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            eval_logger.warning("Ignoring unsupported model arguments: %s", sorted(kwargs))

        sparse_enabled = _as_bool(sparse_dlm)
        self.method = str(
            method or runtime_mode or ("sparse" if sparse_enabled else "dense")
        ).lower()
        if self.method not in {"sparse", "dense", "focus", "losa"}:
            raise ValueError(f"Unsupported evaluation method: {self.method!r}")
        if implementation not in {"reference", "optimized"}:
            raise ValueError(f"Unsupported implementation: {implementation}")
        self.implementation = implementation
        patch_name = self.method + "_optimized" if implementation == "optimized" else self.method
        if implementation == "optimized":
            from src.runtime_compat import install_runtime_compat
            install_runtime_compat()

        batch_size = int(batch_size)
        if batch_size != 1:
            raise ValueError(
                f"{self.MODEL_NAME} block-cache evaluation requires batch_size=1"
            )

        if (
            str(device).startswith("cuda")
            and not torch.cuda.is_available()
            and hasattr(torch, "npu")
            and torch.npu.is_available()
        ):
            idx = str(device).split(":", 1)[1] if ":" in str(device) else "0"
            device = f"npu:{idx}"

        accelerator = Accelerator(
            kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(weeks=52))]
        )
        if accelerator.num_processes > 1:
            self.accelerator = accelerator
            self._device = accelerator.device
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            self._device = torch.device(device)

        if self._device.type == "npu":
            from src.model.llada2_1.configuration import LLaDA2MoeConfig
            from src.model.llada2_1.modeling import LLaDA2MoeModelLM

            cfg = LLaDA2MoeConfig.from_pretrained(pretrained)
            self.model = (
                LLaDA2MoeModelLM.from_pretrained(
                    pretrained,
                    config=cfg,
                    torch_dtype=get_dtype(dtype),
                    attn_implementation=attn_implementation,
                    trust_remote_code=False,
                )
                .to(self._device)
                .eval()
            )
        else:
            load_kwargs = {
                "trust_remote_code": trust_remote_code,
                "torch_dtype": get_dtype(dtype),
                "attn_implementation": attn_implementation,
            }
            if self._device.type != "cpu":
                load_kwargs["device_map"] = {"": str(self._device)}

            self.model = transformers.AutoModelForCausalLM.from_pretrained(
                pretrained, **load_kwargs
            ).eval()
            if self._device.type == "cpu":
                self.model.to(self._device)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained, trust_remote_code=trust_remote_code
        )

        resolve_model_family(self.model, self.MODEL_NAME)
        prefix_selector = str(prefix_selector).lower()
        from src.reference.sparse.selector_config import validate_selector
        validate_selector(prefix_selector)
        prefix_sparse_enabled = sparse_enabled and (
            self.MODEL_NAME == "llada"
            if prefix_sparse is None
            else _as_bool(prefix_sparse)
        )
        if self.method == "sparse":
            patch_method(
                self.model,
                method=patch_name,
                model_name=self.MODEL_NAME,
                ratio=None if sparse_dlm_ratio is None else float(sparse_dlm_ratio),
                top_k=None if sparse_dlm_top_k is None else int(sparse_dlm_top_k),
                selection_interval=(
                    None
                    if sparse_dlm_selection_interval is None
                    else int(sparse_dlm_selection_interval)
                ),
                query_dense_threshold=(
                    None if query_dense_threshold is None else int(query_dense_threshold)
                ),
                query_min_prefix_length=int(query_min_prefix_length),
                refresh_step=(
                    None
                    if sparse_dlm_refresh_step is None
                    else int(sparse_dlm_refresh_step)
                ),
                selection_layer=(
                    None
                    if sparse_dlm_selection_layer is None
                    else int(sparse_dlm_selection_layer)
                ),
                deep_only_transfer=_as_bool(sparse_dlm_deep_only_transfer),
                query_sparse=sparse_enabled and _as_bool(query_sparse),
                prefix_sparse=prefix_sparse_enabled,
                prefix_min_prefix_length=_optional_number(
                    prefix_min_prefix_length, int
                ),
                prefix_token_budget=int(prefix_token_budget),
                prefix_strict_budget=_as_bool(prefix_strict_budget),
                prefix_selector=prefix_selector,
                prefix_dense_before_query_selection=_as_bool(prefix_dense_before_query_selection),
                prefix_rescreen_full_kv=_as_bool(prefix_rescreen_full_kv),
                prefix_chunk_size=_optional_number(prefix_chunk_size, int),
                prefix_share_layer_pairs=_as_bool(prefix_share_layer_pairs),
                losa=sparse_enabled and _as_bool(losa),
                losa_active_topk=int(losa_active_topk),
                losa_score_mode=losa_score_mode,
                losa_key_samples=int(losa_key_samples),
                query_losa_union=sparse_enabled and _as_bool(query_losa_union),
                moe_expert_patch=_as_bool(moe_expert_patch),
            )
        elif self.method == "focus":
            patch_method(
                self.model,
                method=patch_name,
                model_name=self.MODEL_NAME,
                alpha=float(focus_alpha),
                **({"moe_expert_patch": _as_bool(moe_expert_patch)}
                   if self.implementation == "optimized" else {}),
            )
        elif self.method == "losa":
            patch_method(
                self.model,
                method=patch_name,
                model_name=self.MODEL_NAME,
                page_size=int(paper_losa_page_size),
                token_budget=int(paper_losa_token_budget),
                active_topk=int(paper_losa_active_topk),
                gqa_mode=paper_losa_gqa_mode,
                backend=paper_losa_backend,
                kv_stats=_as_bool(paper_losa_kv_stats),
                kv_stats_chunk_size=int(paper_losa_kv_stats_chunk_size),
                **({"moe_expert_patch": _as_bool(moe_expert_patch)}
                   if self.implementation == "optimized" else {}),
            )
        else:
            patch_method(self.model, method=patch_name, model_name=self.MODEL_NAME,
                         **({"moe_expert_patch": _as_bool(moe_expert_patch)}
                            if self.implementation == "optimized" else {}))

        if (
            self.MODEL_NAME == "llada"
            and self.implementation == "reference"
            and self.method != "sparse"
            and _as_bool(moe_expert_patch)
        ):
            patch_moe_experts(self.model)
        eval_logger.info("Applied evaluation method=%s implementation=%s patch=%s",
                         self.method, self.implementation, patch_name)

        self.model_type = self.MODEL_NAME
        self.batch_size_per_gpu = batch_size
        self.max_prompt_len = int(max_prompt_len)
        self.gen_length = int(max_new_tokens or gen_length)
        self.block_length = int(sparse_dlm_block_length or block_length)
        self.steps = int(diffusion_steps or steps)
        self.temperature = float(temperature)
        self.top_p = _optional_number(top_p, float)
        self.top_k = _optional_number(top_k, int)
        if threshold is None:
            threshold = 0.7 if self.MODEL_NAME == "llada" else (
                0.85
            )
        if editing_threshold is None:
            editing_threshold = 0.5 if self.MODEL_NAME == "llada" else (
                0.0 if self.method == "sparse" else 0.9
            )
        self.threshold = float(threshold)
        self.editing_threshold = float(editing_threshold)
        self.max_post_steps = int(max_post_steps)
        self.minimal_topk = int(minimal_topk)
        self.num_to_transfer = int(num_to_transfer)
        self.mask_id = int(mask_id)
        if eos_id is None:
            configured_eos = getattr(self.model.config, "eos_token_id", None)
            if configured_eos is None:
                configured_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            if isinstance(configured_eos, (list, tuple)):
                configured_eos = configured_eos[0] if configured_eos else None
            eos_id = configured_eos
        self.eos_id = None if eos_id is None else int(eos_id)
        self.show_samples = _as_bool(show_samples)
        self.kv_stats_enabled = self.method == "losa" and self.implementation == "optimized" and _as_bool(paper_losa_kv_stats)
        self.kv_stats_chunk_size = int(paper_losa_kv_stats_chunk_size)
        if self.kv_stats_chunk_size <= 0:
            raise ValueError("paper_losa_kv_stats_chunk_size must be positive")
        self.kv_stats_output_dir = Path(paper_losa_kv_stats_output_dir) if paper_losa_kv_stats_output_dir else None
        self.kv_stats_include_heads = _as_bool(paper_losa_kv_stats_include_heads)
        self.kv_stats_compact = _as_bool(paper_losa_kv_stats_compact)
        self._kv_stats_request_index = 0
        self._generation_stats = {
            "generated_tokens": 0,
            "generation_time_seconds": 0.0,
            "generation_tokens_per_second": 0.0,
        }

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def tokenizer_name(self) -> str:
        return self.tokenizer.name_or_path.replace("/", "__")

    def get_model_info(self):
        """Expose generation throughput in the aggregated lm-eval result."""
        return {"method": self.method, "implementation": self.implementation,
                **self._generation_stats}

    def apply_chat_template(
        self, chat_history, add_generation_prompt: bool = True
    ) -> str:
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
        )

    def _extra_generation_kwargs(self) -> dict:
        return {
            "editing_threshold": self.editing_threshold,
            "max_post_steps": self.max_post_steps,
            "minimal_topk": self.minimal_topk,
            "num_to_transfer": self.num_to_transfer,
        }

    def _generate_one(self, context: str, gen_kwargs: dict) -> tuple[str, int]:
        gen_length = int(gen_kwargs.get("max_gen_toks", self.gen_length))
        temperature = gen_kwargs.get("temperature", self.temperature)
        if temperature is None:
            temperature = self.temperature
        model_limit = int(getattr(self.tokenizer, "model_max_length", 0))
        max_prompt_len = self.max_prompt_len
        if 0 < model_limit < 1_000_000_000:
            usable_length = (model_limit // self.block_length) * self.block_length
            max_prompt_len = min(max_prompt_len, usable_length - gen_length)
        if max_prompt_len <= 0:
            raise ValueError("gen_length leaves no room for the prompt")
        input_ids = self.tokenizer(
            context, return_tensors="pt", add_special_tokens=False
        ).input_ids[:, -max_prompt_len:]
        input_ids = input_ids.to(self.device)

        generation_kwargs = {
            "inputs": input_ids,
            "eos_early_stop": True,
            "gen_length": gen_length,
            "block_length": self.block_length,
            "steps": self.steps,
            "temperature": float(temperature),
            "top_p": _optional_number(gen_kwargs.get("top_p", self.top_p), float),
            "top_k": _optional_number(gen_kwargs.get("top_k", self.top_k), int),
            "threshold": self.threshold,
            "mask_id": self.mask_id,
            "eos_id": self.eos_id,
        }
        generation_kwargs.update(self._extra_generation_kwargs())
        output_ids = self.model.generate(**generation_kwargs)
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences
        if self.kv_stats_enabled:
            from src.optimized.losa.kv_stats import export_kv_stats
            if self.kv_stats_output_dir is None:
                raise RuntimeError("LoSA KV statistics enabled without output directory")
            request_dir = self.kv_stats_output_dir / f"request_{self._kv_stats_request_index:06d}"
            stats = export_kv_stats(self.model, request_dir, include_heads=self.kv_stats_include_heads, compact=self.kv_stats_compact)
            if stats is None or not stats.get("completed") or stats.get("forward_count", 0) <= 0:
                raise RuntimeError("incomplete LoSA KV statistics export")
            self._kv_stats_request_index += 1

        response = self.tokenizer.decode(
            output_ids[0].tolist(), skip_special_tokens=True
        )
        until = gen_kwargs.get("until", []) or []
        if isinstance(until, str):
            until = [until]
        for stop_sequence in until:
            response = response.split(stop_sequence, 1)[0]
        token_count = (
            int(output_ids.numel())
            if self.eos_id is None
            else int((output_ids != self.eos_id).sum().item())
        )
        return response, token_count

    def generate_until(
        self, requests: List[Instance], disable_tqdm: bool = False
    ) -> List[str]:
        responses = []
        generated_tokens = 0
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "npu":
            torch.npu.synchronize(self.device)
        start = time.perf_counter()

        for request in tqdm(
            requests,
            disable=disable_tqdm or self.rank != 0,
            desc="Running generate_until requests",
        ):
            context, gen_kwargs = request.args
            response, token_count = self._generate_one(context, gen_kwargs)
            responses.append(response)
            generated_tokens += token_count
            self.cache_hook.add_partial(
                "generate_until", (context, gen_kwargs), response
            )
            if self.show_samples and self.rank == 0:
                print(f"Context:\n{context}\nResponse:\n{response}\n")

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "npu":
            torch.npu.synchronize(self.device)
        elapsed = time.perf_counter() - start
        throughput = generated_tokens / elapsed if elapsed else 0.0
        self._generation_stats = {
            "generated_tokens": int(generated_tokens),
            "generation_time_seconds": float(elapsed),
            "generation_tokens_per_second": float(throughput),
        }
        if self.rank == 0:
            print(f"Time taken: {elapsed:.4f} seconds")
            print(f"Generated token num: {generated_tokens}")
            print(f"Generated token num per second: {throughput:.4f}")
        return responses

    def loglikelihood(self, requests):
        raise NotImplementedError("Diffusion model adapters support generative tasks only")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("Diffusion model adapters support generative tasks only")
